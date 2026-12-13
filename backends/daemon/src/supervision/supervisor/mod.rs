//! The processes a daemon starts on its node and supervises.
//!
//! A node supervises two minimal entities: OS engine [`Process`]es and the logical [`Epoch`]s
//! running inside them. A spawn (`Spawn`) carries an engine's launch, and the node runs it as the
//! `engine` command of the daemon's own image (`proto::ENGINE_COMMAND`), with the launch inherited
//! and its lifeline, so every engine a daemon starts is of the daemon's build (or of the retained
//! previous image while an uncommitted cross-build exec may still restart an adopted epoch). Same-
//! build non-standby epochs share one OS [`Process`] (`shared = true`) via `--host-control`, while
//! standby failover replicas and retained previous-build launches run in dedicated OS processes
//! (`shared = false`) so a serving process crash never takes down a standby or mixes builds.
//!
//! Each OS process is a child of the daemon's supervisor shell (`service::shell`) and leads its
//! own session (and process group). Every process inherits an exit reason file
//! (`service::exit_reason`) and a shared memory file (`service::shm`) recording NCCL `/dev/shm`
//! mappings removed once the OS process is reaped.
//!
//! The service thread never polls on a fixed interval: it blocks in `poll(2)` on each process's
//! `pidfd` and `--host-control` socketpair, waking on exact deadlines ([`Supervisor::next_look`])
//! for [`TERMINATE_GRACE`] (`SIGTERM` → `SIGKILL`) and [`STOP_BOUND`].

mod process;

use proto::process::{
    Exit, FromHost, Reserve, Reserved, RetireReason, Spawn, Spawned, ToHost, from_host, reply,
    to_host,
};
use std::collections::{BTreeSet, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitStatus;
use std::time::{Duration, Instant};

use ::service::shell::{self, Command};

pub(crate) use self::process::SpawnOutcome;
use self::process::{
    Draining, DrainingSnapshot, Epoch, EpochSnapshot, EpochState, Process, ProcessSnapshot,
    inherit_host_control,
};
pub(crate) use crate::config::TERMINATE_GRACE;

/// How long a stop waits for the processes it ended before replying without them: derived from
/// [`TERMINATE_GRACE`] (`3 * TERMINATE_GRACE`, matching `MIN_NODE_LEASE`) so a process gets a full
/// grace window for `SIGTERM` plus headroom for `SIGKILL` and session cleanup.
pub(crate) const STOP_BOUND: Duration = Duration::from_secs(TERMINATE_GRACE.as_secs() * 3);

/// Encodes a [`storage::Claimant`] as a wire [`proto::process::Owner`].
pub(crate) fn owner_to_wire(claimant: storage::Claimant) -> proto::process::Owner {
    use proto::process::owner::Owner as Wire;
    proto::process::Owner {
        owner: Some(match claimant {
            storage::Claimant::Engine(engine) => Wire::Engine(engine),
            storage::Claimant::Head => Wire::Head(proto::process::Head {}),
        }),
    }
}

/// Decodes a wire [`proto::process::Owner`] into a [`storage::Claimant`].
pub(crate) fn claimant_from_wire(
    owner: Option<proto::process::Owner>,
) -> Result<storage::Claimant, String> {
    use proto::process::owner::Owner as Wire;
    match owner.and_then(|owner| owner.owner) {
        Some(Wire::Engine(engine)) => Ok(storage::Claimant::Engine(engine)),
        Some(Wire::Head(_)) => Ok(storage::Claimant::Head),
        None => Err("a forwarded request states no owner".to_owned()),
    }
}

/// Who asked for a launch or any other request: a connection of the leader's process socket, by
/// the identity the leader's service gives it, or the leader's updater, which asks over no
/// connection. A reply goes back to it, and so does the exit report of a launch it asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(crate) enum Requester {
    Connection(u64),
    Updater,
}

impl Requester {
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

/// Identity of a supervised logical epoch: the claimant it was started for, who asked for it, its
/// worker group, its rank, and the launch generation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct Key {
    owner: storage::Claimant,
    asker: Requester,
    group: String,
    rank: u32,
    generation: u64,
}

impl Key {
    /// Evidence that the OS process hosting this key exited and was reaped (`waitid`).
    fn process_reaped(
        self,
        host: &str,
        status: ExitStatus,
        reason: String,
        retire_reason: RetireReason,
    ) -> (Requester, Termination) {
        self.make_reaped(
            host,
            status.to_string(),
            reason,
            ExitKind::ProcessReaped,
            retire_reason,
        )
    }

    /// Evidence that an epoch whose OS process was just reaped previously reported exit code
    /// `code` via `FromHost::EpochExited`.
    fn process_reaped_code(
        self,
        host: &str,
        code: i32,
        reason: String,
        retire_reason: RetireReason,
    ) -> (Requester, Termination) {
        self.make_reaped(
            host,
            format!("exit status: {code}"),
            reason,
            ExitKind::ProcessReaped,
            retire_reason,
        )
    }

    /// Evidence that a logical epoch inside a still-running shared OS process ended via
    /// `FromHost::EpochExited` while sibling epochs continue running in that process.
    fn epoch_exited(
        self,
        host: &str,
        code: i32,
        reason: String,
        retire_reason: RetireReason,
    ) -> (Requester, Termination) {
        self.make_reaped(
            host,
            format!("exit status: {code}"),
            reason,
            ExitKind::EpochExited,
            retire_reason,
        )
    }

    fn make_reaped(
        self,
        host: &str,
        status: String,
        reason: String,
        kind: ExitKind,
        retire_reason: RetireReason,
    ) -> (Requester, Termination) {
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
            retire_reason: retire_reason as i32,
        };
        (asker, Termination { exit, kind })
    }
}

/// Recipients of an epoch's exit report: always the launch's requester (`launched`) so its
/// control connection (`EngineControl::accept` / `await_started`) wakes immediately when its
/// engine ends, plus the explicit stop's requester (`stopped`) when a different requester asked
/// to stop it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExitTargets {
    pub(crate) launched: Requester,
    pub(crate) stopped: Option<Requester>,
}

impl ExitTargets {
    pub(crate) fn for_launch(launched: Requester) -> Self {
        Self {
            launched,
            stopped: None,
        }
    }

    pub(crate) fn for_stop(launched: Requester, stopped: Requester) -> Self {
        Self {
            launched,
            stopped: (stopped != launched).then_some(stopped),
        }
    }

    /// Distinct client connection IDs that must receive `Downstream::Exit` for this exit.
    pub(crate) fn connections(self) -> impl Iterator<Item = u64> {
        let first = match self.launched {
            Requester::Connection(connection) => Some(connection),
            Requester::Updater => None,
        };
        let second = match self.stopped {
            Some(Requester::Connection(connection)) if Some(connection) != first => {
                Some(connection)
            }
            _ => None,
        };
        first.into_iter().chain(second)
    }

    /// Wire connection ID carried in `FromMember::Exited`: preserves an explicit stopper
    /// connection when present (the leader pairs it with the recorded launcher), otherwise
    /// preserves the launcher connection so `Updater`-initiated stops still wake the launcher on
    /// the leader without changing the wire format.
    pub(crate) fn member_wire(self) -> Option<u64> {
        match (self.stopped, self.launched) {
            (Some(Requester::Connection(connection)), _) => Some(connection),
            (_, Requester::Connection(connection)) => Some(connection),
            _ => Requester::Updater.wire(),
        }
    }

    #[cfg(test)]
    pub(crate) fn contains(self, requester: Requester) -> bool {
        self.launched == requester || self.stopped == Some(requester)
    }
}

/// Whether an exit report came from a logical epoch ending inside a still-living shared OS
/// process or from the OS process itself exiting and being reaped by the supervisor shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitKind {
    /// Logical `FromHost::EpochExited` inside a shared process that continues hosting siblings.
    EpochExited,
    /// The OS process exited and was reaped by `service::shell::Shell::reap`.
    ProcessReaped,
}

/// The evidence that a supervised epoch or OS process ended. Only the supervisor makes one
/// ([`Supervisor::exits`]); a member daemon's report is relayed to the leader
/// ([`Termination::relayed`]). It is the one input that ends an epoch for the updater: no timeout,
/// closed connection, or failed stop makes one.
///
/// Nothing outside the supervisor can make one: its fields are private and it has no public
/// constructor.
///
/// ```compile_fail,E0451
/// let exit = proto::process::Exit::default();
/// let _forged = daemon::supervision::Termination { exit };
/// ```
///
/// What is made of one is read through [`Termination::exit`]:
///
/// ```
/// fn launch(reaped: &daemon::supervision::Termination) -> u64 {
///     reaped.exit().generation
/// }
/// # let _ = launch;
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Termination {
    exit: Exit,
    kind: ExitKind,
}

impl Termination {
    /// The exit report: the node, group, rank, launch generation, exit status, and stated reason.
    pub fn exit(&self) -> &Exit {
        &self.exit
    }

    /// Distinguishes a logical epoch exit inside a still-running shared process from an OS
    /// process reap.
    pub fn kind(&self) -> ExitKind {
        self.kind
    }

    /// Typed cause of this epoch or host-process retirement.
    pub fn retire_reason(&self) -> RetireReason {
        self.exit.retire_reason()
    }

    /// The exit report, for its wire.
    pub(crate) fn into_exit(self) -> Exit {
        self.exit
    }

    /// The evidence a member daemon relayed to the leader's service.
    pub(super) fn relayed(exit: Exit) -> Self {
        Self {
            exit,
            kind: ExitKind::ProcessReaped,
        }
    }

    /// Evidence a test's stand-in for the supervision states.
    #[cfg(test)]
    pub(crate) fn stated(exit: Exit) -> Self {
        Self {
            exit,
            kind: ExitKind::ProcessReaped,
        }
    }
}

/// A listening socket held for a group until a process inherits it.
struct Reservation {
    owner: storage::Claimant,
    group: String,
    listener: TcpListener,
}

/// The previous daemon's executable image and sysroot kept across an in-place exec so restarting
/// or spawning an adopted epoch whose `engine_config.executable` names that build executes the
/// matching binary instead of this daemon's own image.
#[derive(Debug)]
pub(crate) struct PreviousImage {
    /// The `builder::sysroot::engine_build()` identity of `image`.
    pub(crate) build: String,
    pub(crate) image: OwnedFd,
    pub(crate) sysroot: Option<builder::sysroot::Named>,
}

impl PreviousImage {
    /// Wraps `image` for this daemon's own build (`builder::sysroot::engine_build()`).
    pub(crate) fn current(image: OwnedFd) -> Self {
        Self {
            build: builder::sysroot::engine_build(),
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

/// Returns whether `launch` is a standby failover replica (same non-zero epoch as its predecessor,
/// running beside the serving engine under a newer launch generation). Standbys always run in an
/// isolated OS process (`shared = false`) so a hard fault in the serving process never takes down
/// its standby.
fn is_standby(launch: &proto::config::EngineArgs) -> bool {
    launch
        .predecessor
        .as_ref()
        .is_some_and(|predecessor| predecessor.epoch == launch.epoch && launch.epoch != 0)
}

/// In-flight spawn extracted for retry on a fresh OS process (only when guaranteed not started on
/// the prior process: never dispatched, explicitly refused by the host, or host confirmed exited).
struct RetrySpawn {
    key: Key,
    request_id: u64,
    spawn: Spawn,
    reserved: Vec<(u64, Reservation)>,
    cancelled: bool,
}

/// The processes of one node.
pub(crate) struct Supervisor {
    /// This node's name in the deployment, its entry of `hosts`, which every exit names.
    host: String,
    /// The deployment's claims of the node's GPUs, claimed before launch and released once unused.
    gpus: super::gpus::Gpus,
    /// Executable image engines of this build run as their `engine` command.
    image: PathBuf,
    /// Engine build identity of [`Self::image`] (`builder::sysroot::engine_build()`).
    build: String,
    /// Previous daemon's executable image and sysroot retained across uncommitted cross-build
    /// execs; cleared on commit.
    previous: Option<PreviousImage>,
    /// Instance-scoped engine-interface version window spoken by this daemon.
    window: super::VersionWindow,
    /// All supervised OS processes on this node.
    processes: HashMap<u64, Process>,
    next_process: u64,
    next_host_request: u64,
    /// Asynchronous replies to queued/multiplexed spawns, drained via [`Supervisor::spawned`].
    spawned_replies: Vec<(Requester, proto::process::Reply)>,
    /// Stops awaiting completion of every epoch they ended, bounded by [`STOP_BOUND`].
    stopping: Vec<Stopping>,
    /// Completed stop replies, drained via [`Supervisor::stopped`].
    stopped: Vec<(Requester, proto::process::Reply)>,
    reservations: HashMap<u64, Reservation>,
    next_reservation: u64,
}

/// A stop not replied to yet: its asker and request, the epochs it ended that have not ended yet,
/// the launch generations of those that have, and when it replies regardless.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Stopping {
    asker: Requester,
    request: u64,
    keys: Vec<Key>,
    exited: Vec<u64>,
    #[serde(skip, default = "default_stop_deadline")]
    deadline: Instant,
}

fn default_stop_deadline() -> Instant {
    Instant::now() + STOP_BOUND
}

impl Supervisor {
    /// The GPUs of the node this supervisor places engines on.
    pub(crate) fn devices(&self) -> &super::gpus::Devices {
        self.gpus.devices()
    }

    /// Creates a supervisor for `host`, claiming GPUs in `gpus` and starting engines from `image`.
    pub(crate) fn new(host: String, gpus: super::gpus::Gpus, image: PathBuf) -> Self {
        Self {
            host,
            gpus,
            image,
            build: builder::sysroot::engine_build(),
            previous: None,
            window: super::VersionWindow::new(),
            processes: HashMap::new(),
            next_process: 1,
            next_host_request: 1,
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

    /// Drops the retained previous-daemon executable image once a cross-build update commits.
    pub(crate) fn clear_previous(&mut self) {
        self.previous = None;
    }

    /// The executable image every current-build engine on this node runs.
    pub(crate) fn image(&self) -> &std::path::Path {
        &self.image
    }

    pub(crate) fn host(&self) -> &str {
        &self.host
    }

    /// Whether every process control channel and spawn queue is quiescent enough for a daemon
    /// `exec` checkpoint right now.
    pub(crate) fn can_checkpoint(&self) -> bool {
        self.processes.values().all(Process::can_checkpoint)
    }

    /// The OS PID hosting a running epoch identified by `(group, rank, generation)`.
    pub(crate) fn pid_of(&self, group: &str, rank: u32, generation: u64) -> Option<u32> {
        self.processes.values().find_map(|process| {
            process
                .epochs
                .iter()
                .any(|epoch| {
                    epoch.is_running()
                        && epoch.key.group == group
                        && epoch.key.rank == rank
                        && epoch.key.generation == generation
                })
                .then_some(process.child.id())
        })
    }

    /// Rebinds every locally supervised epoch's asker to [`Requester::Updater`] when this member
    /// daemon promotes to leader (the old leader's connection ids no longer exist here).
    pub(crate) fn rebind_to_updater(&mut self) {
        for process in self.processes.values_mut() {
            for epoch in &mut process.epochs {
                epoch.key.asker = Requester::Updater;
                if let EpochState::Stopping { report, .. } = &mut epoch.state {
                    *report = Requester::Updater;
                }
            }
        }
    }

    /// Whether any held GPU is no longer used by any supervised process and is pinned solely by
    /// [`super::gpus::Retention`].
    pub(crate) fn has_idle_retained_gpus(&self) -> bool {
        let running: BTreeSet<u32> = self.processes.values().flat_map(Process::gpus).collect();
        self.gpus.has_idle_retained(&running)
    }

    /// Reconciles local GPU retention records against the node Storage Server's authoritative
    /// retained claims and device storage, releasing any GPU that neither a supervised process
    /// nor the server still keeps.
    pub(crate) fn reconcile_retention(&mut self, retained: &super::gpus::StorageRetention) {
        let running_epochs: BTreeSet<u64> = self
            .processes
            .values()
            .flat_map(|process| process.epochs.iter().map(|epoch| epoch.epoch))
            .collect();
        if self.gpus.reconcile(retained, &running_epochs) {
            self.release_unused_gpus();
        }
    }

    /// Decides whether an engine launch requesting `requested_build` runs from this daemon's own
    /// image (`Ok(false)`) or from [`Self::previous`] (`Ok(true)`).
    fn select_previous(&self, generation: u64, requested_build: &str) -> Result<bool, String> {
        if requested_build.is_empty() || requested_build == self.build {
            return Ok(false);
        }
        if let Some(previous) = &self.previous
            && previous.build == requested_build
        {
            return Ok(true);
        }
        Err(format!(
            "engine {generation} requires build `{requested_build}`, which does not match this \
             daemon's build `{}` and no matching previous image is held",
            self.build
        ))
    }

    /// Releases every GPU no supervised epoch runs on and no epoch retains storage on.
    fn release_unused_gpus(&mut self) {
        let running: BTreeSet<u32> = self.processes.values().flat_map(Process::gpus).collect();
        self.gpus.release(&running);
    }

    /// Records a claim of the deployment's storage at this node's Storage Server.
    pub(crate) fn storage_claimed(
        &mut self,
        claimant: storage::Claimant,
        claim: &proto::process::Claim,
    ) {
        let scopes: Vec<hlse_core::updater::WorkerId> = claim
            .scopes
            .iter()
            .map(super::processes::scope_to_core)
            .collect();
        let release: Vec<hlse_core::updater::WorkerId> = claim
            .release
            .iter()
            .map(super::processes::scope_to_core)
            .collect();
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
    fn check_reservations(&self, owner: storage::Claimant, spawn: &Spawn) -> Result<(), String> {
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
    /// Same-build non-standby launches (`shared = true`) multiplex onto an existing shared
    /// [`Process`] once it has sent `FromHost::Hello` (or queue directly in that process's
    /// `epochs` as `EpochState::Spawning { host_request: None, .. }` while `HostHello` is in
    /// flight). Standby failover replicas and retained previous-build launches (`shared = false`)
    /// always start in a dedicated OS [`Process`] with no `--host-control` channel.
    pub(crate) fn spawn_or_defer(
        &mut self,
        owner: storage::Claimant,
        asker: Requester,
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
        let placement = LaunchGpus::of(&launch, self.gpus.devices())
            .map_err(|error| format!("placing engine {}: {error}", spawn.generation))?;
        let shared = !use_previous && !is_standby(&launch);
        // CUPTI is subscribed or kept unloaded once per OS process, as its first epoch starts:
        // an epoch joins only a process of its own setting, and otherwise starts one.
        let counters = launch.engine_config.profiling.counters;

        if shared {
            let now = Instant::now();
            if let Some(process_id) = self
                .processes
                .values()
                .find(|process| process.accepts_shared(&self.build, counters, now))
                .map(|process| process.id)
            {
                let key = Key {
                    owner,
                    asker,
                    group: spawn.group.clone(),
                    rank: spawn.rank,
                    generation: spawn.generation,
                };
                return self
                    .dispatch_spawn_epoch(process_id, key, request_id, spawn, launch, placement);
            }

            if let Some(process_id) = self
                .processes
                .values()
                .find(|process| process.awaiting_hello(&self.build, counters))
                .map(|process| process.id)
                && let Some(process) = self.processes.get_mut(&process_id)
            {
                process.epochs.push(Epoch {
                    key: Key {
                        owner,
                        asker,
                        group: spawn.group.clone(),
                        rank: spawn.rank,
                        generation: spawn.generation,
                    },
                    epoch: placement.epoch,
                    gpus: BTreeSet::new(),
                    state: EpochState::Spawning {
                        request_id,
                        host_request: None,
                        spawn: spawn.clone(),
                        reserved: Vec::new(),
                        cancelled: false,
                        cancel_stop: None,
                    },
                });
                return Ok(SpawnOutcome::Pending);
            }
        }

        let mode = if use_previous {
            ProcessMode::PreviousBuild
        } else if shared {
            ProcessMode::Shared
        } else {
            ProcessMode::Isolated
        };
        let key = Key {
            owner,
            asker,
            group: spawn.group.clone(),
            rank: spawn.rank,
            generation: spawn.generation,
        };
        let pid = self.start_os_process(key, spawn, &launch, placement, mode)?;
        Ok(SpawnOutcome::Spawned(pid))
    }

    /// Dispatches `ToHost::SpawnEpoch` to an already-ready shared [`Process`]. If writing to the
    /// Unix socketpair fails synchronously (broken/closed peer before delivery), restores the
    /// reservations, closes the broken channel, and starts a fresh shared OS process immediately.
    fn dispatch_spawn_epoch(
        &mut self,
        process_id: u64,
        key: Key,
        client_request_id: u64,
        spawn: &Spawn,
        launch: proto::config::EngineArgs,
        placement: LaunchGpus,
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

        // Keep the original `Reservation` entries until `EpochSpawned` succeeds so an explicit
        // refusal or confirmed host crash restores them cleanly before starting a fresh process.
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
            kind: Some(to_host::Kind::SpawnEpoch(proto::process::SpawnEpoch {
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
            .processes
            .get_mut(&process_id)
            .and_then(|process| process.control.as_mut())
            .is_some_and(|control| control.send_with(&frame, &borrowed).is_ok());
        drop(borrowed);
        drop(send_fds);

        if sent {
            let gpus: BTreeSet<u32> = placement.gpus.into_iter().collect();
            self.gpus.place(placement.epoch, placement.ranks);
            if let Some(process) = self.processes.get_mut(&process_id) {
                process.epochs.push(Epoch {
                    key,
                    epoch: placement.epoch,
                    gpus,
                    state: EpochState::Spawning {
                        request_id: client_request_id,
                        host_request: Some(host_req_id),
                        spawn: spawn.clone(),
                        reserved,
                        cancelled: false,
                        cancel_stop: None,
                    },
                });
            }
            tracing::info!(
                process_id,
                group = %spawn.group,
                rank = spawn.rank,
                generation = spawn.generation,
                "dispatched SpawnEpoch to shared engine process"
            );
            return Ok(SpawnOutcome::Pending);
        }

        // Send failed on the peer socket before delivery: restore reservations, detach the broken
        // control channel (settling any concurrent in-flight/queued spawns on that process so
        // none wedge), and start a fresh shared OS process immediately.
        for (id, prev) in reserved {
            self.reservations.insert(id, prev);
        }
        let retries = self.detach_control(
            process_id,
            Instant::now(),
            RetireReason::ControlChannelBroken,
        );
        let mut gpus_changed = false;
        self.retry_spawns(retries, &mut gpus_changed);
        let pid = self.start_os_process(key, spawn, &launch, placement, ProcessMode::Shared)?;
        Ok(SpawnOutcome::Spawned(pid))
    }

    /// Starts a new OS `hlse engine` process (shared with `--host-control`, isolated for standby
    /// replicas, or isolated on a retained previous build) and registers its initial [`Epoch`] in
    /// `self.processes`.
    fn start_os_process(
        &mut self,
        key: Key,
        spawn: &Spawn,
        launch: &proto::config::EngineArgs,
        placement: LaunchGpus,
        mode: ProcessMode,
    ) -> Result<u32, String> {
        let use_previous = mode == ProcessMode::PreviousBuild;
        let shared = mode == ProcessMode::Shared;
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

        let (child, control, build) = match self.exec_child(spawn, launch_fd, use_previous, shared)
        {
            Ok(started) => started,
            Err(error) => {
                self.release_unused_gpus();
                return Err(error);
            }
        };

        // A repeated spawn for an already-tracked launch replaces the prior epoch cleanly.
        self.replace_duplicate_key(&key, key.asker);

        let pid = child.id();
        let gpus: BTreeSet<u32> = placement.gpus.into_iter().collect();
        self.gpus.place(placement.epoch, placement.ranks);
        let process_id = self.next_process;
        self.next_process += 1;
        self.processes.insert(
            process_id,
            Process {
                id: process_id,
                build,
                shared,
                counters: Some(launch.engine_config.profiling.counters),
                child,
                control,
                ready: false,
                draining: None,
                epochs: vec![Epoch {
                    key,
                    epoch: placement.epoch,
                    gpus,
                    state: EpochState::Running,
                }],
            },
        );
        tracing::info!(
            process_id,
            shared,
            group = %spawn.group,
            rank = spawn.rank,
            generation = spawn.generation,
            pid,
            "started a process"
        );
        Ok(pid)
    }

    /// Replaces any existing running epoch matching `key` across `self.processes`.
    fn replace_duplicate_key(&mut self, key: &Key, asker: Requester) {
        let now = Instant::now();
        let reason = "a repeated spawn of its launch replaced it".to_owned();
        for process in self.processes.values_mut() {
            let Some(pos) = process
                .epochs
                .iter()
                .position(|epoch| epoch.is_running() && &epoch.key == key)
            else {
                continue;
            };
            process.epochs[pos].state = EpochState::Stopping {
                report: asker,
                explicit: true,
                reason: Some(reason.clone()),
                reported_exit: None,
                started: now,
            };
            if process.has_live_work() {
                process.send_stop_epoch(key.generation, &reason);
            } else {
                signal_session(process.child.id(), libc::SIGKILL);
                process.control = None;
                process.shared = false;
                process.draining = Some(Draining::killed(false, RetireReason::Stopped));
            }
        }
    }

    /// Executes the OS child process through the supervisor shell, creating a `--host-control`
    /// Unix socketpair only when `shared` is `true`.
    fn exec_child(
        &mut self,
        spawn: &Spawn,
        launch: OwnedFd,
        use_previous: bool,
        shared: bool,
    ) -> Result<(Child, Option<::service::Connection>, String), String> {
        let shell = shell::get().map_err(|error| format!("starting the process: {error}"))?;
        let (image_file, program, sysroot, build): (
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
                previous.build.clone(),
            )
        } else {
            let file = std::fs::File::open(&self.image)
                .map_err(|error| format!("opening {}: {error}", self.image.display()))?;
            (Some(file), self.image.clone(), None, self.build.clone())
        };
        let reason = ::service::exit_reason::create()
            .map_err(|error| format!("creating the process's exit reason file: {error}"))?;
        let shared_mem = ::service::shm::create()
            .map_err(|error| format!("creating the process's shared memory file: {error}"))?;

        let (daemon_control, child_control_fd) = if shared {
            let (daemon_end, child_end) = UnixStream::pair()
                .map_err(|error| format!("creating host-control socketpair: {error}"))?;
            let connection = ::service::Connection::new(daemon_end)
                .map_err(|error| format!("configuring host-control socket: {error}"))?;
            (Some(connection), Some(OwnedFd::from(child_end)))
        } else {
            (None, None)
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
        ::service::shm::inherit(&mut command, &shared_mem);
        command.args(::service::logging::arguments());
        inherit_lifeline(&mut command, shell.lifeline());
        command.session();
        for reservation in &spawn.inherit {
            if let Some(held) = self.reservations.get(reservation) {
                command.inherit(held.listener.as_fd());
            }
        }

        let records = Records {
            reason: Some(reason),
            shared: Some(shared_mem),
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
        for reservation in &spawn.inherit {
            self.reservations.remove(reservation);
        }
        Ok((child, daemon_control, build))
    }

    /// Binds a listening socket for `owner`'s group and holds it until a spawn inherits it.
    pub(crate) fn reserve(
        &mut self,
        owner: storage::Claimant,
        reserve: &Reserve,
        address: Option<IpAddr>,
    ) -> Result<Reserved, String> {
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

    /// Stops every epoch of `owner`'s `group`, of launch generation `generation` when named, as
    /// request `request` of `asker` asked.
    pub(crate) fn stop(
        &mut self,
        owner: storage::Claimant,
        asker: Requester,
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
        let mut detach_controls = Vec::new();
        for (&process_id, process) in &mut self.processes {
            let mut stop_generations = Vec::new();
            let mut idx = 0;
            while idx < process.epochs.len() {
                if !matches(&process.epochs[idx].key) {
                    idx += 1;
                    continue;
                }
                let epoch_asker = process.epochs[idx].key.asker;
                let epoch_key = process.epochs[idx].key.clone();
                match &mut process.epochs[idx].state {
                    EpochState::Spawning {
                        host_request: None,
                        request_id,
                        ..
                    } => {
                        let req_id = *request_id;
                        process.epochs.swap_remove(idx);
                        self.spawned_replies.push((
                            epoch_asker,
                            proto::process::Reply {
                                id: req_id,
                                error: "launch cancelled by stop".to_owned(),
                                kind: None,
                                lost: false,
                            },
                        ));
                        continue;
                    }
                    EpochState::Spawning {
                        host_request: Some(_),
                        request_id,
                        cancelled,
                        cancel_stop,
                        ..
                    } => {
                        if !*cancelled {
                            *cancelled = true;
                            *cancel_stop = Some(asker);
                            self.spawned_replies.push((
                                epoch_asker,
                                proto::process::Reply {
                                    id: *request_id,
                                    error: "launch cancelled by stop".to_owned(),
                                    kind: None,
                                    lost: false,
                                },
                            ));
                        }
                        if !keys.contains(&epoch_key) {
                            keys.push(epoch_key);
                        }
                    }
                    EpochState::Running => {
                        stop_generations.push(epoch_key.generation);
                        process.epochs[idx].state = EpochState::Stopping {
                            report: asker,
                            explicit: true,
                            reason: None,
                            reported_exit: None,
                            started: now,
                        };
                        if !keys.contains(&epoch_key) {
                            keys.push(epoch_key);
                        }
                    }
                    EpochState::Stopping { report, .. } => {
                        if *report == epoch_asker && asker != epoch_asker {
                            *report = asker;
                        }
                        if !keys.contains(&epoch_key) {
                            keys.push(epoch_key);
                        }
                    }
                }
                idx += 1;
            }

            if !stop_generations.is_empty() {
                if process.ready {
                    let mut any_unsent = false;
                    for gen_id in stop_generations {
                        if !process.send_stop_epoch(gen_id, "") {
                            any_unsent = true;
                        }
                    }
                    if any_unsent {
                        detach_controls.push((process_id, RetireReason::ControlChannelBroken));
                    } else if !process.has_live_work()
                        && process.epochs.iter().any(Epoch::is_stopping)
                        && process.draining.is_none()
                    {
                        process.draining = Some(Draining::terminating(now, RetireReason::Stopped));
                    }
                } else {
                    // Dedicated non-shared process or freshly spawned shared process still
                    // awaiting `HostHello`: an explicit stop retires it as `Stopped` (never
                    // `ControlChannelBroken`) while retrying any queued unsent sibling spawns.
                    detach_controls.push((process_id, RetireReason::Stopped));
                }
            }
        }
        let mut retries = Vec::new();
        for (process_id, reason) in detach_controls {
            retries.extend(self.detach_control(process_id, now, reason));
        }
        let mut gpus_changed = false;
        self.retry_spawns(retries, &mut gpus_changed);
        self.stopping.push(Stopping {
            asker,
            request,
            keys,
            exited: Vec::new(),
            deadline: now + STOP_BOUND,
        });
        if generation.is_none() {
            self.reservations
                .retain(|_, held| held.owner != owner || held.group != group);
        }
        self.settle_stops(now);
    }

    /// Ends what a closed connection leaves: every epoch it asked for, and when it was `engine`'s
    /// process link, every epoch and reservation owned by `engine`.
    pub(crate) fn release(&mut self, connection: u64, engine: Option<u64>) {
        let owner = engine.map(storage::Claimant::Engine);
        let now = Instant::now();
        let mut detach_controls = Vec::new();
        for (&process_id, process) in &mut self.processes {
            let mut stop_epochs = Vec::new();
            let mut idx = 0;
            while idx < process.epochs.len() {
                let matched = process.epochs[idx].key.asker == Requester::Connection(connection)
                    || Some(process.epochs[idx].key.owner) == owner;
                if !matched {
                    idx += 1;
                    continue;
                }
                match &mut process.epochs[idx].state {
                    EpochState::Spawning {
                        host_request: None, ..
                    } => {
                        process.epochs.swap_remove(idx);
                        continue;
                    }
                    EpochState::Spawning {
                        host_request: Some(_),
                        cancelled,
                        ..
                    } => {
                        *cancelled = true;
                    }
                    EpochState::Running => {
                        let reason = if Some(process.epochs[idx].key.owner) == owner {
                            "the process link of the engine that owns it closed"
                        } else {
                            "the connection that asked for its launch closed"
                        };
                        let report = process.epochs[idx].key.asker;
                        let gen_id = process.epochs[idx].key.generation;
                        process.epochs[idx].state = EpochState::Stopping {
                            report,
                            explicit: true,
                            reason: Some(reason.to_owned()),
                            reported_exit: None,
                            started: now,
                        };
                        stop_epochs.push((gen_id, reason));
                    }
                    EpochState::Stopping { .. } => {}
                }
                idx += 1;
            }
            if !stop_epochs.is_empty() {
                if process.ready {
                    let mut any_unsent = false;
                    for (gen_id, reason) in stop_epochs {
                        if !process.send_stop_epoch(gen_id, reason) {
                            any_unsent = true;
                        }
                    }
                    if any_unsent {
                        detach_controls.push((process_id, RetireReason::ControlChannelBroken));
                    } else if !process.has_live_work()
                        && process.epochs.iter().any(Epoch::is_stopping)
                        && process.draining.is_none()
                    {
                        process.draining = Some(Draining::terminating(now, RetireReason::Stopped));
                    }
                } else {
                    detach_controls.push((process_id, RetireReason::Stopped));
                }
            }
        }
        let mut retries = Vec::new();
        for (process_id, reason) in detach_controls {
            retries.extend(self.detach_control(process_id, now, reason));
        }
        let mut gpus_changed = false;
        self.retry_spawns(retries, &mut gpus_changed);
        if let Some(owner) = owner {
            self.reservations.retain(|_, held| held.owner != owner);
        }
    }

    /// Ends every process this daemon supervises as the daemon shuts down.
    pub(crate) fn terminate_all(&mut self) {
        let now = Instant::now();
        for process in self.processes.values_mut() {
            process.control = None;
            process.shared = false;
            process
                .epochs
                .retain(|epoch| !matches!(epoch.state, EpochState::Spawning { .. }));
            for epoch in &mut process.epochs {
                if epoch.is_running() {
                    epoch.state = EpochState::Stopping {
                        report: epoch.key.asker,
                        explicit: true,
                        reason: None,
                        reported_exit: None,
                        started: now,
                    };
                }
            }
            if process.draining.is_none() {
                signal_session(process.child.id(), libc::SIGTERM);
                process.draining = Some(Draining::terminating(now, RetireReason::Stopped));
            }
        }
        self.reservations.clear();
        let deadline = now + STOP_BOUND;
        while !self.processes.is_empty() && Instant::now() < deadline {
            let _ = self.exits();
            if !self.processes.is_empty() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let wait = self
                    .next_look()
                    .map_or(remaining, |next| next.min(remaining));
                let mut fds = self.poll_fds();
                let _ = ::service::wait_ready(&mut fds, Some(wait));
            }
        }
        if !self.processes.is_empty() {
            tracing::warn!(
                processes = self.processes.len(),
                "processes did not end within the bound as their daemon ended"
            );
        }
        for process in self.processes.values_mut() {
            if process.child.has_exited().unwrap_or(false) {
                let removed = process.child.release_shared_memory();
                if !removed.is_empty() {
                    tracing::info!(
                        pid = process.child.id(),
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

    /// Processes all incoming `FromHost` messages on `--host-control` channels, dispatches queued
    /// spawns once `HostHello` arrives, retries safe fallbacks, reaps exited OS processes, and
    /// settles stops. Never blocks.
    pub(crate) fn exits(&mut self) -> Vec<(ExitTargets, Termination)> {
        let now = Instant::now();
        let mut reported = Vec::new();
        let mut retry_spawns = Vec::new();
        let mut gpus_changed = false;

        // 1. Drain `--host-control` channels (`HostHello`, `EpochSpawned`, `EpochExited`) purely
        //    event-driven over socketpair + pidfd (no split-brain fallback timeouts).
        let process_ids: Vec<u64> = self.processes.keys().copied().collect();
        for process_id in process_ids {
            self.poll_process_control(
                process_id,
                now,
                &mut reported,
                &mut retry_spawns,
                &mut gpus_changed,
            );
        }

        // 2. Retry spawns guaranteed not started on the previous process.
        self.retry_spawns(retry_spawns, &mut gpus_changed);

        // 2b. Never kill a shared OS process while any live sibling epoch (`has_live_work()`) is
        //     still serving or spawning in it, even if a hosted `Stopping` epoch takes longer than
        //     `TERMINATE_GRACE`. Only processes with no remaining live work enter `Draining`.
        for process in self.processes.values_mut() {
            if process.draining.is_none()
                && !process.has_live_work()
                && process.epochs.iter().any(Epoch::is_stopping)
            {
                if process.control.is_none() {
                    signal_session(process.child.id(), libc::SIGTERM);
                }
                process.draining = Some(Draining::terminating(now, RetireReason::Stopped));
            }
        }

        // 3. Observe OS exits via `pidfd`, escalate draining processes past `TERMINATE_GRACE`,
        //    and reap once sessions are empty — fanning out `ExitKind::ProcessReaped` for every
        //    hosted epoch.
        let mut late_retries = Vec::new();
        let mut reaped_processes = Vec::new();
        let process_ids: Vec<u64> = self.processes.keys().copied().collect();
        for process_id in process_ids {
            let Some(process) = self.processes.get_mut(&process_id) else {
                continue;
            };
            let already_exited = process.draining.as_ref().is_some_and(|d| d.exited);
            if !already_exited && child_exited(&mut process.child, process_id) {
                // Drain any final `EpochExited` frames buffered before OS exit.
                self.poll_process_control(
                    process_id,
                    now,
                    &mut reported,
                    &mut late_retries,
                    &mut gpus_changed,
                );
                let Some(process) = self.processes.get_mut(&process_id) else {
                    continue;
                };
                process.control = None;
                process.shared = false;
                late_retries.extend(extract_spawning_epochs(process));
                let retire_reason = process
                    .draining
                    .as_ref()
                    .map_or(RetireReason::ProcessExited, |d| d.reason);
                signal_session(process.child.id(), libc::SIGKILL);
                process.draining = Some(Draining::killed(true, retire_reason));
            }

            let Some(process) = self.processes.get_mut(&process_id) else {
                continue;
            };
            if let Some(draining) = process.draining.as_mut() {
                let grace_over = draining
                    .terminated
                    .is_none_or(|started| now.duration_since(started) >= TERMINATE_GRACE);
                if !draining.killed && (draining.exited || grace_over) {
                    if !draining.exited {
                        tracing::warn!(
                            process_id,
                            pid = process.child.id(),
                            "a process did not end after grace; its session is sent SIGKILL"
                        );
                    }
                    signal_session(process.child.id(), libc::SIGKILL);
                    draining.killed = true;
                }
                if draining.exited {
                    let needs_scan = if draining.session_wait.is_empty() {
                        draining.session_retry_at.is_none_or(|at| now >= at)
                    } else {
                        draining.session_wait_ready()
                            || draining.session_retry_at.is_some_and(|at| now >= at)
                    };
                    if needs_scan {
                        let mut members = session_members(process.child.id());
                        if !members.is_empty() {
                            signal_session(process.child.id(), libc::SIGKILL);
                            let (opened, non_esrch_err) = open_session_pidfds(&members);
                            if opened.is_empty() && !non_esrch_err {
                                // Every member exited (`ESRCH`) between `/proc` and `pidfd_open`:
                                // re-check once immediately so we reap on this turn without
                                // scheduling a zero-delay spin.
                                members = session_members(process.child.id());
                                if !members.is_empty() {
                                    signal_session(process.child.id(), libc::SIGKILL);
                                    let (reopened, _) = open_session_pidfds(&members);
                                    draining.session_wait = reopened;
                                    draining.session_retry_at = Some(now + TERMINATE_GRACE);
                                }
                            } else {
                                let all_watched = opened.len() == members.len();
                                draining.session_wait = opened;
                                draining.session_retry_at = if all_watched {
                                    None
                                } else {
                                    Some(now + TERMINATE_GRACE)
                                };
                            }
                        }
                        if members.is_empty() {
                            draining.session_wait.clear();
                            match process.child.reap() {
                                Ok(status) => {
                                    draining.session_retry_at = None;
                                    reaped_processes.push((process_id, status));
                                }
                                Err(error) => {
                                    draining.session_retry_at = Some(now + TERMINATE_GRACE);
                                    tracing::warn!(
                                        process_id,
                                        pid = process.child.id(),
                                        %error,
                                        "an exited process could not be reaped; retrying after terminate grace"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        for (process_id, status) in reaped_processes {
            let Some(process) = self.processes.remove(&process_id) else {
                continue;
            };
            gpus_changed = true;
            let os_reason = process.child.reason();
            let removed = process.child.release_shared_memory();
            if !removed.is_empty() {
                tracing::info!(
                    process_id,
                    pid = process.child.id(),
                    ?removed,
                    "removed the NCCL shared memory a process left"
                );
            }
            let drain_reason = process
                .draining
                .as_ref()
                .map_or(RetireReason::ProcessExited, |d| d.reason);
            let sticky_detail = (drain_reason == RetireReason::StickyGpuFault)
                .then(|| {
                    process.epochs.iter().find_map(|epoch| match &epoch.state {
                        EpochState::Stopping {
                            reported_exit: Some((_, reason)),
                            ..
                        } if !reason.is_empty() => Some(reason.clone()),
                        _ => None,
                    })
                })
                .flatten();
            for epoch in process.epochs {
                match epoch.state {
                    EpochState::Stopping {
                        report,
                        explicit,
                        reason,
                        reported_exit,
                        ..
                    } => {
                        let retire_reason = match drain_reason {
                            RetireReason::StickyGpuFault | RetireReason::ControlChannelBroken => {
                                drain_reason
                            }
                            _ if explicit || reason.is_some() => RetireReason::Stopped,
                            _ if reported_exit.is_some() => RetireReason::EpochExited,
                            other => other,
                        };
                        let (reaped_code, final_reason) = match reported_exit {
                            Some((code, slot_reason)) => {
                                (Some(code), reason.unwrap_or(slot_reason))
                            }
                            None => (None, reason.unwrap_or_else(|| os_reason.clone())),
                        };
                        tracing::info!(
                            owner = ?epoch.key.owner,
                            group = %epoch.key.group,
                            rank = epoch.key.rank,
                            generation = epoch.key.generation,
                            %status,
                            ?retire_reason,
                            reason = %final_reason,
                            "a process ended"
                        );
                        self.mark_stopped_key(&epoch.key);
                        let (launched, reaped) = match reaped_code {
                            Some(code) => epoch.key.process_reaped_code(
                                &self.host,
                                code,
                                final_reason,
                                retire_reason,
                            ),
                            None => epoch.key.process_reaped(
                                &self.host,
                                status,
                                final_reason,
                                retire_reason,
                            ),
                        };
                        reported.push((ExitTargets::for_stop(launched, report), reaped));
                    }
                    EpochState::Running => {
                        let epoch_reason = if !os_reason.is_empty() {
                            os_reason.clone()
                        } else {
                            sticky_detail.clone().unwrap_or_default()
                        };
                        tracing::info!(
                            owner = ?epoch.key.owner,
                            group = %epoch.key.group,
                            rank = epoch.key.rank,
                            generation = epoch.key.generation,
                            %status,
                            retire_reason = ?drain_reason,
                            reason = %epoch_reason,
                            "a hosted epoch ended with its process"
                        );
                        self.mark_stopped_key(&epoch.key);
                        let (asker, reaped) = epoch.key.process_reaped(
                            &self.host,
                            status,
                            epoch_reason,
                            drain_reason,
                        );
                        reported.push((ExitTargets::for_launch(asker), reaped));
                    }
                    EpochState::Spawning { .. } => {}
                }
            }
        }

        self.retry_spawns(late_retries, &mut gpus_changed);
        self.settle_stops(now);
        if gpus_changed || !reported.is_empty() {
            self.release_unused_gpus();
        }
        reported
    }

    /// Drains incoming `FromHost` messages on `process_id`'s control channel.
    fn poll_process_control(
        &mut self,
        process_id: u64,
        now: Instant,
        reported: &mut Vec<(ExitTargets, Termination)>,
        retry_spawns: &mut Vec<RetrySpawn>,
        gpus_changed: &mut bool,
    ) {
        let mut received = Vec::new();
        let mut closed = false;
        if let Some(process) = self.processes.get_mut(&process_id)
            && let Some(control) = process.control.as_mut()
        {
            loop {
                match control.try_recv::<FromHost>() {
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
                    let compatible = self.processes.get(&process_id).is_some_and(|process| {
                        (hello.build == proto::BUILD
                            || hello.build == proto::ENGINE_BUILD
                            || hello.build == process.build)
                            && proto::agree(hello.oldest, hello.newest, window).is_ok()
                    });
                    let mut queued_to_dispatch = Vec::new();
                    if let Some(process) = self.processes.get_mut(&process_id)
                        && !process.ready
                        && process.draining.is_none()
                    {
                        if compatible {
                            tracing::info!(
                                process_id,
                                pid = process.child.id(),
                                build = %hello.build,
                                initial_engine = hello.initial_engine,
                                "shared engine process ready for epoch multiplexing"
                            );
                            process.ready = true;
                            queued_to_dispatch = extract_queued_spawns(process);
                        } else {
                            tracing::warn!(
                                process_id,
                                stated_build = %hello.build,
                                expected_build = %process.build,
                                "host hello incompatible; marking process unshared"
                            );
                            process.control = None;
                            process.shared = false;
                            retry_spawns.extend(extract_queued_spawns(process));
                        }
                    }
                    // Dispatch every spawn that queued while waiting for `HostHello`.
                    for queued in queued_to_dispatch {
                        self.dispatch_queued_spawn(process_id, queued);
                    }
                }
                Some(from_host::Kind::EpochSpawned(ack)) => {
                    let removed = self.processes.get_mut(&process_id).and_then(|process| {
                        let pos = process.epochs.iter().position(|epoch| {
                            matches!(
                                epoch.state,
                                EpochState::Spawning {
                                    host_request: Some(req_id),
                                    ..
                                } if req_id == ack.request_id
                            )
                        })?;
                        Some(process.epochs.swap_remove(pos))
                    });
                    let Some(Epoch {
                        key,
                        epoch: storage_epoch,
                        gpus,
                        state:
                            EpochState::Spawning {
                                request_id,
                                spawn,
                                reserved,
                                cancelled,
                                cancel_stop,
                                ..
                            },
                    }) = removed
                    else {
                        continue;
                    };
                    if ack.error.is_empty() {
                        if cancelled {
                            let (report, reason) = match cancel_stop {
                                Some(stop_asker) => (stop_asker, None),
                                None => (
                                    key.asker,
                                    Some(
                                        "the connection that asked for its launch closed"
                                            .to_owned(),
                                    ),
                                ),
                            };
                            if let Some(process) = self.processes.get_mut(&process_id) {
                                process.send_stop_epoch(
                                    key.generation,
                                    reason.as_deref().unwrap_or(""),
                                );
                                process.epochs.push(Epoch {
                                    key,
                                    epoch: storage_epoch,
                                    gpus,
                                    state: EpochState::Stopping {
                                        report,
                                        explicit: true,
                                        reason,
                                        reported_exit: None,
                                        started: now,
                                    },
                                });
                                if !process.has_live_work() && process.draining.is_none() {
                                    process.draining =
                                        Some(Draining::terminating(now, RetireReason::Stopped));
                                }
                            }
                        } else {
                            // Host accepted the epoch and owns the duplicated listeners.
                            drop(reserved);
                            self.replace_duplicate_key(&key, key.asker);
                            if let Some(process) = self.processes.get_mut(&process_id) {
                                let pid = process.child.id();
                                let asker = key.asker;
                                process.epochs.push(Epoch {
                                    key,
                                    epoch: storage_epoch,
                                    gpus,
                                    state: EpochState::Running,
                                });
                                self.spawned_replies.push((
                                    asker,
                                    proto::process::Reply {
                                        id: request_id,
                                        error: String::new(),
                                        kind: Some(reply::Kind::Spawned(Spawned { pid })),
                                        lost: false,
                                    },
                                ));
                            }
                        }
                    } else {
                        // Explicit host refusal guarantees the epoch was NOT started on this
                        // process, so retrying on a fresh OS process cannot split-brain.
                        tracing::info!(
                            process_id,
                            engine = ack.engine,
                            error = %ack.error,
                            "shared engine process declined SpawnEpoch; falling back to fresh process"
                        );
                        if let Some(process) = self.processes.get_mut(&process_id) {
                            process.control = None;
                            process.shared = false;
                            if !process.has_live_work() && process.draining.is_none() {
                                process.draining = Some(Draining::terminating(
                                    now,
                                    RetireReason::ControlChannelBroken,
                                ));
                            }
                        }
                        retry_spawns.push(RetrySpawn {
                            key,
                            request_id,
                            spawn,
                            reserved,
                            cancelled,
                        });
                    }
                }
                Some(from_host::Kind::EpochExited(exited)) => {
                    let mut settled_now = None;
                    if let Some(process) = self.processes.get_mut(&process_id) {
                        if exited.sticky_fault {
                            retry_spawns.extend(extract_queued_spawns(process));
                            if let Some(draining) = process.draining.as_mut() {
                                draining.reason = RetireReason::StickyGpuFault;
                            } else {
                                process.draining =
                                    Some(Draining::terminating(now, RetireReason::StickyGpuFault));
                            }
                        }
                        if let Some(pos) = process.epochs.iter().position(|epoch| {
                            epoch.key.generation == exited.engine
                                && !matches!(epoch.state, EpochState::Spawning { .. })
                        }) {
                            let is_running = process.epochs[pos].is_running();
                            let has_other_live = process
                                .epochs
                                .iter()
                                .enumerate()
                                .any(|(idx, epoch)| idx != pos && epoch.is_live());
                            // Keep the final/sticky epoch until the OS process itself exits and
                            // is reaped so GPUs and NCCL SHM are fully released before relaunch.
                            if !exited.sticky_fault && has_other_live {
                                let epoch = process.epochs.swap_remove(pos);
                                let (report, reason, retire_reason) = match epoch.state {
                                    EpochState::Stopping {
                                        report,
                                        explicit,
                                        reason,
                                        ..
                                    } => (
                                        report,
                                        reason.unwrap_or_else(|| exited.reason.clone()),
                                        if explicit {
                                            RetireReason::Stopped
                                        } else {
                                            RetireReason::EpochExited
                                        },
                                    ),
                                    EpochState::Running | EpochState::Spawning { .. } => (
                                        epoch.key.asker,
                                        exited.reason.clone(),
                                        RetireReason::EpochExited,
                                    ),
                                };
                                settled_now = Some((epoch.key, report, reason, retire_reason));
                            } else if is_running {
                                let report = process.epochs[pos].key.asker;
                                process.epochs[pos].state = EpochState::Stopping {
                                    report,
                                    explicit: false,
                                    reason: None,
                                    reported_exit: Some((exited.code, exited.reason.clone())),
                                    started: now,
                                };
                            } else if let EpochState::Stopping {
                                ref mut reported_exit,
                                ..
                            } = process.epochs[pos].state
                            {
                                *reported_exit = Some((exited.code, exited.reason.clone()));
                            }
                        }
                        if !process.has_live_work() && process.draining.is_none() {
                            let retire_reason = if exited.sticky_fault {
                                RetireReason::StickyGpuFault
                            } else if process.epochs.iter().any(|epoch| {
                                matches!(
                                    epoch.state,
                                    EpochState::Stopping { explicit: true, .. }
                                        | EpochState::Stopping {
                                            reason: Some(_),
                                            ..
                                        }
                                )
                            }) {
                                RetireReason::Stopped
                            } else {
                                RetireReason::EpochExited
                            };
                            process.draining = Some(Draining::terminating(now, retire_reason));
                        }
                    }
                    if let Some((key, report_asker, reason, retire_reason)) = settled_now {
                        *gpus_changed = true;
                        tracing::info!(
                            process_id,
                            group = %key.group,
                            rank = key.rank,
                            generation = key.generation,
                            code = exited.code,
                            ?retire_reason,
                            %reason,
                            "a hosted epoch exited"
                        );
                        self.mark_stopped_key(&key);
                        let (launched, reaped) =
                            key.epoch_exited(&self.host, exited.code, reason, retire_reason);
                        reported.push((ExitTargets::for_stop(launched, report_asker), reaped));
                    }
                }
                None => {}
            }
        }

        if closed {
            retry_spawns.extend(self.detach_control(
                process_id,
                now,
                RetireReason::ControlChannelBroken,
            ));
        }
    }

    /// Detaches `--host-control` on `process_id` with typed `drain_reason`, safely retrying any
    /// spawns guaranteed never sent (or after confirmed OS exit) while transitioning live
    /// in-flight `SpawnEpoch` requests to `EpochState::Stopping` with immediate lost replies and
    /// signalling `SIGTERM` so neither in-flight spawns nor stopping epochs can wedge.
    fn detach_control(
        &mut self,
        process_id: u64,
        now: Instant,
        drain_reason: RetireReason,
    ) -> Vec<RetrySpawn> {
        let mut retry_spawns = Vec::new();
        let mut orphaned_replies = Vec::new();
        if let Some(process) = self.processes.get_mut(&process_id) {
            let os_exited = child_exited(&mut process.child, process_id);
            process.control = None;
            process.shared = false;
            let mut idx = 0;
            while idx < process.epochs.len() {
                if !matches!(process.epochs[idx].state, EpochState::Spawning { .. }) {
                    idx += 1;
                    continue;
                }
                let safe_to_retry = matches!(
                    process.epochs[idx].state,
                    EpochState::Spawning {
                        host_request: None,
                        ..
                    }
                ) || os_exited;
                if safe_to_retry {
                    // Spawns never sent to the host (`host_request == None`) or whose OS process
                    // has confirmed exited (`pidfd` readable) can safely retry on a fresh process.
                    let Epoch {
                        key,
                        state:
                            EpochState::Spawning {
                                request_id,
                                spawn,
                                reserved,
                                cancelled,
                                ..
                            },
                        ..
                    } = process.epochs.swap_remove(idx)
                    else {
                        continue;
                    };
                    retry_spawns.push(RetrySpawn {
                        key,
                        request_id,
                        spawn,
                        reserved,
                        cancelled,
                    });
                    continue;
                }
                // In-flight `SpawnEpoch` on a still-living OS process: retain the epoch and its
                // GPU ownership in `EpochState::Stopping` until the OS process exits and is
                // reaped, preventing split-brain duplicate launches or premature port release.
                let key = process.epochs[idx].key.clone();
                let reason = format!(
                    "host control channel closed while SpawnEpoch for engine {} was \
                     in flight (OS process still alive)",
                    key.generation
                );
                let prev_state = std::mem::replace(
                    &mut process.epochs[idx].state,
                    EpochState::Stopping {
                        report: key.asker,
                        explicit: false,
                        reason: Some(reason.clone()),
                        reported_exit: None,
                        started: now,
                    },
                );
                if let EpochState::Spawning {
                    request_id,
                    cancelled,
                    cancel_stop,
                    ..
                } = prev_state
                {
                    if let EpochState::Stopping { report, .. } = &mut process.epochs[idx].state
                        && let Some(stop_asker) = cancel_stop
                    {
                        *report = stop_asker;
                    }
                    if !cancelled {
                        orphaned_replies.push((
                            key.asker,
                            proto::process::Reply {
                                id: request_id,
                                error: reason,
                                kind: None,
                                lost: true,
                            },
                        ));
                    }
                }
                idx += 1;
            }
            if !os_exited
                && process.epochs.iter().any(Epoch::is_stopping)
                && process.draining.is_none()
            {
                // With `--host-control` detached, stopping/orphaned epochs can only settle when
                // the OS process exits; signal `SIGTERM` immediately rather than waiting out
                // `STOP_BOUND` and record the caller-supplied `drain_reason` (`Stopped` or
                // `ControlChannelBroken` — never `StickyGpuFault`).
                signal_session(process.child.id(), libc::SIGTERM);
                process.draining = Some(Draining::terminating(now, drain_reason));
            }
        }
        self.spawned_replies.extend(orphaned_replies);
        retry_spawns
    }

    /// Dispatches a spawn that had queued while `process_id` awaited `FromHost::Hello`.
    fn dispatch_queued_spawn(&mut self, process_id: u64, queued: RetrySpawn) {
        if queued.cancelled {
            self.mark_stopped_key(&queued.key);
            return;
        }
        // The spawn queued into this process for its CUPTI setting; a launch that does not read
        // is refused by `spawn_or_defer`, which reads it again.
        let counters = serde_json::from_slice::<proto::config::EngineArgs>(&queued.spawn.launch)
            .ok()
            .map(|launch| launch.engine_config.profiling.counters);
        let outcome = if let Some(counters) = counters
            && self.processes.get(&process_id).is_some_and(|process| {
                process.accepts_shared(&self.build, counters, Instant::now())
            }) {
            match self.check_reservations(queued.key.owner, &queued.spawn) {
                Ok(()) => {
                    match serde_json::from_slice::<proto::config::EngineArgs>(&queued.spawn.launch)
                    {
                        Ok(launch) => match LaunchGpus::of(&launch, self.gpus.devices()) {
                            Ok(placement) => self.dispatch_spawn_epoch(
                                process_id,
                                queued.key.clone(),
                                queued.request_id,
                                &queued.spawn,
                                launch,
                                placement,
                            ),
                            Err(error) => {
                                Err(format!("placing engine {}: {error}", queued.key.generation))
                            }
                        },
                        Err(error) => Err(format!(
                            "reading the launch of engine {}: {error}",
                            queued.key.generation
                        )),
                    }
                }
                Err(error) => Err(error),
            }
        } else {
            self.spawn_or_defer(
                queued.key.owner,
                queued.key.asker,
                queued.request_id,
                &queued.spawn,
            )
        };
        match outcome {
            Ok(SpawnOutcome::Spawned(pid)) => {
                self.spawned_replies.push((
                    queued.key.asker,
                    proto::process::Reply {
                        id: queued.request_id,
                        error: String::new(),
                        kind: Some(reply::Kind::Spawned(Spawned { pid })),
                        lost: false,
                    },
                ));
            }
            Ok(SpawnOutcome::Pending) => {}
            Err(error) => {
                self.spawned_replies.push((
                    queued.key.asker,
                    proto::process::Reply {
                        id: queued.request_id,
                        error,
                        kind: None,
                        lost: false,
                    },
                ));
            }
        }
    }

    /// Restores reservations and retries spawns guaranteed not started on their previous process.
    fn retry_spawns(&mut self, retries: Vec<RetrySpawn>, gpus_changed: &mut bool) {
        if retries.is_empty() {
            return;
        }
        *gpus_changed = true;
        for retry in retries {
            for (id, held) in retry.reserved {
                self.reservations.insert(id, held);
            }
            if retry.cancelled {
                self.mark_stopped_key(&retry.key);
                continue;
            }
            match self.spawn_or_defer(
                retry.key.owner,
                retry.key.asker,
                retry.request_id,
                &retry.spawn,
            ) {
                Ok(SpawnOutcome::Spawned(pid)) => {
                    self.spawned_replies.push((
                        retry.key.asker,
                        proto::process::Reply {
                            id: retry.request_id,
                            error: String::new(),
                            kind: Some(reply::Kind::Spawned(Spawned { pid })),
                            lost: false,
                        },
                    ));
                }
                Ok(SpawnOutcome::Pending) => {}
                Err(error) => {
                    self.spawned_replies.push((
                        retry.key.asker,
                        proto::process::Reply {
                            id: retry.request_id,
                            error,
                            kind: None,
                            lost: false,
                        },
                    ));
                }
            }
        }
    }

    /// Replies to every stop whose epochs all ended, or whose [`STOP_BOUND`] passed by `now`.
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

    /// The replies of queued/multiplexed spawns that settled since the last call.
    pub(crate) fn spawned(&mut self) -> Vec<(Requester, proto::process::Reply)> {
        std::mem::take(&mut self.spawned_replies)
    }

    /// The replies of the stops that ended since the last call, each with the asker of its stop.
    pub(crate) fn stopped(&mut self) -> Vec<(Requester, proto::process::Reply)> {
        std::mem::take(&mut self.stopped)
    }

    /// Exact time until the next deadline the supervisor must act on: a stop's [`STOP_BOUND`], a
    /// draining process's [`TERMINATE_GRACE`] (`SIGTERM` → `SIGKILL`), or immediate re-check when
    /// an exited process's lingering session members cleared before `pidfd_open`.
    /// Returns `None` when purely waiting on `pidfd` / `--host-control` descriptors in `poll(2)`.
    pub(crate) fn next_look(&self) -> Option<Duration> {
        let now = Instant::now();
        let mut earliest: Option<Duration> = None;
        let mut consider = |duration: Duration| {
            earliest = Some(earliest.map_or(duration, |current| current.min(duration)));
        };

        for stopping in &self.stopping {
            consider(stopping.deadline.saturating_duration_since(now));
        }
        for process in self.processes.values() {
            let Some(draining) = process.draining.as_ref() else {
                continue;
            };
            if draining.exited {
                // Watched lingering members wake us via `pidfd` in `poll_fds()`; only schedule a
                // bounded retry when a prior reap or `pidfd_open` failed (never `Duration::ZERO`).
                if let Some(retry_at) = draining.session_retry_at {
                    consider(retry_at.saturating_duration_since(now));
                }
            } else if !draining.killed {
                let remaining = match draining.terminated {
                    Some(started) => (started + TERMINATE_GRACE).saturating_duration_since(now),
                    None => Duration::ZERO,
                };
                consider(remaining);
            }
        }
        earliest
    }

    /// Poll descriptors for all supervised processes: each process's `pidfd` (until exited) and
    /// its `--host-control` Unix socketpair.
    pub(crate) fn poll_fds(&self) -> Vec<libc::pollfd> {
        self.processes
            .values()
            .flat_map(Process::poll_fds)
            .collect()
    }
}

/// Removes all queued spawns (`host_request == None`) from `process` without touching dispatched
/// spawns or running/stopping epochs.
fn extract_queued_spawns(process: &mut Process) -> Vec<RetrySpawn> {
    let mut queued = Vec::new();
    let mut idx = 0;
    while idx < process.epochs.len() {
        if !matches!(
            process.epochs[idx].state,
            EpochState::Spawning {
                host_request: None,
                ..
            }
        ) {
            idx += 1;
            continue;
        }
        if let Epoch {
            key,
            state:
                EpochState::Spawning {
                    request_id,
                    spawn,
                    reserved,
                    cancelled,
                    ..
                },
            ..
        } = process.epochs.swap_remove(idx)
        {
            queued.push(RetrySpawn {
                key,
                request_id,
                spawn,
                reserved,
                cancelled,
            });
        }
    }
    queued
}

/// Removes all spawning epochs (queued or in-flight) from an OS process that has confirmed exited.
fn extract_spawning_epochs(process: &mut Process) -> Vec<RetrySpawn> {
    let mut extracted = Vec::new();
    let mut idx = 0;
    while idx < process.epochs.len() {
        if !matches!(process.epochs[idx].state, EpochState::Spawning { .. }) {
            idx += 1;
            continue;
        }
        if let Epoch {
            key,
            state:
                EpochState::Spawning {
                    request_id,
                    spawn,
                    reserved,
                    cancelled,
                    ..
                },
            ..
        } = process.epochs.swap_remove(idx)
        {
            extracted.push(RetrySpawn {
                key,
                request_id,
                spawn,
                reserved,
                cancelled,
            });
        }
    }
    extracted
}

/// Whether `child` of `process_id` exited, without reaping it.
fn child_exited(child: &mut Child, process_id: u64) -> bool {
    match child.has_exited() {
        Ok(exited) => exited,
        Err(error) => {
            tracing::warn!(
                process_id,
                pid = child.id(),
                %error,
                "a process's status is unreadable; it stays supervised"
            );
            false
        }
    }
}

/// Sends `signal` to every process group of the session process `leader` leads.
fn signal_session(leader: u32, signal: libc::c_int) {
    if let Ok(leader) = libc::pid_t::try_from(leader) {
        ::service::session::signal(leader, signal);
    }
}

/// Isolation mode for a newly spawned OS `hlse engine` process.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProcessMode {
    Shared,
    Isolated,
    PreviousBuild,
}

/// Live non-leader members still in the session `leader` leads.
fn session_members(leader: u32) -> Vec<::service::session::Member> {
    libc::pid_t::try_from(leader)
        .map(::service::session::members)
        .unwrap_or_default()
}

/// Opens kernel `pidfd`s for lingering session `members`, returning `(opened, non_esrch_error)` so
/// callers distinguish transient `ESRCH` races (member already exited) from persistent errors such
/// as `EPERM`/`EMFILE`.
fn open_session_pidfds(members: &[::service::session::Member]) -> (Vec<OwnedFd>, bool) {
    let mut opened = Vec::with_capacity(members.len());
    let mut non_esrch_error = false;
    for member in members {
        let Ok(pid) = u32::try_from(member.pid) else {
            non_esrch_error = true;
            continue;
        };
        match ::service::pidfd_open(pid) {
            Ok(fd) => opened.push(fd),
            Err(error) if error.raw_os_error() == Some(libc::ESRCH) => {}
            Err(_) => non_esrch_error = true,
        }
    }
    (opened, non_esrch_error)
}

impl Supervisor {
    /// Summary of the logical epochs this node currently supervises for the daemon's process
    /// table, without transferring ownership.
    pub(crate) fn live(&self) -> Vec<LiveProcess> {
        self.processes
            .values()
            .flat_map(Process::live_entries)
            .collect()
    }

    /// Checkpoints every supervised process, socket reservation, pending stop, and GPU claim into
    /// `fds`, leaving this supervisor holding nothing afterwards.
    pub(crate) fn checkpoint_in_place(
        &mut self,
        fds: &mut ::service::FdTable,
    ) -> std::io::Result<SupervisorSnapshot> {
        if !self.can_checkpoint() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "a process control channel or spawn is still in flight",
            ));
        }
        let mut staged_processes = Vec::with_capacity(self.processes.len());
        for (&process_id, process) in &self.processes {
            let (pidfd, reason, shared_mem) = process.checkpoint_child_fds()?;
            staged_processes.push((process_id, pidfd, reason, shared_mem));
        }
        let mut staged_reservations = Vec::with_capacity(self.reservations.len());
        for (&id, reservation) in &self.reservations {
            let fd = OwnedFd::from(reservation.listener.try_clone()?);
            staged_reservations.push((id, reservation.owner, reservation.group.clone(), fd));
        }
        // Only mutate `self` once every descriptor clone above has succeeded.
        let gpus = self.gpus.checkpoint_in_place(fds)?;
        let mut processes = Vec::with_capacity(staged_processes.len());
        for (process_id, pidfd, reason, shared_mem) in staged_processes {
            if let Some(process) = self.processes.remove(&process_id) {
                processes.push(process.into_snapshot(fds, pidfd, reason, shared_mem)?);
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
        let stopping = std::mem::take(&mut self.stopping);
        Ok(SupervisorSnapshot {
            gpus,
            processes,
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
        for proc_snap in snap.processes {
            let pidfd = fds.take(proc_snap.pidfd)?;
            let reason = proc_snap.reason_fd.map(|slot| fds.take(slot)).transpose()?;
            let shared_mem = proc_snap.shared_fd.map(|slot| fds.take(slot)).transpose()?;
            let child = Child::adopt(
                proc_snap.pid,
                pidfd,
                Records {
                    reason,
                    shared: shared_mem,
                },
            );
            let control = proc_snap
                .control
                .map(|conn| ::service::Connection::restore(conn, fds, &()))
                .transpose()?;
            let draining = proc_snap
                .draining
                .map(|DrainingSnapshot { killed, reason }| {
                    if control.is_none() {
                        let signal = if killed { libc::SIGKILL } else { libc::SIGTERM };
                        signal_session(child.id(), signal);
                    }
                    Draining {
                        terminated: Some(now),
                        killed,
                        exited: false,
                        reason,
                        session_wait: Vec::new(),
                        session_retry_at: None,
                    }
                });
            let epochs: Vec<Epoch> = proc_snap
                .epochs
                .into_iter()
                .map(|epoch_snap: EpochSnapshot| {
                    let state = match epoch_snap.stopping {
                        Some((report, reason)) => {
                            let explicit = epoch_snap.explicit_stop || reason.is_some();
                            let reason = reason.filter(|r| !r.is_empty());
                            EpochState::Stopping {
                                report,
                                explicit,
                                reason,
                                reported_exit: None,
                                started: now,
                            }
                        }
                        None => EpochState::Running,
                    };
                    Epoch {
                        key: epoch_snap.key,
                        epoch: epoch_snap.epoch,
                        gpus: epoch_snap.gpus,
                        state,
                    }
                })
                .collect();
            let draining = draining.or_else(|| {
                (!epochs.iter().any(Epoch::is_live) && epochs.iter().any(Epoch::is_stopping)).then(
                    || {
                        if control.is_none() {
                            signal_session(child.id(), libc::SIGTERM);
                        }
                        Draining::terminating(now, RetireReason::Stopped)
                    },
                )
            });
            let shared = proc_snap.shared && control.is_some();
            let ready = proc_snap.ready && control.is_some();
            let process_id = supervisor.next_process;
            supervisor.next_process += 1;
            tracing::info!(
                process_id,
                pid = child.id(),
                build = %proc_snap.build,
                shared,
                ready,
                draining = draining.is_some(),
                "adopted a supervised process"
            );
            supervisor.processes.insert(
                process_id,
                Process {
                    id: process_id,
                    build: proc_snap.build,
                    shared,
                    counters: proc_snap.counters,
                    child,
                    control,
                    ready,
                    draining,
                    epochs,
                },
            );
        }
        supervisor.stopping = snap.stopping;
        for stopping in &mut supervisor.stopping {
            stopping.deadline = now + STOP_BOUND;
        }
        tracing::info!(
            processes = supervisor.processes.len(),
            "a supervisor restored the processes the previous daemon supervised"
        );
        supervisor.next_reservation = snap.next_reservation;
        Ok(supervisor)
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.terminate_all();
    }
}

/// Summary of one currently supervised epoch for the daemon's live process table.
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
    pub(crate) processes: Vec<ProcessSnapshot>,
    pub(crate) reservations: Vec<ReservationSnapshot>,
    pub(crate) next_reservation: u64,
    pub(crate) stopping: Vec<Stopping>,
}

impl SupervisorSnapshot {
    /// Returns the OS process id hosting `(group, rank, generation)` in this snapshot.
    pub(crate) fn pid(&self, group: &str, rank: u32, generation: u64) -> Option<u32> {
        for process in &self.processes {
            let matched = process.epochs.iter().any(|epoch| {
                epoch.key.group == group
                    && epoch.key.rank == rank
                    && epoch.key.generation == generation
            });
            if matched {
                return Some(process.pid);
            }
        }
        None
    }
}

/// One checkpointed socket reservation referencing its TCP listener descriptor in `FdTable`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ReservationSnapshot {
    pub(crate) id: u64,
    pub(crate) owner: storage::Claimant,
    pub(crate) group: String,
    pub(crate) fd: usize,
}

/// Resolves the installed executable path for `image` via `/proc/self/fd`.
fn fd_image_path(image: &OwnedFd) -> Option<PathBuf> {
    let link = format!("/proc/self/fd/{}", image.as_raw_fd());
    let path = std::fs::read_link(link).ok()?;
    Some(::service::image::installed_path_of(&path))
}

/// Makes `command` inherit the lifeline's read end at its descriptor number.
fn inherit_lifeline(command: &mut Command, read: std::os::fd::BorrowedFd<'_>) {
    command
        .arg(proto::LIFELINE_OPTION)
        .arg(read.as_raw_fd().to_string())
        .inherit(read);
}

/// A process this daemon supervises, a child of its supervisor shell (`service::shell`).
pub(crate) struct Child {
    pid: u32,
    pidfd: OwnedFd,
    exited: Option<ExitStatus>,
    reason: Option<OwnedFd>,
    shared: Option<OwnedFd>,
}

/// Where a launch places the deployment on its node: its physical GPUs and each rank's scope.
struct LaunchGpus {
    epoch: u64,
    gpus: Vec<u32>,
    ranks: Vec<(hlse_core::updater::WorkerId, u32)>,
}

impl LaunchGpus {
    /// Where `launch` places its engine on the node's GPUs, whose ordinals the launch states by
    /// the daemon's `devices`.
    fn of(
        launch: &proto::config::EngineArgs,
        devices: &super::gpus::Devices,
    ) -> Result<Self, String> {
        let gpus = launch
            .devices
            .iter()
            .map(|&ordinal| devices.physical(ordinal))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ranks = Vec::new();
        for (scope, ordinal) in
            crate::engine::control::host_ranks(&launch.engine_config, &launch.host)
        {
            let Some(ordinal) = ordinal.filter(|ordinal| launch.devices.contains(ordinal)) else {
                continue;
            };
            ranks.push((
                super::processes::scope_to_core(&scope),
                devices.physical(ordinal)?,
            ));
        }
        Ok(Self {
            epoch: launch.epoch,
            gpus,
            ranks,
        })
    }
}

/// The files a supervised process inherits to state things to its daemon.
pub(crate) struct Records {
    pub(crate) reason: Option<OwnedFd>,
    pub(crate) shared: Option<OwnedFd>,
}

impl Child {
    pub(crate) fn spawn(
        shell: &shell::Shell,
        image: std::os::fd::BorrowedFd<'_>,
        command: Command,
        records: Records,
    ) -> std::io::Result<Self> {
        let (pid, pidfd) = shell.spawn(image, command)?.into_parts()?;
        Ok(Self {
            pid,
            pidfd,
            exited: None,
            reason: records.reason,
            shared: records.shared,
        })
    }

    fn checkpoint_descriptors(
        &self,
    ) -> std::io::Result<(OwnedFd, Option<OwnedFd>, Option<OwnedFd>)> {
        let pidfd = self.pidfd()?;
        let reason = self.reason.as_ref().map(OwnedFd::try_clone).transpose()?;
        let shared = self.shared.as_ref().map(OwnedFd::try_clone).transpose()?;
        Ok((pidfd, reason, shared))
    }

    fn release_shared_memory(&self) -> Vec<PathBuf> {
        self.shared
            .as_ref()
            .map(::service::shm::release)
            .unwrap_or_default()
    }

    fn reason(&self) -> String {
        self.reason
            .as_ref()
            .map(::service::exit_reason::read)
            .unwrap_or_default()
    }

    fn exit_descriptor(&self) -> std::os::fd::RawFd {
        self.pidfd.as_raw_fd()
    }

    fn adopt(pid: u32, pidfd: OwnedFd, records: Records) -> Self {
        Self {
            pid,
            pidfd,
            exited: None,
            reason: records.reason,
            shared: records.shared,
        }
    }

    pub(crate) fn id(&self) -> u32 {
        self.pid
    }

    fn pidfd(&self) -> std::io::Result<OwnedFd> {
        self.pidfd.try_clone()
    }

    fn has_exited(&mut self) -> std::io::Result<bool> {
        Ok(self.exited.is_some() || ::service::pidfd_exited(self.pidfd.as_fd()))
    }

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
