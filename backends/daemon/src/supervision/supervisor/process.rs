//! Supervised OS engine processes ([`Process`]) and the logical epochs ([`Epoch`]) running
//! inside them.

use std::collections::BTreeSet;
use std::os::fd::{AsRawFd as _, OwnedFd};
use std::time::Instant;

use ::service::{Checkpointable as _, Connection, ConnectionSnapshot, FdTable};
use proto::process::{self, RetireReason, Spawn, to_host};

use super::{Child, Key, LiveProcess, Requester, Reservation};

/// Immediate outcome of [`super::Supervisor::spawn_or_defer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpawnOutcome {
    /// A new OS process started immediately with this PID.
    Spawned(u32),
    /// Waiting for an in-flight `HostHello` or `EpochSpawned` over `--host-control`; the final
    /// `Reply` will be delivered via [`super::Supervisor::spawned`].
    Pending,
}

/// Draining state of a supervised OS [`Process`] moving toward OS exit and shell reap.
#[derive(Debug)]
pub(super) struct Draining {
    /// When `SIGTERM` / final `StopEpoch` grace began (`None` if `SIGKILL` was already sent).
    pub(super) terminated: Option<Instant>,
    /// Whether `SIGKILL` has been sent to this process's session.
    pub(super) killed: bool,
    /// Whether the OS process itself has exited (`pidfd` readable) and is waiting only for any
    /// remaining session members to clear before reaping.
    pub(super) exited: bool,
    /// Typed cause of this process's retirement (clean stop, broken host control channel,
    /// unexpected OS exit, or sticky GPU fault).
    pub(super) reason: RetireReason,
    /// Kernel `pidfd`s for lingering session members watched via `poll(2)` after the leader OS
    /// process itself exited, eliminating `/proc` timer polling before `reap`.
    pub(super) session_wait: Vec<OwnedFd>,
    /// Earliest time to re-scan `/proc` if a previous reap or `pidfd_open` failed or left
    /// unwatched session members (never `Duration::ZERO`, preventing tight-loop `/proc` spins).
    pub(super) session_retry_at: Option<Instant>,
}

impl Draining {
    pub(super) fn terminating(now: Instant, reason: RetireReason) -> Self {
        Self {
            terminated: Some(now),
            killed: false,
            exited: false,
            reason,
            session_wait: Vec::new(),
            session_retry_at: None,
        }
    }

    pub(super) fn killed(exited: bool, reason: RetireReason) -> Self {
        Self {
            terminated: None,
            killed: true,
            exited,
            reason,
            session_wait: Vec::new(),
            session_retry_at: None,
        }
    }

    /// Non-blocking check whether any watched session-member `pidfd` has become readable (meaning
    /// that lingering member exited), avoiding `/proc` scans and `pidfd` churn on unrelated
    /// supervisor loop wakeups.
    pub(super) fn session_wait_ready(&self) -> bool {
        if self.session_wait.is_empty() {
            return false;
        }
        let mut fds: Vec<libc::pollfd> = self
            .session_wait
            .iter()
            .map(|fd| ::service::readable_fd(fd.as_raw_fd()))
            .collect();
        ::service::wait_ready(&mut fds, Some(std::time::Duration::ZERO)).is_ok()
            && fds.iter().any(|pfd| {
                (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
            })
    }
}

/// Lifecycle state of one logical [`Epoch`] inside a supervised [`Process`].
pub(super) enum EpochState {
    /// Waiting to start inside this process: either queued until `FromHost::Hello` arrives
    /// (`host_request == None`) or awaiting `FromHost::EpochSpawned` (`host_request == Some(id)`).
    Spawning {
        request_id: u64,
        host_request: Option<u64>,
        spawn: Spawn,
        reserved: Vec<(u64, Reservation)>,
        cancelled: bool,
        cancel_stop: Option<Requester>,
    },
    /// Actively serving inside this process.
    Running,
    /// Asked to stop or reported `FromHost::EpochExited` while the process drains to OS reap.
    Stopping {
        report: Requester,
        /// Whether this stop was requested by the daemon/updater (as opposed to an unsolicited
        /// `FromHost::EpochExited` while the process drains to OS reap).
        explicit: bool,
        /// Optional daemon-supplied override reason (non-empty); `None` preserves the exit reason
        /// reported by the engine or OS.
        reason: Option<String>,
        reported_exit: Option<(i32, String)>,
        /// When this hosted epoch entered `Stopping`: used to avoid multiplexing new shared
        /// epochs onto a process whose stop has exceeded `TERMINATE_GRACE` while keeping live
        /// sibling epochs undisturbed.
        started: Instant,
    },
}

/// One logical epoch hosted by a supervised [`Process`].
pub(super) struct Epoch {
    pub(super) key: Key,
    /// Deployment storage epoch (`EngineArgs::epoch`) served by this launch.
    pub(super) epoch: u64,
    pub(super) gpus: BTreeSet<u32>,
    pub(super) state: EpochState,
}

impl Epoch {
    pub(super) fn is_live(&self) -> bool {
        matches!(
            self.state,
            EpochState::Spawning { .. } | EpochState::Running
        )
    }

    pub(super) fn is_running(&self) -> bool {
        matches!(self.state, EpochState::Running)
    }

    pub(super) fn is_stopping(&self) -> bool {
        matches!(self.state, EpochState::Stopping { .. })
    }
}

/// One OS `hlse engine` process supervised by [`super::Supervisor`].
pub(super) struct Process {
    pub(super) id: u64,
    /// Engine build identity this OS process runs (`self.build` or retained previous build).
    pub(super) build: String,
    /// Whether additional same-build epochs may be multiplexed into this OS process over
    /// `control`. `false` for standby failover replicas and retained previous-build processes,
    /// keeping them isolated in dedicated OS processes.
    pub(super) shared: bool,
    /// Whether the process subscribed to CUPTI (`true`) or kept it unloaded (`false`) as its
    /// first epoch started (`profiling_config.counters`): CUPTI is subscribed or kept unloaded
    /// once per process, so only an epoch of the same setting may be multiplexed into it.
    /// `None` for a process adopted from a daemon that did not record it, which takes no
    /// further epoch.
    pub(super) counters: Option<bool>,
    pub(super) child: Child,
    /// Daemon end of the local `--host-control` Unix socketpair; `None` when `!shared` or closed.
    pub(super) control: Option<Connection>,
    /// Whether `FromHost::Hello` has confirmed `EPOCH_SLOTS` support on `control`.
    pub(super) ready: bool,
    /// Present once this OS process is draining toward OS exit and shell reap.
    pub(super) draining: Option<Draining>,
    /// Logical epochs owned by this OS process.
    pub(super) epochs: Vec<Epoch>,
}

impl Process {
    /// Whether any running or spawning epoch still keeps this OS process alive.
    pub(super) fn has_live_work(&self) -> bool {
        self.epochs.iter().any(Epoch::is_live)
    }

    /// Whether any epoch in this process is waiting to spawn (`HostHello` or `EpochSpawned`).
    pub(super) fn has_spawning(&self) -> bool {
        self.epochs
            .iter()
            .any(|epoch| matches!(epoch.state, EpochState::Spawning { .. }))
    }

    /// Whether this process can checkpoint cleanly across a daemon `exec` right now.
    pub(super) fn can_checkpoint(&self) -> bool {
        !self.has_spawning() && self.control.as_ref().is_none_or(Connection::can_checkpoint)
    }

    /// Whether any hosted `Stopping` epoch has not exited within [`super::TERMINATE_GRACE`].
    ///
    /// While a stop is overdue and live sibling epochs still run in this OS process, the process
    /// is never killed, but new launches avoid multiplexing onto it so a wedged stop cannot trap
    /// future epochs indefinitely; once the stop finishes, shared eligibility resumes.
    pub(super) fn has_overdue_stop(&self, now: Instant) -> bool {
        self.epochs.iter().any(|epoch| {
            matches!(
                epoch.state,
                EpochState::Stopping { started, .. }
                    if now.saturating_duration_since(started) >= super::TERMINATE_GRACE
            )
        })
    }

    /// Whether this process accepts new `ToHost::SpawnEpoch` multiplexing right now for an epoch
    /// of build `build` whose CUPTI counters are `counters` (`profiling_config.counters`).
    pub(super) fn accepts_shared(&self, build: &str, counters: bool, now: Instant) -> bool {
        self.shared
            && self.build == build
            && self.counters == Some(counters)
            && self.ready
            && self.draining.is_none()
            && self.control.is_some()
            && !self.has_overdue_stop(now)
    }

    /// Whether this process is a newly spawned shared process awaiting `FromHost::Hello` that an
    /// epoch of build `build` whose CUPTI counters are `counters` may queue into.
    pub(super) fn awaiting_hello(&self, build: &str, counters: bool) -> bool {
        self.shared
            && self.build == build
            && self.counters == Some(counters)
            && !self.ready
            && self.draining.is_none()
            && self.control.is_some()
    }

    /// Sends `ToHost::StopEpoch` for logical epoch `engine` over `--host-control`. Returns `true`
    /// if queued/sent cleanly, `false` if no usable control channel exists (clearing `control`).
    pub(super) fn send_stop_epoch(&mut self, engine: u64, reason: &str) -> bool {
        let Some(control) = self.control.as_mut() else {
            return false;
        };
        let frame = process::ToHost {
            kind: Some(to_host::Kind::StopEpoch(process::StopEpoch {
                engine,
                reason: reason.to_owned(),
            })),
        };
        if control.send(&frame).is_ok() {
            true
        } else {
            self.control = None;
            self.shared = false;
            false
        }
    }

    /// All GPU ordinals currently held by epochs in this process.
    pub(super) fn gpus(&self) -> impl Iterator<Item = u32> + '_ {
        self.epochs
            .iter()
            .flat_map(|epoch| epoch.gpus.iter().copied())
    }

    /// Poll descriptors that wake the service loop for this process: its `pidfd` (until exited),
    /// any lingering session member `pidfd`s (after exit), and its `--host-control` socketpair.
    pub(super) fn poll_fds(&self) -> Vec<libc::pollfd> {
        let mut fds = Vec::with_capacity(3);
        let exited = self.draining.as_ref().is_some_and(|d| d.exited);
        if !exited {
            fds.push(::service::readable_fd(self.child.exit_descriptor()));
        } else if let Some(draining) = &self.draining {
            for fd in &draining.session_wait {
                fds.push(::service::readable_fd(fd.as_raw_fd()));
            }
        }
        if let Some(control) = &self.control {
            fds.extend_from_slice(&control.poll_fds());
        }
        fds
    }

    /// Live process table entries for every running and stopping logical epoch in this process.
    pub(super) fn live_entries(&self) -> Vec<LiveProcess> {
        let pid = self.child.id();
        self.epochs
            .iter()
            .filter(|epoch| !matches!(epoch.state, EpochState::Spawning { .. }))
            .map(|epoch| LiveProcess {
                group: epoch.key.group.clone(),
                rank: epoch.key.rank,
                generation: epoch.key.generation,
                pid,
            })
            .collect()
    }

    /// Non-destructively prepares the child's descriptors for checkpointing.
    pub(super) fn checkpoint_child_fds(
        &self,
    ) -> std::io::Result<(OwnedFd, Option<OwnedFd>, Option<OwnedFd>)> {
        self.child.checkpoint_descriptors()
    }

    /// Consumes this process into a [`ProcessSnapshot`] once all descriptors have been prepared.
    pub(super) fn into_snapshot(
        self,
        fds: &mut FdTable,
        pidfd: OwnedFd,
        reason: Option<OwnedFd>,
        shared_mem: Option<OwnedFd>,
    ) -> std::io::Result<ProcessSnapshot> {
        let control = self.control.map(|conn| conn.checkpoint(fds)).transpose()?;
        let draining = self.draining.map(|d| DrainingSnapshot {
            killed: d.killed,
            reason: d.reason,
        });
        let epochs = self
            .epochs
            .into_iter()
            .filter_map(|epoch| match epoch.state {
                EpochState::Running => Some(EpochSnapshot {
                    key: epoch.key,
                    epoch: epoch.epoch,
                    gpus: epoch.gpus,
                    stopping: None,
                    explicit_stop: false,
                }),
                EpochState::Stopping {
                    report,
                    explicit,
                    reason,
                    ..
                } => Some(EpochSnapshot {
                    key: epoch.key,
                    epoch: epoch.epoch,
                    gpus: epoch.gpus,
                    stopping: Some((report, reason)),
                    explicit_stop: explicit,
                }),
                EpochState::Spawning { .. } => None,
            })
            .collect();
        Ok(ProcessSnapshot {
            build: self.build,
            shared: self.shared,
            counters: self.counters,
            pid: self.child.id(),
            pidfd: fds.push(pidfd),
            reason_fd: reason.map(|fd| fds.push(fd)),
            shared_fd: shared_mem.map(|fd| fds.push(fd)),
            control,
            ready: self.ready,
            draining,
            epochs,
        })
    }
}

/// Serializable drain state of a [`Process`] crossing a daemon checkpoint/restore boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct DrainingSnapshot {
    pub(crate) killed: bool,
    pub(crate) reason: RetireReason,
}

/// Serializable snapshot of a [`Process`] crossing a daemon checkpoint/restore boundary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ProcessSnapshot {
    pub(crate) build: String,
    pub(crate) shared: bool,
    /// The process's CUPTI setting ([`Process::counters`]); absent from the snapshot of a daemon
    /// that did not record it.
    #[serde(default)]
    pub(crate) counters: Option<bool>,
    pub(crate) pid: u32,
    pub(crate) pidfd: usize,
    pub(crate) reason_fd: Option<usize>,
    pub(crate) shared_fd: Option<usize>,
    pub(crate) control: Option<ConnectionSnapshot>,
    pub(crate) ready: bool,
    /// Present when draining: whether `SIGKILL` was already sent and why the process retired.
    pub(crate) draining: Option<DrainingSnapshot>,
    pub(crate) epochs: Vec<EpochSnapshot>,
}

/// Serializable logical [`Epoch`] inside a checkpointed [`Process`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct EpochSnapshot {
    pub(super) key: Key,
    pub(crate) epoch: u64,
    pub(crate) gpus: BTreeSet<u32>,
    /// Present when stopping: `(report_asker, optional_daemon_reason)`.
    pub(super) stopping: Option<(Requester, Option<String>)>,
    /// Whether the stop was explicitly requested by the daemon/updater.
    #[serde(default)]
    pub(super) explicit_stop: bool,
}

/// Attaches the `--host-control` descriptor to `command` so the spawned shared `hlse engine`
/// process inherits it without close-on-exec.
pub(super) fn inherit_host_control(command: &mut ::service::shell::Command, fd: OwnedFd) {
    let raw = fd.as_raw_fd().to_string();
    command
        .arg(proto::HOST_CONTROL_OPTION)
        .arg(raw)
        .inherit_owned(fd);
}
