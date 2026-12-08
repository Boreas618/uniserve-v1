//! Resident `hlse engine` host process state and `--host-control` multiplexing records
//! owned by [`super::Supervisor`].

use std::collections::{BTreeSet, HashMap};
use std::os::fd::AsRawFd as _;
use std::time::{Duration, Instant};

use ::service::{Checkpointable as _, Connection, ConnectionSnapshot, FdTable};
use proto::process::{self, Spawn, to_host};

use super::{Asker, Child, Key, LiveProcess, Owner, Reservation};

/// How long a newly spawned current-build `hlse engine` process stays in [`HostPhase::Starting`]
/// awaiting [`proto::process::HostHello`] before being treated as [`HostPhase::Standalone`].
/// A real multi-GPU `hlse engine` opens `CudaRuntime` (retaining primary contexts and enabling
/// P2P across 4–8 GPUs, taking several seconds) before sending `HostHello`, whereas binaries that
/// do not speak `--host-control` close the descriptor immediately and transition via EOF with
/// zero wait.
pub(super) const HOST_HELLO_GRACE: Duration = Duration::from_secs(30);

/// Maximum time to wait for [`proto::process::EpochSpawned`] over `--host-control` before
/// treating the host channel as unresponsive and falling back to a fresh OS host process.
pub(super) const SPAWN_EPOCH_TIMEOUT: Duration = Duration::from_secs(30);

/// Immediate outcome of [`super::Supervisor::spawn_or_defer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpawnOutcome {
    /// A new OS process started immediately with this PID.
    Spawned(u32),
    /// Waiting for an in-flight `HostHello` or `EpochSpawned` over `--host-control`; the final
    /// `Reply` will be delivered via [`super::Supervisor::spawned`].
    Pending,
}

/// Lifecycle phase of one supervised OS child process inside [`super::Supervisor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostPhase {
    /// Newly `fork+exec`ed with `--host-control FD`; awaiting `FromHost::Hello`.
    Starting { started_at: Instant },
    /// Received valid `HostHello`; accepts `ToHost::SpawnEpoch` and `ToHost::StopEpoch`.
    Ready,
    /// Single-slot OS process that does not speak `--host-control` (retained previous build,
    /// adopted pre-`EPOCH_SLOTS` process, or test stand-in that closed/ignored the channel).
    Standalone,
    /// Last slot is stopping, or the host reported exiting / sticky fault / OS exit; never
    /// accepts new `SpawnEpoch`, waiting for OS exit + empty session + shell reap.
    Draining {
        terminated: Option<Instant>,
        killed: bool,
        exited: bool,
        sticky_fault: bool,
    },
}

/// Active logical `EpochSlot` running inside a [`HostProcess`].
#[derive(Clone, Debug)]
pub(super) struct HostedSlot {
    pub(super) gpus: BTreeSet<u32>,
}

/// Logical `EpochSlot` that has been asked to stop (`StopEpoch` or OS signal) and is awaiting
/// `EpochExited` or host OS process reap.
pub(super) struct EndingSlot {
    pub(super) key: Key,
    pub(super) gpus: BTreeSet<u32>,
    /// Whom the slot's exit report goes to: the asker of the stop that ended it, else its launch
    /// asker.
    pub(super) report: Asker,
    /// Daemon-stated reason (empty for a planned stop), or `None` to report the slot/process
    /// reason.
    pub(super) reason: Option<String>,
    /// Slot exit code and reason reported via `FromHost::EpochExited` while waiting for the
    /// draining host OS process to exit and be reaped.
    pub(super) reported_exit: Option<(i32, String)>,
}

/// In-flight `ToHost::SpawnEpoch` awaiting `FromHost::EpochSpawned`.
pub(super) struct SpawningSlot {
    pub(super) key: Key,
    pub(super) asker: Asker,
    pub(super) client_request_id: u64,
    /// Original `Spawn` preserved so a host rejection (e.g. `"host is exiting"` last-slot race or
    /// host crash before ack) cleanly restores `reserved` and falls back to a fresh OS host.
    pub(super) spawn: Spawn,
    pub(super) gpus: BTreeSet<u32>,
    pub(super) reserved: Vec<(u64, Reservation)>,
    pub(super) deadline: Instant,
    /// Set if the requesting connection closed or a matching `Stop` arrived while `EpochSpawned`
    /// was still in flight.
    pub(super) cancelled: bool,
    /// When cancelled by an explicit `Stop`, the asker of that stop so the subsequent stop
    /// settles cleanly once the slot ends.
    pub(super) cancel_stop: Option<Asker>,
}

/// Same-build `Spawn` queued while a newly launched host for that build is in
/// [`HostPhase::Starting`] awaiting `HostHello`.
pub(super) struct DeferredSpawn {
    pub(super) owner: Owner,
    pub(super) asker: Asker,
    pub(super) request_id: u64,
    pub(super) spawn: Spawn,
}

/// One OS process supervised by [`super::Supervisor`], hosting one or more logical `EpochSlot`s.
pub(super) struct HostProcess {
    pub(super) id: u64,
    /// Engine build identity this OS process runs (`self.build` or previous image build).
    pub(super) build: String,
    pub(super) child: Child,
    /// Daemon end of the local `--host-control` Unix socketpair; `None` for standalone or closed.
    pub(super) channel: Option<Connection>,
    pub(super) phase: HostPhase,
    pub(super) slots: HashMap<Key, HostedSlot>,
    pub(super) ending_slots: Vec<EndingSlot>,
    pub(super) spawning_slots: HashMap<u64, SpawningSlot>,
}

impl HostProcess {
    /// Whether any active or spawning slot still keeps this host process alive.
    pub(super) fn has_live_work(&self) -> bool {
        !self.slots.is_empty() || !self.spawning_slots.is_empty()
    }

    /// Whether this host can checkpoint cleanly across a daemon `exec` right now.
    pub(super) fn can_checkpoint(&self) -> bool {
        self.spawning_slots.is_empty()
            && self.channel.as_ref().is_none_or(Connection::can_checkpoint)
    }

    /// Sends `ToHost::StopEpoch` for logical slot `engine` over `--host-control`. Returns `true`
    /// if queued/sent cleanly, `false` if no usable control channel exists (clearing `channel`).
    pub(super) fn send_stop_epoch(&mut self, engine: u64, reason: &str) -> bool {
        let Some(channel) = self.channel.as_mut() else {
            return false;
        };
        let frame = process::ToHost {
            kind: Some(to_host::Kind::StopEpoch(process::StopEpoch {
                engine,
                reason: reason.to_owned(),
            })),
        };
        if channel.send(&frame).is_ok() {
            true
        } else {
            self.channel = None;
            false
        }
    }

    /// All GPU ordinals currently held by active, ending, or spawning slots in this host.
    pub(super) fn gpus(&self) -> impl Iterator<Item = u32> + '_ {
        self.slots
            .values()
            .flat_map(|slot| slot.gpus.iter().copied())
            .chain(
                self.ending_slots
                    .iter()
                    .flat_map(|slot| slot.gpus.iter().copied()),
            )
            .chain(
                self.spawning_slots
                    .values()
                    .flat_map(|slot| slot.gpus.iter().copied()),
            )
    }

    /// Poll descriptors that wake the service loop for this host: its `pidfd` (until exited) and
    /// its `--host-control` socketpair (readable, plus writable if frames are queued).
    pub(super) fn poll_fds(&self) -> Vec<libc::pollfd> {
        let mut fds = Vec::with_capacity(3);
        let exited = matches!(self.phase, HostPhase::Draining { exited: true, .. });
        if !exited {
            fds.push(::service::readable_fd(self.child.exit_descriptor()));
        }
        if let Some(channel) = &self.channel {
            fds.extend_from_slice(&channel.poll_fds());
        }
        fds
    }

    /// Live process table entries for every active and ending logical slot in this host.
    pub(super) fn live_entries(&self) -> Vec<LiveProcess> {
        let pid = self.child.id();
        self.slots
            .keys()
            .chain(self.ending_slots.iter().map(|ending| &ending.key))
            .map(|key| LiveProcess {
                group: key.group.clone(),
                rank: key.rank,
                generation: key.generation,
                pid,
            })
            .collect()
    }

    /// Non-destructively prepares the child's descriptors for checkpointing.
    pub(super) fn checkpoint_child_fds(
        &self,
    ) -> std::io::Result<(
        std::os::fd::OwnedFd,
        Option<std::os::fd::OwnedFd>,
        Option<std::os::fd::OwnedFd>,
    )> {
        self.child.checkpoint_descriptors()
    }

    /// Consumes this host into a [`HostSnapshot`] once all descriptors have been prepared.
    pub(super) fn into_snapshot(
        self,
        fds: &mut FdTable,
        pidfd: std::os::fd::OwnedFd,
        reason: Option<std::os::fd::OwnedFd>,
        shared: Option<std::os::fd::OwnedFd>,
    ) -> std::io::Result<HostSnapshot> {
        let channel = self.channel.map(|conn| conn.checkpoint(fds)).transpose()?;
        let phase = match self.phase {
            HostPhase::Starting { .. } => HostPhaseSnapshot::Starting,
            HostPhase::Ready => HostPhaseSnapshot::Ready,
            HostPhase::Standalone => HostPhaseSnapshot::Standalone,
            HostPhase::Draining {
                killed,
                sticky_fault,
                ..
            } => HostPhaseSnapshot::Draining {
                killed,
                sticky_fault,
            },
        };
        let slots = self
            .slots
            .into_iter()
            .map(|(key, slot)| HostedSlotSnapshot {
                key,
                gpus: slot.gpus,
            })
            .collect();
        let ending_slots = self
            .ending_slots
            .into_iter()
            .map(|ending| EndingSlotSnapshot {
                key: ending.key,
                gpus: ending.gpus,
                report: ending.report,
                reason: ending.reason,
            })
            .collect();
        Ok(HostSnapshot {
            build: self.build,
            pid: self.child.id(),
            pidfd: fds.push(pidfd),
            reason_fd: reason.map(|fd| fds.push(fd)),
            shared_fd: shared.map(|fd| fds.push(fd)),
            channel,
            phase,
            slots,
            ending_slots,
        })
    }
}

/// Serializable snapshot of a [`HostProcess`] crossing a daemon checkpoint/restore boundary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct HostSnapshot {
    pub(crate) build: String,
    pub(crate) pid: u32,
    pub(crate) pidfd: usize,
    #[serde(default)]
    pub(crate) reason_fd: Option<usize>,
    #[serde(default)]
    pub(crate) shared_fd: Option<usize>,
    #[serde(default)]
    pub(crate) channel: Option<ConnectionSnapshot>,
    pub(crate) phase: HostPhaseSnapshot,
    pub(crate) slots: Vec<HostedSlotSnapshot>,
    #[serde(default)]
    pub(crate) ending_slots: Vec<EndingSlotSnapshot>,
}

/// Serializable phase of a checkpointed [`HostProcess`].
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) enum HostPhaseSnapshot {
    Starting,
    Ready,
    Standalone,
    Draining { killed: bool, sticky_fault: bool },
}

/// Serializable active logical slot inside a checkpointed [`HostProcess`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct HostedSlotSnapshot {
    pub(super) key: Key,
    pub(crate) gpus: BTreeSet<u32>,
}

/// Serializable ending logical slot inside a checkpointed [`HostProcess`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct EndingSlotSnapshot {
    pub(super) key: Key,
    pub(crate) gpus: BTreeSet<u32>,
    pub(crate) report: Asker,
    pub(crate) reason: Option<String>,
}

/// Attaches the `--host-control` descriptor to `command` so the spawned `hlse engine` host
/// inherits it without close-on-exec.
pub(super) fn inherit_host_control(
    command: &mut ::service::shell::Command,
    fd: std::os::fd::OwnedFd,
) {
    let raw = fd.as_raw_fd().to_string();
    command
        .arg(proto::HOST_CONTROL_OPTION)
        .arg(raw)
        .inherit_owned(fd);
}
