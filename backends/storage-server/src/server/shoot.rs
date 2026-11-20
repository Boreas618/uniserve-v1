//! Shoot-down: ending a previous writer before its access passes on.
//!
//! The server sends SIGKILL to the victim's process group (the victim alone
//! when it leads no group), waits for its exit on its pidfd, then waits until
//! NVML no longer lists it on any GPU whose storage it held, which is when
//! its context, and every mapping and queued kernel of it, is gone. A
//! process that has not left a GPU by the deadline is a failed shoot-down,
//! and so is one whose leaving NVML cannot tell: it keeps its access, and the
//! requests that waited for it fail.
//!
//! The same evidence closes the session of an engine that is gone
//! ([`super::sessions`]): the server follows its processes without killing
//! them ([`ShootDowns::follow`]), and a process is out once it has exited
//! and no GPU lists it. The deadline then runs from its exit.
//!
//! Processes are identified by their pidfd, never by a process id alone, so
//! a reused id is never mistaken for a process that was shot down.

#[cfg(feature = "verification")]
use std::collections::BTreeSet;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, poll};

use platform::{DeviceUuid, Nvml};

use crate::timer::Timer;

/// Linux 6.9+ flag for `pidfd_send_signal(2)` (`<linux/pidfd.h>`): signal the target's entire
/// process group atomically through its pidfd without any PID-reuse window.
const PIDFD_SIGNAL_PROCESS_GROUP: libc::c_uint = 1 << 2;

/// How long a shoot-down that waits for NVML to stop listing its process waits before it asks
/// again: NVML states no event when a process leaves a GPU, so the question is asked at this
/// period, on the shoot-downs' own timer.
const NVML_PERIOD: Duration = Duration::from_millis(20);

struct ShootDown {
    pid: i32,
    pidfd: Arc<OwnedFd>,
    gpus: Vec<[u8; 16]>,
    exited: bool,
    /// When the process was killed, or for a process followed when it was
    /// seen to exit: the deadline runs from then.
    started: Instant,
    /// Whether the server killed the process, or only follows it.
    killed: bool,
}

/// A followed process carried across an exec handover: its pid, pidfd index, and GPU UUIDs.
pub(super) type FollowedProcess = (i32, usize, Vec<[u8; 16]>);

/// Finished, failed, and followed shoot-downs indexed for an exec handover.
pub(super) type FrozenShootDowns = (Vec<usize>, Vec<usize>, Vec<FollowedProcess>);

/// The shoot-downs in progress and their results.
pub(super) struct ShootDowns {
    /// How long a process may take to leave every GPU it held once it exited
    /// (`storage_config.shoot_down_s`).
    deadline: Duration,
    /// Fires when a shoot-down that waits on NVML or on its deadline is to be asked again;
    /// armed only while one does.
    timer: Timer,
    running: Vec<ShootDown>,
    /// Processes that left every GPU; dropped once nothing else refers to
    /// their pidfd.
    finished: Vec<Arc<OwnedFd>>,
    /// Processes that did not leave a GPU in time, or whose leaving NVML could not tell.
    failed: Vec<Arc<OwnedFd>>,
    /// The NVML session the shoot-downs ask whether a GPU lists a process: opened at the first
    /// question, and opened again after a question failed.
    nvml: Option<Nvml>,
}

impl ShootDowns {
    /// No shoot-down, each to come allowed `deadline` to leave its GPUs.
    ///
    /// # Errors
    ///
    /// Fails when the shoot-downs' timer cannot be created.
    pub(super) fn new(deadline: Duration) -> std::io::Result<Self> {
        Ok(Self {
            deadline,
            timer: Timer::new()?,
            running: Vec::new(),
            finished: Vec::new(),
            failed: Vec::new(),
            nvml: None,
        })
    }

    /// Applies the shoot-down deadline from `settings` to every shoot-down from now on, counted
    /// from when its process was killed or seen to exit: the next check of one that runs reads it
    /// too.
    pub(super) fn configure(&mut self, settings: &::storage::ServerSettings) {
        self.deadline = settings.shoot_down();
    }

    /// Kill the process behind `pidfd` and follow it until it left `gpus`.
    /// A process already being shot down, or already out, is not killed
    /// again.
    pub(super) fn start(&mut self, pid: i32, pidfd: Arc<OwnedFd>, gpus: Vec<[u8; 16]>) {
        let known = |list: &[Arc<OwnedFd>]| list.iter().any(|other| Arc::ptr_eq(other, &pidfd));
        if known(&self.finished)
            || known(&self.failed)
            || self
                .running
                .iter()
                .any(|shot| Arc::ptr_eq(&shot.pidfd, &pidfd))
        {
            return;
        }
        if let Err(error) = kill_via_pidfd(pid, pidfd.as_fd())
            && error != rustix::io::Errno::SRCH
        {
            tracing::warn!(pid, %error, "the storage server could not kill a previous writer");
        }
        tracing::warn!(pid, "shooting down a previous writer");
        self.running.push(ShootDown {
            pid,
            pidfd,
            gpus,
            exited: false,
            started: Instant::now(),
            killed: true,
        });
    }

    /// Follow the process behind `pidfd`, without killing it, until it has
    /// exited and left `gpus`. A process already followed or out is not
    /// followed again.
    pub(super) fn follow(&mut self, pid: i32, pidfd: Arc<OwnedFd>, gpus: Vec<[u8; 16]>) {
        let known = |list: &[Arc<OwnedFd>]| list.iter().any(|other| Arc::ptr_eq(other, &pidfd));
        if known(&self.finished)
            || known(&self.failed)
            || self
                .running
                .iter()
                .any(|shot| Arc::ptr_eq(&shot.pidfd, &pidfd))
        {
            return;
        }
        self.running.push(ShootDown {
            pid,
            pidfd,
            gpus,
            exited: false,
            started: Instant::now(),
            killed: false,
        });
    }

    /// Indexes the finished, failed, and followed processes through `index` for an exec handover.
    pub(super) fn freeze_pidfds(
        &self,
        index: &mut impl FnMut(&Arc<OwnedFd>) -> usize,
    ) -> FrozenShootDowns {
        let finished = self.finished.iter().map(&mut *index).collect();
        let failed = self.failed.iter().map(&mut *index).collect();
        let followed = self
            .running
            .iter()
            .filter(|shot| !shot.killed)
            .map(|shot| (shot.pid, index(&shot.pidfd), shot.gpus.clone()))
            .collect();
        (finished, failed, followed)
    }

    /// Whether a process the server killed has not left yet: a restart in
    /// place waits for it.
    pub(super) fn killing(&self) -> bool {
        self.running.iter().any(|shot| shot.killed)
    }

    /// The pidfds of victims that have not exited, which become readable
    /// when they do.
    pub(super) fn pending_pidfds(&self) -> Vec<Arc<OwnedFd>> {
        self.running
            .iter()
            .filter(|shot| !shot.exited)
            .map(|shot| Arc::clone(&shot.pidfd))
            .collect()
    }

    /// Whether a shoot-down waits on something no descriptor signals: NVML,
    /// or its deadline. A process followed that has not exited waits on its
    /// pidfd.
    fn polling(&self) -> bool {
        self.running.iter().any(|shot| shot.killed || shot.exited)
    }

    /// The timer the loop waits on while a shoot-down waits on NVML or its deadline: readable
    /// when it is to be asked again ([`Self::advance`]).
    pub(super) fn timer(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.polling().then(|| self.timer.as_fd())
    }

    /// Follow every running shoot-down. Returns whether any ended.
    pub(super) fn advance(&mut self) -> bool {
        let mut ended = false;
        let mut still = Vec::with_capacity(self.running.len());
        for mut shot in std::mem::take(&mut self.running) {
            if !shot.exited {
                let mut fd = [PollFd::new(shot.pidfd.as_ref(), PollFlags::IN)];
                shot.exited = matches!(poll(&mut fd, Some(&rustix::time::Timespec::default())), Ok(count) if count > 0);
                if shot.exited && !shot.killed {
                    shot.started = Instant::now();
                }
            }
            let out = match shot.exited.then(|| self.left_every_gpu(&shot)) {
                None => false,
                Some(Ok(left)) => left,
                Some(Err(error)) => {
                    tracing::error!(
                        pid = shot.pid,
                        %error,
                        "NVML cannot tell whether a process left its GPU; its shoot-down fails"
                    );
                    self.failed.push(shot.pidfd);
                    ended = true;
                    continue;
                }
            };
            if out {
                tracing::info!(
                    pid = shot.pid,
                    elapsed_ms = shot.started.elapsed().as_millis() as u64,
                    killed = shot.killed,
                    "a process is out"
                );
                self.finished.push(shot.pidfd);
                ended = true;
            } else if (shot.killed || shot.exited) && shot.started.elapsed() > self.deadline {
                tracing::error!(
                    pid = shot.pid,
                    exited = shot.exited,
                    "a killed writer did not leave its GPU; the GPU needs a reset"
                );
                self.failed.push(shot.pidfd);
                ended = true;
            } else {
                still.push(shot);
            }
        }
        self.running = still;
        // A record nothing else refers to names no holder any more.
        self.finished.retain(|pidfd| Arc::strong_count(pidfd) > 1);
        // The next question to NVML, while a shoot-down waits on it or on its deadline.
        let _ = self.timer.fired();
        if self.polling()
            && let Err(error) = self.timer.arm(NVML_PERIOD)
        {
            tracing::error!(%error, "the shoot-downs' next question cannot be scheduled");
        }
        ended
    }

    /// The processes being shot down.
    pub(super) fn running_pidfds(&self) -> Vec<Arc<OwnedFd>> {
        self.running
            .iter()
            .map(|shot| Arc::clone(&shot.pidfd))
            .collect()
    }

    /// The running and failed shoot-downs named through `name`, for the server's trace state.
    #[cfg(feature = "verification")]
    pub(super) fn trace_state(
        &self,
        name: impl Fn(&Arc<OwnedFd>) -> String,
    ) -> (BTreeSet<String>, BTreeSet<String>) {
        let killing = self.running.iter().map(|shot| name(&shot.pidfd)).collect();
        let failed = self.failed.iter().map(&name).collect();
        (killing, failed)
    }

    /// Of the processes in `before` (running before an advance), those that left every GPU and
    /// all currently failed shoot-downs, named through `name` for the server's trace.
    #[cfg(feature = "verification")]
    pub(super) fn trace_ended(
        &self,
        before: &[Arc<OwnedFd>],
        name: impl Fn(&Arc<OwnedFd>) -> String,
    ) -> (BTreeSet<String>, BTreeSet<String>) {
        let out = before
            .iter()
            .filter(|pidfd| {
                !self
                    .running
                    .iter()
                    .any(|still| Arc::ptr_eq(&still.pidfd, pidfd))
            })
            .filter(|pidfd| !self.failed.iter().any(|failed| Arc::ptr_eq(failed, pidfd)))
            .map(&name)
            .collect();
        let failed = self.failed.iter().map(&name).collect();
        (out, failed)
    }

    /// Records, for a server that goes on after an exec, that the process behind
    /// `pidfd` left every GPU.
    pub(super) fn note_finished(&mut self, pidfd: Arc<OwnedFd>) {
        self.finished.push(pidfd);
    }

    /// Records, for a server a restart in place resumes, that the process behind
    /// `pidfd` did not leave a GPU in time.
    pub(super) fn note_failed(&mut self, pidfd: Arc<OwnedFd>) {
        self.failed.push(pidfd);
    }

    pub(super) fn finished(&self, pidfd: &Arc<OwnedFd>) -> bool {
        self.finished.iter().any(|other| Arc::ptr_eq(other, pidfd))
    }

    /// Whether no GPU of `shot` lists its process, through the shoot-downs' NVML session; a
    /// failed question closes the session, so the next opens it again.
    fn left_every_gpu(&mut self, shot: &ShootDown) -> platform::Result<bool> {
        let nvml = match &mut self.nvml {
            Some(nvml) => nvml,
            slot @ None => slot.insert(Nvml::init()?),
        };
        let listed = shot
            .gpus
            .iter()
            .map(|gpu| nvml.lists_process(DeviceUuid(*gpu), shot.pid.unsigned_abs()))
            .collect::<platform::Result<Vec<bool>>>();
        match listed {
            Ok(listed) => Ok(listed.iter().all(|listed| !listed)),
            Err(error) => {
                self.nvml = None;
                Err(error)
            }
        }
    }

    /// Whether the process behind `pidfd` did not leave its GPU in time.
    pub(super) fn failed(&self, pidfd: &Arc<OwnedFd>) -> bool {
        self.failed.iter().any(|other| Arc::ptr_eq(other, pidfd))
    }
}

/// Sends `SIGKILL` strictly via `pidfd_send_signal(2)`, eliminating any PID-reuse mis-kill window.
/// When the target leads a distinct process group, requests `PIDFD_SIGNAL_PROCESS_GROUP` (Linux
/// 6.9+) and falls back to per-process `pidfd_send_signal` on older kernels (`EINVAL`).
fn kill_via_pidfd(pid: i32, pidfd: BorrowedFd<'_>) -> Result<(), rustix::io::Errno> {
    // SAFETY: `getpgrp` reads process-group metadata only.
    let own_group = unsafe { libc::getpgrp() };
    // SAFETY: `getpgid` reads process-group metadata only; numeric `pid` is never passed to
    // `kill(2)`.
    let target_group = unsafe { libc::getpgid(pid) };
    if target_group == pid && target_group != own_group {
        // SAFETY: `pidfd` is a valid open pidfd and `info` is null.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                pidfd.as_raw_fd(),
                libc::SIGKILL,
                std::ptr::null::<libc::siginfo_t>(),
                PIDFD_SIGNAL_PROCESS_GROUP,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        let err = rustix::io::Errno::from_raw_os_error(
            std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EINVAL),
        );
        if err != rustix::io::Errno::INVAL {
            return Err(err);
        }
    }
    rustix::process::pidfd_send_signal(pidfd, rustix::process::Signal::KILL)
}

#[cfg(test)]
mod tests {
    use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
    use std::process::Command;

    use super::*;

    #[test]
    fn kill_via_pidfd_terminates_live_group_leader_and_handles_exited_pidfd_safely() {
        // Spawn a child in its own process group.
        let mut command = Command::new("/bin/sleep");
        command.arg("60").process_group(0);
        let mut child = command.spawn().unwrap();
        let raw_pid = child.id().cast_signed();
        let pid = rustix::process::Pid::from_child(&child);
        let pidfd = rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty()).unwrap();

        kill_via_pidfd(raw_pid, pidfd.as_fd()).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(libc::SIGKILL));

        // After the child has been reaped, signalling its stale pidfd must return ESRCH and never
        // touch any unrelated process.
        assert_eq!(
            kill_via_pidfd(raw_pid, pidfd.as_fd()),
            Err(rustix::io::Errno::SRCH)
        );
    }
}
