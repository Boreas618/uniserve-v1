//! Shoot-down: ending a previous writer before its access passes on.
//!
//! The server sends SIGKILL to the victim's process group (the victim alone
//! when it leads no group) and, when the victim leads a session of its own as
//! a supervised engine does, to every other process group of that session: a
//! compile job the engine started leads a group of its own inside it. It waits
//! for the victim's exit on its pidfd and for every other process of its
//! session to be gone, then until NVML lists none of them on any GPU whose
//! storage the victim held, which is when their contexts, and every mapping
//! and queued kernel of them, are gone. A process that has not left a GPU by
//! the deadline is a failed shoot-down, and so is one whose leaving NVML cannot
//! tell: it keeps its access, and the requests that waited for it fail.
//!
//! The same evidence closes the session of an engine that is gone
//! ([`super::sessions`]): the server follows its processes without killing
//! them ([`ShootDowns::follow`]), and a process is out once it has exited
//! and no GPU lists it. The deadline then runs from its exit.
//!
//! Each fence and follow is an output of the server's ledger ([`Kill`], [`Close`]), which the
//! shoot-down holds until it ends and then consumes to report the end: the ledger alone records
//! which processes are out.
//!
//! Processes are identified by their pidfd, never by a process id alone, so
//! a reused id is never mistaken for a process that was shot down.

use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::sync::Arc;
use std::time::{Duration, Instant};

use evoserve_core::device_storage::{Close, Kill};
use platform::{DeviceUuid, Nvml};
use rustix::event::{PollFd, PollFlags, poll};

use crate::timer::Timer;

/// Linux 6.9+ flag for `pidfd_send_signal(2)` (`<linux/pidfd.h>`): signal the target's entire
/// process group atomically through its pidfd without any PID-reuse window.
const PIDFD_SIGNAL_PROCESS_GROUP: libc::c_uint = 1 << 2;

/// How long a shoot-down that waits for NVML to stop listing its process waits before it asks
/// again: NVML states no event when a process leaves a GPU, so the question is asked at this
/// period, on the shoot-downs' own timer.
const NVML_PERIOD: Duration = Duration::from_millis(20);

/// One process watched until it is out: it exited and no GPU of `gpus` lists it.
struct Watched {
    pid: i32,
    pidfd: Arc<OwnedFd>,
    gpus: Vec<[u8; 16]>,
    exited: bool,
    /// When the process was killed, or for a process followed when it was seen to exit: the
    /// deadline runs from then.
    started: Instant,
    /// Whether the server killed the process, or only follows it.
    killed: bool,
    /// Whether the process leads a session of its own (not the server's): its session's other
    /// processes end with it, and it is out only once none of them is left.
    session: bool,
    /// Every other process of its session seen so far, by process id: each must have left the
    /// GPUs too before the process is out.
    members: Vec<i32>,
    /// How the watch ended: out (`Some(true)`), or failed to leave a GPU by the deadline or NVML
    /// could not tell (`Some(false)`).
    end: Option<bool>,
}

impl Watched {
    fn new(pid: i32, pidfd: Arc<OwnedFd>, gpus: Vec<[u8; 16]>, killed: bool) -> Self {
        Self {
            pid,
            pidfd,
            gpus,
            exited: false,
            started: Instant::now(),
            killed,
            session: leads_own_session(pid),
            members: Vec::new(),
            end: None,
        }
    }

    /// Whether the watch waits on something no descriptor signals: NVML, or its deadline. A
    /// process followed that has not exited waits on its pidfd.
    fn polling(&self) -> bool {
        self.end.is_none() && (self.killed || self.exited)
    }
}

/// A fence the ledger asked for: its process, and the output its end answers.
struct Fence {
    kill: Kill,
    process: Watched,
}

/// The processes of an engine whose main process's connection closed, followed until all are
/// out, and the session close their end answers.
struct Follow {
    close: Close,
    processes: Vec<Watched>,
}

/// A fence or a follow that ended.
pub(super) enum Ended {
    /// The fence's process exited and left every GPU (`true`), or did not (`false`).
    Fence(Kill, bool),
    /// Every followed process of the session's engine is out.
    Follow(Close),
}

/// The fences and follows under way.
pub(super) struct ShootDowns {
    /// How long a process may take to leave every GPU it held once it exited
    /// (`storage_config.shoot_down_s`).
    deadline: Duration,
    /// Fires when a shoot-down that waits on NVML or on its deadline is to be asked again;
    /// armed only while one does.
    timer: Timer,
    fences: Vec<Fence>,
    follows: Vec<Follow>,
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
            fences: Vec::new(),
            follows: Vec::new(),
            nvml: None,
        })
    }

    /// Applies the shoot-down deadline from `settings` to every shoot-down from now on, counted
    /// from when its process was killed or seen to exit: the next check of one that runs reads it
    /// too.
    pub(super) fn configure(&mut self, settings: &::storage::ServerSettings) {
        self.deadline = settings.shoot_down();
    }

    /// Kills the process behind `pidfd`, the one `kill` names, with its process group, and
    /// watches it until it left `gpus`; its end answers `kill`.
    pub(super) fn start(&mut self, kill: Kill, pid: i32, pidfd: Arc<OwnedFd>, gpus: Vec<[u8; 16]>) {
        if let Err(error) = kill_via_pidfd(pid, pidfd.as_fd())
            && error != rustix::io::Errno::SRCH
        {
            tracing::warn!(pid, %error, "the storage server could not kill a previous writer");
        }
        let mut process = Watched::new(pid, pidfd, gpus, true);
        if process.session {
            process.members = kill_session(pid, process.pidfd.as_fd());
        }
        tracing::warn!(
            pid,
            members = process.members.len(),
            "shooting down a previous writer"
        );
        self.fences.push(Fence { kill, process });
        self.rearm();
    }

    /// Follows `processes`, without killing them, until each has exited and left `gpus`; their
    /// end answers `close`.
    pub(super) fn follow(
        &mut self,
        close: Close,
        processes: Vec<(i32, Arc<OwnedFd>)>,
        gpus: Vec<[u8; 16]>,
    ) {
        let processes = processes
            .into_iter()
            .map(|(pid, pidfd)| Watched::new(pid, pidfd, gpus.clone(), false))
            .collect();
        self.follows.push(Follow { close, processes });
        self.rearm();
    }

    /// Whether no fence and no follow is under way: every output of the ledger's they carry out
    /// was answered, which an exec waits for.
    pub(super) fn is_empty(&self) -> bool {
        self.fences.is_empty() && self.follows.is_empty()
    }

    fn watched(&self) -> impl Iterator<Item = &Watched> {
        self.fences
            .iter()
            .map(|fence| &fence.process)
            .chain(self.follows.iter().flat_map(|follow| &follow.processes))
    }

    /// The pidfds of watched processes that have not exited, which become readable when they
    /// do.
    pub(super) fn pending_pidfds(&self) -> Vec<Arc<OwnedFd>> {
        self.watched()
            .filter(|watched| watched.end.is_none() && !watched.exited)
            .map(|watched| Arc::clone(&watched.pidfd))
            .collect()
    }

    /// The timer the loop waits on while a shoot-down waits on NVML or its deadline: readable
    /// when it is to be asked again ([`Self::advance`]).
    pub(super) fn timer(&self) -> Option<BorrowedFd<'_>> {
        self.watched()
            .any(Watched::polling)
            .then(|| self.timer.as_fd())
    }

    /// Arms the timer while a shoot-down waits on NVML or its deadline, so the loop asks again.
    fn rearm(&mut self) {
        let _ = self.timer.fired();
        if self.watched().any(Watched::polling)
            && let Err(error) = self.timer.arm(NVML_PERIOD)
        {
            tracing::error!(%error, "the shoot-downs' next question cannot be scheduled");
        }
    }

    /// Follows every fence and follow under way; returns those that ended.
    pub(super) fn advance(&mut self) -> Vec<Ended> {
        let deadline = self.deadline;
        let mut nvml = self.nvml.take();
        for fence in &mut self.fences {
            step(&mut fence.process, deadline, &mut nvml);
        }
        for follow in &mut self.follows {
            for process in &mut follow.processes {
                step(process, deadline, &mut nvml);
            }
        }
        self.nvml = nvml;

        let mut ended = Vec::new();
        let mut fences = Vec::with_capacity(self.fences.len());
        for fence in std::mem::take(&mut self.fences) {
            match fence.process.end {
                Some(out) => ended.push(Ended::Fence(fence.kill, out)),
                None => fences.push(fence),
            }
        }
        self.fences = fences;

        // A follow ends once every process is out. One whose process failed to leave a GPU
        // stays: its session closes only once a process the server can no longer tell is out
        // would be, which no later question tells.
        let mut follows = Vec::with_capacity(self.follows.len());
        for follow in std::mem::take(&mut self.follows) {
            if follow
                .processes
                .iter()
                .all(|process| process.end == Some(true))
            {
                ended.push(Ended::Follow(follow.close));
            } else {
                follows.push(follow);
            }
        }
        self.follows = follows;
        self.rearm();
        ended
    }
}

/// Follows `watched` one step: whether it exited, then whether it left every GPU, or passed its
/// deadline.
fn step(watched: &mut Watched, deadline: Duration, nvml: &mut Option<Nvml>) {
    if watched.end.is_some() {
        return;
    }
    if !watched.exited {
        let mut fd = [PollFd::new(watched.pidfd.as_ref(), PollFlags::IN)];
        watched.exited = matches!(
            poll(&mut fd, Some(&rustix::time::Timespec::default())),
            Ok(count) if count > 0
        );
        if watched.exited && !watched.killed {
            watched.started = Instant::now();
        }
    }
    // A session's other processes keep the process from being out while any is left; one the
    // server killed is killed again, as a member may have started another meanwhile.
    let session_left = watched.session && {
        let members = if watched.killed {
            kill_session(watched.pid, watched.pidfd.as_fd())
        } else {
            alive_members(watched.pid, watched.pidfd.as_fd())
        };
        for member in &members {
            if !watched.members.contains(member) {
                watched.members.push(*member);
            }
        }
        !members.is_empty()
    };
    let out = match (watched.exited && !session_left).then(|| left_every_gpu(watched, nvml)) {
        None => false,
        Some(Ok(left)) => left,
        Some(Err(error)) => {
            tracing::error!(
                pid = watched.pid,
                %error,
                "NVML cannot tell whether a process left its GPU; its shoot-down fails"
            );
            watched.end = Some(false);
            return;
        }
    };
    if out {
        tracing::info!(
            pid = watched.pid,
            elapsed_ms = watched.started.elapsed().as_millis() as u64,
            killed = watched.killed,
            "a process is out"
        );
        watched.end = Some(true);
    } else if (watched.killed || watched.exited) && watched.started.elapsed() > deadline {
        tracing::error!(
            pid = watched.pid,
            exited = watched.exited,
            "a process did not leave its GPU; the GPU needs a reset"
        );
        watched.end = Some(false);
    }
}

/// Whether no GPU of `watched` lists its process or a process of its session, through the
/// shoot-downs' NVML session; a failed question closes the session, so the next opens it again.
/// A process that held no GPU is out once it exited.
fn left_every_gpu(watched: &Watched, nvml: &mut Option<Nvml>) -> platform::Result<bool> {
    if watched.gpus.is_empty() {
        return Ok(true);
    }
    if nvml.is_none() {
        *nvml = Some(Nvml::init()?);
    }
    let listed = match nvml.as_ref() {
        Some(session) => std::iter::once(watched.pid)
            .chain(watched.members.iter().copied())
            .flat_map(|pid| watched.gpus.iter().map(move |gpu| (pid, gpu)))
            .map(|(pid, gpu)| session.lists_process(DeviceUuid(*gpu), pid.unsigned_abs()))
            .collect::<platform::Result<Vec<bool>>>(),
        None => Ok(Vec::new()),
    };
    match listed {
        Ok(listed) => Ok(listed.iter().all(|listed| !listed)),
        Err(error) => {
            *nvml = None;
            Err(error)
        }
    }
}

/// Whether process `pid` leads a session of its own, other than the server's: a supervised
/// engine does (its daemon starts it with `setsid`), and its session holds what it started.
fn leads_own_session(pid: i32) -> bool {
    // SAFETY: `getsid` reads session metadata only.
    let (own, theirs) = unsafe { (libc::getsid(0), libc::getsid(pid)) };
    theirs == pid && theirs != own
}

/// Whether the process behind `pidfd` is unreaped (running or a zombie): only then does its id
/// name its session. A signal of 0 checks without sending anything, and fails once the process
/// was reaped.
fn unreaped(pidfd: BorrowedFd<'_>) -> bool {
    // SAFETY: `pidfd` is a valid open pidfd, the signal 0 sends nothing and `info` is null.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            pidfd.as_raw_fd(),
            0,
            std::ptr::null::<libc::siginfo_t>(),
            0,
        )
    };
    rc == 0
}

/// The other processes of the session `leader` leads while the process behind `pidfd` (the
/// leader) is unreaped, by process id; none once it was reaped. Its supervising daemon reaps it
/// only once nothing of its session is left, so a reaped leader left no process behind.
fn alive_members(leader: i32, pidfd: BorrowedFd<'_>) -> Vec<i32> {
    if !unreaped(pidfd) {
        return Vec::new();
    }
    let members = ::service::session::members(leader);
    // Checked again after the read: a leader still unreaped kept its session's id throughout, so
    // the processes read are of its session.
    if !unreaped(pidfd) {
        return Vec::new();
    }
    members.iter().map(|member| member.pid).collect()
}

/// Sends `SIGKILL` to every process group of the session `leader` (the process behind `pidfd`)
/// leads, checking around the read of its members that the leader is unreaped, so no group of a
/// session that later took the id is signalled. Returns the members signalled, by process id.
fn kill_session(leader: i32, pidfd: BorrowedFd<'_>) -> Vec<i32> {
    if !unreaped(pidfd) {
        return Vec::new();
    }
    let members = ::service::session::members(leader);
    if !unreaped(pidfd) {
        return Vec::new();
    }
    ::service::session::signal_groups(leader, &members, libc::SIGKILL);
    members.iter().map(|member| member.pid).collect()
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

    /// The fence a new claim of a deployment asks of a ledger for the process the previous
    /// claim launched, as the server receives it.
    fn fence_of_a_writer() -> Kill {
        use evoserve_core::Machine as _;
        use evoserve_core::device_storage::{DeviceStorage, Input, Output, ProcIdentity};

        let mut ledger = DeviceStorage::new(vec![0]);
        let claim = |head| Input::Claim {
            head,
            claimant: 0,
            scopes: vec![1],
            epoch: 1,
            retire: Vec::new(),
            secret: u128::from(head),
        };
        ledger.take(Input::HeadConnect {
            head: 1,
            deployment: 1,
        });
        ledger.take(claim(1));
        ledger.take(Input::LaunchProc {
            proc_id: 10,
            identity: ProcIdentity {
                deployment: 1,
                scope: 1,
                generation: 1,
            },
            epoch: 1,
            token: Some(1),
        });
        ledger.take(Input::ConnectProc { proc_id: 10 });
        ledger.take(Input::HeadConnect {
            head: 2,
            deployment: 1,
        });
        ledger.take(Input::HeadDisconnect { head: 1 });
        ledger.take(claim(2));
        evoserve_core::machine::drain(&mut ledger)
            .into_iter()
            .find_map(|output| match output {
                Output::Kill(kill) => Some(kill),
                _ => None,
            })
            .expect("the new claim fences the previous claim's process")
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

    /// A shoot-down of a writer that leads a session of its own, as a supervised engine does,
    /// kills the process its writer started in a process group of its own, as a compile job
    /// leads one.
    #[test]
    fn a_shoot_down_kills_the_process_groups_of_the_writers_session() {
        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("job");
        let mut command = Command::new("sh");
        // With job control on, the shell puts its background job in a process group of its own.
        command.args([
            "-c",
            &format!("set -m; sleep 120 & echo $! > {}; wait", marker.display()),
        ]);
        // SAFETY: `setsid` is async-signal-safe.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut writer = command.spawn().unwrap();
        let writer_pid = writer.id().cast_signed();
        let deadline = Instant::now() + Duration::from_secs(30);
        let job: libc::pid_t = loop {
            if let Ok(text) = std::fs::read_to_string(&marker)
                && let Ok(pid) = text.trim().parse()
            {
                break pid;
            }
            assert!(
                Instant::now() < deadline,
                "the writer did not start its job"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        let pid = rustix::process::Pid::from_child(&writer);
        let pidfd = rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty()).unwrap();

        let mut shoot_downs = ShootDowns::new(Duration::from_secs(30)).unwrap();
        shoot_downs.start(fence_of_a_writer(), writer_pid, Arc::new(pidfd), Vec::new());
        assert_eq!(writer.wait().unwrap().signal(), Some(libc::SIGKILL));
        let deadline = Instant::now() + Duration::from_secs(30);
        while runs(job) {
            assert!(
                Instant::now() < deadline,
                "the writer's job outlived its shoot-down"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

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
