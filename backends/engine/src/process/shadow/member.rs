//! A peer engine's side of its scheduler node's sandbox ([`super::group`]): the member process
//! that holds the peer's ranks, which the peer starts and ends as the scheduler node asks
//! (`DataOperation::StartShadowMember`, `DataOperation::EndShadowMember`).
//!
//! A peer holds at most one member: a start ends the member it held first. The member is the
//! peer engine's child as a sandbox is its engine's ([`super::spawn_process`]): a process group
//! of its own whose lifeline the peer holds, stating its NCCL files in the section of the peer's
//! shared memory file the peer lends it. A thread of the peer reaps it however it ends (its
//! leader gone, killed, failed) and then removes the files it stated, so an end waits for that
//! thread.

use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result};
use proto::config::EngineArgs;
use service::shared_memory::ChildSection;

use crate::memory::client::StorageLaunch;

use super::{MemberStart, Role, ShadowSpec, kill_group, spawn_process};

/// A peer engine's member of its scheduler node's sandbox (module documentation).
pub(crate) struct ShadowMember {
    /// The peer engine's launch, the Storage Server its ranks map the serving weights from, and
    /// the first rank it holds, which orders the member among the others.
    launch: EngineArgs,
    storage: StorageLaunch,
    first_rank: u32,
    /// The program the member runs: this process's own image.
    program: PathBuf,
    /// The section of the peer's shared memory file the member states its NCCL files in.
    section: Option<Arc<ChildSection>>,
    running: Mutex<Option<Running>>,
}

/// The member the peer holds.
struct Running {
    instance: u64,
    pid: i32,
    /// The write end of the member's lifeline: the member ends once the peer does.
    _lifeline: OwnedFd,
    /// Whether the member was reaped, held while the reaper reaps it: a kill of its process
    /// group under the lock never reaches a group whose number another process took since.
    reaped: Arc<Mutex<bool>>,
    /// The thread that reaps the member and removes its NCCL files.
    reaper: JoinHandle<()>,
}

impl ShadowMember {
    /// The member side of a peer engine of `launch` over the Storage Server `storage`, whose
    /// first rank is `first_rank`; it holds no member until the scheduler node starts one.
    pub(crate) fn new(launch: EngineArgs, storage: StorageLaunch, first_rank: u32) -> Self {
        Self {
            launch,
            storage,
            first_rank,
            // `/proc/self/exe` is this process's image even when its file was replaced on disk.
            program: PathBuf::from("/proc/self/exe"),
            section: ChildSection::of_this_process().map(Arc::new),
            running: Mutex::new(None),
        }
    }

    /// Starts the member of sandbox `start.instance`, after ending the member the peer held.
    ///
    /// # Errors
    ///
    /// A member that does not spawn, or whose reaper does not start (the member is then killed).
    pub(crate) fn start(&self, start: &MemberStart) -> Result<()> {
        let mut running = service::lock(&self.running);
        if let Some(earlier) = running.take() {
            Self::end_running(earlier, self.section.as_deref());
        }

        let spec = ShadowSpec {
            launch: self.launch.clone(),
            storage: self.storage.clone(),
            serving: (*start.serving).clone(),
            role: Role::Member {
                instance: start.instance,
                first_rank: self.first_rank,
                link: start.link.clone(),
                rendezvous: start.rendezvous.clone(),
            },
        };
        let spawned = spawn_process(&spec, &self.program, self.section.as_ref(), None, &[])?;
        let (mut child, pid) = (spawned.child, spawned.pid);
        let section = self.section.clone();
        let instance = start.instance;
        let reaped = Arc::new(Mutex::new(false));
        let reaping = Arc::clone(&reaped);
        let reaper = std::thread::Builder::new()
            .name("shadow-member-reaper".to_owned())
            .spawn(move || {
                // The member is waited for without being reaped, then reaped under the lock: its
                // process stays a zombie, holding its number, until a kill can no longer race.
                // SAFETY: `waitid` writes only the `siginfo_t` it is given.
                let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
                // SAFETY: as above; `pid` is this process's child, not reaped yet.
                unsafe {
                    libc::waitid(
                        libc::P_PID,
                        pid as libc::id_t,
                        &mut info,
                        libc::WEXITED | libc::WNOWAIT,
                    )
                };
                let status = {
                    let mut reaped = service::lock(&reaping);
                    let status = child.wait();
                    *reaped = true;
                    status
                };
                if let Some(section) = &section {
                    section.release();
                }
                tracing::info!(
                    instance,
                    pid,
                    status = ?status.map(|status| status.to_string()),
                    "the shadow sandbox's member on this host ended"
                );
            });
        let reaper = match reaper {
            Ok(reaper) => reaper,
            Err(error) => {
                // No thread reaped it: its number is still its own.
                kill_group(pid, self.section.as_deref());
                return Err(error).context("starting the shadow sandbox member's reaper");
            }
        };
        tracing::info!(
            instance,
            pid,
            leader = start.link,
            "started the shadow sandbox's member on this host"
        );
        *running = Some(Running {
            instance,
            pid,
            _lifeline: spawned.lifeline,
            reaped,
            reaper,
        });
        Ok(())
    }

    /// Ends the member of sandbox `instance` when the peer holds it: its leader ended.
    pub(crate) fn end(&self, instance: u64) {
        let mut running = service::lock(&self.running);
        if running
            .as_ref()
            .is_some_and(|running| running.instance == instance)
            && let Some(running) = running.take()
        {
            Self::end_running(running, self.section.as_deref());
        }
    }

    /// Ends whatever member the peer holds: the peer engine ends.
    pub(crate) fn close(&self) {
        if let Some(running) = service::lock(&self.running).take() {
            Self::end_running(running, self.section.as_deref());
        }
    }

    /// Kills `running`'s process group unless it was reaped, and waits until its reaper reaped
    /// it and removed its NCCL files.
    fn end_running(running: Running, section: Option<&ChildSection>) {
        {
            let reaped = service::lock(&running.reaped);
            if !*reaped {
                kill_group(running.pid, section);
            }
        }
        let _ = running.reaper.join();
    }
}

impl Drop for ShadowMember {
    fn drop(&mut self) {
        self.close();
    }
}
