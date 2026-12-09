//! A peer engine's side of its scheduler node's sandbox ([`super::group`]): the member process
//! that holds the peer's ranks, which the peer starts and ends as the scheduler node asks
//! (`DataOperation::StartSanitizerMember`, `DataOperation::EndSanitizerMember`).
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
use service::shm::ChildSection;

use crate::storage::client::StorageLaunch;

use super::{MemberStart, Role, SanitizerSpec, kill_group, spawn_process};

/// A peer engine's member of its scheduler node's sandbox (module documentation).
pub(crate) struct SanitizerMember {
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

impl SanitizerMember {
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

        let mut launch = self.launch.clone();
        super::merge_loaded_module_keys(&mut launch);
        let devices: Vec<platform::DeviceId> = launch
            .devices
            .iter()
            .filter_map(|&d| i32::try_from(d).ok().map(platform::DeviceId))
            .collect();
        let multicast_probed = platform::Communicator::local_multicast_probed(&devices);
        let spec = SanitizerSpec {
            launch,
            storage: self.storage.clone(),
            golden: (*start.golden).clone(),
            role: Role::Member {
                instance: start.instance,
                first_rank: self.first_rank,
                link: start.link.clone(),
                rendezvous: start.rendezvous.clone(),
            },
            batches: start.batches.clone(),
            memory_limit: start.memory_limit,
            replay_tokens: start.replay_tokens,
            inter_step_pause_ms: start.inter_step_pause_ms,
            pre_resolved_env: crate::modules::kernels::resolved_environment(),
            multicast_probed,
        };
        let spawned = spawn_process(&spec, &self.program, self.section.as_ref(), None, &[])?;
        let (mut child, pid) = (spawned.child, spawned.pid);
        let section = self.section.clone();
        let instance = start.instance;
        let reaped = Arc::new(Mutex::new(false));
        let reaping = Arc::clone(&reaped);
        let reaper = std::thread::Builder::new()
            .name("sanitizer-member-reaper".to_owned())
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
                    "the sanitizer member on this host ended"
                );
            });
        let reaper = match reaper {
            Ok(reaper) => reaper,
            Err(error) => {
                // No thread reaped it: its number is still its own.
                kill_group(pid, self.section.as_deref());
                return Err(error).context("starting the sanitizer member's reaper");
            }
        };
        tracing::info!(
            instance,
            pid,
            leader = start.link,
            "started the sanitizer member on this host"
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

    /// Waits briefly for the member to finish orderly userspace teardown after its leader relayed
    /// `Shutdown`, falling back to killing its process group only if it does not exit in time.
    fn end_running(running: Running, section: Option<&ChildSection>) {
        // Give the member process time to finish orderly userspace teardown (communicator
        // destroy, VMM unmap flush, and context reset) before force-killing.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if *service::lock(&running.reaped) {
                let _ = running.reaper.join();
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        {
            let reaped = service::lock(&running.reaped);
            if !*reaped {
                kill_group(running.pid, section);
            }
        }
        let _ = running.reaper.join();
    }
}

impl Drop for SanitizerMember {
    fn drop(&mut self) {
        self.close();
    }
}
