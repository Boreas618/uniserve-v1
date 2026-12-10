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
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context as _, Result};
use proto::config::EngineArgs;
use service::shm::ChildSection;

use crate::storage::client::StorageLaunch;

use super::{MemberStart, Role, SanitizerSpec, kill_group, spawn_process};

/// A peer engine's member of its scheduler node's sandbox (module documentation).
pub(crate) struct SanitizerMember {
    /// The peer engine's launch (updated in place on `Tune` and from `MemberStart`), the Storage
    /// Server its ranks map the serving weights from, and the first rank it holds, which orders
    /// the member among the others.
    launch: Mutex<EngineArgs>,
    storage: StorageLaunch,
    first_rank: u32,
    /// The program the member runs: this process's own image.
    program: PathBuf,
    /// The section of the peer's shared memory file the member states its NCCL files in.
    section: Option<Arc<ChildSection>>,
    /// Process-owned GPU gang-window turnstile hub captured at construction so peer member spawns
    /// always register against this host's turnstile regardless of which RPC thread invokes `start`.
    turnstiles: Option<Arc<super::turnstile::TurnstileHub>>,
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
    reaped: Arc<(Mutex<bool>, Condvar)>,
    /// The thread that reaps the member and removes its NCCL files.
    reaper: JoinHandle<()>,
    /// Host GPU turnstile registration for this sanitizer member (revoked and unregistered on
    /// teardown/drop).
    turnstile: Option<super::turnstile::RegisteredSession>,
}

impl SanitizerMember {
    /// The member side of a peer engine of `launch` over the Storage Server `storage`, whose
    /// first rank is `first_rank`; it holds no member until the scheduler node starts one.
    pub(crate) fn new(launch: EngineArgs, storage: StorageLaunch, first_rank: u32) -> Self {
        Self {
            launch: Mutex::new(launch),
            storage,
            first_rank,
            // `/proc/self/exe` is this process's image even when its file was replaced on disk.
            program: PathBuf::from("/proc/self/exe"),
            section: ChildSection::of_this_process().map(Arc::new),
            turnstiles: crate::process::control::host::current_turnstile_hub(),
            running: Mutex::new(None),
        }
    }

    /// Synchronizes the peer's tuned [`proto::config::EngineConfig`] from `EpochLoop::retune`.
    pub(crate) fn apply_engine_config(&self, config: &proto::config::EngineConfig) {
        service::lock(&self.launch).engine_config = config.clone();
    }

    /// Returns a snapshot of this peer member's current [`proto::config::EngineConfig`].
    #[cfg(test)]
    pub(crate) fn launch_config(&self) -> proto::config::EngineConfig {
        service::lock(&self.launch).engine_config.clone()
    }

    fn shutdown_timeout(&self) -> Duration {
        let launch = service::lock(&self.launch);
        launch
            .engine_config
            .sanitizer
            .timeout
            .min(launch.engine_config.worker.join_timeout)
    }

    /// Builds the [`SanitizerSpec`] for `start`, applying the scheduler node's authoritative
    /// `start.engine_config` so peer members always match the leader's tuned `chunked_prefill_size`
    /// and sanitizer settings even if `StartSanitizerMember` arrives before peer `retune()`.
    pub(super) fn build_spec(&self, start: &MemberStart) -> SanitizerSpec {
        let mut launch = {
            let mut held = service::lock(&self.launch);
            held.engine_config = (*start.engine_config).clone();
            held.clone()
        };
        super::merge_loaded_module_keys(&mut launch);
        let devices: Vec<platform::DeviceId> = launch
            .devices
            .iter()
            .filter_map(|&d| i32::try_from(d).ok().map(platform::DeviceId))
            .collect();
        let multicast_probed = platform::Communicator::local_multicast_probed(&devices);
        SanitizerSpec {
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
            pre_resolved_env: crate::modules::kernels::resolved_environment(),
            multicast_probed,
            turnstile_fd: None,
            turnstile_event_fd: None,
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
            Self::end_running(earlier, self.section.as_deref(), self.shutdown_timeout());
        }

        let mut spec = self.build_spec(start);
        let mut inherited = Vec::new();
        let device_uuids = super::turnstile::resolve_device_uuids(&spec.launch.devices);
        let turnstiles = self
            .turnstiles
            .clone()
            .or_else(crate::process::control::host::current_turnstile_hub);
        let registered_turnstile = if !device_uuids.is_empty()
            && let Some(hub) = turnstiles
        {
            let registered = hub.register_member_session(
                device_uuids,
                spec.launch.engine_config.sanitizer.timeout,
            )?;
            let fd = registered.raw_fd();
            spec.turnstile_fd = Some(fd);
            inherited.push(fd);
            // Multi-host `SanitizerMember` deliberately leaves `turnstile_event_fd = None`: its
            // leader drives cross-host `Route` coordination after Phase 1 `post_request()`, so the
            // member must not prematurely wake `WatchTurnstile` before the leader enters Phase 2.
            Some(registered)
        } else {
            None
        };
        let spawned = spawn_process(
            &spec,
            &self.program,
            self.section.as_ref(),
            None,
            &inherited,
        )?;
        let (mut child, pid) = (spawned.child, spawned.pid);
        let section = self.section.clone();
        let instance = start.instance;
        let reaped = Arc::new((Mutex::new(false), Condvar::new()));
        if let Some(registered) = &registered_turnstile {
            let kill_reaped = Arc::clone(&reaped);
            let kill_section = self.section.clone();
            registered.set_timeout_callback(move || {
                let (lock, _) = &*kill_reaped;
                let done = service::lock(lock);
                if !*done {
                    kill_group(pid, kill_section.as_deref());
                }
            });
        }
        let reaping = Arc::clone(&reaped);
        let reaper = std::thread::Builder::new()
            .name("sanitizer-member-reaper".to_owned())
            .spawn(move || {
                // The member is waited for without being reaped, then reaped under the lock: its
                // process stays a zombie, holding its number, until a kill can no longer race.
                loop {
                    // SAFETY: `waitid` writes only the `siginfo_t` it is given.
                    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
                    // SAFETY: as above; `pid` is this process's child, not reaped yet.
                    let rc = unsafe {
                        libc::waitid(
                            libc::P_PID,
                            pid as libc::id_t,
                            &mut info,
                            libc::WEXITED | libc::WNOWAIT,
                        )
                    };
                    if rc == 0
                        || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR)
                    {
                        break;
                    }
                }
                let status = {
                    let (lock, cv) = &*reaping;
                    let mut reaped = service::lock(lock);
                    let status = child.wait();
                    *reaped = true;
                    cv.notify_all();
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
                // SAFETY: `pid` is this process's unreaped child; wait synchronously to avoid
                // leaving a zombie when the reaper thread could not be spawned.
                while unsafe { libc::waitpid(pid, std::ptr::null_mut(), 0) } < 0
                    && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
                {
                }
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
            turnstile: registered_turnstile,
        });
        Ok(())
    }

    /// Ends the member of sandbox `instance` when the peer holds it: its leader ended.
    ///
    /// Keeps `self.running` held across `end_running` so a concurrent `start` cannot spawn a
    /// second member on the same GPUs or share `ChildSection` before the old member is fully
    /// reaped and its NCCL files are cleaned up, and a concurrent `close` waits for completion.
    pub(crate) fn end(&self, instance: u64) {
        let mut running = service::lock(&self.running);
        if running
            .as_ref()
            .is_some_and(|active| active.instance == instance)
            && let Some(active) = running.take()
        {
            Self::end_running(active, self.section.as_deref(), self.shutdown_timeout());
        }
    }

    /// Ends whatever member the peer holds: the peer engine ends.
    ///
    /// Holds `self.running` across `end_running` so callers (including `Drop`) never return while
    /// an earlier `end` or `start` still tears down a live child.
    pub(crate) fn close(&self) {
        let mut running = service::lock(&self.running);
        if let Some(active) = running.take() {
            Self::end_running(active, self.section.as_deref(), self.shutdown_timeout());
        }
    }

    /// Waits for the member to finish orderly userspace teardown via condvar notification from its
    /// reaper thread, falling back to killing its process group only if `timeout` expires first.
    fn end_running(running: Running, section: Option<&ChildSection>, timeout: Duration) {
        if let Some(turnstile) = &running.turnstile {
            turnstile.revoke();
        }
        let (lock, cv) = &*running.reaped;
        let (reaped, _) = cv
            .wait_timeout_while(service::lock(lock), timeout, |done| !*done)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !*reaped {
            kill_group(running.pid, section);
        }
        drop(reaped);
        let _ = running.reaper.join();
    }
}

impl Drop for SanitizerMember {
    fn drop(&mut self) {
        self.close();
    }
}
