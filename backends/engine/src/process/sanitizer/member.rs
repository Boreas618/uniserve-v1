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

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use proto::config::EngineArgs;
use service::shm::ChildSection;

use crate::storage::client::StorageLaunch;

use super::{ChildRegistration, ChildState, MemberStart, Role, SanitizerSpec, spawn_child};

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
    running: Mutex<Option<ChildState>>,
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
        }
    }

    /// Starts the member of sandbox `start.instance`, after ending the member the peer held.
    ///
    /// # Errors
    ///
    /// A member that does not spawn, or whose reaper does not start (the member is then killed).
    pub(crate) fn start(&self, start: &MemberStart) -> Result<()> {
        let mut running = service::lock(&self.running);
        if let Some(mut earlier) = running.take() {
            earlier.orderly_shutdown(self.shutdown_timeout());
        }

        let spec = self.build_spec(start);
        let turnstiles = self
            .turnstiles
            .clone()
            .or_else(crate::process::control::host::current_turnstile_hub);
        let child = spawn_child(
            &spec,
            &self.program,
            self.section.as_ref(),
            turnstiles.as_ref(),
            ChildRegistration::Member {
                instance: start.instance,
                leader_link: &start.link,
            },
        )?;
        *running = Some(child);
        Ok(())
    }

    /// Ends the member of sandbox `instance` when the peer holds it: its leader ended.
    ///
    /// Keeps `self.running` held across teardown so a concurrent `start` cannot spawn a second
    /// member on the same GPUs or share `ChildSection` before the old member is fully reaped and
    /// its NCCL files are cleaned up, and a concurrent `close` waits for completion.
    pub(crate) fn end(&self, instance: u64) {
        let mut running = service::lock(&self.running);
        if running
            .as_ref()
            .is_some_and(|active| active.member_instance() == Some(instance))
            && let Some(mut active) = running.take()
        {
            active.orderly_shutdown(self.shutdown_timeout());
        }
    }

    /// Ends whatever member the peer holds: the peer engine ends.
    ///
    /// Holds `self.running` across teardown so callers (including `Drop`) never return while an
    /// earlier `end` or `start` still tears down a live child.
    pub(crate) fn close(&self) {
        let mut running = service::lock(&self.running);
        if let Some(mut active) = running.take() {
            active.orderly_shutdown(self.shutdown_timeout());
        }
    }
}

impl Drop for SanitizerMember {
    fn drop(&mut self) {
        self.close();
    }
}
