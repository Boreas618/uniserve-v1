//! A peer engine's side of its scheduler node's multi-host sanitizer ([`super::group`]): the
//! in-process member worker thread holding the peer's ranks, started and ended on demand
//! (`DataOperation::StartSanitizerMember`, `DataOperation::EndSanitizerMember`).
//!
//! Runs directly in-process inside the peer `hlse engine` on isolated `SourceScope`,
//! `StreamScope`, `PrivateScope`, and `CancelSignal` contexts with least-priority full-SM
//! `PrimaryContext` streams.

use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use proto::config::EngineArgs;

use crate::process::control::host::{CancelSignal, EpochContext};
use crate::storage::client::{RoomMaker, StorageLaunch};

use super::worker::{self, MemberHandle};
use super::{MemberStart, Role, SanitizerRunConfig};

/// A peer engine's in-process member of its scheduler node's multi-host sanitizer.
pub(crate) struct SanitizerMember {
    /// The peer engine's launch (updated in place on `Tune` and from `MemberStart`), the Storage
    /// Server its ranks map the serving weights from, and the first rank it holds, which orders
    /// the member among the others.
    launch: Mutex<EngineArgs>,
    storage: StorageLaunch,
    first_rank: u32,
    /// Optional epoch [`CancelSignal`] captured at construction so peer shutdown cancels any live
    /// member thread immediately.
    epoch_cancel: Option<Arc<CancelSignal>>,
    running: Mutex<Option<MemberHandle>>,
    /// How the member's storage gets room from the epoch's KV cache: the peer's asks of the
    /// scheduler node over its link (`executor::upstream::RoomAsks`), set once the link serves.
    room: OnceLock<RoomMaker>,
}

impl SanitizerMember {
    /// The member side of a peer engine of `launch` over the Storage Server `storage`, whose
    /// first rank is `first_rank`; it holds no member until the scheduler node starts one.
    pub(crate) fn new(launch: EngineArgs, storage: StorageLaunch, first_rank: u32) -> Self {
        Self {
            launch: Mutex::new(launch),
            storage,
            first_rank,
            epoch_cancel: EpochContext::current().cancel,
            running: Mutex::new(None),
            room: OnceLock::new(),
        }
    }

    /// Has every member this peer starts take the room its storage lacks through `room`: the
    /// peer's asks of the scheduler node, the only engine that releases the epoch's KV
    /// segments. Set once, when the peer's link to the scheduler node serves; a later call
    /// keeps the first.
    pub(crate) fn take_room_through(&self, room: RoomMaker) {
        let _ = self.room.set(room);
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

    /// Builds the in-memory [`SanitizerRunConfig`] for `start`, applying the scheduler node's
    /// authoritative `start.engine_config` so peer members always match the leader's tuned
    /// `chunked_prefill_size` and sanitizer settings.
    pub(super) fn build_spec(&self, start: &MemberStart) -> SanitizerRunConfig {
        let mut launch = {
            let mut held = service::lock(&self.launch);
            held.engine_config = (*start.engine_config).clone();
            held.clone()
        };
        super::merge_loaded_module_keys(&mut launch);
        SanitizerRunConfig {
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
            replay_tokens: start.replay_tokens,
            // A serving epoch's peer member asks the scheduler node for room from the epoch's KV
            // cache; a starting target epoch's succession member (`!start.own_room`) takes none
            // because the scheduler node has not attached its room handler yet and the Storage
            // Server reclaims from the predecessor epoch instead.
            room: start.own_room.then(|| self.room.get().cloned()).flatten(),
            pre_resolved_env: crate::modules::kernels::resolved_environment(),
        }
    }

    /// Starts the in-process member thread of sandbox `start.instance`, cleanly cancelling and
    /// joining any earlier member first.
    pub(crate) fn start(&self, start: &MemberStart) -> Result<()> {
        let mut running = service::lock(&self.running);
        if let Some(mut earlier) = running.take() {
            earlier.shutdown();
        }

        let spec = self.build_spec(start);
        let cancel = match &self.epoch_cancel {
            Some(parent) => parent.child(),
            None => Arc::new(CancelSignal::default()),
        };
        let handle = worker::spawn_in_process_member(spec, start.instance, cancel)?;
        *running = Some(handle);
        tracing::info!(
            instance = start.instance,
            leader = start.link,
            "started in-process sanitizer member on this host"
        );
        Ok(())
    }

    /// Ends the member of sandbox `instance` when the peer holds it.
    pub(crate) fn end(&self, instance: u64) {
        let mut running = service::lock(&self.running);
        if running
            .as_ref()
            .is_some_and(|active| active.instance() == instance)
            && let Some(mut active) = running.take()
        {
            active.shutdown();
        }
    }

    /// Cancels whatever member the peer holds without waiting for its thread, when the peer
    /// engine ends on a sticky device fault: the member's thread may then wait for a device
    /// kernel that never completes, so [`Self::close`] could join it without end. The member
    /// stays held, and the caller keeps this holder undropped for the rest of the process.
    pub(crate) fn abandon(&self) {
        // Whoever holds the lock is ending the member already, and cancelled it first.
        let running = match self.running.try_lock() {
            Ok(running) => running,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        if let Some(active) = running.as_ref() {
            active.cancel();
        }
    }

    /// Ends whatever member the peer holds when the peer engine closes.
    pub(crate) fn close(&self) {
        let mut running = service::lock(&self.running);
        if let Some(mut active) = running.take() {
            active.shutdown();
        }
    }
}

impl Drop for SanitizerMember {
    fn drop(&mut self) {
        self.close();
    }
}
