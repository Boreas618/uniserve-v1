//! Generation-update, storage-growth/reclaim, and sanitizer state machines owned by
//! [`EpochLoop`](crate::process::control::EpochLoop).

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use proto::request::wire;

use super::{Prepared, Shaped, generation, operations};
use crate::batch::Numerics;
use crate::process::control::lifecycle::Update;
use crate::process::control::reports;
use crate::process::sanitizer;
use crate::storage::client::StorageLaunch;

/// Generation-update and host-program hot-swap state tracked on the control thread.
pub(in crate::process) struct GenerationState {
    pub(in crate::process) update: Update,
    /// The daemon's update number for the in-flight generation update (`proto::UPDATE_TAGS`).
    pub(in crate::process) updating: u64,
    /// The executing generation number.
    pub(in crate::process) generation: u64,
    /// Highest generation number prepared or executed so no number names two generations.
    pub(in crate::process) numbered: u64,
    /// Generation kept for rollback during an active trial.
    pub(in crate::process) kept: Option<u64>,
    /// Staged preparation ready to switch to.
    pub(in crate::process) prepared: Option<Prepared>,
    /// Next `Prepare` that arrived while a commit was still releasing the kept generation.
    pub(in crate::process) waiting_prepare: Option<proto::process::Prepare>,
    /// Graph options for the executing generation.
    pub(in crate::process) options: proto::config::GraphOptions,
    /// Graph options and bounds kept for rollback during a shaped trial.
    pub(in crate::process) kept_options: Option<Shaped>,
    /// Numerics kept for rollback during a trial.
    pub(in crate::process) kept_numerics: Option<Numerics>,
    /// Kernel sources of the trial generation, installed into the slot scope on commit.
    pub(in crate::process) trial_sources: Option<Arc<ops::compute::Sources>>,
    /// Background bucket switcher running during a trial.
    pub(in crate::process) switching: Option<generation::Switching>,
    /// Replaced host program kept warm beside serving for an immediate undo swap.
    pub(in crate::process) kept_program: Option<Box<reports::ProgramReady>>,
    /// Monotonic counter of program swaps and generation starts invalidating stale kept programs.
    pub(in crate::process) changes: u64,
}

impl GenerationState {
    /// Initializes generation state at [`hlse_core::updater::FIRST_GENERATION`] with nothing
    /// prepared or kept.
    pub(in crate::process) fn initial(options: proto::config::GraphOptions) -> Self {
        Self {
            update: Update::Steady,
            updating: 0,
            generation: hlse_core::updater::FIRST_GENERATION,
            numbered: hlse_core::updater::FIRST_GENERATION,
            kept: None,
            prepared: None,
            waiting_prepare: None,
            options,
            kept_options: None,
            kept_numerics: None,
            trial_sources: None,
            switching: None,
            kept_program: None,
            changes: 0,
        }
    }

    /// Signals any active trial bucket switcher to stop before workers close.
    pub(in crate::process) fn stop_switching(&self) {
        if let Some(switching) = self.switching.as_ref() {
            switching.stop();
        }
    }

    /// Joins any active trial bucket switcher after workers have stopped.
    pub(in crate::process) fn finish_switching(&mut self) {
        if let Some(switching) = self.switching.take() {
            let _ = switching.finish();
        }
    }
}

/// Single control-thread state machine coordinating all KV region growth triggers
/// (`Command::Grow`, `Promote { grow }`, `Event::LiftReclaim`, and `ResizeCache { Grow }`),
/// preventing concurrent grow chains from interleaving across `Lane::Serial`.
pub(in crate::process) struct Growth {
    /// Deferred grow requested while the engine was starting, parked, draining, updating, or
    /// actively reclaiming.
    pub(in crate::process) pending: bool,
    /// Whether an incremental grow-round chain is currently running on `Lane::Serial`.
    pub(in crate::process) in_flight: bool,
    /// Shared retrigger flag observed by the active grow-round chain.
    pub(in crate::process) retrigger: Arc<AtomicBool>,
    /// Admin `ResizeCache { Grow }` callers (`(front, id)`) waiting on the active grow chain.
    pub(in crate::process) waiters: Vec<(usize, u64)>,
    /// Admin `ResizeCache { Grow }` callers queued for a retriggered follow-up pass.
    pub(in crate::process) next_waiters: Vec<(usize, u64)>,
}

impl Growth {
    pub(in crate::process) fn new() -> Self {
        Self {
            pending: false,
            in_flight: false,
            retrigger: Arc::new(AtomicBool::new(false)),
            waiters: Vec::new(),
            next_waiters: Vec::new(),
        }
    }

    /// Drains all admin waiters awaiting the current and queued grow passes.
    pub(in crate::process) fn take_all_waiters(&mut self) -> Vec<(usize, u64)> {
        let mut all = std::mem::take(&mut self.waiters);
        all.extend(std::mem::take(&mut self.next_waiters));
        all
    }
}

/// Storage growth, epoch promotion/parking readiness, expert allocation room, and GPU reclaim
/// watcher state owned by the control thread.
pub(in crate::process) struct EpochStorage {
    /// Storage Server launch info used by ranks and the colocated sanitizer.
    pub(in crate::process) launch: Option<StorageLaunch>,
    /// Single KV region growth state machine coordinating all growth triggers.
    pub(in crate::process) growth: Growth,
    /// Predecessor epoch whose retirement triggers `Message::Relist` on schedulers.
    pub(in crate::process) relist_predecessor: Option<u64>,
    /// Timestamp when the last promotion opened admission, cleared once opening completes.
    pub(in crate::process) promoted: Option<Instant>,
    /// Whether the first promotion can use the preparation performed before parking.
    pub(in crate::process) readied: bool,
    /// The sources this target held when it parked, retained through its serving announcement.
    pub(in crate::process) precopy: Option<proto::request::wire::Precopy>,
    /// Per-GPU bytes reported by `PrepareExperts`, shrunk from the KV tail before `StartExperts`.
    pub(in crate::process) prepared_experts: BTreeMap<[u8; 16], u64>,
    /// Background watcher consuming `Event::Reclaim` / `Event::LiftReclaim` / `Event::LocalCopy`.
    pub(in crate::process) reclaim_watch: Option<operations::reclaim::ReclaimWatch>,
    /// Active GPU reclaim coordination state.
    pub(in crate::process) switch_host: Arc<Mutex<operations::reclaim::ReclaimState>>,
    /// Monotonic generation incremented on every accepted `EpochLoop::drain` and every immediate
    /// `EpochLoop::open_admission` (which cancels an in-flight drain), tagging detached drain
    /// completion callbacks (`idle_replies` and `replies`) so a late callback from a cancelled or
    /// rolled-back earlier drain can never release active step pages or park a subsequent drain.
    pub(in crate::process) drain_gen: u64,
    /// Monotonic generation incremented on every `EpochLoop::open_admission` and every
    /// `EpochLoop::drain`, tagging `opened()` callbacks so a `Drain` overtaking an in-flight
    /// `Promote` drops the stale `opened()` transition.
    pub(in crate::process) promote_gen: u64,
    /// Whether an `open_admission` job is currently in flight on `Lane::Serial`.
    pub(in crate::process) promoting: bool,
}

impl EpochStorage {
    pub(in crate::process) fn new() -> Self {
        Self {
            launch: None,
            growth: Growth::new(),
            relist_predecessor: None,
            promoted: None,
            readied: false,
            precopy: None,
            prepared_experts: BTreeMap::new(),
            reclaim_watch: None,
            switch_host: Arc::new(Mutex::new(operations::reclaim::ReclaimState::default())),
            drain_gen: 0,
            promote_gen: 0,
            promoting: false,
        }
    }

    /// Stops the head reclaim watcher cleanly before closing the engine's Storage Server session.
    pub(in crate::process) fn stop_reclaim_watch(&mut self) {
        drop(self.reclaim_watch.take());
    }

    /// Records per-GPU bytes reported by `PrepareExperts` for upcoming KV tail shrinking.
    pub(in crate::process) fn record_prepared_experts(&mut self, allocs: &wire::ExpertAllocations) {
        let mut devices: BTreeMap<[u8; 16], u64> = BTreeMap::new();
        for rank in &allocs.ranks {
            if let Ok(gpu) = <[u8; 16]>::try_from(rank.gpu.as_slice()) {
                let entry = devices.entry(gpu).or_default();
                *entry = entry.saturating_add(rank.bytes);
            }
        }
        self.prepared_experts = devices;
    }
}

/// Colocated sanitizer handle and uncompared cross-epoch succession notes owned by the control
/// thread.
#[derive(Default)]
pub(in crate::process) struct SanitizerState {
    pub(in crate::process) handle: Option<Arc<sanitizer::Sanitizer>>,
    /// Reasons an epoch update's target could not be compared with its predecessor.
    pub(in crate::process) succession_uncompared: Vec<String>,
    /// The rows (real requests) the sanitizer calibrated the bounds it admitted an
    /// epoch update's target under on, which its `Parked` report states; `None` when it
    /// calibrated none.
    pub(in crate::process) succession_calibration_rows: Option<u64>,
}

impl SanitizerState {
    /// Explicitly closes and reaps any running sanitizer child process.
    pub(in crate::process) fn close(&mut self) {
        if let Some(sanitizer) = self.handle.take() {
            sanitizer.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Growth;

    #[test]
    fn growth_take_all_waiters_drains_active_then_queued_waiters_once() {
        let mut growth = Growth::new();
        growth.waiters.push((0, 10));
        growth.waiters.push((1, 11));
        growth.next_waiters.push((0, 12));

        assert_eq!(growth.take_all_waiters(), [(0, 10), (1, 11), (0, 12)]);
        assert!(growth.waiters.is_empty());
        assert!(growth.next_waiters.is_empty());
        assert!(growth.take_all_waiters().is_empty());
    }
}
