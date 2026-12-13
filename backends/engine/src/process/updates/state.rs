//! Physical payload holders, worker handles, and admin reply queues owned by
//! [`EpochLoop`](crate::process::control::EpochLoop).
//!
//! All protocol control state (lifecycle, update transitions, generation numbering, deferred
//! prepare gating, promotion/drain generation tracking, KV growth coordination, predecessor relist
//! tracking, and prepared-expert byte accounting) lives exclusively inside
//! [`hlse_core::epoch::EpochControl`].

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use proto::request::wire;

use super::{Prepared, Shaped, generation, operations};
use crate::batch::Numerics;
use crate::process::control::reports;
use crate::process::sanitizer;
use crate::storage::client::StorageLaunch;

/// Physical generation-update and host-program payloads retained on the control thread.
///
/// Protocol state (`update`, `generation`, `numbered`, `updating`, `kept`, `waiting_prepare`,
/// `changes`) is owned by [`hlse_core::epoch::EpochControl`].
pub(in crate::process) struct GenerationState {
    /// Staged preparation ready to switch to.
    pub(in crate::process) prepared: Option<Prepared>,
    /// Wire payload for a `Prepare` deferred behind an active commit; written, dropped, and taken
    /// strictly in response to [`hlse_core::epoch::EpochOutput`] directives.
    pub(in crate::process) waiting_prepare_payload: Option<proto::process::Prepare>,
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
}

impl GenerationState {
    /// Initializes physical generation payloads with nothing staged or kept.
    pub(in crate::process) fn initial(options: proto::config::GraphOptions) -> Self {
        Self {
            prepared: None,
            waiting_prepare_payload: None,
            options,
            kept_options: None,
            kept_numerics: None,
            trial_sources: None,
            switching: None,
            kept_program: None,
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

/// Cross-thread retrigger signal and admin `ResizeCache { Grow }` reply waiters for the active
/// incremental grow chain; growth state (`pending`, `in_flight`, `retrigger`) is owned by
/// [`hlse_core::epoch::EpochControl`].
pub(in crate::process) struct Growth {
    /// Non-zero retrigger token mirrored from `EpochOutput::RetriggerGrow` for the active grow
    /// worker on `Lane::Serial`.
    pub(in crate::process) retrigger_signal: Arc<AtomicU64>,
    /// Admin `ResizeCache { Grow }` callers (`(front, id)`) waiting on the active grow chain.
    pub(in crate::process) waiters: Vec<(usize, u64)>,
    /// Admin `ResizeCache { Grow }` callers queued for a retriggered follow-up pass.
    pub(in crate::process) next_waiters: Vec<(usize, u64)>,
}

impl Growth {
    pub(in crate::process) fn new() -> Self {
        Self {
            retrigger_signal: Arc::new(AtomicU64::new(0)),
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

/// Physical storage handles, watcher threads, and telemetry timestamps owned by the control
/// thread.
///
/// Protocol state (`relist_predecessor`, `readied`, `prepared_experts`, `drain_gen`,
/// `promote_gen`, `promoting`) is owned by [`hlse_core::epoch::EpochControl`].
pub(in crate::process) struct EpochStorage {
    /// Storage Server launch info used by ranks and the colocated sanitizer.
    pub(in crate::process) launch: Option<StorageLaunch>,
    /// Cross-thread grow signal and admin reply waiters.
    pub(in crate::process) growth: Growth,
    /// Timestamp when the last promotion opened admission, cleared once opening completes.
    pub(in crate::process) promoted: Option<Instant>,
    /// The sources this target held when it parked, retained through its serving announcement.
    pub(in crate::process) precopy: Option<proto::request::wire::Precopy>,
    /// Background watcher consuming `Event::Reclaim` / `Event::LiftReclaim` / `Event::LocalCopy`.
    pub(in crate::process) reclaim_watch: Option<operations::reclaim::ReclaimWatch>,
    /// Active GPU reclaim coordination state.
    pub(in crate::process) switch_host: Arc<Mutex<operations::reclaim::ReclaimState>>,
    /// The release plans this epoch stated while it leaves its deployment in an update.
    pub(in crate::process) plans: Arc<Mutex<operations::handover::Plans>>,
}

impl EpochStorage {
    pub(in crate::process) fn new() -> Self {
        Self {
            launch: None,
            growth: Growth::new(),
            promoted: None,
            precopy: None,
            reclaim_watch: None,
            switch_host: Arc::new(Mutex::new(operations::reclaim::ReclaimState::default())),
            plans: Arc::new(Mutex::new(operations::handover::Plans::default())),
        }
    }

    /// Stops the head reclaim watcher cleanly before closing the engine's Storage Server session.
    pub(in crate::process) fn stop_reclaim_watch(&mut self) {
        drop(self.reclaim_watch.take());
    }
}

/// Parses wire `ExpertAllocations` into `(gpu_uuid, bytes)` entries for
/// [`hlse_core::epoch::EpochInput::RecordPreparedExperts`].
pub(in crate::process) fn parse_prepared_experts(
    allocs: &wire::ExpertAllocations,
) -> Vec<([u8; 16], u64)> {
    allocs
        .ranks
        .iter()
        .filter_map(|rank| {
            let gpu = <[u8; 16]>::try_from(rank.gpu.as_slice()).ok()?;
            Some((gpu, rank.bytes))
        })
        .collect()
}

/// Colocated sanitizer handle and uncompared cross-epoch succession notes owned by the control
/// thread.
#[derive(Default)]
pub(in crate::process) struct SanitizerState {
    pub(in crate::process) handle: Option<Arc<sanitizer::Sanitizer>>,
    /// Reasons an epoch update's target could not be compared with its predecessor.
    pub(in crate::process) succession_uncompared: Vec<String>,
    /// The sample the sanitizer calibrated the bounds it admitted an epoch update's target under
    /// on, which its `Parked` report states; `None` when it calibrated none.
    pub(in crate::process) succession_calibration: Option<super::CalibrationSample>,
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
