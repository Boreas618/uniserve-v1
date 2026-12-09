//! Generation-update, storage-growth/reclaim, and sanitizer state machines owned by
//! [`MainProcess`](crate::process::control::MainProcess).

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use proto::request::wire;

use super::{Prepared, Shaped, epoch, generation, operations};
use crate::batch::Numerics;
use crate::process::control::lifecycle::Update;
use crate::process::control::reports;
use crate::process::sanitizer;
use crate::process::topology::ranks;
use crate::process::topology::start::Engine;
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
    /// Initializes generation state at [`ranks::FIRST_GENERATION`] with nothing prepared or kept.
    pub(in crate::process) fn initial(options: proto::config::GraphOptions) -> Self {
        Self {
            update: Update::Steady,
            updating: 0,
            generation: ranks::FIRST_GENERATION,
            numbered: ranks::FIRST_GENERATION,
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

/// Storage growth, epoch promotion/parking readiness, expert allocation room, GPU reclaim watcher,
/// and temporary switch-time host DRAM state owned by the control thread.
pub(in crate::process) struct EpochStorage {
    /// Storage Server launch info used by ranks and the colocated sanitizer.
    pub(in crate::process) launch: Option<StorageLaunch>,
    /// Deferred grow requested while the engine was starting, parked, or draining.
    pub(in crate::process) grow: bool,
    /// Whether an incremental `GrowRoundJob` chain is currently running on `Lane::Serial`.
    pub(in crate::process) grow_in_flight: bool,
    /// Shared retrigger flag observed by the active `GrowRoundJob` chain.
    pub(in crate::process) grow_retrigger: Arc<AtomicBool>,
    /// Last idle-gate value pushed to workers' background cold-capture threads.
    pub(in crate::process) cold_capture_allowed: Option<bool>,
    /// Predecessor epoch whose retirement triggers `Message::Relist` on schedulers.
    pub(in crate::process) relist_predecessor: Arc<Mutex<Option<u64>>>,
    /// Timestamp when the last promotion opened admission, cleared once opening completes.
    pub(in crate::process) promoted: Option<Instant>,
    /// Pre-computed opening state from `epoch::ready_promotion` while parked.
    pub(in crate::process) readied: Option<epoch::Opening>,
    /// Per-GPU bytes reported by `PrepareExperts`, shrunk from the KV tail before `StartExperts`.
    pub(in crate::process) prepared_experts: BTreeMap<[u8; 16], u64>,
    /// Background watcher consuming `Event::Reclaim` / `Event::LiftReclaim` / `Event::LocalCopy`.
    pub(in crate::process) reclaim_watch: Option<operations::reclaim::ReclaimWatch>,
    /// Active GPU reclaim pressure and temporary switch-time host regions (`host_tier = false`).
    pub(in crate::process) switch_host: Arc<Mutex<operations::reclaim::SwitchHostState>>,
}

impl EpochStorage {
    pub(in crate::process) fn new() -> Self {
        Self {
            launch: None,
            grow: false,
            grow_in_flight: false,
            grow_retrigger: Arc::new(AtomicBool::new(false)),
            cold_capture_allowed: None,
            relist_predecessor: Arc::new(Mutex::new(None)),
            promoted: None,
            readied: None,
            prepared_experts: BTreeMap::new(),
            reclaim_watch: None,
            switch_host: Arc::new(Mutex::new(operations::reclaim::SwitchHostState::default())),
        }
    }

    /// Stops the head reclaim watcher cleanly before closing the engine's Storage Server session.
    pub(in crate::process) fn stop_reclaim_watch(&mut self) {
        drop(self.reclaim_watch.take());
    }

    /// Detaches temporary switch-time host regions during non-sticky shutdown (skipped on sticky
    /// faults where workers or schedulers may be wedged).
    pub(in crate::process) fn detach_switch_host_orderly(&self, engine: &Engine) {
        if let Some(head) = engine.execution.head.as_ref() {
            let _ = operations::reclaim::detach_switch_host(
                &engine.inboxes(),
                head,
                &engine.execution.binding,
                &self.switch_host,
                true,
            );
        }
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
}

impl SanitizerState {
    /// Explicitly closes and reaps any running sanitizer child process.
    pub(in crate::process) fn close(&mut self) {
        if let Some(sanitizer) = self.handle.take() {
            sanitizer.close();
        }
    }

    /// Pushes updated sanitizer pacing/threshold settings from a live `Tune` snapshot.
    pub(in crate::process) fn apply_settings(&self, config: proto::config::SanitizerConfig) {
        if let Some(sanitizer) = &self.handle {
            sanitizer.set_settings(sanitizer::SanitizerSettings::from_config(config));
        }
    }

    /// Feeds observed decode step latency from periodic scheduler stats into sanitizer pacing.
    pub(in crate::process) fn record_serving_step(&self, duration: Duration) {
        if let Some(sanitizer) = &self.handle {
            sanitizer.record_serving_step(duration);
        }
    }
}
