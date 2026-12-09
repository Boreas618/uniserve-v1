//! Colocated GPU/driver pacing policy and staggered module-load serialization for the sanitizer
//! worker process.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use platform::DeviceId;

use super::super::progress::IntraStepPace;

/// Closed-loop duty-cycle multiplier (`8 * dt` yield => `<= 11.1%` sanitizer GPU/driver duty
/// cycle, keeping `>= 88.9%` hardware time unobstructed for the live serving engine).
pub(in crate::process::sanitizer) const COLOCATED_DUTY_MULTIPLIER: u32 = 8;

/// Baseline host yield inserted between colocated sanitizer replay steps even before
/// `SanitizerPacer` escalates, giving the live serving engine unobstructed GPU decode windows.
pub(in crate::process::sanitizer) const COLOCATED_INTER_STEP_PAUSE: Duration =
    Duration::from_millis(15);

/// Minimum operator launches between intra-step stream drains when a multi-GPU collective boundary
/// is reached (`1` => drain at every collective boundary / ~1-layer granularity so slow candidate
/// kernels such as unfused `chunked-rms-norm` never monopolize the GPU).
pub(in crate::process::sanitizer) const COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES: u32 = 1;

/// Hard ceiling on operator launches between intra-step stream drains (`8` launches, covering TP1
/// and non-collective forwards at ~1-layer granularity).
pub(in crate::process::sanitizer) const COLOCATED_INTRA_STEP_LAUNCH_STRIDE: u32 = 8;

/// Lower bound on the closed-loop intra-step yield sleep (`(8 * dt).clamp(min, max)`).
pub(in crate::process::sanitizer) const COLOCATED_INTRA_STEP_MIN_YIELD: Duration =
    Duration::from_millis(8);

/// Upper bound on the closed-loop intra-step yield sleep (`(8 * dt).clamp(min, max)`) so bounded
/// replay suites stay well within `sanitizer_config.timeout`.
pub(in crate::process::sanitizer) const COLOCATED_INTRA_STEP_MAX_YIELD: Duration =
    Duration::from_millis(200);

/// Upper bound on escalated minimum intra-step yield under `SanitizerPacer`.
pub(in crate::process::sanitizer) const COLOCATED_INTRA_STEP_ESCALATED_MIN_CAP: Duration =
    Duration::from_millis(32);

/// Settles sanitizer NVML storage accounting once every N staggered GPU module loads (outside
/// [`StaggeredModulePacer`]'s timing window) instead of running two NVML ioctls per module load.
pub(super) const SANITIZER_MODULE_SETTLE_STRIDE: usize = 24;

/// Resolves the effective inter-step yield pause for a colocated sanitizer run, preserving a
/// non-zero baseline while stacking any `SanitizerPacer` escalation on top.
pub(in crate::process::sanitizer) fn effective_inter_step_pause(extra: Duration) -> Duration {
    COLOCATED_INTER_STEP_PAUSE.max(extra)
}

/// Resolves the intra-step GPU pacing applied by [`super::super::progress::Watch`] during
/// colocated eager replay.
///
/// - On a single host (`multi_host == false`), `RankBarrier` aligns every rank in the collective
///   group before and after each yield, so closed-loop `(8 * dt).clamp(min_yield, 200ms)` reflects
///   pure local GPU work with `<= 11.1%` sanitizer duty cycle.
/// - Across multiple hosts (`multi_host == true`, `world_size > local_ranks`), `RankBarrier` only
///   aligns local ranks per host; feeding cross-host NCCL/MNNVL wait time into `8 * dt` creates a
///   positive-feedback anti-phase ping-pong that locks both hosts at `200ms` per collective
///   (`~90 * 200ms = 18s/step`). Instead, every host sleeps the exact same deterministic
///   `min_yield` (`8ms`, escalating up to `32ms` under `SanitizerPacer`) right after each
///   globally-synchronized collective completes, preserving the live serving breathing window with
///   zero cross-host feedback amplification.
pub(super) fn effective_intra_step_pace_for(extra: Duration, multi_host: bool) -> IntraStepPace {
    let min_yield = COLOCATED_INTRA_STEP_MIN_YIELD
        .saturating_add(extra / 8)
        .min(COLOCATED_INTRA_STEP_ESCALATED_MIN_CAP);
    if multi_host {
        IntraStepPace {
            collective_min_launches: COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES,
            launch_stride: COLOCATED_INTRA_STEP_LAUNCH_STRIDE,
            duty_multiplier: 0,
            min_yield,
            max_yield: min_yield,
        }
    } else {
        IntraStepPace {
            collective_min_launches: COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES,
            launch_stride: COLOCATED_INTRA_STEP_LAUNCH_STRIDE,
            duty_multiplier: COLOCATED_DUTY_MULTIPLIER,
            min_yield,
            max_yield: COLOCATED_INTRA_STEP_MAX_YIELD,
        }
    }
}

/// Resolves the closed-loop single-host intra-step GPU pacing applied by
/// [`super::super::progress::Watch`] during colocated eager replay: sleeps
/// `(8 * dt).clamp(min_yield, 200ms)` after draining each bounded 1-layer chunk on the rank's
/// least-priority stream.
pub(in crate::process::sanitizer) fn effective_intra_step_pace(extra: Duration) -> IntraStepPace {
    effective_intra_step_pace_for(extra, false)
}

/// Process-local staggered module-load gate for the independent sanitizer child process.
///
/// Serializes per-module GPU loads (`cuModuleLoadData` / native library binds) across all local
/// sanitizer ranks and enforces a closed-loop cooldown outside all locks (`(dt * factor)` clamped
/// to `[min_yield, max_yield]`) so loading 70–140 modules across 4 GPUs never saturates the
/// NVIDIA RM driver lock beside the live serving engine.
pub(super) struct StaggeredModulePacer {
    gate: Mutex<()>,
    next_allowed: Mutex<Option<Instant>>,
    factor: u32,
    min_yield: Duration,
    max_yield: Duration,
}

impl StaggeredModulePacer {
    pub(super) const fn new(factor: u32, min_yield: Duration, max_yield: Duration) -> Self {
        Self {
            gate: Mutex::new(()),
            next_allowed: Mutex::new(None),
            factor,
            min_yield,
            max_yield,
        }
    }

    fn cooldown_for(&self, elapsed: Duration) -> Duration {
        elapsed
            .saturating_mul(self.factor)
            .clamp(self.min_yield, self.max_yield)
    }

    pub(super) fn run<T>(&self, op: impl FnOnce() -> T) -> T {
        loop {
            let wait = service::lock(&self.next_allowed)
                .and_then(|deadline| deadline.checked_duration_since(Instant::now()));
            if let Some(remaining) = wait {
                std::thread::sleep(remaining);
                continue;
            }
            let gate = service::lock(&self.gate);
            let wait = service::lock(&self.next_allowed)
                .and_then(|deadline| deadline.checked_duration_since(Instant::now()));
            if let Some(remaining) = wait {
                drop(gate);
                std::thread::sleep(remaining);
                continue;
            }
            let began = Instant::now();
            let result = op();
            let cooldown = self.cooldown_for(began.elapsed());
            if !cooldown.is_zero() {
                *service::lock(&self.next_allowed) = Some(Instant::now() + cooldown);
            }
            drop(gate);
            return result;
        }
    }
}

pub(super) fn sanitizer_module_pacer() -> &'static StaggeredModulePacer {
    static PACER: OnceLock<StaggeredModulePacer> = OnceLock::new();
    PACER.get_or_init(|| {
        StaggeredModulePacer::new(4, Duration::from_millis(2), Duration::from_millis(20))
    })
}

/// Runs a per-device initialization closure one device at a time with closed-loop pacing between
/// consecutive devices so multi-GPU sanitizer cold startup does not hammer driver locks in
/// parallel across all colocated devices.
pub(super) fn staggered_device_init<T, E>(
    devices: &[DeviceId],
    pace: IntraStepPace,
    mut init: impl FnMut(DeviceId) -> std::result::Result<T, E>,
) -> Vec<(DeviceId, std::result::Result<T, E>)> {
    let mut results = Vec::with_capacity(devices.len());
    for (idx, &device) in devices.iter().enumerate() {
        let began = Instant::now();
        let outcome = init(device);
        results.push((device, outcome));
        if idx + 1 < devices.len() {
            let delay = pace.yield_for(began.elapsed());
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
    }
    results
}

/// Builds a deterministic round-robin `(rank_index, key)` schedule from per-rank module key sets.
///
/// Iterating key-major, rank-minor interleaves consecutive GPU loads across distinct devices so
/// each individual GPU gets `N×` cooldown between `cuModuleLoadData` calls when `N` local ranks
/// share keys, while still handling asymmetric per-rank key sets (e.g. pipeline or block splits).
pub(super) fn staggered_load_schedule<K: Ord + Clone>(
    per_rank_keys: &[BTreeSet<K>],
) -> Vec<(usize, K)> {
    let mut union = BTreeSet::new();
    for keys in per_rank_keys {
        union.extend(keys.iter().cloned());
    }
    let total: usize = per_rank_keys.iter().map(BTreeSet::len).sum();
    let mut schedule = Vec::with_capacity(total);
    for key in union {
        for (rank_idx, keys) in per_rank_keys.iter().enumerate() {
            if keys.contains(&key) {
                schedule.push((rank_idx, key.clone()));
            }
        }
    }
    schedule
}
