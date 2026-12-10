//! Pure observability for Layer 1 CUDA driver FFI calls and `driver_gate` wait attribution.
//!
//! Kept outside [`crate::driver_gate`] so diagnostic thresholds and callbacks never tangle with
//! synchronization state machines. Below threshold (or when no sink is registered), fast paths
//! perform zero heap allocation and acquire no locks.

use std::panic::Location;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Callback invoked when a Layer 1 CUDA driver FFI call or `driver_gate` contention wait
/// exceeds its configured slow threshold.
///
/// - `op`: static CUDA symbol or gate operation name (e.g. `"cuGraphInstantiateWithFlags"`,
///   `"collective_submit"`).
/// - `wall_us`: elapsed wall time in microseconds.
/// - `holder`: empty for standalone CUDA FFI calls; `"tag@file:line (held Xus)"` for
///   `driver_gate` waits.
/// - `caller`: `#[track_caller]` source location of the slow call or waiting thread.
pub type SlowOpSink = fn(op: &'static str, wall_us: u64, holder: &str, caller: &Location<'static>);

/// Configurable latency thresholds governing [`SlowOpSink`] reporting.
///
/// A zero threshold disables reporting for that category unless overridden explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlowOpThresholds {
    /// Threshold for non-blocking Layer 1 CUDA driver FFI calls (`cuMem*`, `cuGraph*`,
    /// `cuLibrary*`, etc.).
    pub cuda_call: Duration,
    /// Threshold for blocking GPU-completion synchronizations (`cuEventSynchronize`,
    /// `cuStreamSynchronize`).
    pub cuda_sync: Duration,
    /// Threshold for `driver_gate` contention waits.
    pub gate_wait: Duration,
}

impl Default for SlowOpThresholds {
    fn default() -> Self {
        Self {
            cuda_call: Duration::from_millis(5),
            cuda_sync: Duration::from_millis(250),
            gate_wait: Duration::from_micros(500),
        }
    }
}

static SLOW_OP_SINK: OnceLock<SlowOpSink> = OnceLock::new();
static SLOW_OP_THRESHOLDS: OnceLock<SlowOpThresholds> = OnceLock::new();

/// Registers the process-wide callback for slow Layer 1 CUDA FFI calls and `driver_gate` waits.
///
/// When unregistered, slow-op checks are a no-op with zero clock overhead.
pub fn set_slow_op_sink(sink: SlowOpSink) {
    let _ = SLOW_OP_SINK.set(sink);
}

/// Installs explicit process-wide [`SlowOpThresholds`] before the first slow-op check.
pub fn set_slow_op_thresholds(thresholds: SlowOpThresholds) {
    let _ = SLOW_OP_THRESHOLDS.set(thresholds);
}

fn env_micros(var: &str, fallback: Duration) -> Duration {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_micros)
        .unwrap_or(fallback)
}

#[inline]
pub(crate) fn thresholds() -> SlowOpThresholds {
    *SLOW_OP_THRESHOLDS.get_or_init(|| {
        let base = SlowOpThresholds::default();
        SlowOpThresholds {
            cuda_call: env_micros("HLSE_STALL_CUDA_US", base.cuda_call),
            cuda_sync: env_micros("HLSE_STALL_CUDA_SYNC_US", base.cuda_sync),
            gate_wait: env_micros("HLSE_STALL_GATE_WAIT_US", base.gate_wait),
        }
    })
}

#[inline]
pub(crate) fn sink() -> Option<SlowOpSink> {
    SLOW_OP_SINK.get().copied()
}

#[inline]
pub(crate) fn gate_wait_threshold_us() -> u64 {
    u64::try_from(thresholds().gate_wait.as_micros()).unwrap_or(u64::MAX)
}

#[cold]
#[inline(never)]
fn report_slow_cuda_call(
    sink: SlowOpSink,
    op: &'static str,
    wall_us: u64,
    caller: &'static Location<'static>,
) {
    let holder = crate::driver_gate::snapshot_active_driver_holder();
    sink(op, wall_us, &holder, caller);
}

#[inline]
fn timed_call<T>(
    sink: Option<SlowOpSink>,
    op: &'static str,
    threshold_us: u64,
    caller: &'static Location<'static>,
    f: impl FnOnce() -> T,
) -> T {
    let Some(sink) = sink else {
        return f();
    };
    let start = Instant::now();
    let out = f();
    let wall_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
    if wall_us >= threshold_us {
        report_slow_cuda_call(sink, op, wall_us, caller);
    }
    out
}

/// Times one Layer 1 CUDA driver FFI call (`op`) and invokes [`SlowOpSink`] when wall time meets
/// or exceeds [`SlowOpThresholds::cuda_call`]. Zero clock overhead when unregistered.
#[track_caller]
#[inline]
pub(crate) fn cuda_call<T>(op: &'static str, f: impl FnOnce() -> T) -> T {
    let threshold_us = u64::try_from(thresholds().cuda_call.as_micros()).unwrap_or(u64::MAX);
    timed_call(sink(), op, threshold_us, Location::caller(), f)
}

/// Times one blocking GPU-completion synchronization (`cuEventSynchronize`, `cuStreamSynchronize`)
/// against [`SlowOpThresholds::cuda_sync`]. Zero clock overhead when unregistered.
#[track_caller]
#[inline]
pub(crate) fn cuda_sync_call<T>(op: &'static str, f: impl FnOnce() -> T) -> T {
    let threshold_us = u64::try_from(thresholds().cuda_sync.as_micros()).unwrap_or(u64::MAX);
    timed_call(sink(), op, threshold_us, Location::caller(), f)
}
