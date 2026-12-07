//! Where each rank of the sandbox stands, which the sandbox's reader thread answers the engine's
//! `SanitizerRequest::Diagnose` with: the engine asks before it kills a sandbox that sent no frame
//! within a bound, so the kill reports what every rank was computing instead of a bare timeout.
//!
//! Each rank's thread states its phase as it enters one, and the probe step it computes; its
//! [`Watch`], the profiler of the rank's eager forwards, keeps the module the forward is inside
//! and the last call it launched. Eager forwards launch synchronously with the host as far as
//! their collectives go (a collective meets its group on the host first), so a rank whose host
//! thread waits on a peer names the module and the call it waits after.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use platform::Stream;
use serde::{Deserialize, Serialize};

type ProfilerResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Sentinel probe site returned by [`Watch::launch`] when the rank should drain and yield its
/// CUDA stream in [`Watch::launched`] after issuing the operator.
const PACE_SITE: u32 = 1;

/// Intra-step GPU queue pacing configuration for a colocated sanitizer replay step.
///
/// Bounding how many operators (and multi-GPU collectives) are enqueued before draining the
/// rank's least-priority CUDA stream and yielding prevents monolithic eager forward bursts from
/// holding non-MPS GPU contexts continuously runnable and triggering 200 ms gang-scheduling
/// preemption stalls against the live serving engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IntraStepPace {
    /// Minimum operator launches since the last drain before yielding at a collective boundary.
    pub(super) collective_min_launches: u32,
    /// Hard ceiling on operator launches since the last drain (covers TP1 / non-collective paths).
    pub(super) launch_stride: u32,
    /// Host yield sleep after `stream.synchronize()` drains the bounded sanitizer burst.
    pub(super) yield_pause: Duration,
}

impl IntraStepPace {
    /// Returns whether `operator` is a multi-GPU collective whose completion naturally aligns
    /// parallel TP ranks on the device without a host barrier.
    pub(super) fn is_collective_operator(operator: &str) -> bool {
        operator.contains("all_reduce")
            || operator.contains("all_gather")
            || operator.contains("reduce_scatter")
            || operator.contains("all_to_all")
    }
}

/// RAII guard that enables intra-step GPU pacing on a [`Watch`] for the duration of one replay
/// suite and clears it automatically on normal return or unwind.
pub(super) struct PaceGuard<'a> {
    watch: &'a Watch,
}

impl Drop for PaceGuard<'_> {
    fn drop(&mut self) {
        let mut state = service::lock(&self.watch.state);
        state.pace = None;
        state.launches_since_pace = 0;
    }
}

/// Every rank's [`Watch`] of this process, in rank order.
#[derive(Default)]
pub(super) struct Progress {
    watches: Mutex<Vec<Arc<Watch>>>,
}

impl Progress {
    /// The watch of the sandbox's rank `rank`, by its number in the deployment: a sandbox across
    /// hosts reports every process's ranks under their own numbers.
    pub(super) fn watch(&self, rank: usize) -> Arc<Watch> {
        let mut watches = service::lock(&self.watches);
        let watch = Arc::new(Watch {
            rank,
            state: Mutex::new(State {
                phase: "loaded",
                since: Instant::now(),
                step: None,
                modules: Vec::with_capacity(16),
                depth: 0,
                operator: None,
                pace: None,
                launches_since_pace: 0,
                pace_events: 0,
            }),
        });
        watches.push(Arc::clone(&watch));
        watch
    }

    /// Where every rank stands now.
    pub(super) fn report(&self) -> Vec<Standing> {
        let watches = service::lock(&self.watches).clone();
        watches.iter().map(|watch| watch.standing()).collect()
    }
}

/// Where one rank stands, as the engine logs it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Standing {
    pub(super) rank: usize,
    /// What the rank computes (its phase), and for how long it has, in milliseconds.
    pub(super) phase: String,
    pub(super) for_ms: u64,
    /// The probe step the rank computes, within a suite.
    pub(super) step: Option<String>,
    /// The innermost module of the model the rank's eager forward is inside.
    pub(super) module: Option<String>,
    /// The last call the rank's eager forward launched, as its operator's key.
    pub(super) operator: Option<String>,
}

impl std::fmt::Display for Standing {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "rank {}: {} for {} ms",
            self.rank, self.phase, self.for_ms
        )?;
        if let Some(step) = &self.step {
            write!(formatter, ", {step}")?;
        }
        if let Some(module) = &self.module {
            write!(formatter, ", in {module}")?;
        }
        if let Some(operator) = &self.operator {
            write!(formatter, ", last launched {operator}")?;
        }
        Ok(())
    }
}

/// One rank's standing as its thread updates it; a profiler of the rank's eager forwards
/// ([`ops::Profiler`]) that tracks progress and, when armed via [`Watch::pace_guard`], drains and
/// yields the sanitizer's least-priority CUDA stream at bounded launch intervals.
pub(super) struct Watch {
    rank: usize,
    state: Mutex<State>,
}

/// What [`Watch`] guards.
struct State {
    phase: &'static str,
    since: Instant,
    step: Option<String>,
    /// Reusable stack of module range paths (`modules[..depth]` are active, innermost last) so
    /// thousands of eager `enter`/`exit` calls per probe suite avoid per-call `String` allocations.
    modules: Vec<String>,
    depth: usize,
    operator: Option<String>,
    pace: Option<IntraStepPace>,
    launches_since_pace: u32,
    pace_events: u64,
}

impl Watch {
    /// The rank enters `phase`: its step, modules and last call are those of the phase from now.
    pub(super) fn phase(&self, phase: &'static str) {
        let mut state = service::lock(&self.state);
        state.phase = phase;
        state.since = Instant::now();
        state.step = None;
        state.depth = 0;
        state.operator = None;
        state.launches_since_pace = 0;
    }

    /// The rank computes the probe step `step` of its suite.
    pub(super) fn step(&self, step: String) {
        let mut state = service::lock(&self.state);
        state.step = Some(step);
        state.depth = 0;
        state.operator = None;
        state.launches_since_pace = 0;
    }

    /// Arms intra-step GPU pacing for the lifetime of the returned guard.
    pub(super) fn pace_guard(&self, pace: Option<IntraStepPace>) -> PaceGuard<'_> {
        let mut state = service::lock(&self.state);
        state.pace = pace;
        state.launches_since_pace = 0;
        PaceGuard { watch: self }
    }

    /// Decides whether the operator launch just recorded should trigger an intra-step stream drain
    /// and yield in [`ops::Profiler::launched`]. Separated from the CUDA stream sync so unit tests
    /// can verify the exact pacing cadence on pure CPU.
    pub(super) fn record_launch_and_should_pace(&self, operator: &str, key: &str) -> bool {
        let mut state = service::lock(&self.state);
        match &mut state.operator {
            Some(op) => {
                op.clear();
                op.push_str(key);
            }
            None => state.operator = Some(key.to_owned()),
        }
        let Some(pace) = state.pace else {
            return false;
        };
        if pace.launch_stride == 0 {
            return false;
        }
        state.launches_since_pace = state.launches_since_pace.saturating_add(1);
        let at_collective = IntraStepPace::is_collective_operator(operator)
            && state.launches_since_pace >= pace.collective_min_launches;
        let at_stride = state.launches_since_pace >= pace.launch_stride;
        if at_collective || at_stride {
            state.launches_since_pace = 0;
            state.pace_events = state.pace_events.saturating_add(1);
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub(super) fn pace_events(&self) -> u64 {
        service::lock(&self.state).pace_events
    }

    fn standing(&self) -> Standing {
        let state = service::lock(&self.state);
        Standing {
            rank: self.rank,
            phase: state.phase.to_owned(),
            for_ms: state.since.elapsed().as_millis() as u64,
            step: state.step.clone(),
            module: state
                .depth
                .checked_sub(1)
                .and_then(|last| state.modules.get(last))
                .cloned(),
            operator: state.operator.clone(),
        }
    }
}

impl ops::Profiler for Watch {
    fn enter(&self, class: &str, path: &str, _: &Stream) -> ProfilerResult<Option<u32>> {
        // A probed function of a deployment's module enters with its name alone.
        let module = if path.is_empty() { class } else { path };
        let mut state = service::lock(&self.state);
        let depth = state.depth;
        if let Some(slot) = state.modules.get_mut(depth) {
            slot.clear();
            slot.push_str(module);
        } else {
            state.modules.push(module.to_owned());
        }
        state.depth = depth + 1;
        // Any instance: the exit pops the innermost range, which is the one it ends.
        Ok(Some(0))
    }

    fn exit(&self, _: u32, _: &Stream) -> ProfilerResult<()> {
        let mut state = service::lock(&self.state);
        state.depth = state.depth.saturating_sub(1);
        Ok(())
    }

    fn launch(
        &self,
        operator: &str,
        key: &str,
        _: &str,
        _: &Stream,
    ) -> ProfilerResult<Option<u32>> {
        let should_pace = self.record_launch_and_should_pace(operator, key);
        Ok(should_pace.then_some(PACE_SITE))
    }

    fn launched(&self, site: u32, stream: &Stream) -> ProfilerResult<()> {
        if site != PACE_SITE {
            return Ok(());
        }
        let yield_pause = {
            let state = service::lock(&self.state);
            state.pace.map(|pace| pace.yield_pause)
        };
        if let Some(pause) = yield_pause {
            // Drain this bounded burst on the rank's least-priority stream with no mutex held,
            // then yield briefly so the GPU hardware scheduler returns unobstructed cycles to
            // the live serving engine.
            stream.synchronize()?;
            if !pause.is_zero() {
                std::thread::sleep(pause);
            }
        }
        Ok(())
    }
}
