//! Where each rank of the sandbox stands, which the sandbox's reader thread answers the engine's
//! `SanitizerRequest::Diagnose` with: the engine asks before it kills a sandbox that sent no frame
//! within a bound, so the kill reports what every rank was computing instead of a bare timeout.
//!
//! Each rank's thread states its phase as it enters one, and the probe step it computes; its
//! [`Watch`], the profiler of the rank's eager forwards, keeps the module the forward is inside
//! and the last call it launched. Eager forwards launch synchronously with the host as far as
//! their collectives go (a collective meets its group on the host first), so a rank whose host
//! thread waits on a peer names the module and the call it waits after.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use platform::Stream;
use serde::{Deserialize, Serialize};

type ProfilerResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Sentinel probe site returned by [`Watch::launch`] when the rank should drain and yield its
/// CUDA stream in [`Watch::launched`] after issuing the operator.
const PACE_SITE: u32 = 1;

/// Upper bound on waiting for peer ranks at an intra-step post-sync alignment barrier before
/// continuing locally (prevents any asymmetric pipeline/rank op count from ever hanging).
const BARRIER_SYNC_TIMEOUT: Duration = Duration::from_millis(250);

/// Upper bound on waiting for peer ranks at the post-sleep re-entry barrier so all local ranks
/// enter the next 1-layer micro-chunk on the same microsecond despite OS timer wakeup jitter.
const BARRIER_WAKE_TIMEOUT: Duration = Duration::from_millis(50);

/// Abortable, timeout-bounded cross-rank host barrier shared by all local ranks of a sanitizer
/// replay suite.
///
/// Aligning all local TP ranks immediately before each 1-layer GPU micro-chunk eliminates
/// inter-rank launch skew and prevents non-MPS cross-process NVLS/NCCL convoy deadlocks (200 ms
/// hardware time-slice preemption spikes) against the live serving engine.
pub(super) struct RankBarrier {
    parties: usize,
    state: Mutex<BarrierState>,
    cv: Condvar,
}

struct BarrierState {
    generation: u64,
    arrived: usize,
    max_dt: Duration,
    last_max_dt: Duration,
    aborted: bool,
}

impl RankBarrier {
    /// Creates a barrier for `parties` local ranks.
    pub(super) fn new(parties: usize) -> Arc<Self> {
        Arc::new(Self {
            parties: parties.max(1),
            state: Mutex::new(BarrierState {
                generation: 0,
                arrived: 0,
                max_dt: Duration::ZERO,
                last_max_dt: Duration::ZERO,
                aborted: false,
            }),
            cv: Condvar::new(),
        })
    }

    /// Aborts the barrier and wakes every waiting rank immediately (called when any rank exits a
    /// replay suite early on error or panic).
    pub(super) fn abort(&self) {
        let mut state = service::lock(&self.state);
        state.aborted = true;
        self.cv.notify_all();
    }

    /// Waits for all local ranks to arrive (up to `timeout`) and returns the maximum `local_dt`
    /// observed across the aligned wave, or `local_dt` if the barrier was aborted or timed out.
    pub(super) fn align(&self, local_dt: Duration, timeout: Duration) -> Duration {
        if self.parties <= 1 {
            return local_dt;
        }
        let mut state = service::lock(&self.state);
        if state.aborted {
            return local_dt;
        }
        let generation = state.generation;
        state.arrived += 1;
        state.max_dt = state.max_dt.max(local_dt);
        if state.arrived >= self.parties {
            let shared_dt = state.max_dt;
            state.arrived = 0;
            state.last_max_dt = shared_dt;
            state.max_dt = Duration::ZERO;
            state.generation = generation.wrapping_add(1);
            self.cv.notify_all();
            return shared_dt;
        }
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                if state.generation == generation && state.arrived > 0 {
                    state.arrived -= 1;
                }
                return local_dt;
            }
            let (guard, wait_res) = self
                .cv
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = guard;
            if state.generation != generation {
                return state.last_max_dt.max(local_dt);
            }
            if state.aborted || wait_res.timed_out() {
                if state.generation == generation && state.arrived > 0 {
                    state.arrived -= 1;
                }
                return local_dt;
            }
        }
    }
}

/// Closed-loop intra-step GPU duty-cycle pacing configuration for a colocated sanitizer replay
/// step.
///
/// Bounding how many operators (and multi-GPU collectives) are enqueued before draining the
/// rank's least-priority CUDA stream, measuring the chunk's real elapsed duration `dt`, and
/// yielding `(duty_multiplier * dt).clamp(min_yield, max_yield)` caps the sanitizer's GPU duty
/// cycle at `<= 1 / (1 + duty_multiplier)` (<= 11.1% for `duty_multiplier = 8`) even on slow
/// candidate kernels such as unfused `chunked-rms-norm`, so live serving keeps `>= 88.9%` hardware
/// time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IntraStepPace {
    /// Minimum operator launches since the last drain before yielding at a collective boundary.
    pub(super) collective_min_launches: u32,
    /// Hard ceiling on operator launches since the last drain (covers TP1 / non-collective paths).
    pub(super) launch_stride: u32,
    /// Closed-loop multiplier applied to the measured chunk duration `dt` (`8` => `<= 11.1%`
    /// sanitizer GPU duty cycle).
    pub(super) duty_multiplier: u32,
    /// Lower bound on the post-sync host yield sleep.
    pub(super) min_yield: Duration,
    /// Upper bound on the post-sync host yield sleep so bounded replay stays well inside timeout.
    pub(super) max_yield: Duration,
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

    /// Computes the closed-loop yield sleep `(duty_multiplier * dt).clamp(min_yield, max_yield)`
    /// for a measured active chunk duration `dt`.
    pub(super) fn yield_for(self, dt: Duration) -> Duration {
        dt.saturating_mul(self.duty_multiplier)
            .clamp(self.min_yield, self.max_yield)
    }
}

/// RAII guard that enables intra-step GPU pacing and cross-rank barrier alignment on a [`Watch`]
/// for the duration of one replay suite, disarming and aborting the barrier on unwind/exit.
pub(super) struct PaceGuard<'a> {
    watch: &'a Watch,
    barrier: Option<Arc<RankBarrier>>,
    completed: bool,
}

impl PaceGuard<'_> {
    /// Marks the replay suite as cleanly finished so dropping the guard does not abort peers.
    pub(super) fn finish(&mut self) {
        self.completed = true;
    }
}

impl Drop for PaceGuard<'_> {
    fn drop(&mut self) {
        if !self.completed
            && let Some(barrier) = &self.barrier
        {
            barrier.abort();
        }
        let mut state = service::lock(&self.watch.state);
        state.pace = None;
        state.barrier = None;
        state.launches_since_pace = 0;
        state.last_resume = None;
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
                barrier: None,
                launches_since_pace: 0,
                pace_events: 0,
                last_resume: None,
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
    barrier: Option<Arc<RankBarrier>>,
    launches_since_pace: u32,
    pace_events: u64,
    /// Instant immediately after the previous closed-loop yield sleep and re-entry barrier ended
    /// (or step start), so the next drain measures only the active chunk's real duration `dt`.
    last_resume: Option<Instant>,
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
        state.last_resume = None;
    }

    /// The rank computes the probe step `step` of its suite.
    pub(super) fn step(&self, step: String) {
        let mut state = service::lock(&self.state);
        state.step = Some(step);
        state.depth = 0;
        state.operator = None;
        state.launches_since_pace = 0;
        state.last_resume = Some(Instant::now());
    }

    /// Arms intra-step GPU pacing and optional cross-rank barrier alignment for the lifetime of
    /// the returned guard.
    pub(super) fn pace_guard(
        &self,
        pace: Option<IntraStepPace>,
        barrier: Option<Arc<RankBarrier>>,
    ) -> PaceGuard<'_> {
        let mut state = service::lock(&self.state);
        state.pace = pace;
        state.barrier = barrier.clone();
        state.launches_since_pace = 0;
        state.last_resume = pace.map(|_| Instant::now());
        PaceGuard {
            watch: self,
            barrier,
            completed: false,
        }
    }

    /// Aligns all local ranks on the host barrier immediately before launching a replay step and
    /// resets `last_resume` after alignment so `dt` reflects only GPU work of the first chunk.
    pub(super) fn align_before_step(&self) {
        let barrier = service::lock(&self.state).barrier.clone();
        if let Some(barrier) = barrier {
            let _ = barrier.align(Duration::ZERO, BARRIER_SYNC_TIMEOUT);
        }
        service::lock(&self.state).last_resume = Some(Instant::now());
    }

    /// Elapsed active time since the last intra-step yield resumed (used at step end to pace the
    /// final un-drained tail of a replay step).
    pub(super) fn active_tail_elapsed(&self) -> Duration {
        let state = service::lock(&self.state);
        state
            .last_resume
            .map_or(Duration::ZERO, |resume| resume.elapsed())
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
        let pacing = {
            let state = service::lock(&self.state);
            state.pace.map(|pace| {
                (
                    pace,
                    state.barrier.clone(),
                    state.last_resume.unwrap_or_else(Instant::now),
                )
            })
        };
        if let Some((pace, barrier, resume)) = pacing {
            // 1. Drain this bounded 1-layer micro-chunk on the rank's least-priority stream with
            //    no mutex held and measure its real active duration `dt`.
            stream.synchronize()?;
            let local_dt = resume.elapsed();

            // 2. Share the max chunk duration across all local ranks so every GPU stays off the
            //    device for the exact same closed-loop `(8 * dt).clamp(8ms, 200ms)` window
            //    (<= 11.1% sanitizer duty cycle).
            let aligned_dt = match &barrier {
                Some(barrier) => barrier.align(local_dt, BARRIER_SYNC_TIMEOUT),
                None => local_dt,
            };
            let pause = pace.yield_for(aligned_dt);
            if !pause.is_zero() {
                std::thread::sleep(pause);
            }

            // 3. Re-align all local ranks on the host barrier immediately before entering the
            //    next 1-layer micro-chunk so all GPUs enter/exit the Sanitizer CUDA context on
            //    the same microsecond without NVLS convoy skew.
            if let Some(barrier) = &barrier {
                let _ = barrier.align(Duration::ZERO, BARRIER_WAKE_TIMEOUT);
            }
            service::lock(&self.state).last_resume = Some(Instant::now());
        }
        Ok(())
    }
}
