//! Process-wide serving-priority synchronization between multi-rank collective graph submission,
//! heavy background RM/VMM/planning/instantiation work, and driver-syncing CUDA calls, plus
//! mutual exclusion between stream capture and native planning.
//!
//! Stateless OS wrappers (`Mutex` + `Condvar` + `thread_local!`) executing the Verus- and
//! TLAPS-verified [`hlse_core::graph_lease::gate::BipartiteGate`] and
//! [`hlse_core::graph_lease::gate::ThreadLockState`] state machines, paired with a process-wide
//! single-lane serving-priority background gate ([`enter_background`] / [`try_enter_background`]).
//!
//! Lock ordering across the crate is strictly acyclic:
//! `background_lane < LIBRARY_DRIVER_LOCK < capture_plan_gate < private::lock_device_window(device) < {VMM_DRIVER_LOCK, GRAPH_DRIVER_LOCK, HOST_PIN_DRIVER_LOCK} < driver_gate < CUDA driver locks`.
//! Never hold `background_lane` or `driver_gate` across `reclaim::flush()`, `MeasuredWindow`, or
//! any blocking Storage Server RPC (`reserve*` / `request_reclaim`) that can trigger in-process
//! reclaim. Conversely, resource teardown and reclaim paths (`cuMemUnmap`, `cuMemAddressFree`,
//! `cuMemRelease`, `cuMemHostUnregister`, `cuMulticastUnbind`, `VirtualPool` teardown) never
//! acquire `background_lane`; they defer strictly to live serving collectives through
//! [`enter_driver_op`] alone, making allocation-vs-reclaim AB-BA deadlock structurally impossible.
//!
//! Background/teardown implicit-sync CUDA driver calls (`cuMemHostRegister_v2`,
//! `cuMemHostUnregister`, `cuMemHostAlloc`, `cuMemFreeHost`, `cuLibraryLoadData`,
//! `cuLibraryUnload`, `cuFuncSetAttribute`, background `cuGraphInstantiateWithFlags`,
//! `cuGraphClone`, `cuGraphExecUpdate_v2`, `cuGraphExecDestroy`, `cuGraphDestroy`,
//! `cuMulticastBindMem`, and multicast VMM teardown) defer via a process-wide
//! [`HeavyStepGate`] outside `driver_gate` and leaf driver serializer locks, and re-verify
//! heavy-step idleness atomically inside `driver_gate` before committing Side B.
//! Process-wide tracking is required because `PORTABLE` host-pinning ops and global `libcuda.so`
//! context/module/graph locks synchronize across devices in a multi-GPU `EngineHost` process.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use hlse_core::graph_lease::{BipartiteGate, ThreadLockState};

use crate::DeviceId;

/// Default wall-time threshold (`5 ms`) for slow Layer 1 CUDA driver FFI calls
/// (`HLSE_STALL_CUDA_US`).
const DEFAULT_CUDA_CALL_US: u64 = 5_000;

/// Default wall-time threshold (`250 ms`) for blocking GPU-completion synchronizations
/// (`cuEventSynchronize`, `cuStreamSynchronize`; `HLSE_STALL_CUDA_SYNC_US`).
///
/// Normal decode steps (~6 ms) and long-context prefill steps (~60–150 ms) spend their GPU
/// execution time inside blocking sync calls by design; applying the 5 ms driver-stall threshold
/// floods logs with thousands of false warnings and starves `SlowOpSink`'s rate limiter against
/// real driver/RM lock stalls.
const DEFAULT_CUDA_SYNC_US: u64 = 250_000;

/// Default wait-time threshold (`500 us`) for `driver_gate` contention attribution
/// (`HLSE_STALL_GATE_WAIT_US`).
const DEFAULT_DRIVER_GATE_WAIT_US: u64 = 500;

/// Callback invoked when a Layer 1 CUDA driver FFI call or `driver_gate` contention wait
/// exceeds its slow threshold.
///
/// - `op`: static CUDA symbol or gate operation name (e.g. `"cuGraphInstantiateWithFlags"`,
///   `"collective_submit"`).
/// - `wall_us`: elapsed wall time in microseconds.
/// - `holder`: empty for standalone CUDA FFI calls; `"tag@file:line (held Xus)"` (plus optional
///   enclosing background-lane holder) for `driver_gate` waits.
/// - `caller`: `#[track_caller]` source location of the slow call or waiting thread.
pub type SlowOpSink = fn(op: &'static str, wall_us: u64, holder: &str, caller: &Location<'static>);

static SLOW_OP_SINK: OnceLock<SlowOpSink> = OnceLock::new();

/// Registers the process-wide callback for slow Layer 1 CUDA FFI calls and `driver_gate` waits.
///
/// When unregistered, slow-op checks are a no-op. Below threshold, the fast path performs zero
/// allocation and acquires no lock.
pub fn set_slow_op_sink(sink: SlowOpSink) {
    let _ = SLOW_OP_SINK.set(sink);
}

fn env_threshold(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

#[inline]
fn cuda_call_threshold_us() -> u64 {
    static VAL: OnceLock<u64> = OnceLock::new();
    *VAL.get_or_init(|| env_threshold("HLSE_STALL_CUDA_US", DEFAULT_CUDA_CALL_US))
}

#[inline]
fn cuda_sync_threshold_us() -> u64 {
    static VAL: OnceLock<u64> = OnceLock::new();
    *VAL.get_or_init(|| env_threshold("HLSE_STALL_CUDA_SYNC_US", DEFAULT_CUDA_SYNC_US))
}

#[inline]
fn driver_gate_wait_threshold_us() -> u64 {
    static VAL: OnceLock<u64> = OnceLock::new();
    *VAL.get_or_init(|| env_threshold("HLSE_STALL_GATE_WAIT_US", DEFAULT_DRIVER_GATE_WAIT_US))
}

#[cold]
#[inline(never)]
fn snapshot_active_driver_holder_from(gate: &Gate, bg_lane: &BackgroundLane) -> String {
    // Never attribute the calling thread's own `driver_op` hold as an external blocker.
    if LOCK_STATE.get().driver_op_depth > 0 {
        return String::new();
    }
    let now = Instant::now();
    let blocker = gate
        .state
        .try_lock()
        .ok()
        .and_then(|state| GateState::oldest_holder(&state.holders_b));
    let bg = bg_lane.active.try_lock().ok().and_then(|active| *active);
    let mut out = String::new();
    if let Some(info) = blocker {
        let held_us = u64::try_from(now.saturating_duration_since(info.since).as_micros())
            .unwrap_or(u64::MAX);
        out = format!(
            "{}@{}:{} (held {held_us}us)",
            info.tag,
            info.loc.file(),
            info.loc.line()
        );
    }
    if let Some(bg_info) = bg {
        let bg_held_us = u64::try_from(now.saturating_duration_since(bg_info.since).as_micros())
            .unwrap_or(u64::MAX);
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(&format!(
            "bg={}@{}:{} (held {bg_held_us}us)",
            bg_info.tag,
            bg_info.loc.file(),
            bg_info.loc.line()
        ));
    }
    out
}

#[cold]
#[inline(never)]
fn report_slow_cuda_call(
    sink: SlowOpSink,
    op: &'static str,
    wall_us: u64,
    caller: &'static Location<'static>,
) {
    let holder = snapshot_active_driver_holder_from(&GATE, &BACKGROUND_LANE);
    sink(op, wall_us, &holder, caller);
}

#[inline]
fn timed_cuda_call_with<T>(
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

/// Times one Layer 1 CUDA driver FFI call (`op`) and invokes the registered [`SlowOpSink`] when
/// wall time meets or exceeds [`cuda_call_threshold_us`]. Zero clock overhead when unregistered.
#[track_caller]
#[inline]
pub(crate) fn cuda_call<T>(op: &'static str, f: impl FnOnce() -> T) -> T {
    timed_cuda_call_with(
        SLOW_OP_SINK.get().copied(),
        op,
        cuda_call_threshold_us(),
        Location::caller(),
        f,
    )
}

/// Times one blocking GPU-completion synchronization (`cuEventSynchronize`, `cuStreamSynchronize`)
/// against [`cuda_sync_threshold_us`] (`250 ms` default) so normal GPU step durations do not trip
/// the `5 ms` driver-stall warning threshold. Zero clock overhead when unregistered.
#[track_caller]
#[inline]
pub(crate) fn cuda_sync_call<T>(op: &'static str, f: impl FnOnce() -> T) -> T {
    timed_cuda_call_with(
        SLOW_OP_SINK.get().copied(),
        op,
        cuda_sync_threshold_us(),
        Location::caller(),
        f,
    )
}

/// Maximum concurrent active holders tracked inline per gate side (zero heap allocation).
const HOLDER_SLOTS: usize = 16;

/// Snapshot of one thread currently holding a gate or background lane.
#[derive(Clone, Copy)]
struct HolderInfo {
    tag: &'static str,
    loc: &'static Location<'static>,
    since: Instant,
}

/// Verified [`BipartiteGate`] state paired with inline active-holder attribution slots.
struct GateState {
    gate: BipartiteGate,
    holders_a: [Option<(u64, HolderInfo)>; HOLDER_SLOTS],
    holders_b: [Option<(u64, HolderInfo)>; HOLDER_SLOTS],
    next_token: u64,
}

impl GateState {
    const fn new() -> Self {
        Self {
            gate: BipartiteGate::new(),
            holders_a: [None; HOLDER_SLOTS],
            holders_b: [None; HOLDER_SLOTS],
            next_token: 1,
        }
    }

    fn alloc_token(&mut self) -> u64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        token
    }

    fn insert_holder(
        slots: &mut [Option<(u64, HolderInfo)>; HOLDER_SLOTS],
        token: u64,
        info: HolderInfo,
    ) {
        for slot in slots.iter_mut() {
            if slot.is_none() {
                *slot = Some((token, info));
                return;
            }
        }
    }

    fn remove_holder(slots: &mut [Option<(u64, HolderInfo)>; HOLDER_SLOTS], token: u64) {
        for slot in slots.iter_mut() {
            if slot.is_some_and(|(t, _)| t == token) {
                *slot = None;
                return;
            }
        }
    }

    fn oldest_holder(slots: &[Option<(u64, HolderInfo)>; HOLDER_SLOTS]) -> Option<HolderInfo> {
        slots
            .iter()
            .filter_map(|slot| slot.map(|(_, info)| info))
            .min_by_key(|info| info.since)
    }
}

/// Process-wide OS condition-variable wrapper over the verified [`BipartiteGate`] state machine.
struct Gate {
    op_a: &'static str,
    op_b: &'static str,
    state: Mutex<GateState>,
    wake: Condvar,
    /// Side-B callers deferring on `wake` without registering `waiters_b` so Side A retains
    /// strict priority (`enter_b_prefer_a` and `wait_serving_idle`). Checked on `exit_a` to avoid
    /// syscalls when zero.
    deferred_b: AtomicUsize,
}

impl Gate {
    const fn new(op_a: &'static str, op_b: &'static str) -> Self {
        Self {
            op_a,
            op_b,
            state: Mutex::new(GateState::new()),
            wake: Condvar::new(),
            deferred_b: AtomicUsize::new(0),
        }
    }

    fn enter_a_with(
        &self,
        tag: &'static str,
        caller: &'static Location<'static>,
        sink: Option<SlowOpSink>,
        threshold_us: u64,
    ) -> u64 {
        let mut state = crate::lock(&self.state);
        if !state.gate.can_enter_a() {
            let wait_start = Instant::now();
            let blocker = GateState::oldest_holder(&state.holders_b);
            let waited = state.gate.begin_wait_a();
            while !state.gate.can_enter_a() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.gate.finish_enter_a(waited);
            let acquired = Instant::now();
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_a,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: acquired,
                },
            );
            drop(state);

            let wait_us =
                u64::try_from(acquired.duration_since(wait_start).as_micros()).unwrap_or(u64::MAX);
            if wait_us >= threshold_us {
                record_gate_wait(sink, self.op_a, acquired, wait_us, blocker, caller, true);
            }
            token
        } else {
            let _ = state.gate.finish_enter_a(false);
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_a,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: Instant::now(),
                },
            );
            token
        }
    }

    fn exit_a(&self, token: Option<u64>) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.gate.active_a > 0);
        if let Some(tok) = token {
            GateState::remove_holder(&mut state.holders_a, tok);
        } else if state.gate.active_a == 1 {
            state.holders_a = [None; HOLDER_SLOTS];
        }
        if state.gate.exit_a()
            || (state.gate.active_a == 0
                && state.gate.waiters_a == 0
                && self.deferred_b.load(Ordering::Acquire) > 0)
        {
            self.wake.notify_all();
        }
    }

    fn enter_b_with(
        &self,
        tag: &'static str,
        caller: &'static Location<'static>,
        sink: Option<SlowOpSink>,
        threshold_us: u64,
    ) -> u64 {
        let mut state = crate::lock(&self.state);
        if !state.gate.can_enter_b() {
            let wait_start = Instant::now();
            let blocker = GateState::oldest_holder(&state.holders_a);
            let waited = state.gate.begin_wait_b();
            while !state.gate.can_enter_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.gate.finish_enter_b(waited);
            let acquired = Instant::now();
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_b,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: acquired,
                },
            );
            drop(state);

            let wait_us =
                u64::try_from(acquired.duration_since(wait_start).as_micros()).unwrap_or(u64::MAX);
            if wait_us >= threshold_us {
                record_gate_wait(sink, self.op_b, acquired, wait_us, blocker, caller, false);
            }
            token
        } else {
            let _ = state.gate.finish_enter_b(false);
            let token = state.alloc_token();
            GateState::insert_holder(
                &mut state.holders_b,
                token,
                HolderInfo {
                    tag,
                    loc: caller,
                    since: Instant::now(),
                },
            );
            token
        }
    }

    /// Side-B entry that strictly defers to active or waiting Side-A callers (live collective
    /// graph launches) without registering `waiters_b` or flipping `prefer_a = false`.
    ///
    /// Deadlock-free because a thread looping here has not incremented `active_b` or `waiters_b`,
    /// exerting zero blocking on `can_enter_a()`, and every Side-A exit calls `notify_all()`.
    fn enter_b_prefer_a(&self, tag: &'static str, caller: &'static Location<'static>) -> u64 {
        let mut state = crate::lock(&self.state);
        if state.gate.active_a > 0 || state.gate.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            let _deferred = DeferredDrop(&self.deferred_b);
            while state.gate.active_a > 0 || state.gate.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        if !state.gate.can_enter_b() {
            let waited = state.gate.begin_wait_b();
            while !state.gate.can_enter_b() {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = state.gate.finish_enter_b(waited);
        } else {
            let _ = state.gate.finish_enter_b(false);
        }
        let token = state.alloc_token();
        GateState::insert_holder(
            &mut state.holders_b,
            token,
            HolderInfo {
                tag,
                loc: caller,
                since: Instant::now(),
            },
        );
        token
    }

    /// Atomic heavy-step-aware Side-B entry: waits until no Side-A collective submission is active
    /// or waiting, then checks `heavy` BEFORE committing `active_b`.
    ///
    /// Returns `None` without mutating `BipartiteGate` if a heavy GPU step is active for a
    /// non-creator caller (including a heavy step that armed its guard inside `GraphExec::launch`
    /// right before `exit_collective_submit` woke this thread). On ARM64, the mutex handoff
    /// `HeavyStepGate::enter (Release) -> exit_collective_submit (GATE.state unlock) -> wake
    /// (GATE.state lock) -> HeavyStepGate::is_active_for_caller (Acquire)` guarantees visibility
    /// without a TOCTOU window.
    fn try_enter_b_prefer_a_unless_heavy(
        &self,
        tag: &'static str,
        caller: &'static Location<'static>,
        heavy: &HeavyStepGate,
    ) -> Option<u64> {
        let mut state = crate::lock(&self.state);
        if state.gate.active_a > 0 || state.gate.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            let _deferred = DeferredDrop(&self.deferred_b);
            while state.gate.active_a > 0 || state.gate.waiters_a > 0 {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        // `active_a == 0 && waiters_a == 0` holds under `self.state`, so `can_enter_b()` is true.
        // Re-check `heavy` before taking Side B so callers queued behind a leaf serializer lock or
        // behind a heavy prefill's `collective_submit` drop their leaf lock and defer instead of
        // slamming into `libcuda.so` during the heavy step.
        if heavy.is_active_for_caller(std::thread::current().id()) {
            return None;
        }
        debug_assert!(state.gate.can_enter_b());
        let _ = state.gate.finish_enter_b(false);
        let token = state.alloc_token();
        GateState::insert_holder(
            &mut state.holders_b,
            token,
            HolderInfo {
                tag,
                loc: caller,
                since: Instant::now(),
            },
        );
        Some(token)
    }

    fn exit_b(&self, token: u64) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.gate.active_b > 0);
        GateState::remove_holder(&mut state.holders_b, token);
        if state.gate.exit_b() {
            self.wake.notify_all();
        }
    }

    /// Defers cleanly on `self.wake` while any Side-A collective submission is active or waiting,
    /// without incrementing `active_b` or `waiters_b` so Side A retains strict priority.
    /// Returns `false` if `cancelled` becomes `true` before Side A drains.
    fn wait_serving_idle(&self, cancelled: Option<&AtomicBool>) -> bool {
        let mut state = crate::lock(&self.state);
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return false;
        }
        if state.gate.active_a > 0 || state.gate.waiters_a > 0 {
            self.deferred_b.fetch_add(1, Ordering::AcqRel);
            let _deferred = DeferredDrop(&self.deferred_b);
            while state.gate.active_a > 0 || state.gate.waiters_a > 0 {
                if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return false;
                }
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        !cancelled.is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn notify_waiters(&self) {
        let _state = crate::lock(&self.state);
        self.wake.notify_all();
    }
}

/// RAII guard balancing `Gate::deferred_b` across condvar waits and unwinds.
struct DeferredDrop<'a>(&'a AtomicUsize);

impl Drop for DeferredDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

#[cold]
#[inline(never)]
fn record_gate_wait(
    sink: Option<SlowOpSink>,
    op: &'static str,
    acquired: Instant,
    wait_us: u64,
    blocker: Option<HolderInfo>,
    caller: &'static Location<'static>,
    include_bg_holder: bool,
) {
    let Some(sink) = sink.or_else(|| SLOW_OP_SINK.get().copied()) else {
        return;
    };
    let mut holder = match blocker {
        Some(info) => {
            let held_us = u64::try_from(acquired.saturating_duration_since(info.since).as_micros())
                .unwrap_or(u64::MAX);
            format!(
                "{}@{}:{} (held {held_us}us)",
                info.tag,
                info.loc.file(),
                info.loc.line()
            )
        }
        None => "unknown".to_owned(),
    };
    if include_bg_holder && let Some(bg) = BACKGROUND_LANE.current_holder() {
        let bg_held_us = u64::try_from(acquired.saturating_duration_since(bg.since).as_micros())
            .unwrap_or(u64::MAX);
        holder.push_str(&format!(
            ", bg={}@{}:{} (held {bg_held_us}us)",
            bg.tag,
            bg.loc.file(),
            bg.loc.line()
        ));
    }
    sink(op, wait_us, &holder, caller);
}

/// Process-wide single-lane serialization for heavy background RM/VMM/planning/instantiation work.
struct BackgroundLane {
    active: Mutex<Option<HolderInfo>>,
    wake: Condvar,
}

impl BackgroundLane {
    const fn new() -> Self {
        Self {
            active: Mutex::new(None),
            wake: Condvar::new(),
        }
    }

    fn acquire(
        &self,
        tag: &'static str,
        caller: &'static Location<'static>,
        cancelled: Option<&AtomicBool>,
    ) -> bool {
        let mut active = crate::lock(&self.active);
        while active.is_some() {
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return false;
            }
            active = self
                .wake
                .wait(active)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return false;
        }
        *active = Some(HolderInfo {
            tag,
            loc: caller,
            since: Instant::now(),
        });
        true
    }

    fn release(&self) {
        let mut active = crate::lock(&self.active);
        debug_assert!(active.is_some());
        *active = None;
        self.wake.notify_all();
    }

    fn current_holder(&self) -> Option<HolderInfo> {
        *crate::lock(&self.active)
    }

    fn notify_all(&self) {
        let _active = crate::lock(&self.active);
        self.wake.notify_all();
    }
}

/// Maximum concurrent active heavy-step creator threads tracked inline across the process
/// (covers 8+ local GPUs with overlapped prefills without heap allocation).
const HEAVY_STEP_CREATOR_SLOTS: usize = 64;

/// Passive wait window before a waiting background implicit-sync driver op escalates into the
/// heavy-step drain barrier. Under light load or natural inter-prefill gaps, background ops slip
/// into `active == 0` with zero impact on prefill workers; under continuous overlapped `2P2D`/`DP`
/// prefill streams where `active` never naturally reaches zero, escalating after this window
/// briefly pauses *new* heavy prefill launches (never decode steps) so in-flight prefills finish
/// cleanly instead of forcing a timeout breakout into active 60–110 ms GPU steps.
const HEAVY_STEP_PASSIVE_WAIT: Duration = Duration::from_millis(60);

/// Bounded safety ceiling for one heavy-step deferral wait (passive wait + drain phase + retries
/// across leaf driver locks and `driver_gate`), large enough to drain two back-to-back 111 ms 8K
/// prefills cleanly to `active == 0` while guaranteeing bounded forward progress and never hanging
/// `reclaim::flush()`.
const HEAVY_STEP_WAIT_TIMEOUT: Duration = Duration::from_millis(400);

/// Bounded safety ceiling for a foreground worker pausing a *new* heavy prefill launch at
/// [`wait_heavy_step_drain`], covering the drain of up to two in-flight 111 ms prefills plus one
/// 1–5 ms background driver op without ever stalling a prefill worker indefinitely.
const HEAVY_DRAIN_PAUSE_TIMEOUT: Duration = Duration::from_millis(350);

/// Process-wide heavy GPU step tracking state guarded by [`HeavyStepGate::state`].
struct HeavyStepState {
    active: usize,
    /// Number of background implicit-sync driver-op waiters currently requesting a brief drain of
    /// in-flight heavy GPU steps before committing `driver_gate` Side B.
    draining_waiters: usize,
    next_token: u64,
    /// Creator thread IDs of currently active heavy steps across the process, keyed by monotonic
    /// token, so a thread that created a [`HeavyStepGuard`] never self-blocks even if the guard is
    /// moved and later dropped on a completion lander thread.
    creators: [Option<(u64, ThreadId)>; HEAVY_STEP_CREATOR_SLOTS],
}

impl HeavyStepState {
    const fn new() -> Self {
        Self {
            active: 0,
            draining_waiters: 0,
            next_token: 1,
            creators: [None; HEAVY_STEP_CREATOR_SLOTS],
        }
    }

    fn alloc_token(&mut self) -> u64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        token
    }

    fn insert_creator(&mut self, token: u64, tid: ThreadId) {
        for slot in &mut self.creators {
            if slot.is_none() {
                *slot = Some((token, tid));
                return;
            }
        }
    }

    fn remove_creator(&mut self, token: u64) {
        for slot in &mut self.creators {
            if slot.is_some_and(|(t, _)| t == token) {
                *slot = None;
                return;
            }
        }
    }

    fn has_creator(&self, tid: ThreadId) -> bool {
        self.creators
            .iter()
            .any(|slot| slot.is_some_and(|(_, owner)| owner == tid))
    }
}

/// Process-wide heavy GPU step tracker.
///
/// Tracks heavy GPU steps across ALL devices in the process rather than per-device because
/// `CU_MEMHOSTREGISTER_PORTABLE` (`cuMemHostRegister_v2` / `cuMemHostUnregister`),
/// `CU_MEMHOSTALLOC_PORTABLE` (`cuMemHostAlloc` / `cuMemFreeHost`), `cuLibraryLoadData`,
/// `cuLibraryUnload`, `cuGraphInstantiateWithFlags`, `cuGraphExecDestroy`, and `cuGraphDestroy`
/// synchronize across contexts inside `libcuda.so` and hold the process-wide `driver_gate` Side B
/// (blocking every local GPU's `collective_submit` and cross-GPU async copies).
///
/// Lock ordering: pure leaf lock (`GATE.state < HEAVY_STEP_GATE.state`; never acquires `GATE` or
/// any other mutex while held).
struct HeavyStepGate {
    /// Lock-free mirror of `state.active` so fast paths take zero mutex locks when no heavy GPU
    /// step is active anywhere in the process.
    active_fast: AtomicUsize,
    /// Lock-free mirror of `state.draining_waiters` so foreground workers launching heavy prefills
    /// take a single atomic load when no background op is draining.
    draining_fast: AtomicUsize,
    state: Mutex<HeavyStepState>,
    wake: Condvar,
}

impl HeavyStepGate {
    const fn new() -> Self {
        Self {
            active_fast: AtomicUsize::new(0),
            draining_fast: AtomicUsize::new(0),
            state: Mutex::new(HeavyStepState::new()),
            wake: Condvar::new(),
        }
    }

    fn enter(&self) -> u64 {
        let tid = std::thread::current().id();
        let mut state = crate::lock(&self.state);
        assert!(
            state.active < usize::MAX,
            "process-wide heavy GPU step count overflowed"
        );
        let token = state.alloc_token();
        state.active += 1;
        state.insert_creator(token, tid);
        self.active_fast.store(state.active, Ordering::Release);
        token
    }

    fn exit(&self, token: u64) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.active > 0);
        state.remove_creator(token);
        state.active = state.active.saturating_sub(1);
        self.active_fast.store(state.active, Ordering::Release);
        // Wake deferred waiters once every in-flight heavy step across all local GPUs finishes.
        if state.active == 0 {
            self.wake.notify_all();
        }
    }

    /// Returns whether a heavy GPU step created by another thread is currently active in this
    /// process. Lock-free when no heavy step is active.
    fn is_active_for_caller(&self, tid: ThreadId) -> bool {
        if self.active_fast.load(Ordering::Acquire) == 0 {
            return false;
        }
        let state = crate::lock(&self.state);
        state.active > 0 && !state.has_creator(tid)
    }

    /// Parks passively until all process-wide heavy GPU steps drain to zero, `deadline` expires,
    /// the caller becomes a creator, or `reclaim::discarding()` activates (without arming drain).
    #[cfg(test)]
    fn wait_idle_until(&self, deadline: Instant) {
        let mut armed_drain = false;
        self.wait_idle_budget(deadline, deadline, &mut armed_drain);
    }

    /// Parks until all process-wide heavy GPU steps drain to zero, `deadline` expires, the caller
    /// becomes a creator, or `reclaim::discarding()` activates. Once `passive_deadline` passes
    /// with `state.active > 0`, escalates by incrementing `draining_waiters` (recorded in
    /// `*armed_drain`) so newly arriving heavy prefills pause outside `LaunchBarrier`/`driver_gate`
    /// while in-flight heavy steps drain cleanly to zero.
    ///
    /// Keeps `*armed_drain == true` on return ONLY when `state.active == 0` was reached cleanly
    /// without discard, so the caller retains drain protection across its brief handoff into
    /// `driver_gate` Side B and releases it via [`Self::exit_drain`] when `HeavyDeferBudget` drops.
    fn wait_idle_budget(
        &self,
        passive_deadline: Instant,
        deadline: Instant,
        armed_drain: &mut bool,
    ) {
        if self.active_fast.load(Ordering::Acquire) == 0 {
            return;
        }
        let tid = std::thread::current().id();
        let mut state = crate::lock(&self.state);
        if state.active == 0 || state.has_creator(tid) {
            if *armed_drain && state.active > 0 {
                self.release_drain_locked(&mut state, armed_drain);
            }
            return;
        }
        while state.active > 0 && !crate::reclaim::discarding() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            if !*armed_drain && now >= passive_deadline {
                state.draining_waiters += 1;
                self.draining_fast
                    .store(state.draining_waiters, Ordering::Release);
                *armed_drain = true;
            }
            let wait_until = if *armed_drain {
                deadline
            } else {
                passive_deadline.min(deadline)
            };
            let Some(remaining) = wait_until.checked_duration_since(now) else {
                continue;
            };
            if remaining.is_zero() {
                continue;
            }
            let (next, result) = self
                .wake
                .wait_timeout(state, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if state.has_creator(tid) {
                break;
            }
            if *armed_drain && result.timed_out() {
                break;
            }
        }
        if *armed_drain && (state.active > 0 || crate::reclaim::discarding()) {
            self.release_drain_locked(&mut state, armed_drain);
        }
    }

    fn release_drain_locked(&self, state: &mut HeavyStepState, armed_drain: &mut bool) {
        if !*armed_drain {
            return;
        }
        *armed_drain = false;
        debug_assert!(state.draining_waiters > 0);
        state.draining_waiters = state.draining_waiters.saturating_sub(1);
        self.draining_fast
            .store(state.draining_waiters, Ordering::Release);
        if state.draining_waiters == 0 {
            self.wake.notify_all();
        }
    }

    fn exit_drain(&self) {
        let mut state = crate::lock(&self.state);
        debug_assert!(state.draining_waiters > 0);
        state.draining_waiters = state.draining_waiters.saturating_sub(1);
        self.draining_fast
            .store(state.draining_waiters, Ordering::Release);
        if state.draining_waiters == 0 {
            self.wake.notify_all();
        }
    }

    /// Pauses a worker about to launch a *new* heavy GPU step until all active drain waiters have
    /// completed their handoff into `driver_gate` Side B, `deadline` expires, or
    /// `reclaim::discarding()` activates.
    fn wait_drain_until(&self, deadline: Instant) {
        if self.draining_fast.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut state = crate::lock(&self.state);
        while state.draining_waiters > 0 && !crate::reclaim::discarding() {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let (next, result) = self
                .wake
                .wait_timeout(state, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if result.timed_out() {
                break;
            }
        }
    }
}

static BACKGROUND_LANE: BackgroundLane = BackgroundLane::new();
static GATE: Gate = Gate::new("collective_submit", "driver_op");
static CAPTURE_PLAN_GATE: Gate = Gate::new("capture", "plan");
static HEAVY_STEP_GATE: HeavyStepGate = HeavyStepGate::new();

thread_local! {
    /// Per-thread verified lock-order and re-entrancy state (`core::graph_lease::ThreadLockState`).
    static LOCK_STATE: Cell<ThreadLockState> = const { Cell::new(ThreadLockState::new()) };
    /// Per-thread re-entrancy depth for the single-lane serving-priority background gate.
    static BG_DEPTH: Cell<usize> = const { Cell::new(0) };
    /// Per-thread re-entrancy depth for foreground serving worker execution
    /// ([`enter_foreground_serving`]), ensuring foreground critical paths never wait in
    /// [`wait_heavy_step_idle`].
    static FOREGROUND_SERVING_DEPTH: Cell<usize> = const { Cell::new(0) };
    /// Optional pending [`HeavyStepHandle`] installed by [`HeavyStepHandle::arm_on_launch`] on a
    /// serving worker thread and armed automatically inside `GraphExec::launch` right before
    /// `cuGraphLaunch` (strictly after lazy `refresh_for_replay` / `MeasuredWindow` and strictly
    /// before `exit_collective_submit`).
    static PENDING_HEAVY_LAUNCH: RefCell<Option<HeavyStepHandle>> = const { RefCell::new(None) };
}

/// RAII guard marking the calling thread as executing a foreground serving critical path (such as
/// worker step execution or on-demand graph refresh), guaranteeing [`wait_heavy_step_idle`] and
/// heavy-step deferral loops return immediately without blocking even when another co-resident
/// epoch or replica has a heavy GPU step in flight.
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it.
pub struct ForegroundServingGuard {
    _not_send: PhantomData<*const ()>,
}

impl Drop for ForegroundServingGuard {
    fn drop(&mut self) {
        let depth = FOREGROUND_SERVING_DEPTH.get();
        debug_assert!(depth > 0);
        FOREGROUND_SERVING_DEPTH.set(depth.saturating_sub(1));
    }
}

/// Marks the calling thread as inside a foreground serving critical path until the returned guard
/// drops. Re-entrant on the same thread.
pub fn enter_foreground_serving() -> ForegroundServingGuard {
    let depth = FOREGROUND_SERVING_DEPTH.get();
    assert!(
        depth < usize::MAX,
        "foreground serving guard re-entrancy overflow"
    );
    FOREGROUND_SERVING_DEPTH.set(depth + 1);
    ForegroundServingGuard {
        _not_send: PhantomData,
    }
}

/// RAII guard marking an in-flight heavy GPU step (such as a large prefill or media forward) so
/// background/teardown implicit-sync CUDA driver calls defer outside `driver_gate` across the
/// process until the heavy step completes.
///
/// `Send + Sync`: may be created on the submitting worker thread and dropped on a completion
/// lander thread the instant the GPU finishes. Must never be held across `reclaim::flush()`.
pub struct HeavyStepGuard {
    token: u64,
}

impl Drop for HeavyStepGuard {
    fn drop(&mut self) {
        HEAVY_STEP_GATE.exit(self.token);
    }
}

/// Marks one heavy GPU step as in flight until the returned [`HeavyStepGuard`] drops.
///
/// `_device` is accepted for caller clarity; tracking is process-wide because `libcuda.so`
/// implicit-sync driver locks and `PORTABLE` host registrations span all devices in the process.
pub fn enter_heavy_step(_device: DeviceId) -> HeavyStepGuard {
    let token = HEAVY_STEP_GATE.enter();
    HeavyStepGuard { token }
}

/// Lifecycle state of one [`HeavyStepHandle`] coordinating launch-boundary arming on the worker
/// thread with asynchronous completion release on a lander thread.
enum HeavyStepHandleState {
    Pending(DeviceId),
    Armed(HeavyStepGuard),
    Released,
}

/// Thread-safe handle coordinating a single heavy GPU step (`Pending -> Armed -> Released`).
///
/// Installed via [`Self::arm_on_launch`] before calling `Runner::start` / `Runner::execute`, armed
/// automatically inside `GraphExec::launch` (strictly after lazy `refresh_for_replay` /
/// `MeasuredWindow` / `reclaim::flush()` and strictly before `cuGraphLaunch` +
/// `exit_collective_submit()`), and released by the completion lander thread (or RAII drop) the
/// instant the GPU finishes.
#[derive(Clone)]
pub struct HeavyStepHandle {
    state: Arc<Mutex<HeavyStepHandleState>>,
}

impl HeavyStepHandle {
    /// Creates a new un-armed (`Pending`) handle for a heavy step on `device`.
    #[must_use]
    pub fn new(device: DeviceId) -> Self {
        Self {
            state: Arc::new(Mutex::new(HeavyStepHandleState::Pending(device))),
        }
    }

    /// Transitions `Pending -> Armed`, entering [`HeavyStepGate`]. Idempotent once armed or
    /// already released (so an early GPU completion on the lander thread never leaks a guard).
    pub fn arm(&self) {
        let mut state = crate::lock(&self.state);
        if let HeavyStepHandleState::Pending(device) = *state {
            *state = HeavyStepHandleState::Armed(enter_heavy_step(device));
        }
    }

    /// Transitions `Pending | Armed -> Released`, dropping any [`HeavyStepGuard`] outside the
    /// handle mutex. Idempotent.
    pub fn release(&self) {
        let guard = {
            let mut state = crate::lock(&self.state);
            match std::mem::replace(&mut *state, HeavyStepHandleState::Released) {
                HeavyStepHandleState::Armed(guard) => Some(guard),
                HeavyStepHandleState::Pending(_) | HeavyStepHandleState::Released => None,
            }
        };
        drop(guard);
    }

    /// Installs this handle on the calling thread so the next `GraphExec::launch` arms it right
    /// before `cuGraphLaunch` and strictly before `exit_collective_submit()`.
    #[must_use]
    pub fn arm_on_launch(&self) -> HeavyStepLaunchScope {
        let previous = PENDING_HEAVY_LAUNCH.with(|cell| cell.borrow_mut().replace(self.clone()));
        HeavyStepLaunchScope {
            previous,
            _not_send: PhantomData,
        }
    }
}

/// `!Send` RAII scope restoring the thread's pending heavy-step launch hook on drop.
pub struct HeavyStepLaunchScope {
    previous: Option<HeavyStepHandle>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for HeavyStepLaunchScope {
    fn drop(&mut self) {
        let previous = self.previous.take();
        PENDING_HEAVY_LAUNCH.with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }
}

/// Arms the calling thread's pending [`HeavyStepHandle`] (if any) on the `GraphExec::launch`
/// boundary. Fast path on decode/non-heavy steps is a single thread-local `Option::is_none` check.
#[inline]
pub(crate) fn arm_pending_heavy_step() {
    let pending = PENDING_HEAVY_LAUNCH.with(|cell| cell.borrow_mut().take());
    if let Some(handle) = pending {
        handle.arm();
    }
}

/// Returns whether the calling thread should defer background implicit-sync driver ops across
/// active heavy GPU steps (false for foreground serving threads, threads already inside
/// `driver_gate` Side B, and process-exit discard).
#[inline]
fn caller_defers_heavy_steps() -> bool {
    FOREGROUND_SERVING_DEPTH.get() == 0
        && LOCK_STATE.get().driver_op_depth == 0
        && !crate::reclaim::discarding()
}

/// Bounded deferral budget shared across one background driver op's wait-and-retry loop so total
/// heavy-step deferral never resets across retries and strictly terminates within
/// [`HEAVY_STEP_WAIT_TIMEOUT`].
///
/// Escalates from passive waiting to an RAII heavy-step drain ticket once
/// [`HEAVY_STEP_PASSIVE_WAIT`] elapses with heavy steps still continuously active, holding the
/// drain ticket across the microsecond handoff into `driver_gate` Side B and releasing it on drop.
pub(crate) struct HeavyDeferBudget {
    passive_deadline: Instant,
    deadline: Instant,
    armed_drain: bool,
}

impl HeavyDeferBudget {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            passive_deadline: now + HEAVY_STEP_PASSIVE_WAIT,
            deadline: now + HEAVY_STEP_WAIT_TIMEOUT,
            armed_drain: false,
        }
    }

    #[inline]
    pub(crate) fn should_defer(&self) -> bool {
        caller_defers_heavy_steps() && Instant::now() < self.deadline
    }

    /// Parks outside all driver/serializer locks until process-wide heavy GPU steps drain to zero
    /// or this budget expires.
    pub(crate) fn wait_idle(&mut self) {
        if self.should_defer() {
            HEAVY_STEP_GATE.wait_idle_budget(
                self.passive_deadline,
                self.deadline,
                &mut self.armed_drain,
            );
        }
    }
}

impl Drop for HeavyDeferBudget {
    fn drop(&mut self) {
        if self.armed_drain {
            self.armed_drain = false;
            HEAVY_STEP_GATE.exit_drain();
        }
    }
}

/// Defers a background/teardown implicit-sync CUDA driver call while a heavy GPU step is executing
/// on any device in this process.
///
/// Returns immediately without locking when:
/// - the calling thread is inside [`enter_foreground_serving`] (foreground critical path);
/// - the calling thread already holds `driver_gate` Side B (`driver_op_depth > 0`);
/// - the calling thread itself created an active [`HeavyStepGuard`] (no self-block);
/// - no heavy step is currently active anywhere in the process (lock-free atomic fast path); or
/// - process-exit discard (`reclaim::discarding()`) is active.
///
/// Must be called outside `driver_gate` and leaf driver serializer locks so parked callers never
/// block foreground collective submissions.
pub fn wait_heavy_step_idle(_device: DeviceId) {
    let mut budget = HeavyDeferBudget::new();
    budget.wait_idle();
}

/// Pauses a foreground worker BEFORE preparing or launching a *new* heavy GPU step when a
/// background implicit-sync driver op has escalated past [`HEAVY_STEP_PASSIVE_WAIT`] into the
/// heavy-step drain barrier.
///
/// Must be called strictly outside `LaunchBarrier`, `align_union_bucket`, `driver_gate`,
/// `capture_plan_gate`, and leaf driver serializer locks, and ONLY for heavy GPU steps (never for
/// decode steps). Fast path when no background op is draining is a single lock-free atomic load.
pub fn wait_heavy_step_drain() {
    if HEAVY_STEP_GATE.draining_fast.load(Ordering::Acquire) == 0 || crate::reclaim::discarding() {
        return;
    }
    let ts = LOCK_STATE.get();
    if BG_DEPTH.get() > 0 || ts.capture_depth > 0 || ts.plan_depth > 0 || ts.driver_op_depth > 0 {
        return;
    }
    HEAVY_STEP_GATE.wait_drain_until(Instant::now() + HEAVY_DRAIN_PAUSE_TIMEOUT);
}

/// RAII guard for the process-wide single-lane serving-priority background driver lane obtained
/// via [`enter_background`] or [`try_enter_background`].
///
/// Serializes heavy background RM/VMM/planning/instantiation work to one active operation across
/// all local ranks and co-resident slots while deferring to active or waiting serving collective
/// submissions ([`enter_collective_submit`]) via condvar notification without blind sleeping.
///
/// Re-entrant on the same thread. Must be acquired outside [`enter_capture`], [`enter_plan`],
/// `private::lock_device_window`, [`enter_driver_op`], and [`enter_collective_submit`]. Must NEVER
/// be held across blocking Storage Server RPCs (`reserve*`, `MeasuredWindow`, `request_reclaim`),
/// and must NEVER be acquired by memory teardown / reclaim paths (which defer to serving via
/// [`enter_driver_op`] alone).
pub struct BackgroundGuard {
    _not_send: PhantomData<*const ()>,
}

impl Drop for BackgroundGuard {
    fn drop(&mut self) {
        let depth = BG_DEPTH.get();
        debug_assert!(depth > 0);
        let next = depth.saturating_sub(1);
        BG_DEPTH.set(next);
        if next == 0 {
            BACKGROUND_LANE.release();
        }
    }
}

fn assert_background_lock_order() {
    let ts = LOCK_STATE.get();
    assert!(
        ts.capture_depth == 0 && ts.plan_depth == 0 && ts.driver_op_depth == 0,
        "background lane violated lock order (must be acquired outside capture/plan/driver_op): {ts:?}"
    );
}

fn try_reenter_background() -> Option<BackgroundGuard> {
    let depth = BG_DEPTH.get();
    if depth > 0 {
        assert!(depth < usize::MAX, "background lane re-entrancy overflow");
        BG_DEPTH.set(depth + 1);
        return Some(BackgroundGuard {
            _not_send: PhantomData,
        });
    }
    None
}

/// Enters the process-wide single-lane serving-priority background driver lane unconditionally,
/// attributing the hold to static `tag` and caller location (`"tag@file:line"`).
///
/// Re-entrant on the same thread. Defers via condvar whenever serving collective submissions are
/// active or waiting.
#[track_caller]
pub fn enter_background(tag: &'static str) -> BackgroundGuard {
    if let Some(guard) = try_reenter_background() {
        return guard;
    }

    assert_background_lock_order();
    let _ = BACKGROUND_LANE.acquire(tag, Location::caller(), None);
    BG_DEPTH.set(1);
    let guard = BackgroundGuard {
        _not_send: PhantomData,
    };
    let _ = GATE.wait_serving_idle(None);
    guard
}

/// Enters the process-wide single-lane serving-priority background driver lane unless `cancelled`
/// becomes `true` before the lane is acquired (returning `None` on cancellation), attributing the
/// hold to static `tag` and caller location (`"tag@file:line"`).
///
/// Re-entrant on the same thread: nested calls on a thread already holding [`BackgroundGuard`]
/// always succeed. Call [`notify_background_waiters`] after setting `cancelled` to wake parked
/// threads immediately without polling.
#[track_caller]
pub fn try_enter_background(tag: &'static str, cancelled: &AtomicBool) -> Option<BackgroundGuard> {
    if let Some(guard) = try_reenter_background() {
        return Some(guard);
    }

    assert_background_lock_order();
    if cancelled.load(Ordering::Acquire) {
        return None;
    }
    if !BACKGROUND_LANE.acquire(tag, Location::caller(), Some(cancelled)) {
        return None;
    }
    BG_DEPTH.set(1);
    let guard = BackgroundGuard {
        _not_send: PhantomData,
    };

    // Defer cleanly on `GATE` if a live serving collective submission is active or waiting,
    // releasing `BACKGROUND_LANE` automatically via `guard` if cancelled while waiting.
    if !GATE.wait_serving_idle(Some(cancelled)) {
        drop(guard);
        return None;
    }
    Some(guard)
}

/// Wakes any thread currently waiting in [`try_enter_background`] so a newly-set `cancelled` flag
/// is observed immediately without polling or sleep.
pub fn notify_background_waiters() {
    BACKGROUND_LANE.notify_all();
    GATE.notify_waiters();
}

/// RAII guard for an active CUDA stream capture obtained via [`enter_capture`].
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it so thread-local lock
/// depths remain consistent with the process-wide gate.
pub struct CaptureGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_capture();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true) {
            CAPTURE_PLAN_GATE.exit_a(self.token);
        }
    }
}

/// RAII guard for a native planning or library-load entry obtained via [`enter_plan`].
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it.
pub(crate) struct PlanGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_plan();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(token) = self.token
        {
            CAPTURE_PLAN_GATE.exit_b(token);
        }
    }
}

/// Enters the stream-capture side of the capture/plan gate until the returned guard drops.
///
/// Re-entrant on the same thread; concurrent with other threads capturing streams; mutually
/// exclusive with native planning and library loads (`enter_plan`). Must be acquired outside
/// [`enter_driver_op`].
#[track_caller]
pub fn enter_capture() -> CaptureGuard {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_capture()
        .unwrap_or_else(|err| panic!("stream capture violated lock order: {err:?}"));
    let token = if outer {
        Some(CAPTURE_PLAN_GATE.enter_a_with(
            "capture",
            caller,
            None,
            driver_gate_wait_threshold_us(),
        ))
    } else {
        None
    };
    LOCK_STATE.set(ts);
    CaptureGuard {
        token,
        _not_send: PhantomData,
    }
}

/// Enters the planning / library-load side of the capture/plan gate until the returned guard
/// drops, attributing the hold to static `tag` and caller location (`"tag@file:line"`).
///
/// Re-entrant on the same thread; concurrent with other planning threads; mutually exclusive with
/// active stream captures ([`enter_capture`]). Must be acquired outside [`enter_driver_op`].
#[track_caller]
pub(crate) fn enter_plan(tag: &'static str) -> PlanGuard {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_plan()
        .unwrap_or_else(|err| panic!("planning/library load violated lock order: {err:?}"));
    let token = if outer {
        Some(CAPTURE_PLAN_GATE.enter_b_with(tag, caller, None, driver_gate_wait_threshold_us()))
    } else {
        None
    };
    LOCK_STATE.set(ts);
    PlanGuard {
        token,
        _not_send: PhantomData,
    }
}

/// Returns whether the current thread holds an active stream-capture guard from [`enter_capture`].
pub(crate) fn in_capture() -> bool {
    LOCK_STATE.get().in_capture()
}

/// Runs a native host-side planning callback (`hlse_plan`) under Tier-1 capture/plan mutual
/// exclusion (skipped for scratchless read-only workspace queries already inside stream capture),
/// yielding once to any active foreground [`enter_collective_submit`] before entry without holding
/// Tier-2 [`enter_driver_op`] across the callback.
///
/// Native planning callbacks (e.g. cuBLASLt heuristic benchmarking) can run for tens of
/// milliseconds on a non-blocking planning stream; holding `enter_driver_op` across the entire
/// callback stalls every live serving rank at `collective_submit` without preventing any real
/// deadlock. Stream-capture mutual exclusion remains strictly enforced by [`enter_plan`].
#[track_caller]
pub(crate) fn run_plan_gated<T>(has_scratch: bool, call: impl FnOnce() -> T) -> T {
    let needs_plan_gate = has_scratch || !in_capture();
    let _plan_gate = needs_plan_gate.then(|| enter_plan("ops_plan"));
    if needs_plan_gate {
        let _ = GATE.wait_serving_idle(None);
    }
    call()
}

/// RAII guard for a driver-syncing CUDA call obtained via [`enter_driver_op`].
///
/// Strictly `!Send` and `!Sync`: must drop on the thread that acquired it.
pub struct DriverOpGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for DriverOpGuard {
    fn drop(&mut self) {
        let mut ts = LOCK_STATE.get();
        let release = ts.exit_driver_op();
        debug_assert!(release.is_ok());
        LOCK_STATE.set(ts);
        if release == Ok(true)
            && let Some(token) = self.token
        {
            GATE.exit_b(token);
        }
    }
}

/// Enters the driver-operation side of the process-wide gate until the returned guard drops,
/// attributing the hold to static `tag` and caller location (`"tag@file:line"`).
///
/// Re-entrant on the same thread; concurrent with other threads calling `enter_driver_op`;
/// mutually exclusive with collective submission epochs.
#[track_caller]
pub fn enter_driver_op(tag: &'static str) -> DriverOpGuard {
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_driver_op()
        .unwrap_or_else(|err| panic!("driver-op entry violated lock order: {err:?}"));
    let token = if outer {
        Some(GATE.enter_b_prefer_a(tag, caller))
    } else {
        None
    };
    LOCK_STATE.set(ts);
    DriverOpGuard {
        token,
        _not_send: PhantomData,
    }
}

/// Attempts to enter `driver_gate` Side B without committing if a process-wide heavy GPU step is
/// active for a non-creator background caller and `budget` has not expired.
///
/// Foreground serving threads, re-entrant Side-B callers, process-exit discard, and callers whose
/// `budget` expired fall through to unconditional [`enter_driver_op`] and always return `Some`.
#[track_caller]
pub(crate) fn try_enter_driver_op_unless_heavy(
    tag: &'static str,
    budget: &HeavyDeferBudget,
) -> Option<DriverOpGuard> {
    if !budget.should_defer() {
        return Some(enter_driver_op(tag));
    }
    let caller = Location::caller();
    let mut ts = LOCK_STATE.get();
    let outer = ts
        .try_enter_driver_op()
        .unwrap_or_else(|err| panic!("driver-op entry violated lock order: {err:?}"));
    debug_assert!(
        outer,
        "caller_defers_heavy_steps requires driver_op_depth == 0"
    );
    let token = GATE.try_enter_b_prefer_a_unless_heavy(tag, caller, &HEAVY_STEP_GATE)?;
    LOCK_STATE.set(ts);
    Some(DriverOpGuard {
        token: Some(token),
        _not_send: PhantomData,
    })
}

/// RAII guard for a serialized leaf driver op entered with zero-TOCTOU heavy-step deferral.
///
/// Field drop order is load-bearing: `_gate` drops FIRST (waking foreground `collective_submit`),
/// then `_serial` (releasing the next queued caller).
struct SerializedHeavyDeferOp {
    _gate: DriverOpGuard,
    _serial: MutexGuard<'static, ()>,
}

impl Drop for SerializedHeavyDeferOp {
    fn drop(&mut self) {
        // Explicit `Drop` allows returning `impl Drop` while preserving field drop order
        // (`_gate` drops before `_serial`).
    }
}

/// RAII guard for a background-lane serialized leaf driver op entered with zero-TOCTOU heavy-step
/// deferral.
///
/// Field drop order is load-bearing: `_gate` drops FIRST, then `_serial`, then `_bg`.
struct BackgroundSerializedHeavyDeferOp {
    _gate: DriverOpGuard,
    _serial: MutexGuard<'static, ()>,
    _bg: BackgroundGuard,
}

impl Drop for BackgroundSerializedHeavyDeferOp {
    fn drop(&mut self) {
        // Explicit `Drop` allows returning `impl Drop` while preserving field drop order
        // (`_gate` drops before `_serial`, then `_bg`).
    }
}

/// RAII guard for a background-lane driver op entered with zero-TOCTOU heavy-step deferral.
///
/// Field drop order is load-bearing: `_gate` drops FIRST, then `_bg`.
struct BackgroundHeavyDeferOp {
    _gate: DriverOpGuard,
    _bg: BackgroundGuard,
}

impl Drop for BackgroundHeavyDeferOp {
    fn drop(&mut self) {
        // Explicit `Drop` allows returning `impl Drop` while preserving field drop order
        // (`_gate` drops before `_bg`).
    }
}

/// Acquires `serializer` and `driver_gate` Side B with zero-TOCTOU process-wide heavy-step
/// deferral: if a heavy GPU step becomes active while waiting on `serializer` or behind Side A,
/// drops `serializer` before parking on [`HeavyStepGate`] so foreground callers are never blocked.
#[track_caller]
pub(crate) fn enter_serialized_defer_heavy(
    serializer: &'static Mutex<()>,
    tag: &'static str,
) -> impl Drop {
    let mut budget = HeavyDeferBudget::new();
    loop {
        budget.wait_idle();
        let serial = crate::lock(serializer);
        if let Some(gate) = try_enter_driver_op_unless_heavy(tag, &budget) {
            return SerializedHeavyDeferOp {
                _gate: gate,
                _serial: serial,
            };
        }
        drop(serial);
    }
}

/// Acquires `background_lane`, `serializer`, and `driver_gate` Side B in strict lock order with
/// zero-TOCTOU process-wide heavy-step deferral, releasing BOTH `serializer` and `background_lane`
/// before parking on [`HeavyStepGate`] whenever a heavy GPU step becomes active mid-wait.
#[track_caller]
pub(crate) fn enter_background_serialized_defer_heavy(
    bg_tag: &'static str,
    serializer: &'static Mutex<()>,
    tag: &'static str,
) -> impl Drop {
    let mut budget = HeavyDeferBudget::new();
    loop {
        budget.wait_idle();
        let bg = enter_background(bg_tag);
        let serial = crate::lock(serializer);
        if let Some(gate) = try_enter_driver_op_unless_heavy(tag, &budget) {
            return BackgroundSerializedHeavyDeferOp {
                _gate: gate,
                _serial: serial,
                _bg: bg,
            };
        }
        drop(serial);
        drop(bg);
    }
}

/// Acquires `background_lane` and `driver_gate` Side B with zero-TOCTOU process-wide heavy-step
/// deferral, releasing `background_lane` before parking on [`HeavyStepGate`] whenever a heavy GPU
/// step becomes active mid-wait.
#[track_caller]
pub(crate) fn enter_background_driver_op_defer_heavy(
    bg_tag: &'static str,
    tag: &'static str,
) -> impl Drop {
    let mut budget = HeavyDeferBudget::new();
    loop {
        budget.wait_idle();
        let bg = enter_background(bg_tag);
        if let Some(gate) = try_enter_driver_op_unless_heavy(tag, &budget) {
            return BackgroundHeavyDeferOp {
                _gate: gate,
                _bg: bg,
            };
        }
        drop(bg);
    }
}

/// RAII guard holding `driver_gate` Side A across one `GraphExec::launch` (`cuGraphLaunch`).
///
/// Ensures single-rank (`TP=1`, e.g. `2P2D` disaggregation) launches obey the exact same
/// `driver_gate` mutual exclusion and ARM64 `HeavyStepGate` visibility handoff as multi-rank
/// `LaunchBarrier` collective launches, while cleanly nesting inside an already-held
/// `enter_collective_submit` on `TP > 1`.
pub(crate) struct GraphLaunchGuard {
    token: Option<u64>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for GraphLaunchGuard {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            GATE.exit_a(Some(token));
        }
    }
}

/// Enters `driver_gate` Side A for a `GraphExec::launch` call unless the thread already holds
/// `background_lane`, `driver_op`, or `capture` (in which case acquiring Side A would violate
/// lock ordering and this returns a no-op guard).
#[track_caller]
pub(crate) fn enter_graph_launch() -> GraphLaunchGuard {
    let ts = LOCK_STATE.get();
    if BG_DEPTH.get() > 0 || ts.driver_op_depth > 0 || ts.in_capture() {
        return GraphLaunchGuard {
            token: None,
            _not_send: PhantomData,
        };
    }
    let token = GATE.enter_a_with(
        "graph_launch",
        Location::caller(),
        None,
        driver_gate_wait_threshold_us(),
    );
    GraphLaunchGuard {
        token: Some(token),
        _not_send: PhantomData,
    }
}

/// Enters one collective submission epoch on the process-wide gate.
///
/// Must be paired with exactly one matching [`exit_collective_submit`] once every local rank of
/// the submitting TP group has returned from `cuGraphLaunch`. If waiting exceeds the gate wait
/// threshold (`HLSE_STALL_GATE_WAIT_US`, default `500 us`), invokes the registered [`SlowOpSink`]
/// with the active `enter_driver_op` holder and elapsed hold duration.
#[track_caller]
pub fn enter_collective_submit() {
    let caller = Location::caller();
    assert!(
        BG_DEPTH.get() == 0,
        "collective submission must not be entered while holding a background-lane guard"
    );
    if let Err(err) = LOCK_STATE.get().check_enter_collective_submit() {
        panic!(
            "collective submission must not be entered while holding a driver-op guard: {err:?}"
        );
    }
    let _ = GATE.enter_a_with(
        "collective_submit",
        caller,
        None,
        driver_gate_wait_threshold_us(),
    );
}

/// Exits one collective submission epoch on the process-wide gate, waking any waiting driver ops.
pub fn exit_collective_submit() {
    GATE.exit_a(None);
}

/// Lock-free intra-process pre-launch step barrier aligning local TP ranks right before
/// `cuGraphLaunch` to eliminate host-dispatch stagger at the first collective of each step.
///
/// Packs monotonic `(step + 1)` in the upper 32 bits and the arrived rank count (saturating
/// `u32`, never carrying into the step tag) in the lower 32 bits, with a bounded 2 ms spin
/// timeout so a diverging rank can never deadlock peers.
#[derive(Debug)]
pub struct StepBarrier {
    ranks: u32,
    state: AtomicU64,
}

impl StepBarrier {
    /// Creates a barrier expecting `ranks` local participants per step.
    #[must_use]
    pub fn new(ranks: usize) -> Self {
        Self {
            ranks: u32::try_from(ranks).unwrap_or(u32::MAX),
            state: AtomicU64::new(0),
        }
    }

    /// Waits briefly until all local ranks reach `step` (or a newer step supersedes it).
    pub fn arrive(&self, step: u64) {
        if self.ranks <= 1 {
            return;
        }
        let target = self.ranks;
        let tag_step = u64::from(step.wrapping_add(1) as u32);
        let tag = tag_step << 32;

        loop {
            let cur = self.state.load(Ordering::Acquire);
            let cur_step = cur >> 32;
            let next = if cur_step == tag_step {
                let count = (cur as u32).saturating_add(1);
                tag | u64::from(count)
            } else if cur_step < tag_step {
                tag | 1
            } else {
                return;
            };
            if self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if (next as u32) >= target {
                    return;
                }
                break;
            }
        }

        // Spin tightly for up to 2 ms; throttle clock reads so the spin loop stays light.
        let deadline = Instant::now() + Duration::from_millis(2);
        let mut spins: u32 = 0;
        loop {
            let cur = self.state.load(Ordering::Acquire);
            if (cur >> 32) != tag_step || (cur as u32) >= target {
                return;
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(64) && Instant::now() >= deadline {
                return;
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::Location;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::Gate;

    fn test_gate() -> Gate {
        Gate::new("collective_submit", "driver_op")
    }

    #[test]
    fn collective_submit_and_driver_ops_are_strictly_mutually_exclusive() {
        let gate = Arc::new(test_gate());
        let active_submits = Arc::new(AtomicUsize::new(0));
        let active_drivers = Arc::new(AtomicUsize::new(0));
        let overlap_detected = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let gate = Arc::clone(&gate);
            let active_submits = Arc::clone(&active_submits);
            let active_drivers = Arc::clone(&active_drivers);
            let overlap_detected = Arc::clone(&overlap_detected);
            handles.push(thread::spawn(move || {
                for _ in 0..300 {
                    let tok = gate.enter_a_with("a", Location::caller(), None, u64::MAX);
                    active_submits.fetch_add(1, Ordering::AcqRel);
                    if active_drivers.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_submits.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_a(Some(tok));
                }
            }));
        }

        for _ in 0..4 {
            let gate = Arc::clone(&gate);
            let active_submits = Arc::clone(&active_submits);
            let active_drivers = Arc::clone(&active_drivers);
            let overlap_detected = Arc::clone(&overlap_detected);
            handles.push(thread::spawn(move || {
                for _ in 0..300 {
                    let tok = gate.enter_b_with("b", Location::caller(), None, u64::MAX);
                    active_drivers.fetch_add(1, Ordering::AcqRel);
                    if active_submits.load(Ordering::Acquire) > 0 {
                        overlap_detected.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    active_drivers.fetch_sub(1, Ordering::AcqRel);
                    gate.exit_b(tok);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker completed cleanly");
        }
        assert!(
            !overlap_detected.load(Ordering::Acquire),
            "collective submit and driver op overlapped"
        );
    }

    #[test]
    fn staggered_driver_ops_do_not_starve_waiting_collective_submit() {
        let gate = Arc::new(test_gate());
        let (first_entered_tx, first_entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_first_tx, release_first_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            let tok = g1.enter_b_with("first", Location::caller(), None, u64::MAX);
            first_entered_tx.send(()).unwrap();
            release_first_rx.recv().unwrap();
            g1.exit_b(tok);
        });
        first_entered_rx.recv().unwrap();

        let submit_done = Arc::new(AtomicBool::new(false));
        let submit_done_c = Arc::clone(&submit_done);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            let tok = g2.enter_a_with("submit", Location::caller(), None, u64::MAX);
            submit_done_c.store(true, Ordering::Release);
            g2.exit_a(Some(tok));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a == 0 {
            assert!(Instant::now() < deadline, "submit waiter did not register");
            thread::sleep(Duration::from_millis(1));
        }

        let late_driver_ran_before_submit = Arc::new(AtomicBool::new(false));
        let late_flag = Arc::clone(&late_driver_ran_before_submit);
        let submit_done_obs = Arc::clone(&submit_done);
        let g3 = Arc::clone(&gate);
        let t3 = thread::spawn(move || {
            let tok = g3.enter_b_with("late", Location::caller(), None, u64::MAX);
            if !submit_done_obs.load(Ordering::Acquire) {
                late_flag.store(true, Ordering::Release);
            }
            g3.exit_b(tok);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_b == 0 {
            assert!(Instant::now() < deadline, "late driver op did not block");
            thread::sleep(Duration::from_millis(1));
        }

        release_first_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        t3.join().unwrap();

        assert!(
            !late_driver_ran_before_submit.load(Ordering::Acquire),
            "late driver op jumped ahead of waiting collective submit"
        );
    }

    #[test]
    fn reentrant_enter_driver_op_does_not_self_deadlock() {
        let outer = super::enter_driver_op("test");
        let inner = super::enter_driver_op("test");
        drop(inner);
        drop(outer);
    }

    #[test]
    fn capture_and_plan_guards_are_reentrant_and_mutually_exclusive() {
        assert!(!super::in_capture());
        {
            let outer = super::enter_capture();
            assert!(super::in_capture());
            let inner = super::enter_capture();
            assert!(super::in_capture());
            drop(inner);
            assert!(super::in_capture());
            drop(outer);
        }
        assert!(!super::in_capture());

        {
            let outer = super::enter_plan("test");
            let inner = super::enter_plan("test");
            drop(inner);
            drop(outer);
        }

        let active_captures = Arc::new(AtomicUsize::new(0));
        let active_plans = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for _ in 0..3 {
            let ac = Arc::clone(&active_captures);
            let ap = Arc::clone(&active_plans);
            let ov = Arc::clone(&overlap);
            handles.push(thread::spawn(move || {
                for _ in 0..200 {
                    let _g = super::enter_capture();
                    ac.fetch_add(1, Ordering::AcqRel);
                    if ap.load(Ordering::Acquire) > 0 {
                        ov.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    ac.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for _ in 0..3 {
            let ac = Arc::clone(&active_captures);
            let ap = Arc::clone(&active_plans);
            let ov = Arc::clone(&overlap);
            handles.push(thread::spawn(move || {
                for _ in 0..200 {
                    let _g = super::enter_plan("test");
                    ap.fetch_add(1, Ordering::AcqRel);
                    if ac.load(Ordering::Acquire) > 0 {
                        ov.store(true, Ordering::Release);
                    }
                    thread::yield_now();
                    ap.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for h in handles {
            h.join().expect("worker completed cleanly");
        }
        assert!(
            !overlap.load(Ordering::Acquire),
            "capture and plan overlapped"
        );
    }

    #[test]
    fn prefer_a_driver_op_never_blocks_waiting_collective_submit() {
        let gate = Arc::new(test_gate());
        let (b_entered_tx, b_entered_rx) = std::sync::mpsc::sync_channel(1);
        let (b_release_tx, b_release_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            let tok = g1.enter_b_prefer_a("first", Location::caller());
            b_entered_tx.send(()).unwrap();
            b_release_rx.recv().unwrap();
            g1.exit_b(tok);
        });
        b_entered_rx.recv().unwrap();

        let a_ran = Arc::new(AtomicBool::new(false));
        let a_ran_c = Arc::clone(&a_ran);
        let g2 = Arc::clone(&gate);
        let t2 = thread::spawn(move || {
            let tok = g2.enter_a_with("submit", Location::caller(), None, u64::MAX);
            a_ran_c.store(true, Ordering::Release);
            g2.exit_a(Some(tok));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a == 0 {
            assert!(Instant::now() < deadline, "side A waiter did not register");
            thread::sleep(Duration::from_millis(1));
        }

        let b2_jumped = Arc::new(AtomicBool::new(false));
        let b2_jumped_c = Arc::clone(&b2_jumped);
        let a_obs = Arc::clone(&a_ran);
        let g3 = Arc::clone(&gate);
        let t3 = thread::spawn(move || {
            let tok = g3.enter_b_prefer_a("late", Location::caller());
            if !a_obs.load(Ordering::Acquire) {
                b2_jumped_c.store(true, Ordering::Release);
            }
            g3.exit_b(tok);
        });

        // Give `t3` time to park on `waiters_a > 0`; it must NOT register `waiters_b` or flip
        // `prefer_a` while Side A is waiting.
        thread::sleep(Duration::from_millis(5));
        assert_eq!(crate::lock(&gate.state).gate.waiters_b, 0);

        b_release_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        t3.join().unwrap();
        assert!(!b2_jumped.load(Ordering::Acquire));
    }

    #[test]
    fn background_lane_serializes_concurrent_ops_and_is_reentrant() {
        {
            let outer = super::enter_background("test");
            let cancelled = AtomicBool::new(true);
            // Nested re-entry succeeds even if an inner cancel flag is set, and obeys lock order
            // with `enter_plan` and `enter_driver_op`.
            let inner = super::try_enter_background("test", &cancelled);
            assert!(inner.is_some());
            {
                let _plan = super::enter_plan("test");
                let _driver = super::enter_driver_op("test");
            }
            drop(inner);
            drop(outer);
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    for _ in 0..40 {
                        let _bg = super::enter_background("test");
                        let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                        peak.fetch_max(now, Ordering::AcqRel);
                        thread::yield_now();
                        active.fetch_sub(1, Ordering::AcqRel);
                        completed.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(completed.load(Ordering::Acquire), 160);
        assert_eq!(
            peak.load(Ordering::Acquire),
            1,
            "background lane must serialize heavy RM/planning ops to one active thread"
        );
    }

    #[test]
    fn background_lane_defers_to_active_serving_and_wakes_on_cancel() {
        use super::BackgroundLane;

        // Exercise isolated `Gate` + `BackgroundLane` instances so parallel lib tests sharing the
        // process-wide `GATE` can never perturb timing assertions.
        let gate = Arc::new(test_gate());
        let lane = Arc::new(BackgroundLane::new());

        // 1. Serving priority: a background thread that acquired the lane defers cleanly on
        // `gate.wait_serving_idle` while Side A is active, and proceeds as soon as Side A exits.
        let tok_a = gate.enter_a_with("serving", Location::caller(), None, u64::MAX);
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_entered_c = Arc::clone(&bg_entered);
        let g1 = Arc::clone(&gate);
        let l1 = Arc::clone(&lane);
        let waiter = thread::spawn(move || {
            assert!(l1.acquire("bg", Location::caller(), None));
            assert!(g1.wait_serving_idle(None));
            bg_entered_c.store(true, Ordering::Release);
            l1.release();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.deferred_b.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "background waiter did not park on gate"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !bg_entered.load(Ordering::Acquire),
            "background lane entered while serving collective submit was active"
        );
        gate.exit_a(Some(tok_a));
        waiter.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));

        // 2. Cancellation while blocked behind active serving wakes immediately via
        // `notify_waiters()` without leaving `deferred_b` or `lane` wedged.
        let tok_a2 = gate.enter_a_with("serving", Location::caller(), None, u64::MAX);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_c = Arc::clone(&cancelled);
        let g2 = Arc::clone(&gate);
        let l2 = Arc::clone(&lane);
        let cancel_waiter = thread::spawn(move || {
            if !l2.acquire("bg", Location::caller(), Some(&cancel_c)) {
                return false;
            }
            let ok = g2.wait_serving_idle(Some(&cancel_c));
            l2.release();
            ok
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.deferred_b.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "cancellable waiter did not park on gate"
            );
            thread::sleep(Duration::from_millis(1));
        }
        cancelled.store(true, Ordering::Release);
        gate.notify_waiters();
        assert!(
            !cancel_waiter.join().unwrap(),
            "cancelled wait_serving_idle must return false"
        );
        assert_eq!(gate.deferred_b.load(Ordering::Acquire), 0);
        gate.exit_a(Some(tok_a2));

        // 3. Cancellation while queued behind an active background holder also wakes immediately
        // through the public `try_enter_background` + `notify_background_waiters` entry points.
        let holder_guard = super::enter_background("test");
        let cancelled2 = Arc::new(AtomicBool::new(false));
        let cancel2_c = Arc::clone(&cancelled2);
        let queued_waiter =
            thread::spawn(move || super::try_enter_background("test", &cancel2_c).is_some());
        thread::sleep(Duration::from_millis(5));
        cancelled2.store(true, Ordering::Release);
        super::notify_background_waiters();
        assert!(
            !queued_waiter.join().unwrap(),
            "cancelled queued try_enter_background must return None"
        );
        drop(holder_guard);

        let _post = super::enter_background("test");
    }

    #[test]
    fn serving_wait_on_driver_op_records_holder_tag_location_and_hold_duration() {
        static CAPTURED: std::sync::Mutex<Vec<(&'static str, u64, String, String)>> =
            std::sync::Mutex::new(Vec::new());

        fn capture_sink(op: &'static str, wall_us: u64, holder: &str, caller: &Location<'static>) {
            crate::lock(&CAPTURED).push((
                op,
                wall_us,
                holder.to_owned(),
                format!("{}:{}", caller.file(), caller.line()),
            ));
        }

        crate::lock(&CAPTURED).clear();
        let gate = Arc::new(test_gate());
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);

        let g1 = Arc::clone(&gate);
        let holder = thread::spawn(move || {
            let tok = g1.enter_b_prefer_a("cuMemHostRegister_v2", Location::caller());
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            g1.exit_b(tok);
        });
        entered_rx.recv().unwrap();

        let g2 = Arc::clone(&gate);
        let waiter = thread::spawn(move || {
            let tok = g2.enter_a_with(
                "collective_submit",
                Location::caller(),
                Some(capture_sink),
                1_000,
            );
            g2.exit_a(Some(tok));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&gate.state).gate.waiters_a == 0 {
            assert!(Instant::now() < deadline, "waiter did not register");
            thread::yield_now();
        }
        // Hold past the 1 ms threshold so `SlowOpSink` triggers deterministically.
        let hold_cv = std::sync::Condvar::new();
        let hold_mu = std::sync::Mutex::new(false);
        let _ = hold_cv.wait_timeout(crate::lock(&hold_mu), Duration::from_millis(10));
        release_tx.send(()).unwrap();

        holder.join().unwrap();
        waiter.join().unwrap();

        let events = crate::lock(&CAPTURED);
        assert_eq!(events.len(), 1);
        let (op, wait_us, holder_str, caller_str) = &events[0];
        assert_eq!(*op, "collective_submit");
        assert!(*wait_us >= 1_000, "unexpected wait_us: {wait_us}");
        assert!(
            holder_str.starts_with("cuMemHostRegister_v2@")
                && holder_str.contains("driver_gate.rs:")
                && holder_str.contains("(held "),
            "unexpected holder attribution: {holder_str}"
        );
        assert!(
            caller_str.contains("driver_gate.rs:"),
            "unexpected caller attribution: {caller_str}"
        );
    }

    #[test]
    fn gate_guards_are_not_send_and_reject_lock_order_violations() {
        // Compile-time proof that none of the thread-local gate guards implement `Send`.
        trait NotSend {
            const IS_SEND: bool = false;
        }
        impl<T: ?Sized> NotSend for T {}
        struct CheckSend<T>(std::marker::PhantomData<T>);
        impl<T: Send> CheckSend<T> {
            const IS_SEND: bool = true;
        }
        const {
            assert!(CheckSend::<u8>::IS_SEND);
            assert!(!CheckSend::<super::BackgroundGuard>::IS_SEND);
            assert!(!CheckSend::<super::CaptureGuard>::IS_SEND);
            assert!(!CheckSend::<super::PlanGuard>::IS_SEND);
            assert!(!CheckSend::<super::DriverOpGuard>::IS_SEND);
        }

        // Entering `plan` inside `driver_op` violates `capture_plan_gate < driver_gate` and must
        // panic deterministically without corrupting the outer guard's thread-local depth.
        let result = std::panic::catch_unwind(|| {
            let _driver = super::enter_driver_op("outer_op");
            let _plan = super::enter_plan("illegal_inner_plan");
        });
        assert!(result.is_err());

        // Thread-local depths were cleanly unwound when `_driver` dropped, so normal acquisition
        // succeeds afterward.
        let _bg = super::enter_background("recovery_bg");
        let _plan = super::enter_plan("recovery_plan");
        let _driver = super::enter_driver_op("recovery_op");
    }

    #[test]
    fn reclaim_driver_op_completes_while_background_lane_is_held_and_defers_to_serving() {
        use super::BackgroundLane;

        // 1. Live process-wide contract: while thread A holds `BACKGROUND_LANE` and waits on a
        // condvar (simulating a thread waiting on in-process reclaim), thread B executing a VMM
        // reclaim chunk via `enter_driver_op` completes immediately without queuing on
        // `BACKGROUND_LANE` and wakes thread A (zero AB-BA deadlock).
        let (bg_held_tx, bg_held_rx) = std::sync::mpsc::sync_channel(1);
        let reclaim_state = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let reclaim_waiter = Arc::clone(&reclaim_state);

        let bg_holder = thread::spawn(move || {
            let _bg = super::enter_background("simulated_bg_holder");
            bg_held_tx.send(()).unwrap();
            let (lock, cv) = &*reclaim_waiter;
            let mut done = crate::lock(lock);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !*done {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !remaining.is_zero(),
                    "reclaim thread deadlocked against BACKGROUND_LANE holder"
                );
                let (guard, timeout) = cv
                    .wait_timeout(done, remaining)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                done = guard;
                assert!(
                    !timeout.timed_out() || *done,
                    "reclaim thread deadlocked against BACKGROUND_LANE holder"
                );
            }
        });

        bg_held_rx.recv().unwrap();
        let reclaim_worker = thread::spawn(move || {
            let _op = super::enter_driver_op("cuMemUnmap");
            drop(_op);
            let (lock, cv) = &*reclaim_state;
            *crate::lock(lock) = true;
            cv.notify_one();
        });

        reclaim_worker.join().unwrap();
        bg_holder.join().unwrap();

        // 2. Serving priority preserved: even without `BACKGROUND_LANE`, reclaim (`enter_b_prefer_a`)
        // still strictly defers while a serving collective (`enter_a_with`) is active, then
        // completes as soon as serving exits even while `BackgroundLane` remains held.
        let gate = Arc::new(test_gate());
        let lane = Arc::new(BackgroundLane::new());
        assert!(lane.acquire("bg", Location::caller(), None));
        let tok_a = gate.enter_a_with("collective_submit", Location::caller(), None, u64::MAX);

        let unmap_done = Arc::new(AtomicBool::new(false));
        let unmap_done_c = Arc::clone(&unmap_done);
        let g = Arc::clone(&gate);
        let reclaim = thread::spawn(move || {
            let tok_b = g.enter_b_prefer_a("cuMemUnmap", Location::caller());
            unmap_done_c.store(true, Ordering::Release);
            g.exit_b(tok_b);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.deferred_b.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "reclaim op did not defer behind active serving collective"
            );
            thread::yield_now();
        }
        assert!(
            !unmap_done.load(Ordering::Acquire),
            "reclaim op must not enter while serving collective is active"
        );

        gate.exit_a(Some(tok_a));
        reclaim.join().unwrap();
        assert!(unmap_done.load(Ordering::Acquire));
        lane.release();
    }

    /// Repeated arrivals on the same step saturate the low 32-bit arrival count and never carry
    /// into the upper 32-bit monotonic step tag.
    #[test]
    fn step_barrier_over_255_arrivals_never_corrupts_step_tag() {
        let barrier = super::StepBarrier::new(2);
        // Simulate 300 arrivals on step 1: after reaching target 2 each returns immediately, and
        // the step tag stays pinned at (1 + 1) == 2.
        barrier.state.store((2_u64 << 32) | 2, Ordering::Release);
        for _ in 0..300 {
            barrier.arrive(1);
        }
        let packed = barrier.state.load(Ordering::Acquire);
        assert_eq!(packed >> 32, 2);
        assert_eq!(packed as u32, 302);
    }

    #[test]
    fn step_barrier_aligns_two_local_ranks_and_advances_across_steps() {
        let barrier = Arc::new(super::StepBarrier::new(2));
        let step1_entered = Arc::new(AtomicUsize::new(0));
        let step1_released = Arc::new(AtomicUsize::new(0));

        let b1 = Arc::clone(&barrier);
        let e1 = Arc::clone(&step1_entered);
        let r1 = Arc::clone(&step1_released);
        let peer = thread::spawn(move || {
            e1.fetch_add(1, Ordering::AcqRel);
            b1.arrive(1);
            r1.fetch_add(1, Ordering::AcqRel);
            b1.arrive(2);
        });

        // Wait until peer is entering step 1, then release both ranks together across steps 1 and 2.
        while step1_entered.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
        barrier.arrive(1);
        step1_released.fetch_add(1, Ordering::AcqRel);
        barrier.arrive(2);
        peer.join().unwrap();

        assert_eq!(step1_released.load(Ordering::Acquire), 2);
        let packed = barrier.state.load(Ordering::Acquire);
        assert_eq!(packed >> 32, 3);
        assert_eq!(packed as u32, 2);

        // Single-rank barriers return immediately without modifying state.
        let single = super::StepBarrier::new(1);
        single.arrive(10);
        assert_eq!(single.state.load(Ordering::Acquire), 0);
    }

    #[test]
    fn run_plan_gated_does_not_block_collective_submit_while_keeping_capture_exclusion() {
        // 1. While a long-running native plan callback executes inside `run_plan_gated(true, ..)`,
        //    foreground `enter_collective_submit` / `exit_collective_submit` must proceed
        //    immediately without blocking on `ops_plan`.
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let plan_thread = thread::spawn(move || {
            super::run_plan_gated(true, || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                42_u32
            })
        });
        entered_rx.recv().unwrap();

        let (submit_done_tx, submit_done_rx) = std::sync::mpsc::sync_channel(1);
        let submit_thread = thread::spawn(move || {
            super::enter_collective_submit();
            super::exit_collective_submit();
            submit_done_tx.send(()).unwrap();
        });
        assert!(
            submit_done_rx.recv_timeout(Duration::from_secs(2)).is_ok(),
            "collective_submit must not block while run_plan_gated is active"
        );
        submit_thread.join().unwrap();

        // 2. While `run_plan_gated(true, ..)` is still held, a concurrent `enter_capture()` must
        //    remain strictly excluded until the plan callback returns.
        let capture_entered = Arc::new(AtomicBool::new(false));
        let capture_entered_c = Arc::clone(&capture_entered);
        let (cap_started_tx, cap_started_rx) = std::sync::mpsc::sync_channel(1);
        let capture_thread = thread::spawn(move || {
            cap_started_tx.send(()).unwrap();
            let _cap = super::enter_capture();
            capture_entered_c.store(true, Ordering::Release);
            // 3. A scratchless workspace query already inside stream capture must not self-block.
            let nested = super::run_plan_gated(false, || 7_u32);
            assert_eq!(nested, 7);
        });
        cap_started_rx.recv().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::lock(&super::CAPTURE_PLAN_GATE.state).gate.waiters_a == 0 {
            assert!(
                Instant::now() < deadline,
                "capture waiter did not block behind active run_plan_gated"
            );
            thread::yield_now();
        }
        assert!(
            !capture_entered.load(Ordering::Acquire),
            "enter_capture must remain mutually exclusive with active run_plan_gated"
        );

        release_tx.send(()).unwrap();
        assert_eq!(plan_thread.join().unwrap(), 42);
        capture_thread.join().unwrap();
        assert!(capture_entered.load(Ordering::Acquire));
    }

    #[test]
    fn blocking_sync_uses_higher_threshold_than_driver_control_calls() {
        static EVENTS: std::sync::Mutex<Vec<(&'static str, u64)>> =
            std::sync::Mutex::new(Vec::new());

        fn record(op: &'static str, wall_us: u64, _holder: &str, _caller: &Location<'static>) {
            crate::lock(&EVENTS).push((op, wall_us));
        }

        crate::lock(&EVENTS).clear();
        let pause = |ms: u64| {
            let cv = std::sync::Condvar::new();
            let mu = std::sync::Mutex::new(false);
            let _ = cv.wait_timeout(crate::lock(&mu), Duration::from_millis(ms));
        };

        // A ~10 ms blocking GPU step wait exceeds `DEFAULT_CUDA_CALL_US` (5 ms) but must NOT fire
        // under `DEFAULT_CUDA_SYNC_US` (250 ms).
        super::timed_cuda_call_with(
            Some(record),
            "cuEventSynchronize",
            super::DEFAULT_CUDA_SYNC_US,
            Location::caller(),
            || pause(10),
        );
        assert!(
            crate::lock(&EVENTS).is_empty(),
            "normal 10 ms cuEventSynchronize must not trigger SlowOpSink"
        );

        // A ~10 ms non-sync driver call DOES fire under `DEFAULT_CUDA_CALL_US` (5 ms).
        super::timed_cuda_call_with(
            Some(record),
            "cuMemRelease",
            super::DEFAULT_CUDA_CALL_US,
            Location::caller(),
            || pause(10),
        );
        // And an anomalously slow sync that breaches its sync threshold DOES fire.
        super::timed_cuda_call_with(
            Some(record),
            "cuStreamSynchronize",
            5_000,
            Location::caller(),
            || pause(10),
        );

        let recorded = crate::lock(&EVENTS);
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, "cuMemRelease");
        assert!(recorded[0].1 >= 5_000);
        assert_eq!(recorded[1].0, "cuStreamSynchronize");
        assert!(recorded[1].1 >= 5_000);
    }

    #[test]
    fn slow_cuda_call_attributes_concurrent_driver_op_holder_without_self_attribution() {
        let gate = Arc::new(test_gate());
        let bg_lane = Arc::new(super::BackgroundLane::new());

        // When no holder is active, snapshot is empty.
        assert!(super::snapshot_active_driver_holder_from(&gate, &bg_lane).is_empty());

        // Simulate another thread holding Side B (`cuLibraryUnload`) on the isolated gate.
        let tok = gate.enter_b_prefer_a("cuLibraryUnload", Location::caller());
        let attributed = super::snapshot_active_driver_holder_from(&gate, &bg_lane);
        assert!(
            attributed.contains("cuLibraryUnload@"),
            "expected concurrent driver_op holder attribution, got {attributed:?}"
        );

        // When the calling thread itself holds `driver_op`, self-attribution is suppressed.
        let prev = super::LOCK_STATE.get();
        let mut inside = prev;
        inside.driver_op_depth = 1;
        super::LOCK_STATE.set(inside);
        let self_check = super::snapshot_active_driver_holder_from(&gate, &bg_lane);
        super::LOCK_STATE.set(prev);
        assert!(
            self_check.is_empty(),
            "holder thread must not self-attribute: {self_check:?}"
        );

        gate.exit_b(tok);
        assert!(super::snapshot_active_driver_holder_from(&gate, &bg_lane).is_empty());
    }

    /// Serializes unit tests that hold the process-wide global `HEAVY_STEP_GATE` so parallel
    /// `cargo test` threads do not observe each other's active heavy steps.
    static GLOBAL_HEAVY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn heavy_step_defers_background_ops_across_devices_until_cross_thread_guard_drops() {
        let _test_guard = crate::lock(&GLOBAL_HEAVY_TEST_LOCK);
        let dev_prefill = crate::DeviceId(61);
        let dev_decode = crate::DeviceId(62);

        let guard = super::enter_heavy_step(dev_prefill);
        let (drop_tx, drop_rx) = std::sync::mpsc::channel::<()>();
        let (lander_ready_tx, lander_ready_rx) = std::sync::mpsc::channel::<()>();
        // Move `HeavyStepGuard` to a separate lander thread to verify `Send` and cross-thread drop.
        let lander = thread::spawn(move || {
            let held = guard;
            lander_ready_tx.send(()).unwrap();
            drop_rx.recv().unwrap();
            drop(held);
        });
        lander_ready_rx.recv().unwrap();

        // A background op targeting a sibling device (`dev_decode != dev_prefill`) MUST also defer
        // because `PORTABLE` host-pin ops and global `libcuda.so` locks synchronize across devices.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let woke = Arc::new(AtomicBool::new(false));
        let woke_bg = Arc::clone(&woke);
        let bg = thread::spawn(move || {
            entered_tx.send(()).unwrap();
            super::wait_heavy_step_idle(dev_decode);
            woke_bg.store(true, Ordering::Release);
        });
        entered_rx.recv().unwrap();

        // Give the background thread a chance to enter `wait_timeout` on the condvar without
        // sleeping, confirming it does not return prematurely while `guard` is held on `dev_prefill`.
        for _ in 0..64 {
            thread::yield_now();
        }
        assert!(
            !woke.load(Ordering::Acquire),
            "background op on {dev_decode} returned while heavy step was active on {dev_prefill}"
        );

        let release_at = Instant::now();
        drop_tx.send(()).unwrap();
        lander.join().unwrap();
        bg.join().unwrap();
        assert!(woke.load(Ordering::Acquire));
        assert!(
            release_at.elapsed() < Duration::from_millis(200),
            "background waiter did not wake promptly after cross-thread guard drop"
        );
    }

    #[test]
    fn heavy_step_same_thread_foreground_and_driver_op_never_block() {
        let _test_guard = crate::lock(&GLOBAL_HEAVY_TEST_LOCK);
        let dev = crate::DeviceId(60);

        // 1. Same-thread creator exemption without `ForegroundServingGuard`.
        let guard = super::enter_heavy_step(dev);
        let t0 = Instant::now();
        super::wait_heavy_step_idle(dev);
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "creator thread must never self-block in wait_heavy_step_idle"
        );
        drop(guard);

        // 2. Another thread holds `HeavyStepGuard`, while foreground serving thread (including
        //    nested `enter_foreground_serving`) and a thread already holding `enter_driver_op`
        //    bypass deferral immediately.
        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = thread::spawn(move || {
            let _heavy = super::enter_heavy_step(dev);
            held_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        held_rx.recv().unwrap();

        {
            let _fg_outer = super::enter_foreground_serving();
            let _fg_inner = super::enter_foreground_serving();
            let t1 = Instant::now();
            super::wait_heavy_step_idle(dev);
            assert!(
                t1.elapsed() < Duration::from_millis(50),
                "foreground serving thread must never wait in wait_heavy_step_idle"
            );
        }

        {
            let _op = super::enter_driver_op("test_nested_driver_op");
            let t2 = Instant::now();
            super::wait_heavy_step_idle(dev);
            assert!(
                t2.elapsed() < Duration::from_millis(50),
                "thread holding driver_gate Side B must never wait in wait_heavy_step_idle"
            );
        }

        release_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    #[test]
    fn heavy_step_multi_rank_waits_for_final_rank_and_bounds_wait_on_timeout() {
        let gate = Arc::new(super::HeavyStepGate::new());

        // 1. Simulate a 4-rank TP4 prefill (`active == 4`). Exiting the first 3 ranks must NOT
        //    wake the waiter early while rank 4 is still running on the GPU.
        let tokens: Vec<u64> = (0..4).map(|_| gate.enter()).collect();

        let gate_bg = Arc::clone(&gate);
        let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let waiter = thread::spawn(move || {
            started_tx.send(()).unwrap();
            gate_bg.wait_idle_until(Instant::now() + Duration::from_secs(5));
            done_bg.store(true, Ordering::Release);
        });
        started_rx.recv().unwrap();

        for &tok in &tokens[..3] {
            gate.exit(tok);
            for _ in 0..32 {
                thread::yield_now();
            }
            assert!(
                !done.load(Ordering::Acquire),
                "waiter must remain deferred while any sibling rank is still in the heavy step"
            );
        }

        // Final rank completes (`active == 0`): waiter wakes immediately.
        let wake_at = Instant::now();
        gate.exit(tokens[3]);
        waiter.join().unwrap();
        assert!(done.load(Ordering::Acquire));
        assert!(
            wake_at.elapsed() < Duration::from_millis(200),
            "waiter did not wake promptly after final rank exited heavy step"
        );
        assert_eq!(gate.active_fast.load(Ordering::Acquire), 0);

        // 2. Continuous saturation never starves: `wait_idle_until` returns cleanly at deadline.
        let stuck = gate.enter();
        let gate_timeout = Arc::clone(&gate);
        let t0 = Instant::now();
        let bounded = thread::spawn(move || {
            gate_timeout.wait_idle_until(Instant::now() + Duration::from_millis(25));
        });
        bounded.join().unwrap();
        assert!(
            t0.elapsed() >= Duration::from_millis(20) && t0.elapsed() < Duration::from_millis(300),
            "bounded timeout wait did not respect deadline cleanly: {:?}",
            t0.elapsed()
        );
        gate.exit(stuck);
        assert_eq!(gate.active_fast.load(Ordering::Acquire), 0);
    }

    #[test]
    fn heavy_step_recheck_closes_collective_submit_and_serializer_toctou() {
        let _test_guard = crate::lock(&GLOBAL_HEAVY_TEST_LOCK);
        static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

        // 1. Hold `Side A` (`collective_submit`) while a background thread enters
        //    `enter_serialized_defer_heavy`, acquires `TEST_SERIAL`, and parks behind Side A.
        super::enter_collective_submit();

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let acquired = Arc::new(AtomicBool::new(false));
        let acquired_bg = Arc::clone(&acquired);
        let bg = thread::spawn(move || {
            entered_tx.send(()).unwrap();
            let _op = super::enter_serialized_defer_heavy(&TEST_SERIAL, "test_toctou_op");
            acquired_bg.store(true, Ordering::Release);
        });
        entered_rx.recv().unwrap();

        // Wait until `bg` has acquired `TEST_SERIAL` and parked inside `GATE` behind Side A.
        while TEST_SERIAL.try_lock().is_ok() {
            thread::yield_now();
        }

        // Foreground worker arms its `HeavyStepHandle` at the `GraphExec::launch` boundary
        // BEFORE releasing `exit_collective_submit()`.
        let handle = super::HeavyStepHandle::new(crate::DeviceId(0));
        let scope = handle.arm_on_launch();
        super::arm_pending_heavy_step();
        drop(scope);
        super::exit_collective_submit();

        // `bg` wakes from Side A, observes the armed heavy step inside `GATE.state`, MUST NOT
        // commit Side B, and MUST drop `TEST_SERIAL` before parking on `HEAVY_STEP_GATE`.
        let drop_wait = Instant::now();
        loop {
            if let Ok(guard) = TEST_SERIAL.try_lock() {
                drop(guard);
                break;
            }
            assert!(
                drop_wait.elapsed() < Duration::from_millis(200),
                "deferred background op failed to drop leaf serializer lock while heavy step active"
            );
            thread::yield_now();
        }
        assert!(
            !acquired.load(Ordering::Acquire),
            "background op committed Side B across exit_collective_submit into an active heavy step"
        );

        // Releasing the heavy step from another thread (lander) lets `bg` finish immediately.
        let release_at = Instant::now();
        let release_handle = handle.clone();
        let lander = thread::spawn(move || {
            release_handle.release();
        });
        lander.join().unwrap();
        bg.join().unwrap();
        assert!(acquired.load(Ordering::Acquire));
        assert!(
            release_at.elapsed() < Duration::from_millis(200),
            "deferred background op did not resume promptly after heavy step release"
        );
        assert_eq!(
            super::HEAVY_STEP_GATE.active_fast.load(Ordering::Acquire),
            0
        );
    }

    #[test]
    fn heavy_step_and_driver_gate_concurrent_stress_has_no_deadlock() {
        let _test_guard = crate::lock(&GLOBAL_HEAVY_TEST_LOCK);
        static STRESS_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let dev = crate::DeviceId(59);
        let stop = Arc::new(AtomicBool::new(false));
        let (lander_tx, lander_rx) = std::sync::mpsc::channel::<super::HeavyStepHandle>();

        // Simulated lander thread releasing `HeavyStepHandle`s asynchronously.
        let lander = thread::spawn(move || {
            for handle in lander_rx {
                thread::yield_now();
                handle.release();
            }
        });

        // Background teardown/loader/register threads exercising all three atomic deferral wrappers.
        let mut bg_handles = Vec::new();
        for idx in 0..3 {
            let stop = Arc::clone(&stop);
            bg_handles.push(thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    match idx {
                        0 => {
                            let _op = super::enter_serialized_defer_heavy(
                                &STRESS_SERIAL,
                                "stress_teardown",
                            );
                            thread::yield_now();
                        }
                        1 => {
                            let _op = super::enter_background_serialized_defer_heavy(
                                "stress_bg_pin",
                                &STRESS_SERIAL,
                                "stress_bg_pin",
                            );
                            thread::yield_now();
                        }
                        _ => {
                            let _op = super::enter_background_driver_op_defer_heavy(
                                "stress_bg_mc",
                                "stress_bg_mc",
                            );
                            thread::yield_now();
                        }
                    }
                }
            }));
        }

        // Foreground worker threads submitting both multi-rank collectives (`enter_collective_submit`
        // + nested `enter_graph_launch`) and single-rank `TP=1` graph launches (`enter_graph_launch`
        // alone), plus `wait_heavy_step_drain` before each heavy step, handing off to the lander.
        for step in 0..80_u32 {
            let _fg = super::enter_foreground_serving();
            super::wait_heavy_step_drain();
            super::wait_heavy_step_idle(dev);
            let handle = super::HeavyStepHandle::new(dev);
            let _scope = handle.arm_on_launch();
            if step.is_multiple_of(2) {
                super::enter_collective_submit();
                let _launch = super::enter_graph_launch();
                super::arm_pending_heavy_step();
                thread::yield_now();
                drop(_launch);
                super::exit_collective_submit();
            } else {
                let _launch = super::enter_graph_launch();
                super::arm_pending_heavy_step();
                thread::yield_now();
            }
            lander_tx.send(handle).unwrap();
        }

        drop(lander_tx);
        lander.join().unwrap();
        stop.store(true, Ordering::Release);
        for h in bg_handles {
            h.join().unwrap();
        }
        assert_eq!(
            super::HEAVY_STEP_GATE.active_fast.load(Ordering::Acquire),
            0
        );
        assert_eq!(
            super::HEAVY_STEP_GATE.draining_fast.load(Ordering::Acquire),
            0
        );
    }

    #[test]
    fn graph_launch_guard_excludes_side_b_and_closes_tp1_heavy_step_toctou() {
        let _test_guard = crate::lock(&GLOBAL_HEAVY_TEST_LOCK);
        static TP1_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

        // 1. Single-rank (`TP=1`) `enter_graph_launch` holds `driver_gate` Side A across
        //    `arm_pending_heavy_step()`, excluding concurrent Side-B entry and forcing Side-B
        //    waiters waking on guard drop to observe the armed `HeavyStepHandle` without TOCTOU.
        let launch_guard = super::enter_graph_launch();
        assert!(
            launch_guard.token.is_some(),
            "single-rank graph launch must acquire driver_gate Side A"
        );

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let acquired = Arc::new(AtomicBool::new(false));
        let acquired_bg = Arc::clone(&acquired);
        let bg = thread::spawn(move || {
            entered_tx.send(()).unwrap();
            let _op = super::enter_serialized_defer_heavy(&TP1_SERIAL, "test_tp1_toctou");
            acquired_bg.store(true, Ordering::Release);
        });
        entered_rx.recv().unwrap();

        while TP1_SERIAL.try_lock().is_ok() {
            thread::yield_now();
        }

        let handle = super::HeavyStepHandle::new(crate::DeviceId(0));
        let scope = handle.arm_on_launch();
        super::arm_pending_heavy_step();
        drop(scope);
        drop(launch_guard);

        let drop_wait = Instant::now();
        loop {
            if let Ok(guard) = TP1_SERIAL.try_lock() {
                drop(guard);
                break;
            }
            assert!(
                drop_wait.elapsed() < Duration::from_millis(200),
                "Side-B waiter did not drop serializer after TP=1 graph launch armed heavy step"
            );
            thread::yield_now();
        }
        assert!(
            !acquired.load(Ordering::Acquire),
            "Side-B op committed into an active TP=1 heavy step"
        );

        let release_handle = handle.clone();
        let lander = thread::spawn(move || release_handle.release());
        lander.join().unwrap();
        bg.join().unwrap();
        assert!(acquired.load(Ordering::Acquire));

        // 2. Nesting inside `enter_collective_submit` (`TP > 1`) succeeds without blocking, and
        //    calling while already holding `driver_op` or `background_lane` returns a no-op guard.
        super::enter_collective_submit();
        let nested = super::enter_graph_launch();
        assert!(nested.token.is_some());
        drop(nested);
        super::exit_collective_submit();

        {
            let _op = super::enter_driver_op("test_nested_graph_launch");
            assert!(super::enter_graph_launch().token.is_none());
        }
        {
            let _bg = super::enter_background("test_bg_graph_launch");
            assert!(super::enter_graph_launch().token.is_none());
        }
    }

    #[test]
    fn heavy_step_drain_quiesces_sustained_2p2d_prefills_without_timeout_breakout() {
        let gate = Arc::new(super::HeavyStepGate::new());

        // Simulate two dedicated `2P2D` prefill GPUs already running overlapped prefills.
        let tok_p0 = gate.enter();
        let tok_p1 = gate.enter();

        // Background op escalates immediately (`passive_deadline == now`) into the drain barrier.
        let gate_bg = Arc::clone(&gate);
        let (handed_off_tx, handed_off_rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let (release_drain_tx, release_drain_rx) = std::sync::mpsc::channel::<()>();
        let bg = thread::spawn(move || {
            let now = Instant::now();
            let mut armed_drain = false;
            gate_bg.wait_idle_budget(now, now + Duration::from_secs(5), &mut armed_drain);
            assert!(
                armed_drain,
                "clean drain to active == 0 must retain drain across Side-B handoff"
            );
            let active_seen = gate_bg.active_fast.load(Ordering::Acquire);
            let draining_seen = gate_bg.draining_fast.load(Ordering::Acquire);
            handed_off_tx.send((active_seen, draining_seen)).unwrap();
            release_drain_rx.recv().unwrap();
            gate_bg.exit_drain();
        });

        while gate.draining_fast.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }

        // A *new* heavy prefill arriving while draining must pause outside `driver_gate` until
        // the background op finishes its Side-B handoff and drops its drain ticket.
        let gate_next = Arc::clone(&gate);
        let (next_started_tx, next_started_rx) = std::sync::mpsc::channel::<()>();
        let next_resumed = Arc::new(AtomicBool::new(false));
        let next_resumed_worker = Arc::clone(&next_resumed);
        let next_prefill = thread::spawn(move || {
            next_started_tx.send(()).unwrap();
            gate_next.wait_drain_until(Instant::now() + Duration::from_secs(5));
            next_resumed_worker.store(true, Ordering::Release);
        });
        next_started_rx.recv().unwrap();
        for _ in 0..64 {
            thread::yield_now();
        }
        assert!(
            !next_resumed.load(Ordering::Acquire),
            "new heavy prefill must pause while background drain is active"
        );

        // In-flight prefills finish on their lander threads (`2 -> 1 -> 0`): `bg` wakes only at 0.
        gate.exit(tok_p0);
        for _ in 0..32 {
            thread::yield_now();
        }
        assert!(
            handed_off_rx.try_recv().is_err(),
            "draining background op must not wake while P1 prefill is still active"
        );
        gate.exit(tok_p1);

        let (active_seen, draining_seen) = handed_off_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("draining background op did not wake once in-flight prefills finished");
        assert_eq!(
            active_seen, 0,
            "background op must reach Side B with zero active heavy steps"
        );
        assert_eq!(draining_seen, 1);
        assert!(
            !next_resumed.load(Ordering::Acquire),
            "new heavy prefill must stay paused until background op drops its drain ticket"
        );

        // Releasing the drain ticket immediately resumes the paused heavy prefill worker.
        let resume_at = Instant::now();
        release_drain_tx.send(()).unwrap();
        bg.join().unwrap();
        next_prefill.join().unwrap();
        assert!(next_resumed.load(Ordering::Acquire));
        assert!(
            resume_at.elapsed() < Duration::from_millis(200),
            "paused heavy prefill did not resume promptly after drain release"
        );
        assert_eq!(gate.active_fast.load(Ordering::Acquire), 0);
        assert_eq!(gate.draining_fast.load(Ordering::Acquire), 0);

        // Timeout cleanup: if a heavy step exceeds `deadline`, `wait_idle_budget` releases its
        // drain ticket immediately so `draining_fast` never leaks.
        let tok_stuck = gate.enter();
        let gate_timeout = Arc::clone(&gate);
        let timeout_waiter = thread::spawn(move || {
            let now = Instant::now();
            let mut armed_drain = false;
            gate_timeout.wait_idle_budget(now, now + Duration::from_millis(20), &mut armed_drain);
            assert!(
                !armed_drain,
                "timed-out wait_idle_budget must release armed_drain before returning"
            );
        });
        timeout_waiter.join().unwrap();
        assert_eq!(gate.draining_fast.load(Ordering::Acquire), 0);
        gate.exit(tok_stuck);
        assert_eq!(gate.active_fast.load(Ordering::Acquire), 0);
    }
}
