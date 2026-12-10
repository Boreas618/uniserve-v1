//! The engine's colocated sanitizer: an on-demand, independent non-MPS child process that
//! verifies candidate generations and successor epochs on real captured traffic from the pure
//! host-RAM `ReplayBuffer` before anything reaches live serving.
//!
//! ## Lifecycle & Zero Serving-Stall Guarantee
//! - **On-demand launch**: Unlike the legacy resident shadow sandbox, the sanitizer does NOT
//!   leave an idle GPU-context child process resident during steady-state serving. Cold starts
//!   open admission immediately without synthetic warmup probes, and epoch switches (`HoldSanitizer`)
//!   incur zero idle-context teardown stall.
//! - **Pinned Gen 0 `GoldenRef`**: `spec.golden` stays pinned to the epoch's initial trusted
//!   Gen 0 [`GraphOptions`] across all intermediate generation commits (zero-copy read-only
//!   shared `WeightStore`, eliminating multi-generation cumulative drift). Only a new epoch
//!   (weight/format/layout change) rebuilds `GoldenRef`.
//! - **Strict real `ReplayBuffer` consumption**: Consumes ONLY real captured batches filtered by
//!   `memory_limit` and `replay_tokens`. When empty, fails fast rather than running synthetic
//!   fallback inputs.
//! - **Orderly userspace teardown**: After every verification (or on `close`), sends
//!   `Shutdown` and waits for orderly userspace destruction of runners, caches, NCCL/NVLS
//!   communicators, deferred VMM unmaps, outside-quota ledger reservations, and CUDA primary
//!   contexts (never `libc::_exit(0)` on normal shutdown).

mod group;
mod member;
pub(crate) mod numeric_gate;
pub(crate) mod poison;
mod progress;
mod published;
pub(crate) mod replay;
#[cfg(test)]
mod tests;
pub(crate) mod turnstile;
pub(crate) mod worker;

/// The launch generation the sanitizer's ranks connect to the Storage Server under: one no engine
/// launch takes (the daemon numbers those from one), so the sanitizer's connections never stand
/// for a rank of the serving epoch.
pub(super) const SANITIZER_ENGINE_ID: u64 = u64::MAX - 1;

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use hlse_core::Machine as _;
use hlse_core::sanitizer::{RunKind, SanitizerInput, SanitizerMachine, SanitizerOutput, StartKind};
use proto::config::{EngineArgs, GraphOptions};
use serde::{Deserialize, Serialize};
use service::shm::ChildSection;

use crate::storage::client::StorageLaunch;

pub(crate) use self::member::SanitizerMember;
pub(crate) use self::numeric_gate::{GateMetrics, OperatorCheck, SanitizerSettings, Verdict};
pub(crate) use self::replay::ReplayBatch;
pub(crate) use self::worker::run_sanitizer_worker;

/// Merges the parent engine's already-loaded kernel module keys into `launch.module_keys` so the
/// sanitizer child hits cached artifacts by record without regenerating requests.
pub(super) fn merge_loaded_module_keys(launch: &mut EngineArgs) {
    let loaded = crate::modules::kernels::loaded_keys();
    if !loaded.is_empty() {
        let mut merged: std::collections::BTreeSet<String> =
            std::mem::take(&mut launch.module_keys)
                .into_iter()
                .collect();
        merged.extend(loaded);
        launch.module_keys = merged.into_iter().collect();
    }
}

/// Tail bytes of sanitizer stderr retained for diagnostics.
const STDERR_TAIL: usize = 64 * 1024;

/// Specification handed to a sanitizer worker process at spawn in a sealed memfd.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SanitizerSpec {
    launch: EngineArgs,
    storage: StorageLaunch,
    /// Pinned Gen 0 `GoldenRef` graph options for this epoch (never mutated by intermediate
    /// commits).
    golden: GraphOptions,
    role: Role,
    /// Real captured serving batches from `ReplayBuffer` (strictly non-empty; zero synthetic
    /// fallback).
    batches: Vec<ReplayBatch>,
    /// Hard per-GPU byte cap enforced via the exact outside-quota ledger
    /// (`sanitizer_config.memory_limit`).
    memory_limit: u64,
    /// Effective token budget (`sanitizer_config.replay_tokens`).
    replay_tokens: usize,
    /// Pre-resolved `(Environment, Toolchain)` handed down from the parent engine's compiler so
    /// the sanitizer child skips spawning Python `hlse-compile toolchain --json` on every launch.
    pre_resolved_env: Option<(builder::Environment, builder::Toolchain)>,
    /// Parent engine's cached local NVSwitch multicast probe result for `launch.devices`, if
    /// already verified on this host, so the sanitizer child skips the throwaway
    /// `cuMulticastCreate` + `cuMemRelease` probe.
    multicast_probed: Option<bool>,
    /// Inherited `memfd` descriptor of the host [`turnstile::TurnstileHub`] passive GPU idle gate
    /// when this sanitizer shares physical GPUs with a resident `Process`.
    #[serde(default)]
    turnstile_fd: Option<i32>,
}

/// Process role in a single-host or multi-host sanitizer group.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum Role {
    Alone,
    Leader {
        instance: u64,
        members: usize,
        link: i32,
        ranks: i32,
        rendezvous: String,
    },
    Member {
        instance: u64,
        first_rank: u32,
        link: String,
        rendezvous: String,
    },
}

/// Start parameters relayed by the scheduler node to peer engines for multi-host sanitizer
/// members.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct MemberStart {
    pub instance: u64,
    pub link: String,
    pub rendezvous: String,
    /// Latest tuned [`proto::config::EngineConfig`] from the scheduler node so multi-host members
    /// always share identical replay parameters (including `chunked_prefill_size`) without racing
    /// peer control-thread retune ticks.
    pub engine_config: Box<proto::config::EngineConfig>,
    pub golden: Box<GraphOptions>,
    pub batches: Vec<ReplayBatch>,
    pub memory_limit: u64,
    pub replay_tokens: usize,
}

/// Starts and ends multi-host sanitizer members on peer hosts.
pub(crate) trait MemberHosts: Send + Sync {
    fn start_members(&self, start: &MemberStart) -> Result<()>;
    fn end_members(&self, instance: u64);
}

/// Request sent from parent engine to sanitizer child process.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum SanitizerRequest {
    /// Verify candidate `generation` (`stated`) against pinned Gen 0 `GoldenRef` (`golden`)
    /// using matched-sample `B/2` self-calibrated `NumericGate` with `tolerance` (`alpha`).
    Verify {
        generation: u64,
        stated: Box<GraphOptions>,
        golden: Box<GraphOptions>,
        tolerance: f64,
    },
    /// Compare this epoch against predecessor epoch `predecessor`'s published `GoldenRef`
    /// reference under `tolerance`.
    Succeed { predecessor: u64, tolerance: f64 },
    /// Publish this epoch's Gen 0 `GoldenRef` reference on host storage for a successor epoch.
    PublishReference,
    /// Report live per-rank progress across all hosts.
    Diagnose,
    /// Perform orderly userspace teardown and exit cleanly.
    Shutdown,
}

/// Response frame sent from sanitizer child process to parent engine.
#[derive(Debug, Serialize, Deserialize)]
enum SanitizerFrame {
    Loaded {
        init_ms: u64,
        ranks: usize,
    },
    Ready {
        suite_ms: u64,
    },
    Executing,
    Verified(Box<VerifyOutcome>),
    Succeeded(Box<Succession>),
    Ack,
    Failed {
        reason: String,
        poisoned: bool,
    },
    Diagnosis {
        standings: Vec<progress::Standing>,
        silent: Vec<String>,
    },
}

/// Result of verifying a candidate generation in the sanitizer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifyOutcome {
    pub(crate) metrics: GateMetrics,
    /// Populated ONLY offline after a `NumericGate` refusal (never gates admission).
    pub(crate) operator: Option<OperatorCheck>,
    pub(crate) verdict: Verdict,
    /// Candidate chosen tokens on scored rows of the first logit-computing rank.
    pub(crate) chosen: Vec<u32>,
    /// Candidate top-5 tokens per scored row.
    pub(crate) candidates: Vec<Vec<u32>>,
    /// Pinned Gen 0 `GoldenRef` chosen tokens on scored rows.
    pub(crate) baseline_chosen: Vec<u32>,
    /// Pinned Gen 0 `GoldenRef` top-5 tokens per scored row.
    pub(crate) baseline_candidates: Vec<Vec<u32>>,
    /// Wall time of candidate replay and judgement in milliseconds.
    pub(crate) forward_ms: u64,
    /// Total model opens across all ranks.
    pub(crate) opens: u64,
}

/// Result of cross-epoch sanitizer comparison against a predecessor epoch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum Succession {
    Judged {
        metrics: Box<GateMetrics>,
        verdict: Verdict,
        reordered: Option<String>,
    },
    Uncompared(String),
}

/// Synchronization gate guarding one sanitizer child's PID lifetime across concurrent `hold`/
/// `close` kills, member orderly-exit waits, and final `child.wait()` reaping.
///
/// Both `kill_group` and `child.wait()` run under `reaped`, so `kill_group(-pid, ...)` can never
/// target a PID after `wait()` has released it to the OS for reuse, and callers never hold
/// `Sanitizer::core` during blocking signal delivery or `/proc` inspection.
struct ChildGate {
    pid: i32,
    reaped: Mutex<bool>,
    reaped_cv: Condvar,
}

impl ChildGate {
    fn new(pid: i32) -> Self {
        Self {
            pid,
            reaped: Mutex::new(false),
            reaped_cv: Condvar::new(),
        }
    }

    fn is_reaped(&self) -> bool {
        *service::lock(&self.reaped)
    }

    fn kill_if_alive(&self, section: Option<&ChildSection>) {
        let reaped = service::lock(&self.reaped);
        if !*reaped {
            kill_group(self.pid, section);
        }
    }

    /// Runs `reap` (normally `child.wait()`) while holding `reaped` so no concurrent kill can
    /// race OS PID reuse, marks the gate reaped, and wakes all waiters. Returns `None` if already
    /// reaped.
    fn reap_with<T>(&self, reap: impl FnOnce() -> T) -> Option<T> {
        let mut reaped = service::lock(&self.reaped);
        if *reaped {
            return None;
        }
        let result = reap();
        *reaped = true;
        self.reaped_cv.notify_all();
        Some(result)
    }

    /// Waits up to `timeout` for a background reaper thread to mark this child reaped; if
    /// `timeout` expires first, kills the child's process group while still holding the lock so
    /// the kill cannot race reaping or OS PID reuse.
    fn wait_reaped_or_kill(&self, timeout: Duration, section: Option<&ChildSection>) {
        let (reaped, _) = self
            .reaped_cv
            .wait_timeout_while(service::lock(&self.reaped), timeout, |done| !*done)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !*reaped {
            kill_group(self.pid, section);
        }
    }
}

/// Registration mode distinguishing the scheduler node's leader/standalone sanitizer child from a
/// peer host's multi-host sanitizer member child in [`spawn_child`].
enum ChildRegistration<'a> {
    /// Leader or standalone child communicating with the parent engine over a Unix IPC socket pair
    /// and optionally inheriting TCP listener file descriptors for peer members.
    Leader { listeners: &'a [i32] },
    /// Peer-host member child whose lifecycle is reaped asynchronously by a dedicated reaper
    /// thread while sharing [`ChildGate`], turnstile registration, and `ChildSection` cleanup.
    Member { instance: u64, leader_link: &'a str },
}

enum ChildHandle {
    Leader {
        child: Child,
        ipc: UnixStream,
        members: Option<(Arc<dyn MemberHosts>, u64)>,
    },
    Member {
        instance: u64,
        reaper: Option<std::thread::JoinHandle<()>>,
    },
}

/// Non-blocking check whether child `pid` has exited while leaving its zombie unreaped (`WNOWAIT`)
/// so its PID remains reserved until `ChildState::reap_locked` runs under [`ChildGate`].
fn child_exited_nowait(pid: i32) -> bool {
    if pid <= 0 {
        return true;
    }
    loop {
        // SAFETY: `siginfo_t` is a C POD struct valid when zero-initialized.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: `pid` is this process's child; `waitid` writes only to `info`, and `WNOWAIT`
        // keeps any exited child unreaped so its PID cannot be reused before `reap_locked`.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc == 0 {
            // SAFETY: `si_pid()` is populated when `waitid` succeeds; `0` means still running.
            return unsafe { info.si_pid() != 0 };
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::ECHILD) => return true,
            _ => return false,
        }
    }
}

/// Lifecycle owner of one spawned sanitizer child process, shared between the scheduler node's
/// leader/standalone child (`ChildHandle::Leader`) and a peer host's member child
/// (`ChildHandle::Member`).
struct ChildState {
    handle: ChildHandle,
    pid: i32,
    gate: Arc<ChildGate>,
    _lifeline: OwnedFd,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    section: Option<Arc<ChildSection>>,
    turnstile: Option<turnstile::RegisteredSession>,
}

impl ChildState {
    /// Returns the sandbox instance number if this child is a peer-host member.
    fn member_instance(&self) -> Option<u64> {
        match &self.handle {
            ChildHandle::Member { instance, .. } => Some(*instance),
            ChildHandle::Leader { .. } => None,
        }
    }

    fn set_members(&mut self, hosts: Arc<dyn MemberHosts>, instance: u64) {
        if let ChildHandle::Leader { members, .. } = &mut self.handle {
            *members = Some((hosts, instance));
        }
    }

    fn send(&mut self, request: &SanitizerRequest) -> Result<()> {
        match &mut self.handle {
            ChildHandle::Leader { ipc, .. } => write_frame(ipc, request),
            ChildHandle::Member { .. } => {
                bail!("sanitizer member child holds no parent IPC socket")
            }
        }
    }

    fn recv(&mut self, timeout: Duration) -> Result<SanitizerFrame> {
        match &mut self.handle {
            ChildHandle::Leader { ipc, .. } => read_frame_within(ipc, timeout),
            ChildHandle::Member { .. } => {
                bail!("sanitizer member child holds no parent IPC socket")
            }
        }
    }

    /// Requests orderly userspace teardown and waits for clean exit up to `timeout` without
    /// busy-spinning, escalating to `kill_group` under [`ChildGate`] only after `timeout` elapses.
    ///
    /// - Leader/standalone children receive `SanitizerRequest::Shutdown`, wait via `pidfd_open` +
    ///   `poll_readable` (or `waitid(WEXITED | WNOWAIT)` + `Condvar` fallback), and reap inline.
    /// - Member children wait via [`ChildGate::wait_reaped_or_kill`] on their background reaper
    ///   thread's condvar notification and then join the reaper thread.
    fn orderly_shutdown(&mut self, timeout: Duration) {
        if let Some(turnstile) = &self.turnstile {
            turnstile.revoke();
        }
        match &mut self.handle {
            ChildHandle::Leader { ipc, .. } => {
                let deadline = Instant::now() + timeout;
                let _ = write_frame(ipc, &SanitizerRequest::Shutdown);
                let left = deadline.saturating_duration_since(Instant::now());
                if !left.is_zero() {
                    let _ = read_frame_within::<SanitizerFrame>(ipc, left);
                }
                let _ = ipc.shutdown(std::net::Shutdown::Both);

                if self.wait_exit_until(deadline) {
                    self.reap_locked();
                    return;
                }
                tracing::warn!(
                    pid = self.pid,
                    timeout_ms = timeout.as_millis() as u64,
                    "sanitizer child did not finish orderly teardown within timeout; killing process group"
                );
                self.kill_and_reap();
            }
            ChildHandle::Member { reaper, .. } => {
                self.gate
                    .wait_reaped_or_kill(timeout, self.section.as_deref());
                if let Some(reaper) = reaper.take() {
                    let _ = reaper.join();
                }
            }
        }
    }

    /// Waits for `self.pid` to reach exited state (leaving it unreaped via `WNOWAIT`) until
    /// `deadline`. Returns `true` if the child exited before `deadline`.
    fn wait_exit_until(&self, deadline: Instant) -> bool {
        if child_exited_nowait(self.pid) {
            return true;
        }
        if let Ok(pid) = u32::try_from(self.pid)
            && let Ok(pidfd) = service::pidfd_open(pid)
        {
            loop {
                if child_exited_nowait(self.pid) {
                    return true;
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return child_exited_nowait(self.pid);
                }
                match service::poll_readable(pidfd.as_fd(), Some(left)) {
                    Ok(true) => {
                        if child_exited_nowait(self.pid) {
                            return true;
                        }
                    }
                    Ok(false) => return child_exited_nowait(self.pid),
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }

        // Event-driven fallback when `pidfd_open` is unavailable (e.g., seccomp `ENOSYS`/`EPERM`
        // or `EMFILE`) or returned a non-EINTR poll error: block a scoped waiter thread on
        // `waitid(WEXITED | WNOWAIT)` and wait on a `Condvar` until `deadline` so the full grace
        // period is honored without sleeping or losing PID ownership.
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return child_exited_nowait(self.pid);
        }
        let pid = self.pid;
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let signal = Arc::clone(&state);
        let Ok(waiter) = std::thread::Builder::new()
            .name("sanitizer-exit-wait".to_owned())
            .spawn(move || {
                loop {
                    // SAFETY: `siginfo_t` is a C POD struct valid when zero-initialized.
                    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
                    // SAFETY: `pid` is this process's unreaped child; `WNOWAIT` preserves the
                    // zombie so `reap_locked` keeps exclusive PID ownership.
                    let rc = unsafe {
                        libc::waitid(
                            libc::P_PID,
                            pid as libc::id_t,
                            &mut info,
                            libc::WEXITED | libc::WNOWAIT,
                        )
                    };
                    if rc == 0
                        || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR)
                    {
                        break;
                    }
                }
                let (lock, cv) = &*signal;
                *service::lock(lock) = true;
                cv.notify_all();
            })
        else {
            return child_exited_nowait(self.pid);
        };

        let (lock, cv) = &*state;
        let exited = {
            let mut done = service::lock(lock);
            while !*done {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (next, _) = cv
                    .wait_timeout(done, remaining)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                done = next;
            }
            *done
        };
        if exited {
            let _ = waiter.join();
            return true;
        }
        // Grace period elapsed: kill the unreaped group first so the waiter's `waitid` wakes
        // immediately, then join before returning `false` so `orderly_shutdown` logs and reaps.
        self.gate.kill_if_alive(self.section.as_deref());
        let _ = waiter.join();
        false
    }

    fn kill_and_reap(&mut self) {
        if let Some(turnstile) = &self.turnstile {
            turnstile.revoke();
        }
        self.gate.kill_if_alive(self.section.as_deref());
        match &mut self.handle {
            ChildHandle::Leader { .. } => self.reap_locked(),
            ChildHandle::Member { reaper, .. } => {
                if let Some(reaper) = reaper.take() {
                    let _ = reaper.join();
                }
            }
        }
    }

    /// Reaps a leader child while holding [`ChildGate::reaped`] so no concurrent `hold`/`close`
    /// thread can race `kill_group` against OS PID reuse, then cleans up shared memory and peers.
    fn reap_locked(&mut self) {
        let reaped_now = match &mut self.handle {
            ChildHandle::Leader { child, .. } => self
                .gate
                .reap_with(|| {
                    let _ = child.wait();
                })
                .is_some(),
            ChildHandle::Member { reaper, .. } => {
                if let Some(reaper) = reaper.take() {
                    let _ = reaper.join();
                }
                return;
            }
        };
        if reaped_now && let Some(section) = &self.section {
            let removed = section.release();
            if !removed.is_empty() {
                tracing::info!(
                    pid = self.pid,
                    files = removed.len(),
                    "removed residual NCCL shared memory left by sanitizer"
                );
            }
        }
        if let ChildHandle::Leader { members, .. } = &mut self.handle
            && let Some((hosts, instance)) = members.take()
        {
            hosts.end_members(instance);
        }
    }

    fn diagnosis(&mut self, error: &anyhow::Error, timeout: Duration) -> String {
        if error.downcast_ref::<Silent>().is_none() {
            return String::new();
        }
        let threads = thread_states(self.pid);
        let ranks = match self.standings(timeout) {
            Ok((standings, silent)) => standings
                .iter()
                .map(|standing| format!("\n  {standing}"))
                .chain(
                    silent
                        .iter()
                        .map(|host| format!("\n  the process on {host}: no answer")),
                )
                .collect::<String>(),
            Err(error) => format!("\n  no answer: {error:#}"),
        };
        format!("\n--- sanitizer ranks ---{ranks}{threads}")
    }

    fn standings(&mut self, timeout: Duration) -> Result<(Vec<progress::Standing>, Vec<String>)> {
        self.send(&SanitizerRequest::Diagnose)?;
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Silent(timeout).into());
            }
            match self.recv(left)? {
                SanitizerFrame::Diagnosis { standings, silent } => return Ok((standings, silent)),
                late => tracing::info!(frame = ?late, "late frame from sanitizer during Diagnose"),
            }
        }
    }

    fn stderr_tail(&self) -> String {
        let held = service::lock(&self.stderr);
        let bytes: Vec<u8> = held.iter().copied().collect();
        let text = String::from_utf8_lossy(&bytes);
        let text = text.trim();
        if text.is_empty() {
            return String::new();
        }
        let tail: String = text
            .chars()
            .rev()
            .take(1500)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("\n--- sanitizer stderr ---\n{tail}")
    }
}

impl Drop for ChildState {
    fn drop(&mut self) {
        let needs_cleanup = !self.gate.is_reaped()
            || matches!(
                &self.handle,
                ChildHandle::Member {
                    reaper: Some(_),
                    ..
                }
            )
            || matches!(
                &self.handle,
                ChildHandle::Leader {
                    members: Some(_),
                    ..
                }
            );
        if needs_cleanup {
            self.kill_and_reap();
        }
    }
}

/// Engine-owned wrapper around the Verus-verified [`SanitizerMachine`] plus the [`ChildGate`] of
/// any currently live sanitizer child process (used solely for race-free emergency `kill_group` on
/// hold/close timeout) and the two-phase `closing` fence preventing racing spawns from installing
/// orphan children.
struct SanitizerState {
    machine: SanitizerMachine,
    active_child: Option<Arc<ChildGate>>,
    closing: bool,
}

/// Engine-side on-demand handle to the colocated sanitizer.
///
/// Keeps Gen 0 `golden` pinned for the entire epoch (never mutated on intermediate commits),
/// delegates all lifecycle, concurrency, hold, and promotion gating to [`SanitizerMachine`], and
/// consumes only real traffic delivered by the daemon leader or published references.
pub(crate) struct Sanitizer {
    launch: Mutex<EngineArgs>,
    storage: StorageLaunch,
    /// Pinned Gen 0 `GoldenRef` options for this epoch (immutable across intermediate commits).
    golden: GraphOptions,
    settings: Mutex<SanitizerSettings>,
    program: PathBuf,
    section: Option<Arc<ChildSection>>,
    core: Mutex<SanitizerState>,
    changed: Condvar,
    /// Serializes child spawn/teardown so at most one OS child executes at a time.
    run_lock: Mutex<()>,
    members: Option<Arc<dyn MemberHosts>>,
    instances: AtomicU64,
    /// Most recent real `ReplayBatch` snapshot delivered by the daemon leader, retained so a
    /// same-epoch `ApplyProgram -> Prepare` escalation never stalls waiting on an empty batch list.
    last_batches: Mutex<Vec<ReplayBatch>>,
    /// Process-owned GPU gang-window turnstile hub captured at construction so child spawns always
    /// bind the host's turnstile regardless of which control or job thread triggers the spawn.
    turnstiles: Option<Arc<turnstile::TurnstileHub>>,
}

impl Sanitizer {
    /// Whether an engine of `launch` supports running the sanitizer (device execution with real
    /// checkpoint weights).
    pub(crate) fn supported(launch: &EngineArgs) -> bool {
        !launch.devices.is_empty()
            && launch.engine_config.load.format != "dummy"
            && !launch.engine_config.parallel.worker_groups.is_empty()
    }

    /// Creates an on-demand sanitizer handle with pinned Gen 0 `golden` options for a serving
    /// engine (cold start or post-start handle).
    ///
    /// Does NOT spawn any child process or open any CUDA context at startup (zero idle HBM,
    /// zero `HoldSanitizer` teardown stall on epoch switches).
    pub(crate) fn spawn(
        launch: EngineArgs,
        storage: StorageLaunch,
        golden: GraphOptions,
        members: Option<Arc<dyn MemberHosts>>,
    ) -> Arc<Self> {
        let settings = SanitizerSettings::from_config(launch.engine_config.sanitizer);
        Self::with_machine(
            launch,
            storage,
            golden,
            members,
            settings,
            SanitizerMachine::new_serving(),
        )
    }

    /// Creates an on-demand sanitizer handle governed by a fresh startup [`SanitizerMachine`]
    /// for `start_kind` (used by startup / overlapped early epoch-target sanitization).
    pub(crate) fn for_start(
        launch: EngineArgs,
        storage: StorageLaunch,
        golden: GraphOptions,
        members: Option<Arc<dyn MemberHosts>>,
        start_kind: StartKind,
    ) -> Arc<Self> {
        let settings = SanitizerSettings::from_config(launch.engine_config.sanitizer);
        Self::with_machine(
            launch,
            storage,
            golden,
            members,
            settings,
            SanitizerMachine::new(start_kind),
        )
    }

    fn with_machine(
        launch: EngineArgs,
        storage: StorageLaunch,
        golden: GraphOptions,
        members: Option<Arc<dyn MemberHosts>>,
        settings: SanitizerSettings,
        machine: SanitizerMachine,
    ) -> Arc<Self> {
        Arc::new(Self {
            launch: Mutex::new(launch),
            storage,
            golden,
            settings: Mutex::new(settings),
            program: PathBuf::from("/proc/self/exe"),
            section: ChildSection::of_this_process().map(Arc::new),
            core: Mutex::new(SanitizerState {
                machine,
                active_child: None,
                closing: false,
            }),
            changed: Condvar::new(),
            run_lock: Mutex::new(()),
            members,
            instances: AtomicU64::new(0),
            last_batches: Mutex::new(Vec::new()),
            turnstiles: crate::process::control::host::current_turnstile_hub(),
        })
    }

    /// Orderly teardown and control-reply bound derived from typed engine configuration.
    fn shutdown_timeout(&self) -> Duration {
        let join_timeout = service::lock(&self.launch)
            .engine_config
            .worker
            .join_timeout;
        self.settings().timeout.min(join_timeout)
    }

    /// First rank this engine serves on the current host, matching the
    /// `(SANITIZER_BASELINE_GROUP, first_rank)` Storage Server scope claimed at startup and opened
    /// by the sanitizer worker session.
    fn baseline_rank(&self) -> u32 {
        let launch = service::lock(&self.launch);
        crate::process::topology::ranks::members(&launch)
            .ok()
            .and_then(|members| members.first().map(|&(rank, ..)| rank))
            .unwrap_or(0)
    }

    /// Advances the core [`SanitizerMachine`] by one input and returns every output it emitted.
    fn step(&self, input: SanitizerInput) -> Vec<SanitizerOutput> {
        let mut state = service::lock(&self.core);
        state.machine.take(input);
        let outputs = hlse_core::machine::drain(&mut state.machine);
        self.changed.notify_all();
        outputs
    }

    /// Records that all local ranks published target weights (`store.finish()`).
    pub(crate) fn weights_published(&self) {
        let _ = self.step(SanitizerInput::WeightsPublished);
    }

    /// Requests authorization from [`SanitizerMachine`] to start the overlapped early epoch
    /// sanitizer (`BeginEarlySanitizer`).
    pub(crate) fn begin_early(&self) -> Result<()> {
        let outputs = self.step(SanitizerInput::BeginEarlySanitizer);
        match outputs.as_slice() {
            [SanitizerOutput::EarlyStarted] => Ok(()),
            [SanitizerOutput::Refused(reason)] => {
                bail!("SanitizerMachine refused early sanitizer start: {reason:?}")
            }
            other => bail!("unexpected SanitizerMachine output on BeginEarlySanitizer: {other:?}"),
        }
    }

    /// Records that the overlapped early epoch sanitizer completed orderly teardown.
    pub(crate) fn finish_early(&self, passed: bool, published: bool) {
        let mut state = service::lock(&self.core);
        state.active_child = None;
        state
            .machine
            .take(SanitizerInput::FinishEarlySanitizer { passed, published });
        let _ = hlse_core::machine::drain(&mut state.machine);
        self.changed.notify_all();
    }

    /// Checks with [`SanitizerMachine`] that no early sanitizer child is live before
    /// `epoch::settle_warm`.
    pub(crate) fn begin_settle_warm(&self) -> Result<()> {
        let outputs = self.step(SanitizerInput::BeginSettleWarm);
        match outputs.as_slice() {
            [SanitizerOutput::SettleWarmAllowed] => Ok(()),
            [SanitizerOutput::Refused(reason)] => {
                bail!("SanitizerMachine refused settle_warm: {reason:?}")
            }
            other => bail!("unexpected SanitizerMachine output on BeginSettleWarm: {other:?}"),
        }
    }

    /// Checks with [`SanitizerMachine`] that the engine is allowed to enter `Parked`.
    pub(crate) fn mark_parked(&self) -> Result<()> {
        let outputs = self.step(SanitizerInput::MarkParked);
        match outputs.as_slice() {
            [SanitizerOutput::ParkedAllowed] => Ok(()),
            [SanitizerOutput::Refused(reason)] => {
                bail!("SanitizerMachine refused MarkParked: {reason:?}")
            }
            other => bail!("unexpected SanitizerMachine output on MarkParked: {other:?}"),
        }
    }

    /// Holds the sanitizer paused (`HoldSanitizer { held: true }`): publishes Gen 0 `GoldenRef`
    /// once on `replay_batches` if not yet published, transitions [`SanitizerMachine`] into
    /// `Held`, and waits for any active child to finish orderly teardown.
    pub(crate) fn hold(
        self: &Arc<Self>,
        replay_batches: Vec<ReplayBatch>,
        compile_timeout: Duration,
    ) {
        if !replay_batches.is_empty()
            && !self.has_published()
            && let Err(error) = self.publish_reference(replay_batches, compile_timeout)
        {
            tracing::warn!(
                error = %format!("{error:#}"),
                "predecessor sanitizer did not publish Gen 0 GoldenRef before epoch switch"
            );
        }
        let shutdown_timeout = self.shutdown_timeout();
        let kill_gate = {
            let mut state = service::lock(&self.core);
            state.machine.take(SanitizerInput::RequestHold);
            let outputs = hlse_core::machine::drain(&mut state.machine);
            let gate = if outputs.contains(&SanitizerOutput::HoldWaitActiveRun) {
                let (state, _) = self
                    .changed
                    .wait_timeout_while(state, shutdown_timeout, |s| s.machine.child_live())
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if state.machine.child_live() {
                    state.active_child.clone()
                } else {
                    None
                }
            } else {
                None
            };
            self.changed.notify_all();
            gate
        };
        if let Some(gate) = kill_gate {
            gate.kill_if_alive(self.section.as_deref());
        }
    }

    /// Releases a `HoldSanitizer` pause (`HoldSanitizer { held: false }`).
    pub(crate) fn release_hold(&self) {
        let _ = self.step(SanitizerInput::ReleaseHold);
    }

    /// Returns the current sanitizer settings.
    pub(crate) fn settings(&self) -> SanitizerSettings {
        service::lock(&self.settings).clone()
    }

    /// Updates sanitizer settings from step-level [`proto::config::Tuning`] changes.
    pub(crate) fn set_settings(&self, settings: SanitizerSettings) {
        *service::lock(&self.settings) = settings;
    }

    /// Synchronizes the full tuned [`proto::config::EngineConfig`] (including
    /// `scheduler.chunked_prefill_size`, `max_num_batched_tokens`, `worker`, and `sanitizer`)
    /// from the control thread so subsequent sanitizer spawns never drift back to cold-start
    /// config snapshots.
    pub(crate) fn apply_engine_config(&self, config: &proto::config::EngineConfig) {
        service::lock(&self.launch).engine_config = config.clone();
        *service::lock(&self.settings) = SanitizerSettings::from_config(config.sanitizer);
    }

    /// Returns a snapshot of the sanitizer's current [`proto::config::EngineConfig`].
    #[cfg(test)]
    pub(crate) fn launch_config(&self) -> proto::config::EngineConfig {
        service::lock(&self.launch).engine_config.clone()
    }

    /// Builds a [`SanitizerSpec`] with the parent engine's already-loaded module keys (so cache
    /// lookup hits `by_record` without regenerating requests) and pre-resolved builder
    /// `(Environment, Toolchain)`.
    fn build_spec(&self, settings: &SanitizerSettings, batches: Vec<ReplayBatch>) -> SanitizerSpec {
        let mut launch = service::lock(&self.launch).clone();
        merge_loaded_module_keys(&mut launch);
        let devices: Vec<platform::DeviceId> = launch
            .devices
            .iter()
            .filter_map(|&d| i32::try_from(d).ok().map(platform::DeviceId))
            .collect();
        let multicast_probed = platform::Communicator::local_multicast_probed(&devices);
        SanitizerSpec {
            launch,
            storage: self.storage.clone(),
            golden: self.golden.clone(),
            role: Role::Alone,
            batches,
            memory_limit: settings.memory_limit,
            replay_tokens: settings.replay_tokens,
            pre_resolved_env: crate::modules::kernels::resolved_environment(),
            multicast_probed,
            turnstile_fd: None,
        }
    }

    /// Returns the pinned Gen 0 `GoldenRef` options for this epoch.
    #[cfg(test)]
    pub(crate) fn golden_options(&self) -> GraphOptions {
        self.golden.clone()
    }

    /// Closes the handle.
    ///
    /// Sets `closing = true` immediately under `self.core` so any concurrent `launch_and_ready`
    /// spawn aborts and reaps its child instead of installing an orphan; after awaiting orderly
    /// teardown up to [`Self::shutdown_timeout`], drops `self.core` before issuing any fallback
    /// [`ChildGate::kill_if_alive`] so blocking signal/`/proc` inspection never holds `self.core`
    /// and can never race with final `child.wait()` reaping.
    pub(crate) fn close(&self) {
        let shutdown_timeout = self.shutdown_timeout();
        let kill_gate = {
            let mut state = service::lock(&self.core);
            state.closing = true;
            self.changed.notify_all();
            if state.machine.child_live() {
                let (mut waited, _) = self
                    .changed
                    .wait_timeout_while(state, shutdown_timeout, |s| s.machine.child_live())
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let gate = if waited.machine.child_live() {
                    waited.active_child.take()
                } else {
                    waited.active_child = None;
                    None
                };
                waited.machine.take(SanitizerInput::Close);
                let _ = hlse_core::machine::drain(&mut waited.machine);
                self.changed.notify_all();
                gate
            } else {
                state.active_child = None;
                state.machine.take(SanitizerInput::Close);
                let _ = hlse_core::machine::drain(&mut state.machine);
                self.changed.notify_all();
                None
            }
        };
        if let Some(gate) = kill_gate {
            gate.kill_if_alive(self.section.as_deref());
        }
    }

    /// Whether this epoch's pinned Gen 0 `GoldenRef` reference has already been published on the
    /// host's Storage Server.
    pub(crate) fn has_published(&self) -> bool {
        service::lock(&self.core).machine.has_published()
    }

    fn acquire_run(&self, kind: RunKind, generation: u64) -> Result<()> {
        let outputs = self.step(SanitizerInput::BeginRun { kind, generation });
        match outputs.as_slice() {
            [SanitizerOutput::RunStarted { .. }] => Ok(()),
            [SanitizerOutput::Refused(reason)] => {
                bail!("the sanitizer cannot start {kind:?}: {reason:?}")
            }
            other => bail!("unexpected SanitizerMachine output on BeginRun: {other:?}"),
        }
    }

    fn complete_run(&self, passed: bool, published: bool, early: bool) {
        if early {
            self.finish_early(passed, published);
        } else {
            let mut state = service::lock(&self.core);
            state.active_child = None;
            state
                .machine
                .take(SanitizerInput::FinishRun { passed, published });
            let _ = hlse_core::machine::drain(&mut state.machine);
            self.changed.notify_all();
        }
    }

    /// Runs an on-demand Gen 0 `GoldenRef` publish pass on real `ReplayBuffer` batches (followed
    /// immediately by orderly userspace teardown) if this epoch has not yet published a reference
    /// for cross-epoch comparison. No-op in < 1 us if already published.
    pub(crate) fn publish_reference(
        self: &Arc<Self>,
        batches: Vec<ReplayBatch>,
        compile_timeout: Duration,
    ) -> Result<()> {
        if self.has_published() || batches.is_empty() {
            return Ok(());
        }
        let settings = self.settings();
        if !settings.enabled {
            return Ok(());
        }
        if let Err(reason) = settings.validate() {
            bail!("{reason}");
        }
        let _run_guard = service::lock(&self.run_lock);
        if self.has_published() {
            return Ok(());
        }
        {
            let state = service::lock(&self.core);
            if state.closing || state.machine.is_closed() || state.machine.is_held() {
                return Ok(());
            }
        }
        self.acquire_run(RunKind::Publish, 0)?;
        let spec = self.build_spec(&settings, batches);
        let forward_timeout = settings.timeout;
        let setup_timeout = compile_timeout.max(forward_timeout);
        let mut child = match self.launch_and_ready(&spec, setup_timeout, forward_timeout) {
            Ok(child) => child,
            Err(error) => {
                self.complete_run(false, false, false);
                return Err(error);
            }
        };
        let published = (|| -> Result<()> {
            child
                .send(&SanitizerRequest::PublishReference)
                .with_context(|| {
                    format!(
                        "asking sanitizer to publish Gen 0 GoldenRef reference{}",
                        child.stderr_tail()
                    )
                })?;
            match child.recv(forward_timeout)? {
                SanitizerFrame::Ack => Ok(()),
                SanitizerFrame::Failed { reason, .. } => bail!(
                    "sanitizer failed to publish Gen 0 GoldenRef reference: {reason}{}",
                    child.stderr_tail()
                ),
                other => bail!("sanitizer answered PublishReference with {other:?}"),
            }
        })();
        self.teardown_child(child, published.is_err());
        self.complete_run(published.is_ok(), published.is_ok(), false);
        published
    }

    /// Runs an on-demand sanitizer verification of candidate `generation` (`stated`) against
    /// pinned Gen 0 `GoldenRef` using ONLY real captured traffic from `ReplayBuffer` (`batches`
    /// delivered by the daemon leader, or waiting on `self.replay` if empty — never synthetic).
    ///
    /// Performs orderly userspace teardown of the sanitizer child process before returning so no
    /// idle GPU contexts remain resident afterward.
    pub(crate) fn verify(
        self: &Arc<Self>,
        generation: u64,
        stated: GraphOptions,
        batches: Vec<ReplayBatch>,
        compile_timeout: Duration,
    ) -> Result<VerifyOutcome> {
        let settings = self.settings();
        if !settings.enabled {
            return Ok(VerifyOutcome {
                metrics: GateMetrics::default(),
                operator: None,
                verdict: Verdict::Admitted,
                chosen: Vec::new(),
                candidates: Vec::new(),
                baseline_chosen: Vec::new(),
                baseline_candidates: Vec::new(),
                forward_ms: 0,
                opens: 0,
            });
        }
        if let Err(reason) = settings.validate() {
            bail!("{reason}");
        }

        self.await_resolution();
        let _run_guard = service::lock(&self.run_lock);
        self.acquire_run(RunKind::Verify, generation)?;

        // Consume ONLY real captured batches delivered by the daemon leader (or this epoch's
        // already-published pinned Gen 0 `GoldenRef` batch so every hop in the same epoch is
        // judged against the identical baseline without sampling drift). Retain the latest leader
        // snapshot so a same-epoch `ApplyProgram -> Prepare` escalation still has real batches
        // available; fail fast if zero real batches exist (never synthesize fallback tokens or
        // stall waiting on a placeholder source).
        let pinned_batch = if self.has_published() {
            match published::Publisher::new(self.storage.clone(), self.baseline_rank())
                .read(self.storage.epoch)
            {
                Ok(Some(published)) => Some(published.batch),
                Ok(None) => None,
                Err(error) => {
                    tracing::warn!(
                        epoch = self.storage.epoch,
                        error = %format!("{error:#}"),
                        "sanitizer could not read its own published Gen 0 reference before verify"
                    );
                    None
                }
            }
        } else {
            None
        };
        let batches = if let Some(pinned) = pinned_batch {
            if !batches.is_empty() {
                *service::lock(&self.last_batches) = batches;
            }
            vec![pinned]
        } else if !batches.is_empty() {
            *service::lock(&self.last_batches) = batches.clone();
            batches
        } else {
            service::lock(&self.last_batches).clone()
        };
        if batches.is_empty() {
            self.complete_run(false, false, false);
            bail!(
                "sanitizer received zero real batches from ReplayBuffer \
                 (send a real request before triggering an update)"
            );
        }

        let spec = self.build_spec(&settings, batches);

        let forward_timeout = settings.timeout;
        let setup_timeout = compile_timeout.max(forward_timeout);
        let diagnose_timeout = self.shutdown_timeout();
        let mut child = match self.launch_and_ready(&spec, setup_timeout, forward_timeout) {
            Ok(child) => child,
            Err(error) => {
                self.complete_run(false, false, false);
                return Err(error);
            }
        };

        let result = (|| -> Result<VerifyOutcome> {
            let request = SanitizerRequest::Verify {
                generation,
                stated: Box::new(stated),
                golden: Box::new(self.golden.clone()),
                tolerance: settings.tolerance,
            };
            child.send(&request).with_context(|| {
                format!(
                    "asking sanitizer to verify generation {generation}{}",
                    child.stderr_tail()
                )
            })?;

            let first = child.recv(setup_timeout).map_err(|error| {
                anyhow!(
                    "sanitizer did not compile and load generation {generation}: {error:#}{}{}",
                    child.diagnosis(&error, diagnose_timeout),
                    child.stderr_tail()
                )
            })?;
            let last = match first {
                SanitizerFrame::Executing => child.recv(forward_timeout).map_err(|error| {
                    anyhow!(
                        "sanitizer replay of generation {generation} did not end: \
                             {error:#}{}{}",
                        child.diagnosis(&error, diagnose_timeout),
                        child.stderr_tail()
                    )
                })?,
                other => other,
            };
            match last {
                SanitizerFrame::Verified(outcome) => Ok(*outcome),
                SanitizerFrame::Failed {
                    reason,
                    poisoned: true,
                } => Err(anyhow!(
                    "sanitizer faulted on generation {generation}: {reason}{}",
                    child.stderr_tail()
                )),
                SanitizerFrame::Failed {
                    reason,
                    poisoned: false,
                } => Err(Refused(reason).into()),
                other => bail!("sanitizer answered verification with {other:?}"),
            }
        })();

        // Always tear down the on-demand sanitizer cleanly in userspace right after verification
        // so zero idle CUDA contexts stay resident during live serving.
        self.teardown_child(child, result.is_err());
        let admitted = matches!(&result, Ok(out) if matches!(out.verdict, Verdict::Admitted));
        self.complete_run(admitted, result.is_ok(), false);
        result
    }

    /// Runs an on-demand cross-epoch sanitizer comparison against epoch `predecessor`'s published
    /// Gen 0 `GoldenRef` reference on real `ReplayBuffer` traffic, followed by orderly userspace
    /// teardown.
    pub(crate) fn succeed(
        self: &Arc<Self>,
        predecessor: u64,
        compile_timeout: Duration,
    ) -> Result<Succession> {
        self.succeed_inner(predecessor, compile_timeout, false)
    }

    /// Runs the overlapped early cross-epoch sanitizer comparison after [`Self::begin_early`]
    /// already acquired the [`SanitizerMachine`] run slot, completing [`Self::finish_early`] on
    /// orderly teardown.
    pub(crate) fn succeed_early(
        self: &Arc<Self>,
        predecessor: u64,
        compile_timeout: Duration,
    ) -> Result<Succession> {
        self.succeed_inner(predecessor, compile_timeout, true)
    }

    fn succeed_inner(
        self: &Arc<Self>,
        predecessor: u64,
        compile_timeout: Duration,
        early: bool,
    ) -> Result<Succession> {
        let settings = self.settings();
        if !settings.enabled {
            if early {
                self.complete_run(true, false, true);
            }
            return Ok(Succession::Uncompared(
                "sanitizer_config.enabled is false".to_owned(),
            ));
        }
        if let Err(reason) = settings.validate() {
            if early {
                self.complete_run(false, false, true);
            }
            bail!("{reason}");
        }

        let _run_guard = service::lock(&self.run_lock);
        if !early {
            self.acquire_run(RunKind::Succeed, 0)?;
        }

        // Prefer the exact real `ReplayBatch` published by `predecessor`'s `GoldenRef` on this
        // host so `batch_digest` matches verbatim with zero waiting; otherwise fall back to any
        // cached real batches from the leader (never synthesizing tokens).
        let batches = match published::Publisher::new(self.storage.clone(), self.baseline_rank())
            .read(predecessor)
        {
            Ok(Some(published)) => vec![published.batch],
            Ok(None) => service::lock(&self.last_batches).clone(),
            Err(error) => {
                tracing::warn!(
                    predecessor,
                    error = %format!("{error:#}"),
                    "sanitizer could not read predecessor's published Gen 0 reference"
                );
                service::lock(&self.last_batches).clone()
            }
        };
        if batches.is_empty() {
            self.complete_run(true, false, early);
            return Ok(Succession::Uncompared(format!(
                "epoch {predecessor} published no sanitizer reference and no real ReplayBuffer \
                 batch is available yet"
            )));
        }

        let spec = self.build_spec(&settings, batches);
        let forward_timeout = settings.timeout;
        let setup_timeout = compile_timeout.max(forward_timeout);
        let diagnose_timeout = self.shutdown_timeout();
        let mut child = match self.launch_and_ready(&spec, setup_timeout, forward_timeout) {
            Ok(child) => child,
            Err(error) => {
                self.complete_run(false, false, early);
                return Err(error);
            }
        };

        let result = (|| -> Result<Succession> {
            let request = SanitizerRequest::Succeed {
                predecessor,
                tolerance: settings.tolerance,
            };
            child.send(&request).with_context(|| {
                format!(
                    "asking sanitizer to compare against epoch {predecessor}{}",
                    child.stderr_tail()
                )
            })?;
            let answer = child.recv(forward_timeout).map_err(|error| {
                anyhow!(
                    "sanitizer comparison against epoch {predecessor} did not end: {error:#}{}{}",
                    child.diagnosis(&error, diagnose_timeout),
                    child.stderr_tail()
                )
            })?;
            match answer {
                SanitizerFrame::Succeeded(succession) => Ok(*succession),
                SanitizerFrame::Failed { reason, .. } => Err(anyhow!(
                    "sanitizer failed to compare against epoch {predecessor}: {reason}{}",
                    child.stderr_tail()
                )),
                other => bail!("sanitizer answered cross-epoch comparison with {other:?}"),
            }
        })();

        self.teardown_child(child, result.is_err());
        let passed = matches!(
            &result,
            Ok(Succession::Uncompared(_))
                | Ok(Succession::Judged {
                    verdict: Verdict::Admitted,
                    ..
                })
        );
        self.complete_run(passed, result.is_ok(), early);
        result
    }

    /// Spawns the on-demand sanitizer child process (and multi-host members), waits for `Loaded`
    /// and `Ready` (with live `Diagnose` available on ANY timeout!), and registers the active pid.
    fn launch_and_ready(
        &self,
        spec: &SanitizerSpec,
        setup_timeout: Duration,
        ready_timeout: Duration,
    ) -> Result<ChildState> {
        {
            let state = service::lock(&self.core);
            if state.closing || state.machine.is_closed() {
                bail!("the sanitizer closed before starting");
            }
        }
        let mut child = self.spawn_child(spec)?;
        {
            let mut state = service::lock(&self.core);
            if state.closing || state.machine.is_closed() {
                drop(state);
                child.kill_and_reap();
                bail!("the sanitizer closed while starting");
            }
            state.active_child = Some(Arc::clone(&child.gate));
            self.changed.notify_all();
        }

        let diagnose_timeout = self.shutdown_timeout();
        let ready = (|| -> Result<()> {
            let (init_ms, ranks) = wait_loaded(&mut child, setup_timeout, diagnose_timeout)?;
            let suite_ms = wait_ready(&mut child, ready_timeout, diagnose_timeout)?;
            tracing::info!(
                pid = child.pid,
                init_ms,
                ranks,
                suite_ms,
                "on-demand sanitizer computed pinned Gen 0 GoldenRef"
            );
            Ok(())
        })();

        if let Err(error) = ready {
            self.teardown_child(child, true);
            return Err(error);
        }
        Ok(child)
    }

    fn teardown_child(&self, mut child: ChildState, failed: bool) {
        if failed {
            child.kill_and_reap();
        } else {
            child.orderly_shutdown(self.shutdown_timeout());
        }
        service::lock(&self.core).active_child = None;
    }

    /// Committing generation `generation` keeps pinned Gen 0 `golden` unchanged (eliminating
    /// multi-generation cumulative drift) and unblocks any waiting verification.
    pub(crate) fn commit(self: &Arc<Self>, generation: u64, _options: GraphOptions) {
        // Intentionally do NOT overwrite `self.golden`: Gen 0 stays pinned for the entire epoch.
        self.settled(generation);
    }

    /// Discards `generation` and unblocks any waiting verification.
    pub(crate) fn discard(self: &Arc<Self>, generation: u64) {
        self.settled(generation);
    }

    pub(crate) fn committing(&self, generation: u64) {
        let _ = self.step(SanitizerInput::BeginResolve { generation });
    }

    pub(crate) fn settled(&self, generation: u64) {
        let _ = self.step(SanitizerInput::FinishResolve { generation });
    }

    fn await_resolution(&self) {
        let mut state = service::lock(&self.core);
        while state.machine.resolving().is_some() {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn spawn_child(&self, spec: &SanitizerSpec) -> Result<ChildState> {
        let turnstiles = self
            .turnstiles
            .clone()
            .or_else(crate::process::control::host::current_turnstile_hub);
        let Some(hosts) = &self.members else {
            let spec = SanitizerSpec {
                role: Role::Alone,
                ..spec.clone()
            };
            return spawn_child(
                &spec,
                &self.program,
                self.section.as_ref(),
                turnstiles.as_ref(),
                ChildRegistration::Leader { listeners: &[] },
            );
        };
        let world = spec
            .launch
            .world
            .as_ref()
            .context("a multi-host sanitizer serves an engine of no world")?;
        let (host, _) = world
            .store
            .rsplit_once(':')
            .with_context(|| format!("the epoch's rendezvous {} names no host", world.store))?;
        let bind = || {
            std::net::TcpListener::bind((host.trim_start_matches('[').trim_end_matches(']'), 0))
                .with_context(|| format!("binding a listener of the sanitizer at {host}"))
        };
        let endpoint = |listener: &std::net::TcpListener| -> Result<String> {
            Ok(format!("{host}:{}", listener.local_addr()?.port()))
        };
        let (link, ranks) = (bind()?, bind()?);
        let instance = self.instances.fetch_add(1, Ordering::Relaxed) + 1;
        let start = MemberStart {
            instance,
            link: endpoint(&link)?,
            rendezvous: endpoint(&ranks)?,
            engine_config: Box::new(spec.launch.engine_config.clone()),
            golden: Box::new(spec.golden.clone()),
            batches: spec.batches.clone(),
            memory_limit: spec.memory_limit,
            replay_tokens: spec.replay_tokens,
        };
        let leader = SanitizerSpec {
            role: Role::Leader {
                instance,
                members: world.peers as usize,
                link: link.as_raw_fd(),
                ranks: ranks.as_raw_fd(),
                rendezvous: start.rendezvous.clone(),
            },
            ..spec.clone()
        };
        let listeners = [link.as_raw_fd(), ranks.as_raw_fd()];
        let mut child = spawn_child(
            &leader,
            &self.program,
            self.section.as_ref(),
            turnstiles.as_ref(),
            ChildRegistration::Leader {
                listeners: &listeners,
            },
        )?;
        drop((link, ranks));
        child.set_members(Arc::clone(hosts), instance);
        if let Err(error) = hosts.start_members(&start) {
            child.kill_and_reap();
            return Err(error.context("starting the sanitizer's members on the peers' hosts"));
        }
        tracing::info!(
            instance,
            members = world.peers,
            link = start.link,
            rendezvous = start.rendezvous,
            "started multi-host sanitizer members"
        );
        Ok(child)
    }
}

impl Drop for Sanitizer {
    fn drop(&mut self) {
        self.close();
    }
}

#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "the sanitizer refused the candidate: {}", self.0)
    }
}

impl std::error::Error for Refused {}

fn kill_group(pid: i32, section: Option<&ChildSection>) {
    if pid <= 0 {
        return;
    }
    // SAFETY: `pid` leads the sanitizer's unreaped process group.
    unsafe { libc::kill(-pid, libc::SIGSTOP) };
    if let Some(section) = section
        && let Err(error) = section.state_held_by(pid)
    {
        tracing::warn!(pid, %error, "NCCL files held by sanitizer were not stated");
    }
    // SAFETY: as above.
    unsafe { libc::kill(-pid, libc::SIGKILL) };
}

fn wait_loaded(
    child: &mut ChildState,
    timeout: Duration,
    diagnose_timeout: Duration,
) -> Result<(u64, usize)> {
    match child.recv(timeout) {
        Ok(SanitizerFrame::Loaded { init_ms, ranks }) => Ok((init_ms, ranks)),
        Ok(SanitizerFrame::Failed { reason, .. }) => bail!(
            "the sanitizer did not start: {reason}{}",
            child.stderr_tail()
        ),
        Ok(other) => bail!("the sanitizer started with unexpected frame {other:?}"),
        Err(error) => bail!(
            "the sanitizer was not set up: {error:#}{}{}",
            child.diagnosis(&error, diagnose_timeout),
            child.stderr_tail()
        ),
    }
}

fn wait_ready(
    child: &mut ChildState,
    timeout: Duration,
    diagnose_timeout: Duration,
) -> Result<u64> {
    match child.recv(timeout) {
        Ok(SanitizerFrame::Ready { suite_ms }) => Ok(suite_ms),
        Ok(SanitizerFrame::Failed { reason, .. }) => bail!(
            "the sanitizer's GoldenRef calibration failed: {reason}{}",
            child.stderr_tail()
        ),
        Ok(other) => bail!("the sanitizer answered GoldenRef calibration with {other:?}"),
        Err(error) => bail!(
            "the sanitizer did not finish GoldenRef calibration: {error:#}{}{}",
            child.diagnosis(&error, diagnose_timeout),
            child.stderr_tail()
        ),
    }
}

/// Spawns the background reaper thread for a peer-host sanitizer member child.
///
/// Waits with `waitid(WEXITED | WNOWAIT)` outside [`ChildGate`] so the child keeps its PID as a
/// zombie until [`ChildGate::reap_with`] runs `child.wait()` under the anti-PID-reuse lock, then
/// releases `section` NCCL shared memory files. If thread creation fails, kills and synchronously
/// reaps the child under `gate` so no zombie leaks.
fn spawn_member_reaper(
    mut child: Child,
    pid: i32,
    instance: u64,
    gate: Arc<ChildGate>,
    section: Option<Arc<ChildSection>>,
) -> Result<std::thread::JoinHandle<()>> {
    let reaping_gate = Arc::clone(&gate);
    let reaping_section = section.clone();
    let reaper = std::thread::Builder::new()
        .name("sanitizer-member-reaper".to_owned())
        .spawn(move || {
            loop {
                // SAFETY: `siginfo_t` is a C POD struct valid when zero-initialized.
                let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
                // SAFETY: `pid` is this process's child, not reaped yet; `WNOWAIT` keeps the
                // zombie holding its PID until `gate.reap_with` runs under the lock.
                let rc = unsafe {
                    libc::waitid(
                        libc::P_PID,
                        pid as libc::id_t,
                        &mut info,
                        libc::WEXITED | libc::WNOWAIT,
                    )
                };
                if rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    break;
                }
            }
            let status = reaping_gate.reap_with(|| child.wait());
            if let Some(section) = &reaping_section {
                section.release();
            }
            tracing::info!(
                instance,
                pid,
                status = ?status.map(|res| res.map(|st| st.to_string())),
                "the sanitizer member on this host ended"
            );
        });
    match reaper {
        Ok(reaper) => Ok(reaper),
        Err(error) => {
            gate.kill_if_alive(section.as_deref());
            let _ = gate.reap_with(|| {
                // SAFETY: `pid` is this process's unreaped child; wait synchronously to avoid
                // leaving a zombie when the reaper thread could not be spawned.
                while unsafe { libc::waitpid(pid, std::ptr::null_mut(), 0) } < 0
                    && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
                {
                }
            });
            if let Some(section) = &section {
                section.release();
            }
            Err(error).context("starting the sanitizer member's reaper")
        }
    }
}

/// Spawns one sanitizer child process (either [`ChildRegistration::Leader`] on the scheduler node
/// or [`ChildRegistration::Member`] on a peer host) with shared turnstile registration, lifeline,
/// anti-PID-reuse [`ChildGate`], orderly shutdown, and reaping.
fn spawn_child(
    spec: &SanitizerSpec,
    program: &Path,
    section: Option<&Arc<ChildSection>>,
    turnstiles: Option<&Arc<turnstile::TurnstileHub>>,
    registration: ChildRegistration<'_>,
) -> Result<ChildState> {
    let mut spec = spec.clone();
    let mut inherited = match registration {
        ChildRegistration::Leader { listeners } => listeners.to_vec(),
        ChildRegistration::Member { .. } => Vec::new(),
    };
    let device_uuids = turnstile::resolve_device_uuids(&spec.launch.devices);
    let registered_turnstile = if !device_uuids.is_empty()
        && let Some(hub) = turnstiles
    {
        let registered = hub.register_session(device_uuids)?;
        let fd = registered.raw_fd();
        spec.turnstile_fd = Some(fd);
        inherited.push(fd);
        Some(registered)
    } else {
        None
    };

    match registration {
        ChildRegistration::Leader { .. } => {
            let (ipc, theirs) = UnixStream::pair().context("making the sanitizer's socket pair")?;
            let process = spawn_process(
                &spec,
                program,
                section,
                Some(theirs.as_raw_fd()),
                &inherited,
            )?;
            drop(theirs);
            let gate = Arc::new(ChildGate::new(process.pid));
            Ok(ChildState {
                handle: ChildHandle::Leader {
                    child: process.child,
                    ipc,
                    members: None,
                },
                pid: process.pid,
                gate,
                _lifeline: process.lifeline,
                stderr: process.stderr,
                section: section.cloned(),
                turnstile: registered_turnstile,
            })
        }
        ChildRegistration::Member {
            instance,
            leader_link,
        } => {
            let process = spawn_process(&spec, program, section, None, &inherited)?;
            let pid = process.pid;
            let gate = Arc::new(ChildGate::new(pid));
            let reaper = spawn_member_reaper(
                process.child,
                pid,
                instance,
                Arc::clone(&gate),
                section.cloned(),
            )?;
            tracing::info!(
                instance,
                pid,
                leader = leader_link,
                "started the sanitizer member on this host"
            );
            Ok(ChildState {
                handle: ChildHandle::Member {
                    instance,
                    reaper: Some(reaper),
                },
                pid,
                gate,
                _lifeline: process.lifeline,
                stderr: process.stderr,
                section: section.cloned(),
                turnstile: registered_turnstile,
            })
        }
    }
}

struct Spawned {
    child: Child,
    pid: i32,
    lifeline: OwnedFd,
    stderr: Arc<Mutex<VecDeque<u8>>>,
}

fn spawn_process(
    spec: &SanitizerSpec,
    program: &Path,
    section: Option<&Arc<ChildSection>>,
    ipc: Option<i32>,
    inherited: &[i32],
) -> Result<Spawned> {
    let encoded = service::msgpack::encode(spec).context("encoding the sanitizer specification")?;
    let spec_file = sealed_file(&encoded).context("writing the sanitizer specification")?;

    let service::Lifeline {
        read: lifeline_read,
        write: lifeline_write,
    } = service::Lifeline::new().context("making the sanitizer's lifeline")?;

    let mut kept = vec![spec_file.as_raw_fd(), lifeline_read.as_raw_fd()];
    kept.extend(ipc);
    kept.extend_from_slice(inherited);
    let mut command = Command::new(program);
    if let Some(section) = section {
        section.inherit(&mut command);
    }
    command
        .arg("engine")
        .arg("--sanitizer")
        .arg(spec_file.as_raw_fd().to_string());
    if let Some(ipc) = ipc {
        command.arg("--sanitizer-ipc").arg(ipc.to_string());
    }
    command
        .arg("--lifeline")
        .arg(lifeline_read.as_raw_fd().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // Cap the sanitizer child's NCCL internal ring/NVLS footprint so it stays well within
    // `sanitizer_config.memory_limit` and uses at most 2 SMs for collectives under non-MPS
    // colocation (preventing preemption spikes against live serving). `Communicator::symmetric()`
    // uses CUDA driver `cuMulticastCreate` directly, independent of `NCCL_NVLS_ENABLE`.
    for (key, value) in [
        ("NCCL_NVLS_ENABLE", "0"),
        ("NCCL_MAX_NCHANNELS", "2"),
        ("NCCL_MIN_NCHANNELS", "1"),
        ("NCCL_BUFFSIZE", "1048576"),
    ] {
        if std::env::var_os(key).is_none() {
            command.env(key, value);
        }
    }
    // Sanitizer executes pure eager replay (no CUDA graph capture). Explicitly override the parent
    // engine's inherited `CUDA_MODULE_LOADING=EAGER` so `cublasLtCreate` does not eagerly blast
    // hundreds of megabytes of unused GEMM cubins across colocated live serving GPUs.
    command.env("CUDA_MODULE_LOADING", "LAZY");
    // SAFETY: calls only async-signal-safe `setpgid` and `fcntl`.
    unsafe {
        command.pre_exec(move || {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            for &descriptor in &kept {
                let flags = libc::fcntl(descriptor, libc::F_GETFD);
                if flags < 0
                    || libc::fcntl(descriptor, libc::F_SETFD, flags & !libc::FD_CLOEXEC) != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut child = command.spawn().context("spawning the sanitizer")?;
    let pid = i32::try_from(child.id()).unwrap_or(0);
    drop((spec_file, lifeline_read));

    let stderr = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL)));
    if let Some(mut pipe) = child.stderr.take() {
        let kept = Arc::clone(&stderr);
        let reader = std::thread::Builder::new()
            .name("sanitizer-stderr".to_owned())
            .spawn(move || {
                let mut buffer = [0_u8; 4096];
                while let Ok(read) = pipe.read(&mut buffer) {
                    if read == 0 {
                        break;
                    }
                    let _ = std::io::stderr().write_all(&buffer[..read]);
                    let mut held = service::lock(&kept);
                    for &byte in &buffer[..read] {
                        if held.len() >= STDERR_TAIL {
                            held.pop_front();
                        }
                        held.push_back(byte);
                    }
                }
            });
        if let Err(error) = reader {
            tracing::warn!(%error, "the sanitizer's stderr reader did not start");
        }
    }

    tracing::info!(pid, "started on-demand sanitizer process");
    Ok(Spawned {
        child,
        pid,
        lifeline: lifeline_write,
        stderr,
    })
}

fn sealed_file(bytes: &[u8]) -> Result<OwnedFd> {
    service::sealed_memfd(c"hlse-sanitizer-spec", bytes).context("creating sealed sanitizer spec")
}

fn write_frame<T: Serialize>(stream: &mut impl Write, value: &T) -> Result<()> {
    let payload = service::msgpack::encode(value).context("encoding a sanitizer frame")?;
    let length = u32::try_from(payload.len()).context("a sanitizer frame past 4 GiB")?;
    stream.write_all(&length.to_le_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut impl Read) -> Result<T> {
    let mut header = [0_u8; 4];
    stream.read_exact(&mut header)?;
    let length = u32::from_le_bytes(header) as usize;
    if length == 0 || length > proto::SPAN_PAGE_BYTES {
        bail!("a sanitizer frame of {length} bytes");
    }
    let mut payload = vec![0_u8; length];
    stream.read_exact(&mut payload)?;
    service::msgpack::decode(&payload).context("decoding a sanitizer frame")
}

fn read_frame_within<T: for<'de> Deserialize<'de>>(
    stream: &mut UnixStream,
    timeout: Duration,
) -> Result<T> {
    stream.set_read_timeout(Some(timeout))?;
    let read = read_frame(stream);
    let _ = stream.set_read_timeout(None);
    read.map_err(|error| {
        let kind = error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind);
        match kind {
            Some(std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                Silent(timeout).into()
            }
            _ => error,
        }
    })
}

#[derive(Debug)]
struct Silent(Duration);

impl std::fmt::Display for Silent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no frame within {}s", self.0.as_secs())
    }
}

impl std::error::Error for Silent {}

fn thread_states(pid: i32) -> String {
    let task = PathBuf::from(format!("/proc/{pid}/task"));
    let Ok(entries) = std::fs::read_dir(&task) else {
        return String::new();
    };
    let read = |tid: &std::ffi::OsStr, file: &str| {
        std::fs::read_to_string(task.join(tid).join(file))
            .map(|text| text.trim().to_owned())
            .unwrap_or_default()
    };
    let mut alike: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for entry in entries.flatten() {
        let tid = entry.file_name();
        let stat = read(&tid, "stat");
        let state = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .unwrap_or("?")
            .to_owned();
        let line = format!(
            "{} {state} wchan={} syscall={}",
            read(&tid, "comm"),
            read(&tid, "wchan"),
            read(&tid, "syscall"),
        );
        *alike.entry(line).or_default() += 1;
    }
    let lines: String = alike
        .into_iter()
        .map(|(line, count)| format!("\n  {count} x {line}"))
        .collect();
    format!("\n--- sanitizer threads ---{lines}")
}
