//! The colocated sanitizer worker process (`hlse engine --sanitizer`).
//!
//! Key architectural invariants:
//! - Independent non-MPS child process with zero-copy read-only shared `WeightStore`.
//! - Every GPU allocation and measured NVML footprint is booked authoritatively in Storage
//!   Server's `DeviceStorage` (`Item::Sanitizer`, enforced against `OutsideBound` via
//!   `sanitizer_config.memory_limit` and whole-GPU `DeviceBound`; zero headroom, zero floor,
//!   zero estimation).
//! - Consumes ONLY real captured traffic batches from `ReplayBuffer` (`ReplayBatch` ->
//!   [`super::replay::CalibratedPlan`]: prefix reconstruction, captured step, `D = 4`
//!   teacher-forced follow-up decode, and matched-sample `B/2 + B/2` half-batch self-calibration).
//! - Keeps Gen 0 `GoldenRef` permanently pinned for the life of the epoch (never overwritten on
//!   intermediate generation commits; intermediate candidate modules are released via
//!   `release_unused_modules()`; weight/format epoch changes rebuild `GoldenRef`).
//! - Fills `PoisonPool` with `0x7FC0_0000` NaN before every replay (never zero-fill) and checks
//!   all bystander guard blocks byte-for-byte after every candidate replay.
//! - Evaluates matched-sample `B/2` self-calibrated `evaluate_gate`; demotes per-operator
//!   `compare_operators` strictly to post-rejection offline diagnostics.
//! - Performs orderly userspace teardown on `Shutdown` (stream sync -> drop runners/caches ->
//!   parallel `member.release()` + `ncclCommDestroy` -> drop `WeightStore` -> `reclaim::flush()`
//!   -> release outside-quota ledger -> `PrimaryContext::reset_all()` -> clean `Ok(())` exit;
//!   never calls `libc::_exit(0)` on normal shutdown).

mod candidate;
mod ipc;
mod memory;
mod modules;
mod pacing;
mod rank;
mod replay;
mod session;
mod succession;
#[cfg(test)]
mod tests;

use std::io::{Read, Write};
use std::os::fd::{FromRawFd, RawFd};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};

use super::group::Peers;
use super::progress::Progress;
use super::{SanitizerFrame, SanitizerRequest, SanitizerSpec};

pub(in crate::process::sanitizer) use self::ipc::Failure;
#[cfg(test)]
pub(in crate::process::sanitizer) use self::memory::{
    LAZY_CUBIN_FIRST_FORWARD_HEADROOM, observed_open_overhead, select_batch_with_lazy_headroom,
};
#[cfg(test)]
pub(in crate::process::sanitizer) use self::pacing::{
    COLOCATED_DUTY_MULTIPLIER, COLOCATED_INTER_STEP_PAUSE,
    COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES, COLOCATED_INTRA_STEP_ESCALATED_MIN_CAP,
    COLOCATED_INTRA_STEP_LAUNCH_STRIDE, COLOCATED_INTRA_STEP_MAX_YIELD,
    COLOCATED_INTRA_STEP_MIN_YIELD, effective_inter_step_pause, effective_intra_step_pace,
};
#[cfg(test)]
pub(crate) use self::replay::{
    ReplaySide, merge_calibration_baselines, resolve_publish_calibration,
    run_calibrated_verification, run_lazy_calibrated_verification, run_replay_steps,
};
#[cfg(test)]
pub(in crate::process::sanitizer) use self::replay::{
    needs_forced_rerun, project_published_row_prefix,
};

use self::ipc::{Incoming, connect_ipc_and_peers};
use self::session::Session;

/// Lowered OS scheduling priority (`nice`) for the colocated sanitizer process so host-side Wasm
/// loading, kernel cache lookups, and replay loops never preempt live serving engine threads.
const SANITIZER_PROCESS_NICE: libc::c_int = 10;

/// Entry point of the independent non-MPS sanitizer child process.
///
/// Loads pinned Gen 0 `GoldenRef` over zero-copy read-only shared weights, runs the selected real
/// `ReplayBatch` (plus matched-sample `B/2 + B/2` self-calibration), serves `Verify` / `Commit` /
/// `Discard` / `Succeed` requests, and performs orderly userspace teardown on `Shutdown` (zero
/// `libc::_exit(0)` stalls).
pub(crate) fn run_sanitizer_worker(spec: RawFd, ipc: Option<RawFd>) -> Result<()> {
    // Lower this sanitizer process's OS CPU scheduling priority so host-side Wasm compilation,
    // module loading, and replay pacing never preempt the live serving engine's threads.
    // SAFETY: `setpriority` on the calling process (`who = 0`) is safe and best-effort.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, SANITIZER_PROCESS_NICE);
    }

    // SAFETY: the parent engine created the sealed memfd exclusively for this process.
    let mut spec_file = unsafe { std::fs::File::from_raw_fd(spec) };
    let mut encoded = Vec::new();
    spec_file
        .read_to_end(&mut encoded)
        .context("reading the sanitizer specification")?;
    drop(spec_file);
    let spec: SanitizerSpec =
        service::msgpack::decode(&encoded).context("decoding the sanitizer specification")?;
    if let Some(supported) = spec.multicast_probed {
        let devices: Vec<platform::DeviceId> = spec
            .launch
            .devices
            .iter()
            .filter_map(|&d| i32::try_from(d).ok().map(platform::DeviceId))
            .collect();
        platform::Communicator::seed_local_multicast_probe(&devices, supported);
    }

    let began = Instant::now();
    let progress = Arc::new(Progress::default());
    let peer_lost: Arc<Mutex<Option<String>>> = Arc::default();
    let (engine, peers) = connect_ipc_and_peers(&spec, ipc, &progress, &peer_lost)?;

    // Bind a single explicit isolated `SourceScope` before any rank or module work so kernel
    // source and device build lookups never rely on a fallback scope, and every scoped rank thread
    // spawned via `rank::spawn_rank` / `rank::spawn_scoped_with_scope` inherits this exact scope.
    let source_scope = ops::SourceScope::new();
    let _source_guard = source_scope.enter();

    let mut session = match Session::load(&spec, &progress, &peers) {
        Ok(session) => session,
        Err(error) => {
            engine.fail(&peers, &format!("{error:#}"));
            return Err(error);
        }
    };
    if let Some(reason) = service::lock(&peer_lost).take() {
        session.teardown(true);
        let _ = std::io::stderr().flush();
        return Err(anyhow!(
            "sanitizer lost a cross-host peer during startup: {reason}"
        ));
    }
    crate::process::state_shared_memory();
    let ranks = match peers.agree(session.ranks.len(), |parts| {
        parts.into_iter().sum::<usize>()
    }) {
        Ok(ranks) => ranks,
        Err(failure) => {
            session.teardown(true);
            let _ = std::io::stderr().flush();
            return Err(anyhow!(failure.reason));
        }
    };
    if let Err(error) = engine.send(&SanitizerFrame::Loaded {
        init_ms: began.elapsed().as_millis() as u64,
        ranks,
    }) {
        session.teardown(false);
        let _ = std::io::stderr().flush();
        return Err(error);
    }

    // `Session::load` already executed pinned Gen 0 `golden_full` with `PoisonPool` verification
    // and exact NVML enforcement; matched-sample `B/2 + B/2` self-calibration runs lazily only
    // when a candidate or cross-epoch comparison observes non-zero divergence or a layout change.
    if let Err(failure) = peers.agree((), drop) {
        session.teardown(true);
        let _ = std::io::stderr().flush();
        return Err(anyhow!(failure.reason));
    }
    if let Err(error) = engine.send(&SanitizerFrame::Ready {
        suite_ms: session.golden_full_elapsed.as_millis() as u64,
    }) {
        session.teardown(false);
        let _ = std::io::stderr().flush();
        return Err(error);
    }

    loop {
        let request = match engine.recv() {
            Incoming::Request(request) => request,
            Incoming::Closed => {
                // Engine closed its end cleanly: perform orderly userspace teardown before exit.
                if let Peers::Leader(leader) = &peers {
                    let _ = leader.relay(SanitizerRequest::Shutdown);
                }
                session.teardown(false);
                let _ = std::io::stderr().flush();
                return Ok(());
            }
            Incoming::PeerLost(reason) => {
                // Peer link broke outside an agreement: run poisoned userspace teardown so
                // outside-quota reservations and local CUDA resources are released cleanly
                // without an abrupt `std::process::exit(1)` driver teardown stall.
                tracing::error!(
                    reason,
                    "sanitizer lost a cross-host peer; running poisoned userspace teardown"
                );
                session.teardown(true);
                let _ = std::io::stderr().flush();
                return Err(anyhow!("sanitizer lost a cross-host peer: {reason}"));
            }
        };
        // Relay every collective request (including Shutdown!) to cross-host members in order.
        if let Peers::Leader(leader) = &peers
            && matches!(
                request,
                SanitizerRequest::Verify { .. }
                    | SanitizerRequest::Succeed { .. }
                    | SanitizerRequest::PublishReference
                    | SanitizerRequest::Shutdown
            )
            && let Err(error) = leader.relay(request.clone())
        {
            if matches!(request, SanitizerRequest::Shutdown) {
                session.teardown(false);
                let _ = std::io::stderr().flush();
                return Ok(());
            }
            engine.fail(
                &peers,
                &format!("relaying a request to the sanitizer's members: {error:#}"),
            );
            session.teardown(true);
            return Err(error);
        }

        let outcome = match request {
            SanitizerRequest::Diagnose => continue,
            SanitizerRequest::Verify {
                generation,
                stated,
                golden,
                tolerance,
                inter_step_pause_ms,
            } => session
                .verify(
                    generation,
                    (&stated, &golden),
                    tolerance,
                    Duration::from_millis(inter_step_pause_ms),
                    (&peers, &engine),
                )
                .map(|outcome| SanitizerFrame::Verified(Box::new(outcome))),
            SanitizerRequest::Succeed {
                predecessor,
                tolerance,
            } => session
                .succeed(predecessor, tolerance, &peers)
                .map(|succession| SanitizerFrame::Succeeded(Box::new(succession))),
            SanitizerRequest::PublishReference => session
                .publish(&peers)
                .and_then(|()| peers.agree((), drop))
                .map(|()| SanitizerFrame::Ack),
            SanitizerRequest::Shutdown => {
                // Orderly userspace teardown: destroys runners, caches, NCCL/NVLS communicators,
                // flushes deferred VMM unmaps, releases outside-quota ledger, and resets primary
                // contexts cleanly in userspace so live serving suffers zero `_exit(0)` stall.
                session.teardown(false);
                let _ = engine.send(&SanitizerFrame::Ack);
                let _ = std::io::stderr().flush();
                return Ok(());
            }
        };
        match outcome {
            Ok(frame) => {
                if let Err(error) = engine.send(&frame) {
                    session.teardown(false);
                    let _ = std::io::stderr().flush();
                    return Err(error);
                }
            }
            Err(failure) if failure.agreed && !peers.speaks() => {}
            Err(failure) => {
                let poisoned = failure.poisoned || (peers.spans_hosts() && !failure.agreed);
                match peers.speaks() {
                    true => {
                        let _ = engine.send(&SanitizerFrame::Failed {
                            reason: failure.reason,
                            poisoned,
                        });
                    }
                    false => engine.fail(&peers, &failure.reason),
                }
                if poisoned {
                    session.teardown(true);
                    let _ = std::io::stderr().flush();
                    return Err(anyhow!("sanitizer exited after a poisoned failure"));
                }
            }
        }
    }
}
