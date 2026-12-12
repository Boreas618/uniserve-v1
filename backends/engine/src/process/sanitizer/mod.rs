//! The engine's in-process full-SM least-priority sanitizer.
//!
//! Verifies candidate generations and successor epochs directly inside `hlse engine` on real
//! captured traffic from the pure host-RAM `ReplayBuffer` before anything reaches live serving:
//!
//! ## Architecture & Isolation Guarantees
//! - **In-process full-SM `PrimaryContext` + 4-tier stream priorities**: Runs on the shared CUDA
//!   `PrimaryContext` with full physical SMs (no Green Context SM reduction) using hardware
//!   least-priority streams (`Stream::with_sanitizer_priority`) and least-priority NCCL
//!   collectives (`ops::Group::with_least_priority`), yielding on-device compute scheduling to
//!   live serving (`serving` / `side` streams) and transfers (`transfer` streams). When disjoint
//!   healthy idle GPUs with P2P access exist on the host, automatically offloads onto them with
//!   zero-copy read-only P2P weight mapping.
//! - **Graphed replay & zero serving-stall teardown**: Captures decode and repeated replay
//!   buckets into CUDA graphs launched under `GroupMode::GraphSubmit` (concurrent with live
//!   serving `GraphSubmit`), isolates per-session streams (`StreamScope`), kernel sources
//!   (`SourceScope`), and VMM/NVML accounting (`PrivateScope` -> `StorageTag::Sanitizer`), and
//!   performs scoped orderly teardown without ever resetting live primary contexts.
//! - **Steady-state async `GoldenRef` pre-publishing & isomorphic skip**: Pre-publishes Gen 0
//!   `GoldenRef` + `B/2` self-calibration asynchronously when real traffic arrives so subsequent
//!   `HoldSanitizer` returns immediately; cryptographically skips redundant GPU replay when
//!   weights, format, parallel layout, kernels, and numerical options are identical.
//! - **Full-chain cancellation & independent timeout**: Every wait and agreement obeys
//!   [`CancelSignal`] (aborting in milliseconds on disconnect/discard/close) and is bounded
//!   strictly by `sanitizer_config.timeout` (detached from `builder_config.timeout`).

mod group;
mod member;
pub(crate) mod numeric_gate;
pub(crate) mod poison;
mod progress;
mod published;
pub(crate) mod replay;
#[cfg(test)]
mod tests;
pub(crate) mod worker;

/// The launch generation the sanitizer's ranks connect to the Storage Server under: one no engine
/// launch takes (the daemon numbers those from one), so the sanitizer's connections never stand
/// for a rank of the serving epoch.
pub(super) const SANITIZER_ENGINE_ID: u64 = u64::MAX - 1;

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow, bail};
use hlse_core::Machine as _;
use hlse_core::sanitizer::{RunKind, SanitizerInput, SanitizerMachine, SanitizerOutput, StartKind};
use proto::config::{EngineArgs, GraphOptions, SanitizerConfig};
use serde::{Deserialize, Serialize};

use crate::process::control::host::{CancelSignal, EpochContext};
use crate::storage::client::StorageLaunch;

pub(crate) use self::member::SanitizerMember;
pub(crate) use self::numeric_gate::{GateMetrics, OperatorCheck, Verdict};
pub(crate) use self::replay::ReplayBatch;

use self::worker::{WorkerEvent, WorkerHandle};

/// Merges the parent engine's already-loaded kernel module keys into `launch.module_keys` so the
/// sanitizer hits cached artifacts by record without regenerating requests.
pub(super) fn merge_loaded_module_keys(launch: &mut EngineArgs) {
    let loaded = crate::modules::kernels::loaded_keys();
    if !loaded.is_empty() {
        let mut merged: BTreeSet<String> = std::mem::take(&mut launch.module_keys)
            .into_iter()
            .collect();
        merged.extend(loaded);
        launch.module_keys = merged.into_iter().collect();
    }
}

/// In-memory specification handed to an in-process sanitizer worker thread.
pub(super) struct SanitizerSpec {
    pub(super) launch: EngineArgs,
    pub(super) storage: StorageLaunch,
    /// Pinned Gen 0 `GoldenRef` graph options for this epoch (never mutated by intermediate
    /// commits).
    pub(super) golden: GraphOptions,
    pub(super) role: Role,
    /// Real captured serving batches from `ReplayBuffer` (strictly non-empty; zero synthetic
    /// fallback).
    pub(super) batches: Vec<ReplayBatch>,
    /// Hard per-GPU byte cap enforced via the exact outside-quota ledger
    /// (`sanitizer_config.memory_limit`).
    pub(super) memory_limit: u64,
    /// Bytes of `memory_limit` the replay content leaves free on every GPU for the candidate's
    /// own storage (its modules, its model's derived storage, its activation region): the room
    /// an earlier attempt of this verification measured the candidate to need
    /// (`worker::Failure::room`), zero on the first attempt and for a session that verifies no
    /// candidate.
    pub(super) candidate_room: u64,
    /// Effective token budget (`sanitizer_config.replay_tokens`).
    pub(super) replay_tokens: usize,
    /// Pre-resolved `(Environment, Toolchain)` fallback when the process compiler is absent.
    pub(super) pre_resolved_env: Option<(builder::Environment, builder::Toolchain)>,
}

/// Role in a single-host or multi-host sanitizer group.
pub(super) enum Role {
    Alone,
    Leader {
        instance: u64,
        members: usize,
        link: Option<TcpListener>,
        ranks: Option<TcpListener>,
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

/// Request sent from the leader engine to its in-process worker thread and relayed over TCP to
/// multi-host peer sanitizer members.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum SanitizerRequest {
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
    /// Perform orderly in-process teardown and exit cleanly.
    Shutdown,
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

struct SanitizerState {
    machine: SanitizerMachine,
    active_kind: Option<RunKind>,
    active_cancel: Option<Arc<CancelSignal>>,
    active_generation: Option<u64>,
    pre_publishing: bool,
    cancel_non_publish: bool,
    closing: bool,
}

/// Engine-side handle to the in-process full-SM least-priority sanitizer.
///
/// Keeps Gen 0 `golden` pinned for the entire epoch (never mutated on intermediate commits),
/// delegates all lifecycle, concurrency, hold, and promotion gating to [`SanitizerMachine`], and
/// consumes only real traffic delivered by the daemon leader or published references.
pub(crate) struct Sanitizer {
    launch: Mutex<EngineArgs>,
    storage: StorageLaunch,
    /// Pinned Gen 0 `GoldenRef` options for this epoch (immutable across intermediate commits).
    golden: GraphOptions,
    core: Mutex<SanitizerState>,
    changed: Condvar,
    /// Serializes in-process sanitizer sessions so at most one worker runs at a time.
    run_lock: Mutex<()>,
    members: Option<Arc<dyn MemberHosts>>,
    instances: AtomicU64,
    /// Most recent real `ReplayBatch` snapshot delivered by the daemon leader.
    last_batches: Mutex<Vec<ReplayBatch>>,
    /// Non-zero `options_digest` values already verified in this epoch (Gen 0 plus admitted
    /// generations) for zero-GPU Tier 1 isomorphic skip-reverification.
    verified_option_digests: Mutex<BTreeSet<[u8; 32]>>,
    /// Optional parent epoch [`CancelSignal`] captured at construction so epoch shutdown /
    /// disconnect cascades automatically into every in-process sanitizer run.
    epoch_cancel: Option<Arc<CancelSignal>>,
    /// Background steady-state async `GoldenRef` pre-publisher thread handle (joined on `close`).
    pre_publish_thread: Mutex<Option<JoinHandle<()>>>,
}

impl Sanitizer {
    /// Whether an engine of `launch` supports running the sanitizer (device execution with real
    /// checkpoint weights).
    pub(crate) fn supported(launch: &EngineArgs) -> bool {
        !launch.devices.is_empty()
            && launch.engine_config.load.format != "dummy"
            && !launch.engine_config.parallel.worker_groups.is_empty()
    }

    /// Creates an on-demand in-process sanitizer handle with pinned Gen 0 `golden` options for a
    /// serving engine (cold start or post-start handle).
    pub(crate) fn spawn(
        launch: EngineArgs,
        storage: StorageLaunch,
        golden: GraphOptions,
        members: Option<Arc<dyn MemberHosts>>,
    ) -> Arc<Self> {
        Self::with_machine(
            launch,
            storage,
            golden,
            members,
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
        Self::with_machine(
            launch,
            storage,
            golden,
            members,
            SanitizerMachine::new(start_kind),
        )
    }

    fn with_machine(
        launch: EngineArgs,
        storage: StorageLaunch,
        golden: GraphOptions,
        members: Option<Arc<dyn MemberHosts>>,
        machine: SanitizerMachine,
    ) -> Arc<Self> {
        let mut verified_option_digests = BTreeSet::new();
        let golden_digest = published::options_digest_of(&worker::judged(&golden));
        if golden_digest != [0; 32] {
            verified_option_digests.insert(golden_digest);
        }
        Arc::new(Self {
            launch: Mutex::new(launch),
            storage,
            golden,
            core: Mutex::new(SanitizerState {
                machine,
                active_kind: None,
                active_cancel: None,
                active_generation: None,
                pre_publishing: false,
                cancel_non_publish: false,
                closing: false,
            }),
            changed: Condvar::new(),
            run_lock: Mutex::new(()),
            members,
            instances: AtomicU64::new(0),
            last_batches: Mutex::new(Vec::new()),
            verified_option_digests: Mutex::new(verified_option_digests),
            epoch_cancel: EpochContext::current().cancel,
            pre_publish_thread: Mutex::new(None),
        })
    }

    /// Creates a per-run [`CancelSignal`] linked as a child of the epoch's [`CancelSignal`]
    /// (when present) so epoch teardown or engine disconnect cancels the run immediately.
    fn make_run_cancel(&self) -> Arc<CancelSignal> {
        match &self.epoch_cancel {
            Some(parent) => parent.child(),
            None => Arc::new(CancelSignal::default()),
        }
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
        let mut state = service::lock(&self.core);
        state.machine.take(SanitizerInput::BeginEarlySanitizer);
        let outputs = hlse_core::machine::drain(&mut state.machine);
        match outputs.as_slice() {
            [SanitizerOutput::EarlyStarted] => {
                state.active_kind = Some(RunKind::Succeed);
                self.changed.notify_all();
                Ok(())
            }
            [SanitizerOutput::Refused(reason)] => {
                self.changed.notify_all();
                bail!("SanitizerMachine refused early sanitizer start: {reason:?}")
            }
            other => {
                self.changed.notify_all();
                bail!("unexpected SanitizerMachine output on BeginEarlySanitizer: {other:?}")
            }
        }
    }

    /// Records that the overlapped early epoch sanitizer completed orderly teardown.
    pub(crate) fn finish_early(&self, passed: bool, published: bool) {
        let mut state = service::lock(&self.core);
        state.active_kind = None;
        state.active_cancel = None;
        state.active_generation = None;
        state
            .machine
            .take(SanitizerInput::FinishEarlySanitizer { passed, published });
        let _ = hlse_core::machine::drain(&mut state.machine);
        self.changed.notify_all();
    }

    /// Checks with [`SanitizerMachine`] that no early sanitizer session is live before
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

    /// Triggers non-blocking steady-state asynchronous Gen 0 `GoldenRef` pre-publishing on real
    /// `ReplayBuffer` traffic so subsequent hot-update `HoldSanitizer` returns immediately with
    /// zero GPU wait.
    ///
    /// No-op when disabled, already published, already pre-publishing, held, closing, or `batches`
    /// is empty.
    pub(crate) fn pre_publish(self: &Arc<Self>, batches: Vec<ReplayBatch>) {
        if batches.is_empty() || self.has_published() {
            return;
        }
        let settings = self.settings();
        if !settings.enabled || settings.validate().is_err() {
            return;
        }
        {
            let mut last = service::lock(&self.last_batches);
            if last.is_empty() {
                *last = batches.clone();
            }
        }
        {
            let mut state = service::lock(&self.core);
            if state.closing
                || state.pre_publishing
                || state.machine.is_closed()
                || state.machine.is_held()
                || state.machine.child_live()
                || state.machine.has_published()
            {
                return;
            }
            state.pre_publishing = true;
        }

        // Reap any previously finished background pre-publish handle before spawning.
        if let Some(prev) = service::lock(&self.pre_publish_thread).take() {
            let _ = prev.join();
        }

        let sanitizer = Arc::clone(self);
        let slot_ctx = EpochContext::current();
        match std::thread::Builder::new()
            .name("sanitizer-prepublish".to_owned())
            .spawn(move || {
                struct ClearPrePublishing<'a>(&'a Sanitizer);
                impl Drop for ClearPrePublishing<'_> {
                    fn drop(&mut self) {
                        service::lock(&self.0.core).pre_publishing = false;
                        self.0.changed.notify_all();
                    }
                }
                let _clear = ClearPrePublishing(&sanitizer);
                let _ctx = slot_ctx.enter();
                // Non-blocking `try_lock(&run_lock)`: if another sanitizer run (`verify`/`succeed`/
                // `hold`) already owns `run_lock`, exit immediately and clear `pre_publishing` so
                // a concurrent `hold()` never blocks behind an in-flight verification.
                if let Err(error) = sanitizer.publish_reference_inner(batches, true) {
                    tracing::info!(
                        error = %format!("{error:#}"),
                        "steady-state async GoldenRef pre-publish skipped or failed"
                    );
                }
            }) {
            Ok(handle) => {
                *service::lock(&self.pre_publish_thread) = Some(handle);
            }
            Err(error) => {
                service::lock(&self.core).pre_publishing = false;
                self.changed.notify_all();
                tracing::warn!(%error, "spawning steady-state GoldenRef pre-publisher failed");
            }
        }
    }

    /// Holds the sanitizer paused (`HoldSanitizer { held: true }`): immediately cancels any active
    /// non-`Publish` run (`Verify` or `Succeed`), awaits any in-flight steady-state async
    /// pre-publish, publishes Gen 0 `GoldenRef` once on `replay_batches` only if not yet published
    /// (instant `< 1 ms` when already pre-published), transitions [`SanitizerMachine`] into
    /// `Held`, and cancels/drains any other active run immediately.
    pub(crate) fn hold(self: &Arc<Self>, replay_batches: Vec<ReplayBatch>) {
        struct HoldCancelGuard<'a>(&'a Sanitizer);
        impl Drop for HoldCancelGuard<'_> {
            fn drop(&mut self) {
                let mut state = service::lock(&self.0.core);
                state.cancel_non_publish = false;
                self.0.changed.notify_all();
            }
        }
        let _hold_cancel = HoldCancelGuard(self);
        let wait_bound = self.settings().timeout;

        // Cancel any active non-Publish run immediately BEFORE waiting on `pre_publishing` or
        // acquiring `run_lock` for `publish_reference`, so `hold()` never stalls behind `verify`
        // or `succeed`.
        let non_publish_cancel = {
            let mut state = service::lock(&self.core);
            state.cancel_non_publish = true;
            if state
                .active_kind
                .is_some_and(|kind| kind != RunKind::Publish)
            {
                state.active_cancel.clone()
            } else {
                None
            }
        };
        if let Some(cancel) = non_publish_cancel {
            cancel.trigger();
        }

        // Reuse any in-flight steady-state async pre-publish instead of aborting and redoing it.
        // Because `pre_publish` uses `try_lock(&self.run_lock)`, it clears `pre_publishing`
        // immediately whenever another run holds `run_lock`.
        {
            let state = service::lock(&self.core);
            if state.pre_publishing {
                let _ = self
                    .changed
                    .wait_timeout_while(state, wait_bound, |s| s.pre_publishing && !s.closing);
            }
        }
        if !replay_batches.is_empty()
            && !self.has_published()
            && let Err(error) = self.publish_reference(replay_batches)
        {
            tracing::warn!(
                error = %format!("{error:#}"),
                "predecessor sanitizer did not publish Gen 0 GoldenRef before epoch switch"
            );
        }
        let cancel_to_trigger = {
            let mut state = service::lock(&self.core);
            state.machine.take(SanitizerInput::RequestHold);
            let outputs = hlse_core::machine::drain(&mut state.machine);
            let cancel = if outputs.contains(&SanitizerOutput::HoldWaitActiveRun) {
                state.active_cancel.clone()
            } else {
                None
            };
            self.changed.notify_all();
            cancel
        };
        if let Some(cancel) = cancel_to_trigger {
            cancel.trigger();
            let state = service::lock(&self.core);
            let _ = self
                .changed
                .wait_timeout_while(state, wait_bound, |s| s.machine.child_live());
        }
    }

    /// Releases a `HoldSanitizer` pause (`HoldSanitizer { held: false }`).
    pub(crate) fn release_hold(&self) {
        let _ = self.step(SanitizerInput::ReleaseHold);
    }

    /// Returns the current sanitizer settings from the authoritative [`EngineArgs::engine_config`].
    pub(crate) fn settings(&self) -> SanitizerConfig {
        service::lock(&self.launch).engine_config.sanitizer
    }

    /// Synchronizes the full tuned [`proto::config::EngineConfig`] from the control thread so
    /// subsequent sanitizer runs never drift back to cold-start config snapshots.
    pub(crate) fn apply_engine_config(&self, config: &proto::config::EngineConfig) {
        service::lock(&self.launch).engine_config = config.clone();
    }

    /// Returns a snapshot of the sanitizer's current [`proto::config::EngineConfig`].
    #[cfg(test)]
    pub(crate) fn launch_config(&self) -> proto::config::EngineConfig {
        service::lock(&self.launch).engine_config.clone()
    }

    /// Builds an in-memory [`SanitizerSpec`] carrying the parent engine's already-loaded module
    /// keys and pre-resolved compiler environment.
    fn build_spec(&self, settings: &SanitizerConfig, batches: Vec<ReplayBatch>) -> SanitizerSpec {
        let mut launch = service::lock(&self.launch).clone();
        merge_loaded_module_keys(&mut launch);
        SanitizerSpec {
            launch,
            storage: self.storage.clone(),
            golden: self.golden.clone(),
            role: Role::Alone,
            batches,
            memory_limit: settings.memory_limit,
            candidate_room: 0,
            replay_tokens: settings.replay_tokens.get(),
            pre_resolved_env: crate::modules::kernels::resolved_environment(),
        }
    }

    /// Returns the pinned Gen 0 `GoldenRef` options for this epoch.
    #[cfg(test)]
    pub(crate) fn golden_options(&self) -> GraphOptions {
        self.golden.clone()
    }

    /// Admits no further run or pre-publish and cancels the active one, waiting for nothing.
    fn cancel_runs(&self) {
        let cancel_to_trigger = {
            let mut state = service::lock(&self.core);
            state.closing = true;
            let cancel = state.active_cancel.clone();
            self.changed.notify_all();
            cancel
        };
        if let Some(cancel) = cancel_to_trigger {
            cancel.trigger();
        }
    }

    /// Cancels any active in-process sanitizer run or steady-state pre-publisher and admits no
    /// further one, without waiting for either to unwind or joining any thread.
    ///
    /// For an epoch that ends on a sticky device fault: a sanitizer thread may then wait for a
    /// device kernel that never completes, so [`Self::close`] could wait for it without end. The
    /// caller keeps the handle undropped for the rest of the process, because dropping the last
    /// handle closes it ([`Drop`]).
    pub(crate) fn abandon(&self) {
        self.cancel_runs();
    }

    /// Closes the handle, cancelling any active in-process sanitizer run or steady-state
    /// pre-publisher immediately and waiting cleanly for scoped teardown to complete.
    pub(crate) fn close(&self) {
        let wait_bound = self.settings().timeout;
        self.cancel_runs();
        {
            let mut state = service::lock(&self.core);
            if state.machine.child_live() || state.pre_publishing {
                let (waited, _) = self
                    .changed
                    .wait_timeout_while(state, wait_bound, |s| {
                        s.machine.child_live() || s.pre_publishing
                    })
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state = waited;
            }
            state.active_kind = None;
            state.active_cancel = None;
            state.active_generation = None;
            state.cancel_non_publish = false;
            state.machine.take(SanitizerInput::Close);
            let _ = hlse_core::machine::drain(&mut state.machine);
            self.changed.notify_all();
        }
        let handle = service::lock(&self.pre_publish_thread).take();
        if let Some(handle) = handle
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }

    /// Whether this epoch's pinned Gen 0 `GoldenRef` reference has already been published on the
    /// host's Storage Server.
    pub(crate) fn has_published(&self) -> bool {
        service::lock(&self.core).machine.has_published()
    }

    /// Marks this handle as already published (used in pure-CPU behavioral tests exercising
    /// steady-state pre-publish fast paths).
    #[cfg(test)]
    pub(crate) fn mark_published_for_test(&self) {
        let _ = self.step(SanitizerInput::BeginRun {
            kind: RunKind::Publish,
            generation: 0,
        });
        self.complete_run(true, true, false);
    }

    /// Enters a `Verify` run of `generation` that nothing completes, as a run whose thread waits
    /// for the device leaves the handle, and returns the run's cancel signal (used in pure-CPU
    /// behavioral tests of how an ending epoch treats such a run).
    #[cfg(test)]
    pub(crate) fn begin_unfinished_run_for_test(&self, generation: u64) -> Arc<CancelSignal> {
        self.acquire_run(RunKind::Verify, generation)
            .expect("an idle handle starts a run");
        let cancel = Arc::new(CancelSignal::default());
        service::lock(&self.core).active_cancel = Some(Arc::clone(&cancel));
        cancel
    }

    fn acquire_run(&self, kind: RunKind, generation: u64) -> Result<()> {
        let mut state = service::lock(&self.core);
        state
            .machine
            .take(SanitizerInput::BeginRun { kind, generation });
        let outputs = hlse_core::machine::drain(&mut state.machine);
        match outputs.as_slice() {
            [SanitizerOutput::RunStarted { .. }] => {
                state.active_kind = Some(kind);
                self.changed.notify_all();
                Ok(())
            }
            [SanitizerOutput::Refused(reason)] => {
                self.changed.notify_all();
                bail!("the sanitizer cannot start {kind:?}: {reason:?}")
            }
            other => {
                self.changed.notify_all();
                bail!("unexpected SanitizerMachine output on BeginRun: {other:?}")
            }
        }
    }

    fn complete_run(&self, passed: bool, published: bool, early: bool) {
        if early {
            self.finish_early(passed, published);
        } else {
            let mut state = service::lock(&self.core);
            state.active_kind = None;
            state.active_cancel = None;
            state.active_generation = None;
            state
                .machine
                .take(SanitizerInput::FinishRun { passed, published });
            let _ = hlse_core::machine::drain(&mut state.machine);
            self.changed.notify_all();
        }
    }

    /// Runs an on-demand Gen 0 `GoldenRef` publish pass on real `ReplayBuffer` batches (followed
    /// immediately by orderly in-process teardown) if this epoch has not yet published a reference
    /// for cross-epoch comparison. No-op in `< 1 us` if already published.
    pub(crate) fn publish_reference(self: &Arc<Self>, batches: Vec<ReplayBatch>) -> Result<()> {
        self.publish_reference_inner(batches, false)
    }

    fn publish_reference_inner(
        self: &Arc<Self>,
        batches: Vec<ReplayBatch>,
        non_blocking: bool,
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
        let _run_guard = if non_blocking {
            match self.run_lock.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::WouldBlock) => return Ok(()),
                Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            }
        } else {
            service::lock(&self.run_lock)
        };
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
        let timeout = settings.timeout;
        let worker = match self.launch_and_ready(spec, timeout, None) {
            Ok(worker) => worker,
            Err(error) => {
                self.complete_run(false, false, false);
                return Err(error);
            }
        };
        let published = (|| -> Result<()> {
            worker
                .send(SanitizerRequest::PublishReference)
                .context("asking in-process sanitizer to publish Gen 0 GoldenRef reference")?;
            match worker.recv(timeout)? {
                WorkerEvent::Ack => Ok(()),
                WorkerEvent::Failed { reason, .. } => {
                    bail!("sanitizer failed to publish Gen 0 GoldenRef reference: {reason}")
                }
                other => bail!("sanitizer answered PublishReference with {other:?}"),
            }
        })();
        self.teardown_worker(worker, published.is_err());
        self.complete_run(published.is_ok(), published.is_ok(), false);
        published
    }

    /// Runs an on-demand sanitizer verification of candidate `generation` (`stated`) against
    /// pinned Gen 0 `GoldenRef` using ONLY real captured traffic from `ReplayBuffer`.
    ///
    /// Uses Tier 1 cryptographic option/source digest skip when the candidate is identical to an
    /// already-verified generation in this epoch, and otherwise runs full in-process least-priority
    /// graphed `NumericGate` verification bounded strictly by `sanitizer_config.timeout` +
    /// [`CancelSignal`].
    pub(crate) fn verify(
        self: &Arc<Self>,
        generation: u64,
        stated: GraphOptions,
        batches: Vec<ReplayBatch>,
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

        self.await_resolution()?;
        let _run_guard = service::lock(&self.run_lock);
        self.acquire_run(RunKind::Verify, generation)?;

        let pinned_batch = if self.has_published() {
            match published::Publisher::new(self.storage.clone(), self.baseline_rank())
                .read(self.storage.epoch)
            {
                Ok(Some(published)) => Some(published.batch),
                Ok(None) => None,
                Err(error) => {
                    self.complete_run(false, false, false);
                    return Err(error.context(format!(
                        "reading epoch {}'s published Gen 0 reference before verify failed",
                        self.storage.epoch
                    )));
                }
            }
        } else {
            None
        };
        let fresh_present = !batches.is_empty();
        if fresh_present {
            *service::lock(&self.last_batches) = batches.clone();
        }
        let last = if fresh_present {
            Vec::new()
        } else {
            service::lock(&self.last_batches).clone()
        };
        let batches = select_verify_batches(pinned_batch, batches, &last);
        if batches.is_empty() {
            self.complete_run(false, false, false);
            bail!(
                "sanitizer received zero real batches from ReplayBuffer \
                 (send a real request before triggering an update)"
            );
        }

        // Tier 1 zero-GPU isomorphic skip: when the candidate's numerical options, Wasm module
        // digests, and kernel source digests match an already-verified fingerprint in this epoch,
        // skip spawning a GPU session completely (`< 1 ms`).
        let stated_opt_digest = published::options_digest_of(&worker::judged(&stated));
        if stated_opt_digest != [0; 32]
            && service::lock(&self.verified_option_digests).contains(&stated_opt_digest)
        {
            tracing::info!(
                generation,
                "sanitizer skipped GPU session for cryptographically isomorphic same-epoch candidate"
            );
            let already_published = self.has_published();
            self.complete_run(true, already_published, false);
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

        let timeout = settings.timeout;

        // One attempt of the verification, in a session of its own: the outcome, or the room the
        // candidate's build lacked beside the session's replay content.
        enum Attempt {
            Verified(Box<VerifyOutcome>),
            NoRoom { reason: String, room: u64 },
        }

        // The candidate's own storage is taken from the same `memory_limit` as the replay
        // content, and is known only once the candidate is built. A build that is refused for
        // room states the room it needs (`worker::Failure::room`); the verification then runs
        // again in a session whose replay content leaves that room free. The stated room is the
        // candidate's storage up to the refused request, so each attempt states more than the
        // one before and the replay content strictly narrows; the attempts end when the
        // candidate fits, or when the session finds no real batch within what is left and
        // states the parts in bytes.
        let mut candidate_room = 0_u64;
        let result = loop {
            let mut spec = self.build_spec(&settings, batches.clone());
            spec.candidate_room = candidate_room;
            let worker = match self.launch_and_ready(spec, timeout, Some(generation)) {
                Ok(worker) => worker,
                Err(error) => {
                    self.complete_run(false, false, false);
                    return Err(error);
                }
            };

            let attempt = (|| -> Result<Attempt> {
                let request = SanitizerRequest::Verify {
                    generation,
                    stated: Box::new(stated.clone()),
                    golden: Box::new(self.golden.clone()),
                    tolerance: settings.tolerance,
                };
                worker.send(request).with_context(|| {
                    format!("asking sanitizer to verify generation {generation}")
                })?;

                let first = worker.recv(timeout).map_err(|error| {
                    anyhow!(
                        "sanitizer did not compile and load generation {generation}: {error:#}{}",
                        worker.diagnosis(&error)
                    )
                })?;
                let last = match first {
                    WorkerEvent::Executing => worker.recv(timeout).map_err(|error| {
                        anyhow!(
                            "sanitizer replay of generation {generation} did not end: {error:#}{}",
                            worker.diagnosis(&error)
                        )
                    })?,
                    other => other,
                };
                match last {
                    WorkerEvent::Verified(outcome) => Ok(Attempt::Verified(outcome)),
                    WorkerEvent::Failed {
                        reason,
                        poisoned: true,
                        ..
                    } => Err(anyhow!(
                        "sanitizer faulted on generation {generation}: {reason}"
                    )),
                    WorkerEvent::Failed {
                        reason,
                        poisoned: false,
                        cancelled: true,
                        ..
                    } => Err(anyhow!(
                        "sanitizer verification of generation {generation} cancelled: {reason}"
                    )),
                    WorkerEvent::Failed {
                        reason,
                        poisoned: false,
                        cancelled: false,
                        room,
                    } if room > 0 => Ok(Attempt::NoRoom { reason, room }),
                    WorkerEvent::Failed {
                        reason,
                        poisoned: false,
                        cancelled: false,
                        ..
                    } => Err(Refused(reason).into()),
                    other => bail!("sanitizer answered verification with {other:?}"),
                }
            })();
            self.teardown_worker(worker, !matches!(attempt, Ok(Attempt::Verified(_))));

            match attempt {
                Ok(Attempt::Verified(outcome)) => break Ok(*outcome),
                Ok(Attempt::NoRoom { reason, room }) if room > candidate_room => {
                    tracing::info!(
                        generation,
                        room,
                        earlier_room = candidate_room,
                        reason,
                        "the candidate's own storage found no room beside the sanitizer's replay \
                         content; verifying again over replay content narrowed by that room"
                    );
                    candidate_room = room;
                }
                // A build that lacks no more room than its session already left free is not
                // helped by narrowing the content further: the refusal stands.
                Ok(Attempt::NoRoom { reason, .. }) => break Err(Refused(reason).into()),
                Err(error) => break Err(error),
            }
        };

        let admitted = matches!(&result, Ok(out) if matches!(out.verdict, Verdict::Admitted));
        if admitted && stated_opt_digest != [0; 32] {
            service::lock(&self.verified_option_digests).insert(stated_opt_digest);
        }
        self.complete_run(admitted, result.is_ok(), false);
        result
    }

    /// Runs an on-demand cross-epoch sanitizer comparison against epoch `predecessor`'s published
    /// Gen 0 `GoldenRef` reference on real `ReplayBuffer` traffic.
    pub(crate) fn succeed(self: &Arc<Self>, predecessor: u64) -> Result<Succession> {
        self.succeed_inner(predecessor, false)
    }

    /// Runs the overlapped early cross-epoch sanitizer comparison after [`Self::begin_early`]
    /// already acquired the [`SanitizerMachine`] run slot.
    pub(crate) fn succeed_early(self: &Arc<Self>, predecessor: u64) -> Result<Succession> {
        self.succeed_inner(predecessor, true)
    }

    fn succeed_inner(self: &Arc<Self>, predecessor: u64, early: bool) -> Result<Succession> {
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

        let mut publisher = published::Publisher::new(self.storage.clone(), self.baseline_rank());
        let pred_published = match publisher.read(predecessor) {
            Ok(found) => found,
            Err(error) => {
                // Storage/I/O read error reading predecessor's GoldenRef MUST fail the update,
                // never downgrade to `Succession::Uncompared`.
                self.complete_run(false, false, early);
                return Err(error.context(format!(
                    "reading epoch {predecessor}'s published Gen 0 reference failed"
                )));
            }
        };

        // Tier 1 zero-GPU cross-epoch isomorphic skip on single-host epochs: when canonical
        // checkpoint, weight identity (`base`, `lora_path`, `locks`, `root`, `load.format`,
        // `dtype`), numerical execution config (`executable`, `max_model_len`, `kv_cache`, `moe`,
        // `builder`, `device`), parallel layout, active compiler/target/device `Build`, and
        // numerical graph/module/kernel-source options match predecessor's already-calibrated
        // `GoldenRef`, carry forward the calibrated `GoldenRef` directly to this epoch and return
        // `Admitted` in `< 5 ms` with zero GPU replay. Falls through to Tier 2 whenever any
        // digest (including `own_build_digest`) is unavailable or differs.
        if self.members.is_none()
            && let Some(read_pub) = &pred_published
        {
            let own_build_digest = crate::modules::kernels::compiler()
                .map(|compiler| published::build_digest_of(compiler.build()))
                .unwrap_or([0; 32]);
            let tier1_match = {
                let launch = service::lock(&self.launch);
                published::is_tier1_isomorphic(
                    &launch.engine_config,
                    &worker::judged(&self.golden),
                    own_build_digest,
                    read_pub,
                )
            };
            if tier1_match {
                if let Err(error) = publisher.publish(
                    &read_pub.identity,
                    &read_pub.batch,
                    &read_pub.outputs,
                    &read_pub.calibration,
                ) {
                    self.complete_run(false, false, early);
                    return Err(error.context(format!(
                        "carrying forward predecessor epoch {predecessor}'s GoldenRef failed"
                    )));
                }
                tracing::info!(
                    predecessor,
                    "sanitizer skipped cross-epoch GPU session for cryptographically isomorphic epoch"
                );
                self.complete_run(true, true, early);
                return Ok(Succession::Judged {
                    metrics: Box::new(GateMetrics::default()),
                    verdict: Verdict::Admitted,
                    reordered: None,
                });
            }
        }

        let batches = match pred_published {
            Some(published) => vec![published.batch],
            None => service::lock(&self.last_batches).clone(),
        };
        if batches.is_empty() {
            self.complete_run(true, false, early);
            return Ok(Succession::Uncompared(format!(
                "epoch {predecessor} published no sanitizer reference and no real ReplayBuffer \
                 batch is available yet"
            )));
        }

        let spec = self.build_spec(&settings, batches);
        let timeout = settings.timeout;
        let worker = match self.launch_and_ready(spec, timeout, None) {
            Ok(worker) => worker,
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
            worker.send(request).with_context(|| {
                format!("asking sanitizer to compare against epoch {predecessor}")
            })?;
            let answer = worker.recv(timeout).map_err(|error| {
                anyhow!(
                    "sanitizer comparison against epoch {predecessor} did not end: {error:#}{}",
                    worker.diagnosis(&error)
                )
            })?;
            match answer {
                WorkerEvent::Succeeded(succession) => Ok(*succession),
                WorkerEvent::Failed { reason, .. } => Err(anyhow!(
                    "sanitizer failed to compare against epoch {predecessor}: {reason}"
                )),
                other => bail!("sanitizer answered cross-epoch comparison with {other:?}"),
            }
        })();

        self.teardown_worker(worker, result.is_err());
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

    /// Spawns the on-demand in-process sanitizer worker (and multi-host members), waits for
    /// `Loaded` and `Ready`, and registers its [`CancelSignal`] for immediate abort on
    /// hold/discard/close.
    fn launch_and_ready(
        &self,
        spec: SanitizerSpec,
        timeout: Duration,
        generation: Option<u64>,
    ) -> Result<WorkerHandle> {
        {
            let state = service::lock(&self.core);
            if state.closing || state.machine.is_closed() {
                bail!("the sanitizer closed before starting");
            }
            if state.cancel_non_publish
                && state
                    .active_kind
                    .is_some_and(|kind| kind != RunKind::Publish)
            {
                bail!("the sanitizer was held before starting");
            }
        }
        let cancel = self.make_run_cancel();
        {
            let mut state = service::lock(&self.core);
            if state.closing || state.machine.is_closed() {
                bail!("the sanitizer closed while starting");
            }
            if state.cancel_non_publish
                && state
                    .active_kind
                    .is_some_and(|kind| kind != RunKind::Publish)
            {
                bail!("the sanitizer was held while starting");
            }
            state.active_cancel = Some(Arc::clone(&cancel));
            state.active_generation = generation;
            self.changed.notify_all();
        }
        let worker = match self.spawn_worker(spec, Arc::clone(&cancel)) {
            Ok(worker) => worker,
            Err(error) => {
                let mut state = service::lock(&self.core);
                state.active_cancel = None;
                state.active_generation = None;
                self.changed.notify_all();
                return Err(error);
            }
        };

        let ready = (|| -> Result<()> {
            let (init_ms, ranks) = wait_loaded(&worker, timeout)?;
            let suite_ms = wait_ready(&worker, timeout)?;
            tracing::info!(
                init_ms,
                ranks,
                suite_ms,
                "in-process sanitizer computed pinned Gen 0 GoldenRef"
            );
            Ok(())
        })();

        if let Err(error) = ready {
            self.teardown_worker(worker, true);
            return Err(error);
        }
        Ok(worker)
    }

    fn teardown_worker(&self, mut worker: WorkerHandle, cancel_now: bool) {
        worker.shutdown(cancel_now);
        let mut state = service::lock(&self.core);
        state.active_cancel = None;
        state.active_generation = None;
        self.changed.notify_all();
    }

    /// Committing generation `generation` keeps pinned Gen 0 `golden` unchanged (eliminating
    /// multi-generation cumulative drift) and unblocks any waiting verification.
    pub(crate) fn commit(self: &Arc<Self>, generation: u64, _options: GraphOptions) {
        self.settled(generation);
    }

    /// Discards `generation`, cancels any active verification targeting `generation` immediately,
    /// and unblocks any waiting verification.
    pub(crate) fn discard(self: &Arc<Self>, generation: u64) {
        let cancel = {
            let state = service::lock(&self.core);
            if state.active_generation == Some(generation) {
                state.active_cancel.clone()
            } else {
                None
            }
        };
        if let Some(cancel) = cancel {
            cancel.trigger();
        }
        self.settled(generation);
    }

    pub(crate) fn committing(&self, generation: u64) {
        let _ = self.step(SanitizerInput::BeginResolve { generation });
    }

    pub(crate) fn settled(&self, generation: u64) {
        let _ = self.step(SanitizerInput::FinishResolve { generation });
    }

    /// Waits until no generation is being committed or discarded.
    ///
    /// # Errors
    ///
    /// Once the sanitizer closes: a generation that was resolving when its epoch ended may
    /// never report its resolution, and no verification starts on a closing sanitizer.
    fn await_resolution(&self) -> Result<()> {
        let mut state = service::lock(&self.core);
        while state.machine.resolving().is_some() {
            if state.closing {
                bail!("the sanitizer closed while a generation was resolving");
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        Ok(())
    }

    fn spawn_worker(
        &self,
        mut spec: SanitizerSpec,
        cancel: Arc<CancelSignal>,
    ) -> Result<WorkerHandle> {
        let Some(hosts) = &self.members else {
            spec.role = Role::Alone;
            return worker::spawn_in_process_leader(spec, cancel);
        };
        let (host, peer_count) = {
            let world = spec
                .launch
                .world
                .as_ref()
                .context("a multi-host sanitizer serves an engine of no world")?;
            let (host, _) = world
                .store
                .rsplit_once(':')
                .with_context(|| format!("the epoch's rendezvous {} names no host", world.store))?;
            (host.to_owned(), world.peers)
        };
        let bind = || {
            TcpListener::bind((host.trim_start_matches('[').trim_end_matches(']'), 0))
                .with_context(|| format!("binding a listener of the sanitizer at {host}"))
        };
        let endpoint = |listener: &TcpListener| -> Result<String> {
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
        spec.role = Role::Leader {
            instance,
            members: peer_count as usize,
            link: Some(link),
            ranks: Some(ranks),
            rendezvous: start.rendezvous.clone(),
        };
        let mut handle = worker::spawn_in_process_leader(spec, cancel)?;
        handle.set_members(Arc::clone(hosts), instance);
        if let Err(error) = hosts.start_members(&start) {
            handle.shutdown(true);
            return Err(error.context("starting the sanitizer's members on the peers' hosts"));
        }
        tracing::info!(
            instance,
            members = peer_count,
            link = start.link,
            rendezvous = start.rendezvous,
            "started multi-host in-process sanitizer members"
        );
        Ok(handle)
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

fn wait_loaded(worker: &WorkerHandle, timeout: Duration) -> Result<(u64, usize)> {
    match worker.recv(timeout) {
        Ok(WorkerEvent::Loaded { init_ms, ranks }) => Ok((init_ms, ranks)),
        Ok(WorkerEvent::Failed { reason, .. }) => {
            bail!("the sanitizer did not start: {reason}")
        }
        Ok(other) => bail!("the sanitizer started with unexpected event {other:?}"),
        Err(error) => bail!(
            "the sanitizer was not set up: {error:#}{}",
            worker.diagnosis(&error)
        ),
    }
}

fn wait_ready(worker: &WorkerHandle, timeout: Duration) -> Result<u64> {
    match worker.recv(timeout) {
        Ok(WorkerEvent::Ready { suite_ms }) => Ok(suite_ms),
        Ok(WorkerEvent::Failed { reason, .. }) => {
            bail!("the sanitizer's GoldenRef calibration failed: {reason}")
        }
        Ok(other) => bail!("the sanitizer answered GoldenRef calibration with {other:?}"),
        Err(error) => bail!(
            "the sanitizer did not finish GoldenRef calibration: {error:#}{}",
            worker.diagnosis(&error)
        ),
    }
}

pub(super) fn write_frame<T: Serialize>(stream: &mut impl Write, value: &T) -> Result<()> {
    let payload = service::msgpack::encode(value).context("encoding a sanitizer frame")?;
    let length = u32::try_from(payload.len()).context("a sanitizer frame past 4 GiB")?;
    stream.write_all(&length.to_le_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

pub(super) fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut impl Read) -> Result<T> {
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

/// Minimum row count (`B/2 + B/2` with at least 2 rows per half) at which a pinned same-epoch
/// Gen 0 `GoldenRef` batch is retained verbatim without upgrading when wider multi-row traffic
/// arrives.
const TARGET_CALIBRATION_ROWS: usize = 4;

/// Chooses the real `ReplayBatch` list for [`Sanitizer::verify`].
///
/// Reuses an already-published same-epoch Gen 0 batch verbatim once it already reaches
/// [`TARGET_CALIBRATION_ROWS`] (avoiding batch drift and redundant `B/2` calibration across
/// multi-generation updates) or when `fresh` offers no wider multi-row batch. If an earlier
/// single-row or undersized warmup published a `< TARGET_CALIBRATION_ROWS` baseline and live
/// traffic now provides a strictly wider multi-row batch (`rows >= 2`), upgrades to `fresh` so
/// self-calibration reflects real multi-row `B/2 + B/2` variance rather than staying trapped at
/// `B == 1`.
fn select_verify_batches(
    pinned: Option<ReplayBatch>,
    fresh: Vec<ReplayBatch>,
    last: &[ReplayBatch],
) -> Vec<ReplayBatch> {
    if let Some(pinned) = pinned {
        let fresh_max_rows = fresh
            .iter()
            .map(|batch| batch.rows.len())
            .max()
            .unwrap_or(0);
        if pinned.rows.len() < TARGET_CALIBRATION_ROWS
            && fresh_max_rows >= 2
            && fresh_max_rows > pinned.rows.len()
        {
            return fresh;
        }
        return vec![pinned];
    }
    if !fresh.is_empty() {
        fresh
    } else {
        last.to_vec()
    }
}

#[cfg(test)]
mod verify_batch_tests {
    use proto::replay::{ReplayKind, ReplayRow};

    use super::*;

    fn batch(seq: u64, rows: usize) -> ReplayBatch {
        ReplayBatch {
            seq,
            rows: (0..rows)
                .map(|idx| ReplayRow {
                    request_id: idx as u64 + 1,
                    prefix_tokens: vec![1, 2, 3],
                    step_tokens: vec![4 + idx as u32],
                    followup_tokens: Vec::new(),
                    seed: Some(idx as u64),
                    kind: ReplayKind::Decode,
                    has_multimodal: false,
                })
                .collect(),
        }
    }

    #[test]
    fn select_verify_batches_upgrades_undersized_pinned_batch_and_keeps_calibrated_pin() {
        // Degraded `B == 1` published batch upgrades when live traffic supplies multi-row batches.
        let upgraded = select_verify_batches(Some(batch(0, 1)), vec![batch(5, 4)], &[]);
        assert_eq!(upgraded.len(), 1);
        assert_eq!(upgraded[0].seq, 5);
        assert_eq!(upgraded[0].rows.len(), 4);

        // Once pinned at `>= TARGET_CALIBRATION_ROWS` (`4`), reuse pinned Gen 0 verbatim even if
        // later traffic has more rows, avoiding cross-generation calibration drift.
        let kept = select_verify_batches(Some(batch(2, 4)), vec![batch(9, 8)], &[]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].seq, 2);
        assert_eq!(kept[0].rows.len(), 4);

        // Pure single-row deployments keep the pinned single-row batch verbatim.
        let single_kept = select_verify_batches(Some(batch(0, 1)), vec![batch(3, 1)], &[]);
        assert_eq!(single_kept.len(), 1);
        assert_eq!(single_kept[0].seq, 0);

        // Without a pinned batch, prefer `fresh` and fall back to `last`.
        let from_fresh = select_verify_batches(None, vec![batch(4, 2)], &[batch(1, 1)]);
        assert_eq!(from_fresh[0].seq, 4);
        let from_last = select_verify_batches(None, Vec::new(), &[batch(1, 1)]);
        assert_eq!(from_last[0].seq, 1);
    }
}
