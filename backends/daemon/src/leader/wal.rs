//! Single authoritative host-RAM request WAL, migration, and recovery module (`Wal`).
//!
//! Holds each in-flight request's record (`prompt_token_ids`, `generated_token_ids`, seed,
//! and `CacheResume` position) **once** in daemon host RAM alongside its lightweight
//! [`RecoveryCursor`], shared between the request's event stream ([`RequestEvents`]) and the
//! leader's recovery control plane ([`Wal`]).
//!
//! Detached from any worker CUDA context and never persisted to disk, this state survives:
//! - transparent engine migrations (drains, handoffs, losses, failed transfers),
//! - daemon in-place `exec` upgrades (carrying [`RecoveryCursor`] inside [`RequestCheckpoint`]),
//! - untrusted trial generation/epoch rollbacks (cleanly terminating only streams that already
//!   emitted untrusted tokens on the rolled-back engine epoch, while leaving unrelated epochs
//!   and streams with no untrusted emitted tokens uninterrupted), and
//! - hard GPU faults, which follow the same ordinary engine-loss continuation path so in-flight
//!   requests resume cleanly on healthy or replacement replicas without terminating unrelated
//!   replicas.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::task::{Context, Poll, ready};
use std::time::Instant;

use proto::replay::ReplayKind;
use proto::request::{
    CachePolicy, CacheResume, Event, GenerationRequest, Lend, MigrationCause, Request, RequestId,
    wire,
};
use serde::{Deserialize, Serialize};

use super::replay_buffer::{ReplayBuffer, TokenRangeSource, WalRowRef};
use crate::engine::client::{
    EngineClient, EventStream, Landing, StateSeeds, StreamCancelCause, SubmitError,
};
use crate::engine::hold::AdmissionGate;
use crate::node::choices::ChoiceSnapshot;

#[cfg(test)]
mod tests;

/// Which engine epoch and update kind a WAL trial covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialScope {
    /// In-place generation trial on serving engine `epoch`: only tokens emitted on `epoch`
    /// after [`Wal::enter_trial`] are untrusted; pre-trial tokens on `epoch` came from the
    /// trusted kept generation.
    Generation { epoch: u64 },
    /// New-epoch trial targeting engine `epoch`: any token emitted on `epoch` (including
    /// between target activation and `enter_trial`, or by post-trial arrivals) is untrusted;
    /// requests remaining on any other epoch are unaffected.
    Epoch { epoch: u64 },
}

impl TrialScope {
    /// Engine epoch governed by this trial scope.
    pub const fn epoch(self) -> u64 {
        match self {
            Self::Generation { epoch } | Self::Epoch { epoch } => epoch,
        }
    }
}

/// Lightweight per-request untrusted-token state embedded inside [`Wal`] and serialized across
/// daemon `exec` upgrades inside [`RequestCheckpoint`].
///
/// Tracks only the highest engine epoch that has emitted a token to the consumer stream, whether
/// any token was emitted while an uncommitted trial was active on an epoch, and any terminal
/// rollback error — never KV block sizes, checkpoint intervals, or cache positions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryCursor {
    /// Highest engine epoch (`EventStream::epoch()`) that has ever emitted a generated token to
    /// the consumer stream (`None` if no generated token has been emitted yet). Monotonic so
    /// migrating back to an older epoch never erases an emission on a newer target epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highest_emitted_epoch: Option<u64>,
    /// Engine epoch on which this stream emitted at least one token during an uncommitted trial
    /// (`Some(epoch)` until that trial commits or cancels cleanly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untrusted_epoch: Option<u64>,
    /// If non-`None`, this stream MUST terminate cleanly with this error message instead of
    /// migrating or stitching contradictory text after an untrusted trial rollback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminated_reason: Option<String>,
}

/// Where an active generation request is currently executing on a replica engine.
#[derive(Clone)]
pub(crate) struct ActivePlacement {
    /// Hold of the replica currently serving the request.
    pub(crate) hold: Arc<AdmissionGate>,
    /// Scheduler ordinal within that replica's engine (`None` only for an exec-adopted stream
    /// before its next migration).
    pub(crate) scheduler: Option<u32>,
    /// Engine-assigned request identifier (`EventStream::engine_id()`), addressed by
    /// `EngineOp::SetTransfer`.
    pub(crate) engine_request: RequestId,
}

/// Lightweight routing metadata for one active generation request captured from [`Wal`] for
/// post-program-swap transfer re-evaluation without cloning prompt or generated token vectors.
pub(crate) struct ActiveRouteItem {
    pub(crate) wal_id: RequestId,
    pub(crate) placement: ActivePlacement,
    pub(crate) priority: i32,
    pub(crate) prompt_len: u32,
    pub(crate) generated_len: u32,
    pub(crate) isolation_key: Option<u64>,
    pub(crate) extras: BTreeMap<String, String>,
}

impl ActiveRouteItem {
    pub(crate) fn is_active_decode(&self) -> bool {
        self.generated_len > 0
    }
}

/// Active streaming KV follow dispatched to a decode replica for an in-flight prefill request.
/// Cancelled automatically when the request is cancelled, retargeted, or faulted before handoff;
/// cleared without cancellation when `MigrationCause::Handoff` delivers the continuation to adopt
/// the follower holder.
struct ActiveFollow {
    client: Arc<EngineClient>,
    cancel: wire::CancelFollow,
}

/// Arms a fire-once `FromEngine::FollowReady` hook on `stream` so `ToEngine::Follow` is sent to
/// `decode` only after the prefill scheduler's `Request::Attach` completes in its Storage Server
/// (preventing any `Follow`-before-`Attach` race), and only while `entry` still targets `decode`
/// with compatible prefix seeds (`ps == ds`).
///
/// Must be called without holding `entry`'s mutex, because `stream.arm_follow` invokes the hook
/// synchronously when lender coordinates have already arrived.
fn arm_streaming_follow(
    wal_id: RequestId,
    record: &Request,
    stream: &EventStream,
    source_hold: &AdmissionGate,
    decode: &Next,
    entry: &Arc<Mutex<WalEntry>>,
) {
    let Request::Generation(generation) = record else {
        return;
    };
    let Some(decode_client) = decode.hold.client() else {
        return;
    };
    if let Some(source_client) = source_hold.client()
        && source_client.prefix_seeds() != decode_client.prefix_seeds()
    {
        return;
    }
    let prompt_tokens = u32::try_from(generation.prompt_token_ids.len()).unwrap_or(u32::MAX);
    let trace = generation.trace;
    let decode_coords = (decode.replica, decode.scheduler);
    let entry = Arc::clone(entry);
    stream.arm_follow(move |lender| {
        let mut guard = lock_entry(&entry);
        if guard.request.is_none()
            || guard.decode != Some(decode_coords)
            || guard.active_follow.is_some()
        {
            return;
        }
        decode_client.follow(wire::Follow {
            request: wal_id.0,
            scheduler: Some(decode_coords.1),
            endpoint: lender.endpoint.clone(),
            session: lender.session,
            owner: lender.owner,
            prompt_tokens,
            trace,
        });
        guard.active_follow = Some(ActiveFollow {
            client: decode_client,
            cancel: wire::CancelFollow {
                scheduler: Some(decode_coords.1),
                endpoint: lender.endpoint,
                session: lender.session,
                owner: lender.owner,
            },
        });
    });
}

/// Single authoritative host-RAM record for one in-flight request, shared via `Arc<Mutex<_>>`
/// between [`RequestEvents`] (the stream hot path) and [`Wal`] (leader recovery control plane).
///
/// Lock order invariant: whenever both locks are needed, [`Wal::state`] is ALWAYS acquired before
/// [`WalEntry`]; [`RequestEvents`] NEVER acquires [`Wal::state`] while holding a [`WalEntry`]
/// lock. On the per-token hot path, [`RequestEvents`] reads [`Wal::active_trial_epoch`] via a
/// lock-free atomic load and locks ONLY this uncontended per-request entry.
struct WalEntry {
    request_id: RequestId,
    /// Authoritative request record kept for migration, replay, and recovery; `None` for a
    /// taken-over stream without a record or once the stream finished/handed over.
    request: Option<Request>,
    /// Live replica/scheduler/engine placement while this request is admitted on an engine;
    /// `None` while a migration is pending or once the stream ends.
    placement: Option<ActivePlacement>,
    /// Pre-planned `(replica, scheduler)` decode target for `MigrationCause::Handoff`; cleared
    /// atomically across all entries when a program swap commits so stale targets from the prior
    /// schedule are never reused.
    decode: Option<(u32, u32)>,
    /// Monotonic program-swap epoch under which `request.transfer` and `decode` were last
    /// evaluated (updated on initial submission, re-routed migrations, and `set_transfer_if_placed`).
    evaluated_epoch: u64,
    /// Highest context position stated by any engine serving this request (`CacheResume`).
    num_computed_tokens: u32,
    /// Authoritative untrusted-token and rollback-termination state persisted across daemon exec.
    cursor: RecoveryCursor,
    /// Waker of the task currently awaiting this stream (in [`RequestEvents::poll_step`],
    /// [`RequestEvents::next_event`], [`RequestEvents::migrate_pending`], or response formatting),
    /// woken immediately when an untrusted trial rollback populates `cursor.terminated_reason`.
    terminated_waker: Option<std::task::Waker>,
    /// True from the moment a `MigrationCause::Handoff` boundary is received until the
    /// continuation generates its first token on the destination replica (or the request ends).
    /// Used by `Replicas::reevaluate_transfers` to pace live-decode handoffs strictly 1-in-flight
    /// per `(source_replica, dest_replica)` link without waking early before `LocalCopy` completes.
    resuming_handoff: bool,
    /// Active streaming KV follow sent to the pre-planned decode replica, if any.
    active_follow: Option<ActiveFollow>,
}

impl WalEntry {
    fn new(
        request_id: RequestId,
        request: Option<Request>,
        placement: Option<ActivePlacement>,
        decode: Option<(u32, u32)>,
        evaluated_epoch: u64,
        num_computed_tokens: u32,
        cursor: RecoveryCursor,
    ) -> Self {
        Self {
            request_id,
            request,
            placement,
            decode,
            evaluated_epoch,
            num_computed_tokens,
            cursor,
            terminated_waker: None,
            resuming_handoff: false,
            active_follow: None,
        }
    }

    fn cancel_active_follow(&mut self) {
        if let Some(follow) = self.active_follow.take() {
            follow.client.cancel_follow(follow.cancel);
        }
    }

    fn record_scheduled(&mut self, cached_tokens: u32) {
        self.num_computed_tokens = self.num_computed_tokens.max(cached_tokens);
    }

    fn record_commit(&mut self, num_computed_tokens: u32) {
        self.num_computed_tokens = self.num_computed_tokens.max(num_computed_tokens);
    }

    fn record_tokens(&mut self, ids: &[u32], stream_epoch: u64, active_trial_epoch: u64) {
        if let Some(Request::Generation(generation)) = &mut self.request {
            generation.generated_token_ids.extend_from_slice(ids);
            let total = u32::try_from(
                generation
                    .prompt_token_ids
                    .len()
                    .saturating_add(generation.generated_token_ids.len()),
            )
            .unwrap_or(u32::MAX);
            // A committed token's every position before it is computed.
            let position = total.saturating_sub(1);
            self.num_computed_tokens = self.num_computed_tokens.max(position);
        }
        if !ids.is_empty() && stream_epoch != 0 {
            self.cursor.highest_emitted_epoch = Some(
                self.cursor
                    .highest_emitted_epoch
                    .map_or(stream_epoch, |prev| prev.max(stream_epoch)),
            );
            if active_trial_epoch == stream_epoch {
                self.cursor.untrusted_epoch = Some(stream_epoch);
            }
        }
    }

    /// Consumes `self.request` for daemon exec handover and encodes it to protobuf wire bytes
    /// with its latest `CacheResume` provenance and `num_computed_tokens` (zero token-vector
    /// cloning).
    fn take_encoded_record(&mut self, provenance: Option<CacheResume>) -> Option<Vec<u8>> {
        let mut record = self.request.take()?;
        reach_cache(record.cache_mut(), provenance, self.num_computed_tokens);
        Some(prost::Message::encode_to_vec(&record.to_wire()))
    }
}

fn lock_entry(entry: &Mutex<WalEntry>) -> MutexGuard<'_, WalEntry> {
    entry.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Polls `entry` for a WAL untrusted-rollback termination, registering `cx.waker()` under
/// `entry`'s mutex before returning `Poll::Pending` so a concurrent
/// [`Wal::terminate_untrusted_streams`] cannot miss waking the waiting task.
fn poll_entry_terminated(entry: &Mutex<WalEntry>, cx: &mut Context<'_>) -> Poll<String> {
    let mut guard = lock_entry(entry);
    if let Some(message) = guard.cursor.terminated_reason.clone() {
        return Poll::Ready(message);
    }
    if !guard
        .terminated_waker
        .as_ref()
        .is_some_and(|waker| waker.will_wake(cx.waker()))
    {
        guard.terminated_waker = Some(cx.waker().clone());
    }
    Poll::Pending
}

#[derive(Clone, Copy)]
struct ActiveTrial {
    update: u64,
    scope: TrialScope,
}

#[derive(Default)]
struct WalState {
    active_trial: Option<ActiveTrial>,
    /// Untrusted target epochs already rolled back (`TrialScope::Epoch` only), retaining their
    /// terminal error message so late socket-buffered tokens from a rolled-back target epoch are
    /// never delivered to the consumer. Bounded to the most recent 64 epochs.
    rolled_back_epochs: BTreeMap<u64, String>,
    entries: BTreeMap<RequestId, Arc<Mutex<WalEntry>>>,
}

/// Pure host-RAM write-ahead log owned by [`super::Leader`], tracking all in-flight requests
/// independently of worker CUDA contexts with zero duplicate token storage.
pub struct Wal {
    state: Mutex<WalState>,
    /// Lock-free mirror of `state.active_trial.map(|t| t.scope.epoch()).unwrap_or(0)` so the
    /// per-token hot path checks trial epoch membership without acquiring `Wal::state`.
    active_trial_epoch: AtomicU64,
    /// Lock-free fast-path flag indicating whether `state.rolled_back_epochs` is non-empty.
    has_rolled_back_epochs: AtomicBool,
    /// Leader-wide monotonic WAL entry identifier so multiple replicas whose `EngineClient`
    /// connection-local IDs each start at 1 never collide in [`WalState::entries`].
    next_id: AtomicU64,
    /// Wakes paced post-swap handoff loops whenever an in-flight handoff continuation produces
    /// its first token on the destination replica, diverges via another migration, or ends.
    handoff_settled: tokio::sync::Notify,
}

impl Default for Wal {
    fn default() -> Self {
        Self {
            state: Mutex::new(WalState::default()),
            active_trial_epoch: AtomicU64::new(0),
            has_rolled_back_epochs: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            handoff_settled: tokio::sync::Notify::new(),
        }
    }
}

impl Wal {
    /// Creates an empty host-RAM WAL.
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a leader-wide unique WAL key for a newly registered request stream.
    fn allocate_id(&self) -> RequestId {
        RequestId(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn lock(&self) -> MutexGuard<'_, WalState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Number of active requests tracked in host RAM.
    pub fn active_count(&self) -> usize {
        self.lock().entries.len()
    }

    /// Active trial update number, if any.
    pub fn active_trial(&self) -> Option<u64> {
        self.lock().active_trial.map(|active| active.update)
    }

    /// Lock-free read of the engine epoch currently in an uncommitted trial (`0` when none).
    fn active_trial_epoch(&self) -> u64 {
        self.active_trial_epoch.load(Ordering::Acquire)
    }

    /// Returns the rollback error if `epoch` is an untrusted target epoch that has already rolled
    /// back (`TrialScope::Epoch` only). Avoids locking `Wal::state` when no epoch has rolled back.
    fn rolled_back_epoch_reason(&self, epoch: u64) -> Option<String> {
        if epoch == 0 || !self.has_rolled_back_epochs.load(Ordering::Acquire) {
            return None;
        }
        self.lock().rolled_back_epochs.get(&epoch).cloned()
    }

    /// Clears every active request's pre-planned `decode` target (preventing
    /// `MigrationCause::Handoff` from routing back to a role-flipped target chosen by the prior
    /// schedule) and returns lightweight routing metadata for every active generation request
    /// currently admitted on an engine for sequential batch re-evaluation.
    ///
    /// Releases the global `Wal::state` lock immediately after cloning `Arc<Mutex<WalEntry>>`
    /// handles so per-entry inspection never stalls unrelated registrations or lookups, and never
    /// clones prompt or generated token vectors.
    pub(crate) fn clear_decodes_and_snapshot_active(&self) -> Vec<ActiveRouteItem> {
        let handles: Vec<(RequestId, Arc<Mutex<WalEntry>>)> = {
            let state = self.lock();
            state
                .entries
                .iter()
                .map(|(&wal_id, entry)| (wal_id, Arc::clone(entry)))
                .collect()
        };
        let mut active = Vec::with_capacity(handles.len());
        for (wal_id, entry) in handles {
            let mut guard = lock_entry(&entry);
            guard.decode = None;
            guard.cancel_active_follow();
            if let (Some(placement), Some(Request::Generation(generation))) =
                (&guard.placement, &guard.request)
            {
                active.push(ActiveRouteItem {
                    wal_id,
                    placement: placement.clone(),
                    priority: generation.priority,
                    prompt_len: u32::try_from(generation.prompt_token_ids.len())
                        .unwrap_or(u32::MAX),
                    generated_len: u32::try_from(generation.generated_token_ids.len())
                        .unwrap_or(u32::MAX),
                    isolation_key: generation.cache.isolation_key,
                    extras: generation.extras.clone(),
                });
            }
        }
        active
    }

    /// Clears the pre-planned `decode` target on a single active WAL entry and returns its
    /// lightweight routing metadata when it is still an admitted generation request (used to
    /// close the TOCTOU window when a program swap commits while a request's submission or
    /// migration is in flight).
    pub(crate) fn clear_decode_and_snapshot_entry(
        &self,
        wal_id: RequestId,
    ) -> Option<ActiveRouteItem> {
        let entry = {
            let state = self.lock();
            state.entries.get(&wal_id).cloned()?
        };
        let mut guard = lock_entry(&entry);
        guard.decode = None;
        guard.cancel_active_follow();
        if let (Some(placement), Some(Request::Generation(generation))) =
            (&guard.placement, &guard.request)
        {
            Some(ActiveRouteItem {
                wal_id,
                placement: placement.clone(),
                priority: generation.priority,
                prompt_len: u32::try_from(generation.prompt_token_ids.len()).unwrap_or(u32::MAX),
                generated_len: u32::try_from(generation.generated_token_ids.len())
                    .unwrap_or(u32::MAX),
                isolation_key: generation.cache.isolation_key,
                extras: generation.extras.clone(),
            })
        } else {
            None
        }
    }

    /// Returns whether `wal_id` is still placed on `(hold, engine_request)` without mutating WAL
    /// state (used to filter already-ended or migrated entries before dispatching `SetTransfer`).
    pub(crate) fn is_placed(
        &self,
        wal_id: RequestId,
        hold: &Arc<AdmissionGate>,
        engine_request: RequestId,
    ) -> bool {
        let Some(entry) = ({
            let state = self.lock();
            state.entries.get(&wal_id).cloned()
        }) else {
            return false;
        };
        let guard = lock_entry(&entry);
        guard.placement.as_ref().is_some_and(|placement| {
            Arc::ptr_eq(&placement.hold, hold) && placement.engine_request == engine_request
        }) && matches!(guard.request, Some(Request::Generation(_)))
    }

    /// Pre-stages the single chosen `decode` destination on `wal_id` BEFORE `EngineOp::SetTransfer`
    /// is sent so an `Event::End(Migratable(Handoff))` racing ahead of `EngineReply::Operated`
    /// reads `guard.decode == Some(dest)` instead of re-routing. Leaves `generation.transfer` and
    /// `evaluated_epoch` untouched until [`Self::confirm_transfer_if_placed`] runs.
    pub(crate) fn stage_decode_if_placed(
        &self,
        wal_id: RequestId,
        hold: &Arc<AdmissionGate>,
        engine_request: RequestId,
        dest: (u32, u32),
    ) -> bool {
        let Some(entry) = ({
            let state = self.lock();
            state.entries.get(&wal_id).cloned()
        }) else {
            return false;
        };
        let mut guard = lock_entry(&entry);
        let matches_placement = guard.placement.as_ref().is_some_and(|placement| {
            Arc::ptr_eq(&placement.hold, hold) && placement.engine_request == engine_request
        });
        if !matches_placement || !matches!(guard.request, Some(Request::Generation(_))) {
            return false;
        }
        guard.decode = Some(dest);
        true
    }

    /// Reverts a pre-staged `decode` destination when `EngineOp::SetTransfer` fails on the source
    /// engine, only if `wal_id` still sits at `(hold, engine_request)` with `guard.decode == Some(dest)`.
    pub(crate) fn revert_staged_decode_if_placed(
        &self,
        wal_id: RequestId,
        hold: &Arc<AdmissionGate>,
        engine_request: RequestId,
        dest: (u32, u32),
    ) {
        let Some(entry) = ({
            let state = self.lock();
            state.entries.get(&wal_id).cloned()
        }) else {
            return;
        };
        let mut guard = lock_entry(&entry);
        let matches_placement = guard.placement.as_ref().is_some_and(|placement| {
            Arc::ptr_eq(&placement.hold, hold) && placement.engine_request == engine_request
        });
        if matches_placement && guard.decode == Some(dest) {
            guard.decode = None;
        }
    }

    /// Commits `WalEntry.request.transfer`, the single chosen `decode` destination (when
    /// transferring), and `evaluated_epoch` AFTER the source engine has confirmed `SetTransfer`,
    /// ignoring entries that already migrated or ended while the RPC was in flight.
    pub(crate) fn confirm_transfer_if_placed(
        &self,
        wal_id: RequestId,
        hold: &Arc<AdmissionGate>,
        engine_request: RequestId,
        transfer: bool,
        decode: Option<(u32, u32)>,
        evaluated_epoch: u64,
    ) -> bool {
        let Some(entry) = ({
            let state = self.lock();
            state.entries.get(&wal_id).cloned()
        }) else {
            return false;
        };
        let mut guard = lock_entry(&entry);
        let matches_placement = guard.placement.as_ref().is_some_and(|placement| {
            Arc::ptr_eq(&placement.hold, hold) && placement.engine_request == engine_request
        });
        if !matches_placement {
            return false;
        }
        if let Some(Request::Generation(generation)) = &mut guard.request {
            generation.transfer = transfer;
            guard.decode = if transfer { decode } else { None };
            guard.evaluated_epoch = evaluated_epoch;
            if !transfer {
                guard.cancel_active_follow();
            }
            true
        } else {
            false
        }
    }

    /// Attaches an existing [`WalEntry`] (shared with [`RequestEvents`]) into the leader's index.
    fn register_entry(&self, request_id: RequestId, entry: Arc<Mutex<WalEntry>>) {
        self.lock().entries.insert(request_id, entry);
    }

    /// Returns a future that resolves when any tracked handoff settles (first token generated on
    /// its destination replica, non-handoff migration, or stream end). Callers must register this
    /// future BEFORE checking [`Self::is_handoff_in_flight`] to guarantee zero lost wakeups.
    pub(crate) fn handoff_settled_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.handoff_settled.notified()
    }

    fn notify_handoff_settled(&self) {
        self.handoff_settled.notify_waiters();
    }

    /// Whether `wal_id` is still waiting to hand off from `(hold, engine_request)` or importing
    /// its `MigrationCause::Handoff` continuation before emitting its first token on the
    /// destination replica.
    pub(crate) fn is_handoff_in_flight(
        &self,
        wal_id: RequestId,
        hold: &Arc<AdmissionGate>,
        engine_request: RequestId,
    ) -> bool {
        let state = self.lock();
        let Some(entry) = state.entries.get(&wal_id) else {
            return false;
        };
        let guard = lock_entry(entry);
        let still_on_source = guard.placement.as_ref().is_some_and(|placement| {
            Arc::ptr_eq(&placement.hold, hold) && placement.engine_request == engine_request
        });
        still_on_source || guard.resuming_handoff
    }

    /// Removes `request_id` only if the slot still points to `entry`, preventing a dropped
    /// handed-over [`RequestEvents`] from evicting a newly taken-over stream that reused the ID.
    fn unregister_entry(&self, request_id: RequestId, entry: &Arc<Mutex<WalEntry>>) {
        let removed = {
            let mut state = self.lock();
            if state
                .entries
                .get(&request_id)
                .is_some_and(|existing| Arc::ptr_eq(existing, entry))
            {
                state.entries.remove(&request_id).is_some()
            } else {
                false
            }
        };
        if removed {
            self.notify_handoff_settled();
        }
    }

    /// Marks the start of a trial on `scope` so generated tokens emitted on `scope.epoch()` are
    /// recorded as untrusted until the trial commits or cancels cleanly.
    ///
    /// - For [`TrialScope::Generation`], only tokens emitted *after* this call on `epoch` are
    ///   untrusted (pre-trial tokens on `epoch` came from the trusted kept generation).
    /// - For [`TrialScope::Epoch`], any token already emitted on `epoch` between target
    ///   activation and this call is also marked untrusted, while requests staying on any other
    ///   epoch are never marked.
    pub fn enter_trial(&self, update: u64, scope: TrialScope) {
        let mut state = self.lock();
        state.active_trial = Some(ActiveTrial { update, scope });
        match scope {
            TrialScope::Generation { epoch } => {
                // Clear any stale non-terminal untrusted mark from a prior trial on `epoch`
                // BEFORE publishing `active_trial_epoch` so no concurrent token emitted after
                // `enter_trial` can be wiped.
                if epoch != 0 {
                    for entry in state.entries.values() {
                        let mut guard = lock_entry(entry);
                        if guard.cursor.terminated_reason.is_none()
                            && guard.cursor.untrusted_epoch == Some(epoch)
                        {
                            guard.cursor.untrusted_epoch = None;
                        }
                    }
                }
                self.active_trial_epoch.store(epoch, Ordering::Release);
            }
            TrialScope::Epoch { epoch } => {
                // Publish `active_trial_epoch` BEFORE scanning existing entries so tokens emitted
                // concurrently with the scan are guaranteed to be marked either by `keep()` or by
                // promoting `highest_emitted_epoch >= Some(epoch)`.
                self.active_trial_epoch.store(epoch, Ordering::Release);
                if epoch != 0 {
                    for entry in state.entries.values() {
                        let mut guard = lock_entry(entry);
                        if guard
                            .cursor
                            .highest_emitted_epoch
                            .is_some_and(|highest| highest >= epoch)
                        {
                            guard.cursor.untrusted_epoch = Some(epoch);
                        }
                    }
                }
            }
        }
    }

    /// Commits the active trial update, clearing untrusted-token marks for that trial's epoch.
    pub fn commit_trial(&self, update: u64) {
        self.clear_trial(update);
    }

    /// Cancels the active trial after a healthy (non-fault) rollback — such as operator `SIGINT`,
    /// controller selection of kept options, or trial deadline expiration — without terminating
    /// any live stream.
    pub fn cancel_trial(&self, update: u64) {
        self.clear_trial(update);
    }

    fn clear_trial(&self, update: u64) {
        let mut state = self.lock();
        if !state
            .active_trial
            .is_some_and(|active| active.update == update)
        {
            return;
        }
        let Some(trial) = state.active_trial.take() else {
            return;
        };
        let target_epoch = trial.scope.epoch();
        // Clear the hot-path atomic BEFORE clearing per-entry marks so any token racing ahead of
        // the atomic store is cleaned up by the loop below.
        self.active_trial_epoch.store(0, Ordering::Release);
        for entry in state.entries.values() {
            let mut guard = lock_entry(entry);
            if guard.cursor.untrusted_epoch == Some(target_epoch) {
                guard.cursor.untrusted_epoch = None;
            }
        }
    }

    /// Counts active requests whose pre-assigned disaggregated `decode` destination is
    /// `(replica, scheduler)` and that have not yet migrated onto that decode replica.
    ///
    /// Adding these pending decode reservations into [`super::replicas::Replicas`] slot loads
    /// prevents concurrent arrival waves from seeing `running = 0` across decode DP ranks while
    /// earlier requests are still prefilling.
    pub(super) fn pending_decode_counts(&self) -> BTreeMap<(u32, u32), usize> {
        let state = self.lock();
        let mut counts = BTreeMap::new();
        for entry in state.entries.values() {
            let guard = lock_entry(entry);
            if let Some(dest) = guard.decode {
                *counts.entry(dest).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Terminates and wakes every live stream that emitted at least one untrusted token on
    /// `scope.epoch()`, returning the terminated WAL request IDs.
    ///
    /// Streams running on another epoch during a split-traffic epoch update, pre-trial generation
    /// streams that emitted no token during the trial, and post-trial arrivals that emitted zero
    /// tokens are left untouched to continue normally.
    pub fn terminate_untrusted_streams(
        &self,
        update: u64,
        scope: TrialScope,
        reason: impl Into<String>,
    ) -> Vec<RequestId> {
        let reason = reason.into();
        let target_epoch = scope.epoch();
        let msg = format!(
            "stream terminated after untrusted trial rollback ({reason}): \
             untrusted trial tokens were already emitted on epoch {target_epoch}"
        );
        let mut state = self.lock();
        if state
            .active_trial
            .is_some_and(|active| active.update == update)
        {
            state.active_trial = None;
        }
        if matches!(scope, TrialScope::Epoch { .. }) && target_epoch != 0 {
            state.rolled_back_epochs.insert(target_epoch, msg.clone());
            if state.rolled_back_epochs.len() > 64
                && let Some(&oldest) = state.rolled_back_epochs.keys().next()
            {
                state.rolled_back_epochs.remove(&oldest);
            }
            self.has_rolled_back_epochs.store(true, Ordering::Release);
        }

        let mut terminated = Vec::new();
        for entry in state.entries.values() {
            let mut guard = lock_entry(entry);
            let emitted_untrusted = match scope {
                TrialScope::Generation { epoch } => {
                    epoch != 0 && guard.cursor.untrusted_epoch == Some(epoch)
                }
                TrialScope::Epoch { epoch } => {
                    epoch != 0
                        && (guard.cursor.untrusted_epoch == Some(epoch)
                            || guard
                                .cursor
                                .highest_emitted_epoch
                                .is_some_and(|highest| highest >= epoch))
                }
            };
            if emitted_untrusted {
                guard.cursor.terminated_reason = Some(msg.clone());
                if let Some(waker) = guard.terminated_waker.take() {
                    waker.wake();
                }
                terminated.push(guard.request_id);
            }
        }
        // Clear the hot-path atomic AFTER scanning entries so no concurrent `keep()` racing before
        // the scan can miss the active trial epoch.
        if state.active_trial.is_none() {
            self.active_trial_epoch.store(0, Ordering::Release);
        }
        terminated
    }

    /// Returns a lightweight copy of `request_id`'s [`RecoveryCursor`] (zero token cloning).
    #[cfg(test)]
    pub fn cursor(&self, request_id: RequestId) -> Option<RecoveryCursor> {
        let entry = self.lock().entries.get(&request_id).cloned()?;
        Some(lock_entry(&entry).cursor.clone())
    }
}

/// Whether the rollback an update ended with for `failure` leaves what its trial computed
/// untrusted, which requires [`Wal::terminate_untrusted_streams`]; otherwise the responses in
/// flight continue ([`Wal::cancel_trial`]).
///
/// The update state machine decides it, by the failure's kind alone
/// (`hlse_core::updater::FailureKind::is_untrusted`): the daemon settles its responses by the
/// kind the rollback and promote commands were sent with, never by a list of its own.
pub fn is_untrusted_rollback(failure: Option<&proto::admin::Failure>) -> bool {
    failure.is_some_and(|failure| crate::updates::update::kind_to_core(failure.kind).is_untrusted())
}

/// Routes a migrated request's continuation to the next serving replica target.
pub(crate) trait Router: Send + Sync {
    fn route<'a>(
        &'a self,
        request: &'a Request,
        named: Option<(u32, u32)>,
        lender: Option<&'a proto::request::Lend>,
    ) -> Pin<Box<dyn Future<Output = Result<Target, SubmitError>> + Send + 'a>>;

    /// Current monotonic program-swap epoch used to detect commits racing with in-flight routing
    /// or continuation submission.
    fn program_epoch(&self) -> u64;

    /// Re-evaluates a single active WAL entry after a program swap raced with its submission.
    fn reevaluate_entry<'a>(
        &'a self,
        epoch: u64,
        wal: &'a Wal,
        active: ActiveRouteItem,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

    /// Registers expected prefix blocks for an in-flight generation request routed to `slot` so
    /// consecutive same-prefix requests immediately hit the same replica before prefill finishes.
    fn expect_request(&self, _wal_id: RequestId, _slot: (u32, u32), _request: &Request) {}

    /// Releases any remaining expected prefix blocks for `wal_id` when the request finishes,
    /// cancels, errors, or migrates away from its slot.
    fn clear_request(&self, _wal_id: RequestId) {}

    /// Attaches a newly installed replica `EngineClient` to the leader's cache mirror and syncs
    /// the current cache view and scheduler reporting mode to it.
    fn on_client_installed(&self, _replica: u32, _client: &Arc<EngineClient>) {}
}

/// Where a request goes next: the hold of a replica's engine, and the route's coordinates of the
/// scheduler it names, the replica and the scheduler's index in its engine.
#[derive(Clone)]
pub struct Next {
    pub hold: Arc<AdmissionGate>,
    pub replica: u32,
    pub scheduler: u32,
}

/// Where a request goes: the replica that computes its prompt, and the replica
/// that generates its tokens when that is another one, to which it is passed
/// off once its first token is sampled.
#[derive(Clone)]
pub struct Target {
    pub first: Next,
    pub decode: Option<Next>,
}

/// Submits the leader's requests, registers them in [`Wal`], and moves token/media requests
/// transparently across engine boundaries.
pub struct Migrator {
    hold: Arc<AdmissionGate>,
    /// The deployment's replicas, through whose routing every migrated request's continuation
    /// selects its target replica (`Drain`, `Transfer`, `Loss`, and `Handoff`, [`Router::route`]);
    /// a migrator outlives no deployment it serves.
    routes: Option<Weak<dyn Router>>,
    /// Migrations caused by losses or failed transfers a request survives, updated in place when
    /// `migration_config.max_migrations` changes (`UpdateKind::Step`).
    max_migrations: AtomicU32,
    /// Optional host-RAM write-ahead log shared across the deployment's leader.
    wal: Option<Arc<Wal>>,
    /// Optional pure host-RAM replay ring buffer recording real traffic for `Sanitizer`.
    replay_buffer: Option<Arc<ReplayBuffer>>,
    /// Replica ordinal that owns this migrator (used for expected-block slot coordinates).
    replica: u32,
}

impl Migrator {
    /// A migrator that submits through `hold`, under which a request survives
    /// `max_migrations` migrations caused by losses or failed transfers, and that routes every
    /// migration continuation over the deployment's replicas `routes`.
    pub(crate) fn new(
        hold: Arc<AdmissionGate>,
        max_migrations: u32,
        routes: Option<Weak<dyn Router>>,
    ) -> Self {
        Self {
            hold,
            routes,
            max_migrations: AtomicU32::new(max_migrations),
            wal: None,
            replay_buffer: None,
            replica: 0,
        }
    }

    /// Attaches the leader's host-RAM [`Wal`], [`ReplayBuffer`], and replica ordinal to this
    /// migrator.
    pub(crate) fn with_wal_and_replay(
        mut self,
        wal: Arc<Wal>,
        replay_buffer: Arc<ReplayBuffer>,
        replica: u32,
    ) -> Self {
        self.wal = Some(wal);
        self.replay_buffer = Some(replay_buffer);
        self.replica = replica;
        self
    }

    /// Updates the migration limit applied to newly submitted requests from the next request on.
    pub fn set_max_migrations(&self, max_migrations: u32) {
        self.max_migrations.store(max_migrations, Ordering::Relaxed);
    }

    /// Submits `request` through the hold to `scheduler` and returns its [`RequestEvents`]
    /// backed by a single shared [`WalEntry`] (no secondary prompt/generated token copy).
    ///
    /// # Errors
    ///
    /// Fails as `AdmissionGate::submit` fails.
    pub async fn submit(
        &self,
        mut request: Request,
        scheduler: Option<u32>,
        decode: Option<Next>,
    ) -> Result<(RequestEvents, Option<u32>), SubmitError> {
        // A token request transfers to its decode replica; a media request has no handoff.
        if let Request::Generation(generation) = &mut request {
            generation.transfer = decode.is_some();
        }
        let routes = self.routes.as_ref().and_then(Weak::upgrade);
        let evaluated_epoch = routes.as_ref().map_or(0, |routes| routes.program_epoch());
        let record = request.clone();
        let pre_wal_id = self.wal.as_deref().map(Wal::allocate_id);
        let expected_slot = scheduler.map(|sched| (self.replica, sched));
        // Cancel-safe RAII guard: if `self.hold.submit(...).await` fails or the caller drops this
        // future mid-await (disconnect/timeout), clear the provisional `CACHE_TIER_EXPECTED` keys
        // immediately instead of leaking them into `CacheView` and engine `CacheMirror`s.
        struct ExpectedGuard {
            routes: Option<Arc<dyn Router>>,
            wal_id: Option<RequestId>,
        }
        impl ExpectedGuard {
            fn disarm(&mut self) {
                self.routes = None;
                self.wal_id = None;
            }
        }
        impl Drop for ExpectedGuard {
            fn drop(&mut self) {
                if let (Some(routes), Some(wal_id)) = (self.routes.take(), self.wal_id.take()) {
                    routes.clear_request(wal_id);
                }
            }
        }
        let mut expected_guard = ExpectedGuard {
            routes: routes.clone(),
            wal_id: pre_wal_id,
        };
        if let (Some(routes), Some(wal_id), Some(slot)) = (&routes, pre_wal_id, expected_slot) {
            routes.expect_request(wal_id, slot, &record);
        }
        let (stream, scheduler) = self.hold.submit(request, scheduler).await?;
        let wal_id = pre_wal_id.unwrap_or_else(|| stream.id());
        if let (Some(routes), Some(accepted)) = (&routes, scheduler) {
            let actual_slot = (self.replica, accepted);
            if expected_slot != Some(actual_slot) {
                routes.expect_request(wal_id, actual_slot, &record);
                expected_guard.wal_id = Some(wal_id);
            }
        }
        let placement = stream.engine_id().map(|engine_request| ActivePlacement {
            hold: Arc::clone(&self.hold),
            scheduler,
            engine_request,
        });
        let decode_coords = decode.as_ref().map(|next| (next.replica, next.scheduler));
        let is_generation = matches!(&record, Request::Generation(_));
        let wal_entry = WalEntry::new(
            wal_id,
            Some(record.clone()),
            placement,
            decode_coords,
            evaluated_epoch,
            0,
            RecoveryCursor::default(),
        );
        let entry = Arc::new(Mutex::new(wal_entry));
        if let (Some(wal), true) = (&self.wal, is_generation) {
            wal.register_entry(wal_id, Arc::clone(&entry));
        }
        if let Some(next) = decode.as_ref() {
            arm_streaming_follow(wal_id, &record, &stream, &self.hold, next, &entry);
        }
        let events = RequestEvents {
            stream: Some(stream),
            entry,
            hold: Some(Arc::clone(&self.hold)),
            routes: self.routes.clone(),
            max_migrations: self.max_migrations.load(Ordering::Relaxed),
            counted: 0,
            consecutive_handoffs: 0,
            pending: None,
            resumed: false,
            scheduled: false,
            prompt_positions: 0,
            repeated_positions: 0,
            migrated_at: None,
            landing: None,
            open: true,
            wal_id,
            wal: self.wal.clone(),
            replay_buffer: self.replay_buffer.clone(),
            replay_log: None,
            prefill_epoch: 0,
            decode_epoch: 0,
        };
        expected_guard.disarm();
        Ok((events, scheduler))
    }

    /// Takes over an in-flight request across a daemon `exec`: restores its [`RecoveryCursor`]
    /// from `continuity.recovery` (falling back to `record`'s progress when upgrading from an
    /// older image) and registers the single authoritative [`WalEntry`] without cloning token
    /// vectors.
    ///
    /// # Errors
    ///
    /// Fails when the handed migration is no migratable event this build reads.
    pub(crate) fn take_over(
        &self,
        stream: Option<EventStream>,
        consumed: u64,
        record: Option<Request>,
        continuity: &RequestCheckpoint,
    ) -> Result<RequestEvents, SubmitError> {
        let num_computed_tokens = record
            .as_ref()
            .and_then(|record| record.cache().resume)
            .map_or(0, |resume| resume.num_computed_tokens);
        let pending = continuity.migration()?;
        if let Some(migration) = &pending {
            tracing::info!(
                cause = ?migration.cause,
                "a request handed over with its migration pending continues from its record"
            );
        }
        let scheduled = continuity.scheduled.unwrap_or(consumed > 0);
        let wal_id = self.wal.as_deref().map_or_else(
            || {
                stream
                    .as_ref()
                    .map(EventStream::id)
                    .or_else(|| record.as_ref().map(Request::request_id))
                    .unwrap_or(RequestId(0))
            },
            Wal::allocate_id,
        );
        let has_record = record.is_some();
        let placement = has_record
            .then(|| {
                stream
                    .as_ref()
                    .and_then(EventStream::engine_id)
                    .map(|engine_request| ActivePlacement {
                        hold: Arc::clone(&self.hold),
                        scheduler: None,
                        engine_request,
                    })
            })
            .flatten();
        let is_generation = matches!(&record, Some(Request::Generation(_)));
        let cursor = continuity.recovery.clone().unwrap_or_default();
        let wal_entry = WalEntry::new(
            wal_id,
            record,
            placement,
            continuity.decode,
            0,
            num_computed_tokens,
            cursor,
        );
        let entry = Arc::new(Mutex::new(wal_entry));
        if let (Some(wal), true) = (&self.wal, is_generation) {
            wal.register_entry(wal_id, Arc::clone(&entry));
        }
        Ok(RequestEvents {
            stream,
            entry,
            hold: has_record.then(|| Arc::clone(&self.hold)),
            routes: self.routes.clone(),
            max_migrations: self.max_migrations.load(Ordering::Relaxed),
            counted: continuity.counted,
            consecutive_handoffs: 0,
            pending,
            resumed: scheduled,
            scheduled,
            prompt_positions: usize::try_from(continuity.prompt_positions).unwrap_or(usize::MAX),
            repeated_positions: usize::try_from(continuity.repeated_positions)
                .unwrap_or(usize::MAX),
            migrated_at: None,
            landing: None,
            open: true,
            wal_id,
            wal: self.wal.clone(),
            replay_buffer: self.replay_buffer.clone(),
            replay_log: None,
            prefill_epoch: if consumed > 0 {
                self.replay_buffer
                    .as_ref()
                    .map_or(0, |replay| replay.recording_epoch())
            } else {
                0
            },
            decode_epoch: 0,
        })
    }
}

/// What one step of a request's events resolved to; an event's tokens are
/// already kept as the request's facts.
#[derive(Debug)]
pub enum Step {
    /// One event ready for the consumer.
    Event(Event),
    /// The stream paused on a migratable boundary; call [`RequestEvents::migrate_pending`].
    Migrate,
    /// The stream ended.
    Ended,
}

/// Makes `record`, a request's record, the continuation `migration` submits, and returns it: a
/// token request with the tokens it committed and the position its contexts reached
/// (`num_computed_tokens`), its previous life's private pages named by `provenance` (none for a
/// request its engine did not admit) unless an earlier migration named them already; a media
/// request with the calls it computed (`num_computed_tokens`, its positions) and its previous
/// life's pages named the same way, whose trajectory the engine that serves next finds by key.
/// `kept` is the state an epoch change keeps of the requests in flight (`in_flight = keep`),
/// which the request continues with when the epoch that serves next computes other numerics.
/// The next migration continues from what this one submits.
fn continuation(
    record: &mut Request,
    migration: &Migration,
    kept: Option<StateSeeds>,
    provenance: Option<CacheResume>,
    num_computed_tokens: u32,
) -> Request {
    let cause = migration.cause;
    match record {
        Request::Generation(request) => {
            // A request that generated a token received its prompt's every score before it.
            // One that generated none keeps asking for them: it may have left in the
            // middle of its prefill, and `RequestEvents` passes on only the positions its
            // consumer did not receive.
            if !request.generated_token_ids.is_empty() {
                request.sampling.return_prompt_logprobs = false;
                request.sampling.n_prompt_logprobs = 0;
            }
            // A handoff's continuation imports what the prefill replica lent and hands
            // nothing off again; a later migration finds no lend, which its import ended.
            if cause == MigrationCause::Handoff {
                request.transfer = false;
            }
            request.lend = migration.lend.clone();
            reach(request, provenance, num_computed_tokens);
            // It reads the state it reached and publishes later pages
            // only to its private continuation: they are neither epoch's.
            if let Some(seeds) = kept.and_then(|kept| kept.prefix_seeds) {
                request.cache.state_seeds = seeds;
                request.cache.write = false;
            }
            tracing::info!(
                ?cause,
                generated = request.generated_token_ids.len(),
                num_computed_tokens,
                "a request migrated to the engine that serves next"
            );
        }
        // A media request continues from the calls its previous life computed: the engine that
        // serves next finds their trajectory by key and computes the rest.
        Request::Media(request) => {
            reach_cache(&mut request.cache, provenance, num_computed_tokens);
            tracing::info!(
                ?cause,
                num_computed_calls = num_computed_tokens,
                "a media request migrated to the engine that serves next"
            );
        }
    }
    record.clone()
}

/// States in a token request's record the private pages its previous life computed, by
/// `provenance` unless an earlier life named them already, and the position its contexts
/// reached, `num_computed_tokens`, which never goes back.
fn reach(
    request: &mut GenerationRequest,
    provenance: Option<CacheResume>,
    num_computed_tokens: u32,
) {
    reach_cache(&mut request.cache, provenance, num_computed_tokens);
}

/// States in a request's cache policy the private pages its previous life computed, by
/// `provenance` unless an earlier life named them already, and the positions it reached (a
/// media request's: its calls), which never go back.
fn reach_cache(cache: &mut CachePolicy, provenance: Option<CacheResume>, num_computed: u32) {
    if cache.resume.is_none() {
        cache.resume = provenance;
    }
    if let Some(resume) = &mut cache.resume {
        resume.num_computed_tokens = resume.num_computed_tokens.max(num_computed);
    }
}

/// Why a request left its engine, what the engine stored of it (`Event::Migratable`), and the
/// engine it left.
#[derive(Clone)]
struct Migration {
    /// The migratable event as the engine stated it, which a handoff carries
    /// ([`RequestCheckpoint::migratable`]).
    event: Event,
    cause: MigrationCause,
    /// The KV a prefill replica lent at a handoff, which the continuation
    /// imports.
    lend: Option<Lend>,
    /// The epoch of the engine the request left, from which a drain's continuation moves.
    epoch: u64,
    /// The private pages the request's life on that engine computed (`EventStream::cache_resume`);
    /// `None` for an engine that did not admit it, or once the record names them (a migration an
    /// exec handed over: the handed record states them).
    provenance: Option<CacheResume>,
}

impl Migration {
    /// The migration `event` states, for a request that left the engine of epoch `epoch`, whose
    /// life there computed the private pages `provenance` names; `None` for any other event.
    fn of(event: &Event, epoch: u64, provenance: Option<CacheResume>) -> Option<Self> {
        match event {
            Event::Migratable { cause, lend, .. } => Some(Self {
                event: event.clone(),
                cause: *cause,
                lend: lend.clone(),
                epoch,
                provenance,
            }),
            _ => None,
        }
    }
}

/// What a request's events carry across a daemon exec beside the engine stream they read and the
/// request's record ([`RequestEvents::checkpoint`], [`Migrator::take_over`]): the pending
/// migration, consumer progress, migration count, and authoritative [`RecoveryCursor`]. Every
/// field defaults to what an image that wrote none of them meant.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RequestCheckpoint {
    /// The migratable event the request left its engine with, prost-encoded (`wire::Event`),
    /// while its continuation is not submitted: the next image submits it, and takes no engine
    /// stream over, the engine having ended the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) migratable: Option<Vec<u8>>,
    /// The epoch of the engine that event came from, from which a drain's continuation moves.
    #[serde(default)]
    pub(crate) epoch: u64,
    /// Whether the consumer received the request's scheduling event; `None` from an image that
    /// stated none, which meant that it did once it consumed an event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) scheduled: Option<bool>,
    /// The route's coordinates of the decode replica a handoff continues the request on: the
    /// replica and its scheduler's index in its engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) decode: Option<(u32, u32)>,
    /// The prompt positions whose scores the consumer received, from every engine that served
    /// the request.
    #[serde(default)]
    pub(crate) prompt_positions: u64,
    /// The positions the engine serving now scores again that the consumer received from one
    /// before it, which the stream still drops.
    #[serde(default)]
    pub(crate) repeated_positions: u64,
    /// The migrations counted against `max_migrations` the request survived, caused by losses
    /// and failed transfers on every engine that served it; a migration still pending is not
    /// among them until its continuation is submitted.
    #[serde(default)]
    pub(crate) counted: u32,
    /// Authoritative untrusted-token and rollback-termination state persisted across daemon exec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) recovery: Option<RecoveryCursor>,
}

impl RequestCheckpoint {
    /// The migration the handoff carries.
    ///
    /// # Errors
    ///
    /// Fails when the carried event is no migratable event this build reads.
    fn migration(&self) -> Result<Option<Migration>, SubmitError> {
        let Some(encoded) = &self.migratable else {
            return Ok(None);
        };
        let refused =
            |error: String| SubmitError::Unavailable(format!("the handed migration: {error}"));
        let wire: wire::Event = prost::Message::decode(encoded.as_slice())
            .map_err(|error| refused(error.to_string()))?;
        let (_, event) =
            Event::from_wire(wire, None).map_err(|error| refused(error.to_string()))?;
        Migration::of(&event, self.epoch, None)
            .map(Some)
            .ok_or_else(|| refused("not a migratable event".to_owned()))
    }
}

/// Shared backing token log for one request referenced by [`ReplayBuffer`].
///
/// While the request is live, borrows directly from [`WalEntry`]'s single authoritative
/// `prompt_token_ids` and `generated_token_ids` buffers (zero copies per generated token). When
/// the request finishes, cancels, or drops while [`ReplayBuffer`] still retains references,
/// ownership of the existing `Vec<u32>` buffers moves here in O(1) without copying.
///
/// Lock order invariant: whenever both locks are acquired, `backing` is ALWAYS acquired before
/// [`WalEntry`].
struct WalTokenLog {
    backing: Mutex<TokenBacking>,
    /// Exclusive upper bound of token indices referenced by registered [`WalRowRef`] rows
    /// (`max(prefix_len, step_start + step_len + MAX_FOLLOWUP_TOKENS)`). Detached buffers are
    /// truncated and shrunk to this bound so resident host RAM stays strictly aligned with
    /// `ReplayBuffer::used_bytes()`.
    max_end: AtomicUsize,
}

enum TokenBacking {
    Live(Weak<Mutex<WalEntry>>),
    Detached {
        prompt: Vec<u32>,
        generated: Vec<u32>,
    },
}

impl WalTokenLog {
    fn live(entry: &Arc<Mutex<WalEntry>>) -> Self {
        Self {
            backing: Mutex::new(TokenBacking::Live(Arc::downgrade(entry))),
            max_end: AtomicUsize::new(0),
        }
    }
}

fn copy_token_slice_pair(
    prompt: &[u32],
    generated: &[u32],
    start: usize,
    len: usize,
    out: &mut Vec<u32>,
) {
    if len == 0 {
        return;
    }
    let prompt_len = prompt.len();
    let mut remaining = len;
    if start < prompt_len {
        let take = (prompt_len - start).min(remaining);
        out.extend_from_slice(&prompt[start..start + take]);
        remaining -= take;
    }
    if remaining > 0 {
        let gen_start = start.saturating_sub(prompt_len);
        if gen_start < generated.len() {
            let take = (generated.len() - gen_start).min(remaining);
            out.extend_from_slice(&generated[gen_start..gen_start + take]);
        }
    }
}

impl TokenRangeSource for WalTokenLog {
    fn total_len(&self) -> usize {
        let backing = self.backing.lock().unwrap_or_else(PoisonError::into_inner);
        match &*backing {
            TokenBacking::Live(weak) => {
                let Some(entry) = weak.upgrade() else {
                    return 0;
                };
                let entry = lock_entry(&entry);
                match &entry.request {
                    Some(Request::Generation(req)) => req
                        .prompt_token_ids
                        .len()
                        .saturating_add(req.generated_token_ids.len()),
                    _ => 0,
                }
            }
            TokenBacking::Detached { prompt, generated } => {
                prompt.len().saturating_add(generated.len())
            }
        }
    }

    fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        if len == 0 {
            return;
        }
        let backing = self.backing.lock().unwrap_or_else(PoisonError::into_inner);
        match &*backing {
            TokenBacking::Live(weak) => {
                let Some(entry) = weak.upgrade() else {
                    return;
                };
                let entry = lock_entry(&entry);
                if let Some(Request::Generation(req)) = &entry.request {
                    copy_token_slice_pair(
                        &req.prompt_token_ids,
                        &req.generated_token_ids,
                        start,
                        len,
                        out,
                    );
                }
            }
            TokenBacking::Detached { prompt, generated } => {
                copy_token_slice_pair(prompt, generated, start, len, out);
            }
        }
    }

    fn note_read_end(&self, end: usize) {
        self.max_end.fetch_max(end, Ordering::AcqRel);
    }
}

/// One request's events across the engines that serve it, sharing its single authoritative
/// [`WalEntry`] with [`Wal`].
///
/// An `Event::Migratable` never reaches its consumer: the stream submits the request again and
/// goes on with the next engine's events, or ends with an `Event::Error` when the request does
/// not migrate or when [`Wal`] terminated the stream for honest soft/hard-fault recovery.
/// Dropping it before its terminal event cancels the request on the engine that serves it.
pub struct RequestEvents {
    /// The events of the engine that serves the request now; `None` for a request an exec handed
    /// over while its migration was pending, until that migration submits it.
    stream: Option<EventStream>,
    /// Single authoritative host-RAM record and [`RecoveryCursor`] shared with [`Wal`].
    entry: Arc<Mutex<WalEntry>>,
    /// The hold of the replica that serves the request now, through which a drain or a failed
    /// transfer continues it; `None` for a request this process took over without its record,
    /// which the engine that serves it admitted.
    hold: Option<Arc<AdmissionGate>>,
    /// The deployment's replicas, whose routing places a continuation a loss or a handoff moves.
    routes: Option<Weak<dyn Router>>,
    max_migrations: u32,
    /// Migrations counted against `max_migrations` so far: those caused by
    /// losses, failed transfers, or repeated no-progress handoffs.
    counted: u32,
    /// Consecutive `MigrationCause::Handoff` migrations since the last generated token.
    /// The first handoff (e.g., prefill -> decode or a live-decode transfer) is uncounted;
    /// any further handoff without generating a token counts against `max_migrations` so a
    /// misrouted handoff cannot loop indefinitely.
    consecutive_handoffs: u32,
    /// The migration the request left its engine for, which the next `recv` or
    /// `migrate_pending` carries out. It stays here until its continuation is submitted or
    /// refused: a caller may drop the future carrying it out (a keep-alive's timeout, an exec's
    /// pause), and the next `recv`, or the next image, carries it out again from the start.
    pending: Option<Migration>,
    /// Whether the stream resumed on another engine, whose scheduling event
    /// repeats one the consumer received.
    resumed: bool,
    /// Whether the consumer received the request's scheduling event.
    scheduled: bool,
    /// The prompt positions whose scores the consumer received, from every
    /// engine that served the request.
    prompt_positions: usize,
    /// The positions the engine serving now scores that the consumer received
    /// from one before it: an engine scores a continuation's prompt from its
    /// first scored position again, and the stream drops these first ones.
    repeated_positions: usize,
    /// When the request's last migration began, until the engine that serves
    /// it next delivers its first token.
    migrated_at: Option<Instant>,
    /// The interest of the engine the request last left in its continuation, held until the
    /// engine that serves it now sends its first event or the request ends: the engine it left
    /// stays of use to it until then, as it may still read what that engine lent it
    /// ([`EngineClient::handed_back`]).
    landing: Option<Landing>,
    /// Whether the request may still be cancelled.
    open: bool,
    /// Stable request key used in [`Wal`] and [`ReplayBuffer`].
    wal_id: RequestId,
    /// Host-RAM write-ahead log shared with the leader daemon, if attached.
    wal: Option<Arc<Wal>>,
    /// Host-RAM replay ring buffer shared with the leader daemon, if attached.
    replay_buffer: Option<Arc<ReplayBuffer>>,
    /// Lazily allocated zero-copy WAL token range handle shared with [`Self::replay_buffer`] only
    /// when replay recording is enabled.
    replay_log: Option<Arc<WalTokenLog>>,
    /// Last [`ReplayBuffer::recording_epoch`] in which this request registered its prefill ref.
    prefill_epoch: u64,
    /// Last [`ReplayBuffer::recording_epoch`] in which this request registered its decode ref.
    decode_epoch: u64,
}

impl RequestEvents {
    /// Leader-wide unique WAL identifier of this request stream.
    pub(crate) fn wal_id(&self) -> RequestId {
        self.wal_id
    }

    /// Checks whether an untrusted trial rollback terminated this stream in [`Wal`]; when so,
    /// closes the stream and returns the terminal `Event::Error` cleanly without stitching
    /// contradictory text.
    pub(crate) fn take_wal_termination(&mut self) -> Option<Event> {
        let message = lock_entry(&self.entry).cursor.terminated_reason.clone()?;
        self.close(StreamCancelCause::DroppedStream);
        Some(Event::Error { message })
    }

    /// Polls whether an untrusted trial rollback has terminated this stream in [`Wal`],
    /// registering `cx.waker()` under the entry mutex when still active.
    pub(crate) fn poll_terminated(&self, cx: &mut Context<'_>) -> Poll<String> {
        poll_entry_terminated(&self.entry, cx)
    }

    /// Returns the rollback error when this stream's current engine epoch is an untrusted target
    /// epoch that has already rolled back, preventing late buffered tokens from escaping.
    fn rolled_back_epoch_reason(&self) -> Option<String> {
        let wal = self.wal.as_deref()?;
        let epoch = self.stream.as_ref().map_or(0, EventStream::epoch);
        wal.rolled_back_epoch_reason(epoch)
    }

    /// Receives the next event, carrying out any migration on the way;
    /// `None` once the request ended.
    ///
    /// Drives the same [`Self::poll_step`] and [`Self::carry_out_or_terminate`] path as
    /// multi-choice HTTP serving so termination wakeups, rollback interception, and migration
    /// cancellation share one state machine.
    async fn next_event(&mut self) -> Option<Event> {
        loop {
            match std::future::poll_fn(|cx| self.poll_step(cx)).await {
                Step::Event(event) => return Some(event),
                Step::Migrate => match self.carry_out_or_terminate().await {
                    Ok(()) => {}
                    Err(event) => return self.deliver(Some(event)),
                },
                Step::Ended => return None,
            }
        }
    }

    /// Takes `event` as a migration or a commit boundary when it is one, and returns
    /// what the consumer receives of it otherwise ([`Self::unrepeated`]).
    fn pends(&mut self, event: Event) -> Option<Event> {
        // Any event of the engine that serves the request now but its migration shows the
        // continuation admitted there, past the import of what the engine it left lent it: that
        // engine is of no more use to it.
        if !matches!(event, Event::Migratable { .. }) {
            self.landing = None;
        }
        match event {
            // A media request's continuation finds its trajectory by key: the stored steps
            // the event states are not part of its record.
            Event::Migratable { cause, .. } => {
                let (epoch, provenance) = self
                    .stream
                    .as_ref()
                    .map_or((0, None), |stream| (stream.epoch(), stream.cache_resume()));
                {
                    let mut entry = lock_entry(&self.entry);
                    entry.resuming_handoff = cause == MigrationCause::Handoff;
                    entry.placement = None;
                    if cause != MigrationCause::Handoff {
                        entry.cancel_active_follow();
                    }
                }
                if cause != MigrationCause::Handoff
                    && let Some(wal) = &self.wal
                {
                    wal.notify_handoff_settled();
                }
                if let Some(routes) = self.routes.as_ref().and_then(Weak::upgrade) {
                    routes.clear_request(self.wal_id);
                }
                self.pending = Migration::of(&event, epoch, provenance);
                None
            }
            // The record's alone: its consumer reads tokens and scores.
            Event::Commit {
                num_computed_tokens,
            } => {
                lock_entry(&self.entry).record_commit(num_computed_tokens);
                None
            }
            Event::Scheduled { .. } => {
                // `Event::Scheduled` on the destination engine is emitted strictly after
                // `Request::Import` lands and releases the source lend (`serving/mod.rs`).
                // Settling `resuming_handoff` here unblocks the per-link `HandoffGate` sliding
                // window as soon as the transfer completes rather than waiting an extra decode
                // step for the destination's first generated token.
                let settled = std::mem::take(&mut lock_entry(&self.entry).resuming_handoff);
                if settled && let Some(wal) = &self.wal {
                    wal.notify_handoff_settled();
                }
                self.unrepeated(event)
            }
            event => self.unrepeated(event),
        }
    }

    /// Carries out the pending migration, aborting immediately with `Event::Error` if an untrusted
    /// trial rollback terminates this WAL entry while routing, waiting for capacity, or submitting.
    async fn carry_out_or_terminate(&mut self) -> Result<(), Event> {
        let entry = Arc::clone(&self.entry);
        let terminated = std::future::poll_fn(|cx| poll_entry_terminated(&entry, cx));
        tokio::select! {
            biased;
            message = terminated => {
                self.close(StreamCancelCause::DroppedStream);
                Err(Event::Error { message })
            }
            carried = self.carry_out() => carried,
        }
    }

    /// Carries out the pending migration, which stays pending until its continuation is
    /// submitted or refused: dropping this future leaves it for the next call.
    ///
    /// If the migration fails terminally, finishes the stream immediately so any unhanded
    /// standing `Lend` on the lender engine is abandoned right away (including for multi-choice
    /// callers driving [`Self::migrate_pending`] directly).
    async fn carry_out(&mut self) -> Result<(), Event> {
        let Some(migration) = self.pending.clone() else {
            return Ok(());
        };
        let carried = self.migrate(migration).await;
        self.pending = None;
        if carried.is_err() {
            self.finish();
        }
        carried
    }

    /// What the consumer receives of `event`, less what it received from an
    /// engine before: nothing of a resumed request's scheduling it read, and of
    /// a continuation's prompt scores the positions after those it received,
    /// nothing when it received all of the event's.
    fn unrepeated(&mut self, event: Event) -> Option<Event> {
        match event {
            Event::Scheduled { .. } if self.resumed && self.scheduled => {
                self.resumed = false;
                None
            }
            Event::PromptLogprobs { mut positions } if self.repeated_positions > 0 => {
                let repeated = self.repeated_positions.min(positions.len());
                self.repeated_positions -= repeated;
                positions.drain(..repeated);
                (!positions.is_empty()).then_some(Event::PromptLogprobs { positions })
            }
            event => Some(event),
        }
    }

    /// Goes on with `stream`, the events of the engine that serves the
    /// request from here on, which scores again every prompt position the
    /// consumer received (`repeated_positions`).
    fn continue_on(&mut self, stream: EventStream) {
        self.stream = Some(stream);
        self.repeated_positions = self.prompt_positions;
    }

    /// Hands `event` to the consumer, keeping the tokens it carries or converting an untrusted
    /// token from a terminated or rolled-back trial into a clean terminal `Event::Error`.
    fn deliver(&mut self, event: Option<Event>) -> Option<Event> {
        match event {
            Some(event) => Some(self.observe(event)),
            None => {
                self.finish();
                None
            }
        }
    }

    /// Keeps the tokens of `event` and counts the prompt positions it scores,
    /// finishes on a terminal event, and intercepts untrusted `Event::TextToken`s under rollback
    /// without a TOCTOU gap.
    fn observe(&mut self, event: Event) -> Event {
        match event {
            Event::Scheduled { cached_tokens, .. } => {
                self.scheduled = true;
                let cached = u32::try_from(cached_tokens).unwrap_or(u32::MAX);
                lock_entry(&self.entry).record_scheduled(cached);
                event
            }
            Event::PromptLogprobs { ref positions } => {
                self.prompt_positions += positions.len();
                event
            }
            Event::TextToken { id, .. } => {
                if let Some(error) = self.keep(&[id]) {
                    return error;
                }
                event
            }
            Event::Finished { .. } => {
                if let Some(message) = self.rolled_back_epoch_reason() {
                    lock_entry(&self.entry).cursor.terminated_reason = Some(message.clone());
                    self.close(StreamCancelCause::DroppedStream);
                    return Event::Error { message };
                }
                self.finish();
                event
            }
            event if event.is_terminal() => {
                self.finish();
                event
            }
            event => event,
        }
    }

    /// Appends generated tokens once to the single authoritative [`WalEntry`], lazily registers
    /// zero-copy [`WalRowRef`] ranges into [`ReplayBuffer`] when recording is enabled, and
    /// advances the recovery cursor.
    ///
    /// Returns `Some(Event::Error)` if this stream was already terminated in [`Wal`] or if its
    /// serving engine epoch rolled back as untrusted before returning the token to the consumer,
    /// closing the stream immediately so no untrusted token leaks across the rollback boundary.
    fn keep(&mut self, ids: &[u32]) -> Option<Event> {
        if !ids.is_empty() {
            self.consecutive_handoffs = 0;
        }
        let migrated = self.migrated_at.take();
        if let Some(migrated_at) = migrated {
            tracing::info!(
                wait_ms = migrated_at.elapsed().as_millis() as u64,
                "a migrated request generates on the engine that serves it"
            );
        }
        let recording_epoch = self
            .replay_buffer
            .as_ref()
            .map_or(0, |replay| replay.recording_epoch());
        let need_prefill = recording_epoch != 0 && self.prefill_epoch != recording_epoch;
        let need_decode = recording_epoch != 0 && self.decode_epoch != recording_epoch;

        let stream_epoch = self.stream.as_ref().map_or(0, EventStream::epoch);
        let (settled_handoff, replay_meta) = {
            let mut entry = lock_entry(&self.entry);
            // Check `terminated_reason` under `entry` lock BEFORE recording `ids` so a concurrent
            // `terminate_untrusted_streams` that already marked this entry never leaks one more
            // untrusted token to the consumer.
            if let Some(message) = entry.cursor.terminated_reason.clone() {
                drop(entry);
                self.close(StreamCancelCause::DroppedStream);
                return Some(Event::Error { message });
            }
            let active_trial_epoch = self.wal.as_deref().map_or(0, Wal::active_trial_epoch);
            let settled = migrated.is_some() && std::mem::take(&mut entry.resuming_handoff);
            let meta = if (need_prefill || need_decode)
                && let Some(Request::Generation(request)) = &entry.request
            {
                Some((
                    request.prompt_token_ids.len(),
                    request.generated_token_ids.len(),
                    request.sampling.seed,
                    !request.multimodal_inputs.images.is_empty(),
                ))
            } else {
                None
            };
            entry.record_tokens(ids, stream_epoch, active_trial_epoch);
            (settled, meta)
        };

        // Re-check rolled-back untrusted target epochs AFTER releasing `entry` (preserving the
        // strict lock order `Wal::state -> WalEntry`) and BEFORE exposing the token to the
        // consumer or `ReplayBuffer`. Because `terminate_untrusted_streams(Epoch)` records
        // `rolled_back_epochs` + `has_rolled_back_epochs.store(true, Release)` BEFORE scanning
        // `entry`, any rollback that scanned `entry` ahead of this `keep()` is guaranteed to be
        // observed here and intercepted cleanly.
        if let Some(message) = self.rolled_back_epoch_reason() {
            lock_entry(&self.entry).cursor.terminated_reason = Some(message.clone());
            self.close(StreamCancelCause::DroppedStream);
            return Some(Event::Error { message });
        }

        // Acquire `ReplayBuffer` only after releasing `WalEntry` (strict lock DAG:
        // `ReplayBuffer::state` -> `WalTokenLog::backing` -> `WalEntry`), at most once per
        // prefill and once per decode in a recording epoch, with zero token copies.
        if let (Some((prompt_len, gen_len, seed, has_multimodal)), Some(replay)) =
            (replay_meta, &self.replay_buffer)
        {
            let record_prefill = need_prefill && prompt_len > 0;
            let record_decode = need_decode && gen_len > 0;
            if record_prefill || record_decode {
                let log = self
                    .replay_log
                    .get_or_insert_with(|| Arc::new(WalTokenLog::live(&self.entry)));
                let source: Arc<dyn TokenRangeSource> = Arc::<WalTokenLog>::clone(log);
                if record_prefill {
                    self.prefill_epoch = recording_epoch;
                    replay.record_request_ref(WalRowRef {
                        request_id: self.wal_id.0,
                        source: Arc::clone(&source),
                        prefix_len: 0,
                        step_start: 0,
                        step_len: prompt_len,
                        seed,
                        kind: ReplayKind::Prefill,
                        has_multimodal,
                    });
                }
                if record_decode {
                    self.decode_epoch = recording_epoch;
                    let prefix_len = prompt_len.saturating_add(gen_len - 1);
                    replay.record_request_ref(WalRowRef {
                        request_id: self.wal_id.0,
                        source,
                        prefix_len,
                        step_start: prefix_len,
                        step_len: 1,
                        seed,
                        kind: ReplayKind::Decode,
                        has_multimodal,
                    });
                }
            }
        }
        if settled_handoff && let Some(wal) = &self.wal {
            wal.notify_handoff_settled();
        }
        None
    }

    /// Clears the live [`WalEntry`] payload while transferring ownership of `prompt_token_ids` and
    /// `generated_token_ids` into [`WalTokenLog`] by O(1) pointer move if [`ReplayBuffer`] still
    /// holds references to this request.
    fn detach_replay_log_and_clear_entry(&mut self) {
        let live_log = self
            .replay_log
            .take()
            .filter(|log| Arc::strong_count(log) > 1);
        if let Some(log) = live_log {
            let mut backing = log.backing.lock().unwrap_or_else(PoisonError::into_inner);
            let mut entry = lock_entry(&self.entry);
            let cap_end = log.max_end.load(Ordering::Acquire);
            let (mut prompt, mut generated) = match entry.request.take() {
                Some(Request::Generation(mut req)) => (
                    std::mem::take(&mut req.prompt_token_ids),
                    std::mem::take(&mut req.generated_token_ids),
                ),
                _ => (Vec::new(), Vec::new()),
            };
            let keep_prompt = prompt.len().min(cap_end);
            let keep_gen = cap_end.saturating_sub(keep_prompt).min(generated.len());
            if prompt.len() > keep_prompt || prompt.capacity() > keep_prompt {
                prompt.truncate(keep_prompt);
                prompt.shrink_to_fit();
            }
            if generated.len() > keep_gen || generated.capacity() > keep_gen {
                generated.truncate(keep_gen);
                generated.shrink_to_fit();
            }
            entry.placement = None;
            entry.decode = None;
            entry.terminated_waker = None;
            entry.cancel_active_follow();
            *backing = TokenBacking::Detached { prompt, generated };
        } else {
            let mut entry = lock_entry(&self.entry);
            entry.request = None;
            entry.placement = None;
            entry.decode = None;
            entry.terminated_waker = None;
            entry.cancel_active_follow();
        }
    }

    /// Closes generation after the tokens received, as
    /// `EventStream::cancel_at_consumed_prefix` does; a request whose
    /// migration is pending is not submitted again.
    fn close(&mut self, cause: StreamCancelCause) {
        self.open = false;
        self.pending = None;
        self.landing = None;
        self.detach_replay_log_and_clear_entry();
        if let Some(wal) = &self.wal {
            wal.unregister_entry(self.wal_id, &self.entry);
        }
        if let Some(routes) = self.routes.as_ref().and_then(Weak::upgrade) {
            routes.clear_request(self.wal_id);
        }
        if let Some(stream) = &mut self.stream {
            stream.cancel_at_consumed_prefix(cause);
        }
    }

    /// Submits the request again, with its generated tokens or the
    /// trajectory steps the engine stored, to the engine that serves next,
    /// and goes on with that engine's events.
    ///
    /// Nothing of the request's events changes before the continuation is submitted: the record
    /// the continuation is made from, the hold and decode replica a route names, and the count of
    /// migrations against `max_migrations` follow the submission. A caller that drops this future
    /// at any of its awaits therefore leaves the request as the migratable event left it, and
    /// the migration is carried out again from the start.
    ///
    /// # Errors
    ///
    /// Returns the terminal event the consumer receives instead: the
    /// request does not resume, was cancelled, lost its engine more often
    /// than it may, or could not be submitted again.
    async fn migrate(&mut self, migration: Migration) -> Result<(), Event> {
        let cause = migration.cause;
        let started = Instant::now();
        tracing::info!(
            ?cause,
            request = self.stream.as_ref().map(|stream| stream.id().0),
            "a response migrates to the engine that serves it now"
        );
        let failed = |message: String| Event::Error { message };
        if !self.open {
            return Err(failed(
                "the request was cancelled while it migrated".to_owned(),
            ));
        }
        let (record_opt, num_computed_tokens) = {
            let entry = lock_entry(&self.entry);
            (entry.request.clone(), entry.num_computed_tokens)
        };
        let (Some(mut record), Some(hold)) = (record_opt, &self.hold) else {
            return Err(failed(
                "the request's engine stopped serving it, and it does not migrate".to_owned(),
            ));
        };
        let hold = Arc::clone(hold);
        // A loss, a failed transfer, or a repeated handoff without generating a token may repeat
        // on the next attempt and counts against `max_migrations`; a drain or a first handoff is
        // the deployment's own decision.
        let repeated_handoff = cause == MigrationCause::Handoff && self.consecutive_handoffs >= 1;
        let counted =
            matches!(cause, MigrationCause::Loss | MigrationCause::Transfer) || repeated_handoff;
        if counted && self.counted >= self.max_migrations {
            let message = if repeated_handoff {
                format!(
                    "the request handed off {} times without generating a token",
                    self.consecutive_handoffs + 1
                )
            } else {
                format!(
                    "the request's workers were lost or its transfers failed {} times",
                    self.counted + 1
                )
            };
            return Err(failed(message));
        }
        let previous_epoch = (cause == MigrationCause::Drain).then_some(migration.epoch);
        let (epoch_before, client, continuation, scheduler, routed) = match &self.routes {
            // Unified continuation path for every deployment-backed request (`Drain`, `Transfer`,
            // `Loss`, and `Handoff`): always select the target replica via `Router::route` so
            // scale-up epoch switches (e.g. 1 -> 4 replicas) and failed transfers spread across
            // every target replica's real free capacity instead of piling onto the old hold.
            Some(routes_weak) => {
                let routes = routes_weak.upgrade().ok_or_else(|| {
                    failed(
                        "the request could not migrate: the deployment serves no more".to_owned(),
                    )
                })?;
                let epoch_before = routes.program_epoch();
                let kept_on_old = previous_epoch.and_then(|epoch| hold.kept(epoch));
                let named = match cause {
                    MigrationCause::Handoff => lock_entry(&self.entry).decode,
                    MigrationCause::Drain | MigrationCause::Transfer | MigrationCause::Loss => None,
                };
                let mut continuation = continuation(
                    &mut record,
                    &migration,
                    kept_on_old.clone(),
                    migration.provenance,
                    num_computed_tokens,
                );
                // A request still in prefill must keep the schedule's prefill/decode
                // split. Only a draining decode can resume on a pre-copy holder.
                let lender = match &continuation {
                    Request::Generation(request)
                        if cause == MigrationCause::Drain
                            && !request.generated_token_ids.is_empty() =>
                    {
                        request.lend.as_ref()
                    }
                    _ => None,
                };
                let mut target = routes
                    .route(&continuation, named, lender)
                    .await
                    .map_err(|error| failed(format!("the request could not migrate: {error}")))?;
                drop(routes);
                // A handoff continuation already completed prefill and imports its `lend` on a
                // decode replica: if the router fell back to a `(prefill, decode)` split because
                // the original decode target disappeared, land directly on `decode` and never
                // re-arm `transfer = true` (which would bounce into an unbounded handoff loop).
                if cause == MigrationCause::Handoff
                    && let Some(decode) = target.decode.take()
                {
                    target.first = decode;
                }
                let transfer = cause != MigrationCause::Handoff && target.decode.is_some();
                if let Request::Generation(record) = &mut record {
                    record.transfer = transfer;
                }
                if let Request::Generation(submitted) = &mut continuation {
                    submitted.transfer = transfer;
                }
                let (client, target_kept) = target
                    .first
                    .hold
                    .ready(previous_epoch)
                    .await
                    .map_err(|error| failed(format!("the request could not migrate: {error}")))?;
                if kept_on_old.is_none()
                    && let Some(seeds) = target_kept.and_then(|kept| kept.prefix_seeds)
                {
                    if let Request::Generation(record) = &mut record {
                        record.cache.state_seeds = seeds.clone();
                        record.cache.write = false;
                    }
                    if let Request::Generation(submitted) = &mut continuation {
                        submitted.cache.state_seeds = seeds;
                        submitted.cache.write = false;
                    }
                }
                let scheduler = Some(target.first.scheduler);
                (epoch_before, client, continuation, scheduler, Some(target))
            }
            // Standalone single-hold `Migrator` without a deployment `Router` (unit tests only).
            None => match cause {
                MigrationCause::Drain | MigrationCause::Transfer => {
                    let (client, kept) = hold.ready(previous_epoch).await.map_err(|error| {
                        failed(format!("the request could not migrate: {error}"))
                    })?;
                    let continuation = continuation(
                        &mut record,
                        &migration,
                        kept,
                        migration.provenance,
                        num_computed_tokens,
                    );
                    (0, client, continuation, None, None)
                }
                MigrationCause::Loss | MigrationCause::Handoff => {
                    return Err(failed(
                        "the request could not migrate: the deployment serves no more".to_owned(),
                    ));
                }
            },
        };
        let expected_target = routed
            .as_ref()
            .map(|target| (target.first.replica, target.first.scheduler));
        if let (Some(routes), Some(slot)) = (
            self.routes.as_ref().and_then(Weak::upgrade),
            expected_target,
        ) {
            routes.expect_request(self.wal_id, slot, &record);
        }
        let (stream, accepted_scheduler) = match client.submit(continuation, scheduler).await {
            Ok(pair) => pair,
            Err(error) => {
                if let Some(routes) = self.routes.as_ref().and_then(Weak::upgrade) {
                    routes.clear_request(self.wal_id);
                }
                return Err(failed(format!("the request could not migrate: {error}")));
            }
        };
        if let (Some(routes), Some(target), Some(accepted)) = (
            self.routes.as_ref().and_then(Weak::upgrade),
            routed.as_ref(),
            accepted_scheduler,
        ) {
            let actual_slot = (target.first.replica, accepted);
            if expected_target != Some(actual_slot) {
                routes.expect_request(self.wal_id, actual_slot, &record);
            }
        }
        // The continuation is submitted: the record, placement, decode target, stream and count
        // follow synchronously with zero post-submit `.await` points so `carry_out` / `migrate`
        // remains strictly cancel-safe against caller `recv()` timeouts or `select!` drops.
        let follow_arm = routed.as_ref().and_then(|target| {
            target
                .decode
                .as_ref()
                .map(|next| (Arc::clone(&target.first.hold), next, record.clone()))
        });
        let evaluated_epoch = {
            let mut entry = lock_entry(&self.entry);
            if let Some(message) = entry.cursor.terminated_reason.clone() {
                drop(entry);
                let mut stream = stream;
                stream.cancel_at_consumed_prefix(StreamCancelCause::DroppedStream);
                self.close(StreamCancelCause::DroppedStream);
                return Err(Event::Error { message });
            }
            let next_scheduler =
                accepted_scheduler.or_else(|| routed.as_ref().map(|target| target.first.scheduler));
            let adopted_by_target = cause == MigrationCause::Handoff
                && entry.active_follow.as_ref().is_some_and(|follow| {
                    Arc::ptr_eq(&follow.client, &client)
                        && follow.cancel.scheduler == next_scheduler
                });
            if adopted_by_target {
                // Target decode continuation adopts the follower holder; do not cancel it.
                entry.active_follow = None;
            } else {
                // Non-handoff migrations or handoffs re-routed to a different decode replica or
                // scheduler must cancel the orphaned follow immediately.
                entry.cancel_active_follow();
            }
            let next_hold = match &routed {
                Some(target) => Arc::clone(&target.first.hold),
                None => Arc::clone(&hold),
            };
            entry.request = Some(record);
            entry.placement = stream.engine_id().map(|engine_request| ActivePlacement {
                hold: next_hold,
                scheduler: next_scheduler,
                engine_request,
            });
            if let Some(target) = &routed {
                entry.decode = target
                    .decode
                    .as_ref()
                    .map(|next| (next.replica, next.scheduler));
                entry.evaluated_epoch = epoch_before;
            }
            entry.evaluated_epoch
        };
        if let Some((source_hold, next_decode, follow_record)) = follow_arm {
            arm_streaming_follow(
                self.wal_id,
                &follow_record,
                &stream,
                &source_hold,
                next_decode,
                &self.entry,
            );
        }
        if counted {
            self.counted += 1;
        }
        if cause == MigrationCause::Handoff {
            self.consecutive_handoffs = self.consecutive_handoffs.saturating_add(1);
        }
        if let Some(target) = routed {
            self.hold = Some(target.first.hold);
        }
        // The engine the request left stays of use to it until its continuation lands.
        self.landing = self.stream.as_mut().map(EventStream::landing);
        self.continue_on(stream);
        self.resumed = true;
        self.migrated_at = Some(started);
        // If a program swap committed since this request's transfer policy was last evaluated
        // (including while `Migratable` was pending, while `route()`/`submit()` was in flight, or
        // while a concurrent swap had not yet synced `Wal`), clear any stale `decode` synchronously
        // and re-evaluate in the background so `migrate()` adds no post-submit `.await` and
        // caller `recv()` cancellation cannot drop the stream or cancel `SetTransfer`.
        if let (Some(wal), Some(routes)) = (&self.wal, self.routes.as_ref().and_then(Weak::upgrade))
        {
            let epoch_after = routes.program_epoch();
            if epoch_after != evaluated_epoch
                && let Some(active) = wal.clear_decode_and_snapshot_entry(self.wal_id)
            {
                let wal = Arc::clone(wal);
                tokio::spawn(async move {
                    routes.reevaluate_entry(epoch_after, &wal, active).await;
                });
            }
        }
        Ok(())
    }

    /// Ends the stream on its side, abandoning any unhanded standing lend on the lender engine
    /// (e.g., when a migration fails before submitting a continuation).
    fn finish(&mut self) {
        self.open = false;
        self.landing = None;
        if let Some(stream) = &mut self.stream {
            stream.cancel_at_consumed_prefix(StreamCancelCause::DroppedStream);
        }
        self.detach_replay_log_and_clear_entry();
        if let Some(wal) = &self.wal {
            wal.unregister_entry(self.wal_id, &self.entry);
        }
        if let Some(routes) = self.routes.as_ref().and_then(Weak::upgrade) {
            routes.clear_request(self.wal_id);
        }
    }
}

impl Drop for RequestEvents {
    fn drop(&mut self) {
        if self.replay_log.is_some() {
            self.detach_replay_log_and_clear_entry();
        } else if self.open {
            lock_entry(&self.entry).cancel_active_follow();
        }
        if let Some(wal) = &self.wal {
            wal.unregister_entry(self.wal_id, &self.entry);
        }
        if let Some(routes) = self.routes.as_ref().and_then(Weak::upgrade) {
            routes.clear_request(self.wal_id);
        }
    }
}

impl RequestEvents {
    /// Polls for the next event, migration boundary, or stream end.
    ///
    /// Registers `cx.waker()` on the WAL entry's termination slot before polling the underlying
    /// engine stream so [`Wal::terminate_untrusted_streams`] wakes multi-choice HTTP streams
    /// immediately without waiting for another engine frame or socket EOF.
    pub fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step> {
        loop {
            if let Poll::Ready(message) = self.poll_terminated(cx) {
                self.close(StreamCancelCause::DroppedStream);
                return Poll::Ready(Step::Event(Event::Error { message }));
            }
            if self.pending.is_some() {
                return Poll::Ready(Step::Migrate);
            }
            let Some(stream) = self.stream.as_mut() else {
                self.finish();
                return Poll::Ready(Step::Ended);
            };
            match ready!(stream.poll_recv(cx)) {
                Some(event) => {
                    if let Some(error) = self.take_wal_termination() {
                        return Poll::Ready(Step::Event(error));
                    }
                    if let Some(event) = self.pends(event) {
                        let event = self.observe(event);
                        return Poll::Ready(Step::Event(event));
                    }
                }
                None => {
                    if let Some(error) = self.take_wal_termination() {
                        return Poll::Ready(Step::Event(error));
                    }
                    self.finish();
                    return Poll::Ready(Step::Ended);
                }
            }
        }
    }

    /// Receives the next event, transparently migrating across engine boundaries.
    ///
    /// Waiting is cancel-safe: a migration in progress stays pending when the future is
    /// dropped, and the next call carries it out.
    pub async fn recv(&mut self) -> Option<Event> {
        self.next_event().await
    }

    /// The next event of the unit the last received event came with (`EventStream::same_step`),
    /// without waiting.
    ///
    /// Stops and returns `None` if a migration boundary is pending or encountered so the next
    /// [`Self::recv`] drives the migration cleanly.
    pub fn same_step(&mut self) -> Option<Event> {
        loop {
            if let Some(error) = self.take_wal_termination() {
                return Some(error);
            }
            if self.pending.is_some() {
                return None;
            }
            let event = self.stream.as_mut()?.same_step()?;
            if let Some(event) = self.pends(event) {
                return Some(self.observe(event));
            }
        }
    }

    /// Executes a pending migration discovered by [`Self::poll_step`], aborting cleanly if an
    /// untrusted trial rollback terminates the WAL entry while migrating.
    pub async fn migrate_pending(&mut self) -> Result<(), Event> {
        self.carry_out_or_terminate().await
    }

    /// Cancels the stream on consumer disconnect or early handler completion.
    pub fn cancel(&mut self) {
        self.close(StreamCancelCause::DroppedStream);
    }

    /// The position, among `replicas` (the serving replicas a daemon exec hands over, in the
    /// order the next image adopts them), of the replica the next image goes on with this
    /// request on; `Ok(None)` for a request [`Self::checkpoint`] hands over none of.
    ///
    /// A request that streams goes on with the replica whose engine feeds its stream
    /// ([`EventStream::is_from`]): the request may have migrated to another engine since it was
    /// submitted (an epoch change that moves every replica, a rollback), and engines number
    /// their requests each on its own, so its engine identity names it on that engine alone. A
    /// request handed over with its migration pending goes on with the replica whose hold it
    /// migrates from, whose kept state its continuation reads.
    ///
    /// # Errors
    ///
    /// Fails, naming the engine or the hold, when no replica of `replicas` holds it: the next
    /// image could not go on with the request, and the exec must not hand it over.
    pub(crate) fn placement(
        &self,
        replicas: &[Arc<super::replica::Replica>],
    ) -> Result<Option<usize>, String> {
        if !self.open {
            return Ok(None);
        }
        if self.pending.is_some() {
            let hold = self.hold.as_ref().ok_or_else(|| {
                "a request whose migration is pending has no hold to migrate from".to_owned()
            })?;
            return replicas
                .iter()
                .position(|replica| Arc::ptr_eq(&replica.hold, hold))
                .map(Some)
                .ok_or_else(|| {
                    "the replica a pending migration moves from is not handed over".to_owned()
                });
        }
        let Some(stream) = self
            .stream
            .as_ref()
            .filter(|stream| stream.engine_id().is_some())
        else {
            return Ok(None);
        };
        replicas
            .iter()
            .position(|replica| {
                replica
                    .client()
                    .is_some_and(|client| stream.is_from(&client))
            })
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "the engine of epoch {} that streams the request is not handed over",
                    stream.epoch()
                )
            })
    }

    /// Checkpoints and detaches the request for a daemon exec, returning the choice's unified
    /// [`ChoiceSnapshot`] for the next image ([`Migrator::take_over`]): the engine stream it
    /// takes over, at the events the consumer took, on the replica at position `replica` of the
    /// handed-over replicas ([`Self::placement`]), the request's record, and what its events
    /// carry (including [`RecoveryCursor`]); `None` for a request that ended, or that an engine
    /// dropped before admitting it.
    pub(crate) fn checkpoint(&mut self, replica: usize) -> Option<ChoiceSnapshot> {
        if !self.open {
            return None;
        }
        let engine_request = match &self.pending {
            Some(_) => None,
            None => Some(self.stream.as_ref()?.engine_id()?),
        };
        let migratable = self.pending.as_ref().map(|migration| {
            let (event, _) = migration.event.to_wire(RequestId(0));
            prost::Message::encode_to_vec(&event)
        });
        let provenance = match &self.pending {
            Some(migration) => migration.provenance,
            None => self.stream.as_ref().and_then(EventStream::cache_resume),
        };
        let live_log = self
            .replay_log
            .take()
            .filter(|log| Arc::strong_count(log) > 1);
        let (record, recovery, decode) = if let Some(log) = live_log {
            let mut backing = log.backing.lock().unwrap_or_else(PoisonError::into_inner);
            let mut entry = lock_entry(&self.entry);
            let cap_end = log.max_end.load(Ordering::Acquire);
            let (prompt, generated) = match &entry.request {
                Some(Request::Generation(req)) => {
                    let keep_prompt = req.prompt_token_ids.len().min(cap_end);
                    let keep_gen = cap_end
                        .saturating_sub(keep_prompt)
                        .min(req.generated_token_ids.len());
                    (
                        req.prompt_token_ids[..keep_prompt].to_vec(),
                        req.generated_token_ids[..keep_gen].to_vec(),
                    )
                }
                _ => (Vec::new(), Vec::new()),
            };
            let record = entry.take_encoded_record(provenance);
            let recovery = Some(entry.cursor.clone());
            let decode = entry.decode.take();
            entry.placement = None;
            *backing = TokenBacking::Detached { prompt, generated };
            (record, recovery, decode)
        } else {
            let mut entry = lock_entry(&self.entry);
            let record = entry.take_encoded_record(provenance);
            let recovery = Some(entry.cursor.clone());
            let decode = entry.decode.take();
            entry.placement = None;
            (record, recovery, decode)
        };
        let snapshot = ChoiceSnapshot {
            replica,
            engine_request: engine_request.map_or(0, |id| id.0),
            consumed: self.stream.as_ref().map_or(0, EventStream::consumed),
            record,
            ended: false,
            continuity: RequestCheckpoint {
                migratable,
                epoch: self.pending.as_ref().map_or(0, |migration| migration.epoch),
                scheduled: Some(self.scheduled),
                decode,
                prompt_positions: self.prompt_positions as u64,
                repeated_positions: self.repeated_positions as u64,
                counted: self.counted,
                recovery,
            },
        };
        self.open = false;
        self.pending = None;
        if let Some(wal) = &self.wal {
            wal.unregister_entry(self.wal_id, &self.entry);
        }
        if let Some(routes) = self.routes.as_ref().and_then(Weak::upgrade) {
            routes.clear_request(self.wal_id);
        }
        if let Some(stream) = &mut self.stream {
            stream.detach();
        }
        Some(snapshot)
    }
}
