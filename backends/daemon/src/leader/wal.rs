//! Single authoritative host-RAM request WAL, migration, and recovery module (`Wal`).
//!
//! Holds each in-flight request's record (`prompt_token_ids`, `generated_token_ids`, seed,
//! and `CacheResume` position) **once** in daemon host RAM alongside its lightweight
//! [`RecoveryCursor`], shared between the request's event stream ([`RequestEvents`]) and the
//! leader's recovery control plane ([`Wal`]).
//!
//! Detached from any worker CUDA context and never persisted to disk, this state survives:
//! - transparent engine migrations (drains, handoffs, losses, failed transfers),
//! - daemon in-place `exec` upgrades (carrying [`RecoveryCursor`] inside [`Continuity`]),
//! - soft-fault generation/epoch rollbacks (cleanly terminating streams whose trial tokens
//!   crossed `emitted_cursor`, and computing checkpoint + sub-block tail recovery for clean
//!   streams without ever cloning token vectors on the hot path), and
//! - hard GPU faults, which follow the same ordinary engine-loss continuation path so in-flight
//!   requests resume cleanly on healthy or replacement replicas without terminating unrelated
//!   replicas.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::task::{Context, Poll, ready};
use std::time::Instant;

use proto::replay::ReplayKind;
use proto::request::{
    CachePolicy, CacheResume, Event, GenerationRequest, Lend, MigrationCause, Request, RequestId,
    SamplingParams, wire,
};
use serde::{Deserialize, Serialize};

use super::replay_buffer::{ReplayBuffer, TokenRangeSource, WalRowRef};
use crate::engine::client::{
    EngineClient, EventStream, StateSeeds, StreamCancelCause, SubmitError,
};
use crate::engine::hold::RequestHold;

#[cfg(test)]
mod tests;

/// One committed full KV block whose pages live in `ImmutableArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRef {
    /// Block ordinal (0-indexed) within the request sequence.
    pub block_index: u32,
    /// Exclusive token position covered by this full block (`(block_index + 1) * block_size`).
    pub token_end: u32,
}

/// Latest committed recurrent / gated-delta checkpoint whose state pages live in `ImmutableArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointRef {
    /// Block ordinal / state-table column (`>= 1`) of the checkpoint.
    pub column: u32,
    /// Sequence token length represented by the checkpointed recurrent state.
    pub token_len: u32,
}

/// Lightweight per-request recovery cursor embedded inside [`Wal`] and serialized across daemon
/// `exec` upgrades inside [`Continuity`].
///
/// Stores only scalar watermarks and trial/termination state; committed blocks, latest
/// checkpoint, and uncommitted tail slices are derived lazily from this cursor and the single
/// authoritative `Request` token slices (zero token-vector duplication).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryCursor {
    /// KV block size in tokens used for committed-block boundary tracking.
    #[serde(default)]
    pub block_size: u32,
    /// Periodic recurrent-state checkpoint interval in tokens (`kv_cache_config.checkpoint_interval`).
    #[serde(default)]
    pub checkpoint_interval: u32,
    /// Total sequence length (prompt + generated) durably committed in `ImmutableArena`.
    #[serde(default)]
    pub committed_len: u32,
    /// Number of generated tokens already emitted to the HTTP/SSE consumer stream.
    #[serde(default)]
    pub emitted_cursor: u32,
    /// Value of `emitted_cursor` when an active trial generation started; `Some(c)` means any
    /// generated token emitted beyond `c` originated from the uncommitted trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial_start_emitted: Option<u32>,
    /// Whether any event or token was observed while an uncommitted trial generation was active.
    #[serde(default)]
    pub trial_tainted: bool,
    /// If non-`None`, this stream MUST be terminated cleanly with this error message instead of
    /// migrating or stitching contradictory text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminated_reason: Option<String>,
}

impl RecoveryCursor {
    /// Whether this request is currently observing an uncommitted trial generation.
    pub const fn in_trial(&self) -> bool {
        self.trial_start_emitted.is_some()
    }

    /// Whether corrupted or uncommitted trial tokens have already crossed `emitted_cursor` to the
    /// client stream.
    pub const fn crossed_emitted_cursor(&self) -> bool {
        if !self.trial_tainted {
            return false;
        }
        match self.trial_start_emitted {
            Some(start) => self.emitted_cursor > start,
            None => self.emitted_cursor > 0,
        }
    }

    /// Number of full blocks durably committed in `ImmutableArena`.
    pub const fn committed_block_count(&self) -> u32 {
        let block = if self.block_size == 0 {
            1
        } else {
            self.block_size
        };
        self.committed_len / block
    }

    /// Exclusive token position covered by the last committed full block.
    pub const fn durable_prefix_len(&self) -> usize {
        let block = if self.block_size == 0 {
            1
        } else {
            self.block_size
        };
        (self.committed_block_count() as usize).saturating_mul(block as usize)
    }

    /// Lazy iterator over all committed full KV blocks (`token_end <= committed_len`).
    pub fn committed_blocks(&self) -> impl Iterator<Item = BlockRef> + '_ {
        let block = self.block_size.max(1);
        (0..self.committed_block_count()).map(move |block_index| BlockRef {
            block_index,
            token_end: (block_index + 1).saturating_mul(block),
        })
    }

    /// Latest durably committed recurrent/gated-delta checkpoint aligned on a committed block
    /// boundary.
    pub fn latest_checkpoint(&self) -> Option<CheckpointRef> {
        let block = self.block_size.max(1);
        let ckpt_step = self.checkpoint_interval.max(block);
        let ckpt_tokens = (self.committed_len / ckpt_step).saturating_mul(ckpt_step);
        (ckpt_tokens > 0).then(|| CheckpointRef {
            column: (ckpt_tokens / block).max(1),
            token_len: ckpt_tokens,
        })
    }

    /// Zero-copy view of the uncommitted sub-block tail strictly beyond [`Self::durable_prefix_len`],
    /// borrowed directly from the request's single authoritative `prompt` and `generated` slices.
    pub fn uncommitted_tail<'a>(
        &self,
        prompt: &'a [u32],
        generated: &'a [u32],
    ) -> (&'a [u32], &'a [u32]) {
        let durable = self.durable_prefix_len();
        if durable < prompt.len() {
            (&prompt[durable..], generated)
        } else {
            let gen_start = durable.saturating_sub(prompt.len()).min(generated.len());
            (&[], &generated[gen_start..])
        }
    }

    fn advance_committed(&mut self, committed_len: u32, total_tokens: u32) {
        let clamped = committed_len.min(total_tokens);
        if clamped > self.committed_len {
            self.committed_len = clamped;
        }
    }

    fn promote_full_blocks(&mut self, total_tokens: u32) {
        let computed = total_tokens.saturating_sub(1);
        let block = self.block_size.max(1);
        let full_committed = (computed / block).saturating_mul(block);
        self.advance_committed(full_committed, total_tokens);
    }

    fn normalize_bounds(&mut self, fallback_block: u32, fallback_checkpoint: u32) {
        if self.block_size == 0 {
            self.block_size = fallback_block.max(1);
        }
        if self.checkpoint_interval == 0 {
            self.checkpoint_interval = fallback_checkpoint.max(1);
        }
    }
}

/// Per-request recovery action computed by [`Wal::plan_soft_fault_recovery`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    /// Cleanly terminate the HTTP/SSE stream with an explicit error rather than stitching
    /// contradictory text because corrupted/trial tokens already crossed `emitted_cursor`.
    TerminateStream {
        request_id: RequestId,
        emitted_cursor: u32,
        trial_start_emitted: u32,
        reason: String,
    },
    /// Keep the stream alive cleanly: discard `MutableState`, O(1) `table_rw` remap to
    /// `ImmutableArena` (`committed_blocks`), restore `latest_checkpoint` via
    /// `KvStorage::copy_states`, and recompute only `recompute_tail_tokens`.
    RestoreAndRecomputeTail {
        request_id: RequestId,
        committed_len: u32,
        committed_blocks: Vec<BlockRef>,
        latest_checkpoint: Option<CheckpointRef>,
        recompute_tail_tokens: Vec<u32>,
    },
}

/// Complete honest soft-fault recovery plan produced on trial degradation, NaN, or explicit
/// generation rollback while the worker CUDA context remains healthy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoftFaultRecovery {
    pub reason: String,
    pub rolled_back_trial: Option<u64>,
    pub actions: Vec<RecoveryAction>,
}

impl SoftFaultRecovery {
    /// Number of streams cleanly terminated because corrupted/trial tokens crossed `emitted_cursor`.
    pub fn terminated_count(&self) -> usize {
        self.actions
            .iter()
            .filter(|a| matches!(a, RecoveryAction::TerminateStream { .. }))
            .count()
    }

    /// Number of streams restored cleanly from `ImmutableArena` + checkpoint + tail recompute.
    pub fn restored_count(&self) -> usize {
        self.actions
            .iter()
            .filter(|a| matches!(a, RecoveryAction::RestoreAndRecomputeTail { .. }))
            .count()
    }
}

/// Where an active generation request is currently executing on a replica engine.
#[derive(Clone)]
pub(crate) struct ActivePlacement {
    /// Hold of the replica currently serving the request.
    pub(crate) hold: Arc<RequestHold>,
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
    source_hold: &RequestHold,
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
/// lock. Because `cursor.trial_start_emitted.is_some()` reflects the serialized trial state of
/// each entry, the per-token hot path locks ONLY this uncontended per-request entry.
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
    /// Authoritative recovery cursor (`committed_len`, `emitted_cursor`, trial/termination state).
    cursor: RecoveryCursor,
    /// Wakes [`RequestEvents::next_event`] immediately when soft-fault or hard-fault recovery
    /// marks `cursor.terminated_reason`, so blocked streams terminate without waiting for another
    /// engine frame.
    terminated: Arc<tokio::sync::Notify>,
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
            terminated: Arc::new(tokio::sync::Notify::new()),
            resuming_handoff: false,
            active_follow: None,
        }
    }

    fn cancel_active_follow(&mut self) {
        if let Some(follow) = self.active_follow.take() {
            follow.client.cancel_follow(follow.cancel);
        }
    }

    fn total_tokens(&self) -> u32 {
        match &self.request {
            Some(Request::Generation(generation)) => u32::try_from(
                generation
                    .prompt_token_ids
                    .len()
                    .saturating_add(generation.generated_token_ids.len()),
            )
            .unwrap_or(u32::MAX),
            _ => 0,
        }
    }

    fn record_scheduled(&mut self, cached_tokens: u32) {
        self.num_computed_tokens = self.num_computed_tokens.max(cached_tokens);
        let total = self.total_tokens();
        self.cursor.advance_committed(cached_tokens, total);
    }

    fn record_commit(&mut self, num_computed_tokens: u32) {
        self.num_computed_tokens = self.num_computed_tokens.max(num_computed_tokens);
        if !self.cursor.in_trial() {
            let total = self.total_tokens();
            self.cursor.advance_committed(num_computed_tokens, total);
        } else {
            self.cursor.trial_tainted = true;
        }
    }

    fn record_tokens(&mut self, ids: &[u32], emitted: bool) {
        if let Some(Request::Generation(generation)) = &mut self.request {
            generation.generated_token_ids.extend_from_slice(ids);
            let count = u32::try_from(ids.len()).unwrap_or(u32::MAX);
            if emitted {
                self.cursor.emitted_cursor = self.cursor.emitted_cursor.saturating_add(count);
            }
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
            if self.cursor.in_trial() {
                self.cursor.trial_tainted = true;
            } else {
                self.cursor.promote_full_blocks(total);
            }
        }
    }

    fn collect_uncommitted_tail(&self) -> Vec<u32> {
        let Some(Request::Generation(generation)) = &self.request else {
            return Vec::new();
        };
        let (prompt_tail, gen_tail) = self.cursor.uncommitted_tail(
            &generation.prompt_token_ids,
            &generation.generated_token_ids,
        );
        let mut out = Vec::with_capacity(prompt_tail.len().saturating_add(gen_tail.len()));
        out.extend_from_slice(prompt_tail);
        out.extend_from_slice(gen_tail);
        out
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

#[derive(Default)]
struct WalState {
    active_trial: Option<u64>,
    entries: BTreeMap<RequestId, Arc<Mutex<WalEntry>>>,
}

/// Pure host-RAM write-ahead log owned by [`super::Leader`], tracking all in-flight requests
/// independently of worker CUDA contexts with zero duplicate token storage.
pub struct Wal {
    state: Mutex<WalState>,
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

    /// Active trial generation, if any.
    pub fn active_trial(&self) -> Option<u64> {
        self.lock().active_trial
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
        hold: &Arc<RequestHold>,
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
        hold: &Arc<RequestHold>,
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
        hold: &Arc<RequestHold>,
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
        hold: &Arc<RequestHold>,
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

    /// Attaches an existing [`WalEntry`] (shared with [`RequestEvents`]) into the leader's index,
    /// syncing `trial_start_emitted` atomically if a trial is already active and the entry did
    /// not carry an inherited trial cursor across daemon exec.
    fn register_entry(&self, request_id: RequestId, entry: Arc<Mutex<WalEntry>>) {
        let mut state = self.lock();
        {
            let mut guard = lock_entry(&entry);
            if state.active_trial.is_some() && guard.cursor.trial_start_emitted.is_none() {
                guard.cursor.trial_start_emitted = Some(guard.cursor.emitted_cursor);
            }
        }
        state.entries.insert(request_id, entry);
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
        hold: &Arc<RequestHold>,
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

    /// Registers a standalone generation request directly in host RAM (moving `prompt_tokens` and
    /// `generated_tokens` without cloning).
    pub fn open_request(
        &self,
        request_id: RequestId,
        prompt_tokens: Vec<u32>,
        generated_tokens: Vec<u32>,
        block_size: u32,
        checkpoint_interval: u32,
    ) {
        let emitted_cursor = u32::try_from(generated_tokens.len()).unwrap_or(u32::MAX);
        let request = Request::Generation(Box::new(GenerationRequest {
            request_id,
            trace: 0,
            prompt_token_ids: prompt_tokens,
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 0,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: generated_tokens,
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }));
        let cursor = RecoveryCursor {
            block_size: block_size.max(1),
            checkpoint_interval: checkpoint_interval.max(1),
            committed_len: 0,
            emitted_cursor,
            trial_start_emitted: None,
            trial_tainted: false,
            terminated_reason: None,
        };
        let entry = Arc::new(Mutex::new(WalEntry::new(
            request_id,
            Some(request),
            None,
            None,
            0,
            0,
            cursor,
        )));
        self.next_id
            .fetch_max(request_id.0.saturating_add(1), Ordering::Relaxed);
        self.register_entry(request_id, entry);
    }

    /// Records `Event::Scheduled { cached_tokens }` for `request_id`: cached prefix tokens are
    /// already backed by `ImmutableArena`.
    pub fn record_scheduled(&self, request_id: RequestId, cached_tokens: u32) {
        let entry = self.lock().entries.get(&request_id).cloned();
        if let Some(entry) = entry {
            lock_entry(&entry).record_scheduled(cached_tokens);
        }
    }

    /// Records `Event::Commit { num_computed_tokens }` for `request_id`.
    ///
    /// While an uncommitted trial generation is active, trial blocks stay in `MutableArena` and
    /// never publish into `ImmutableArena` before [`Self::commit_trial`], so `committed_len` does
    /// not advance past the pre-trial durable watermark.
    pub fn record_commit(&self, request_id: RequestId, num_computed_tokens: u32) {
        let entry = self.lock().entries.get(&request_id).cloned();
        if let Some(entry) = entry {
            lock_entry(&entry).record_commit(num_computed_tokens);
        }
    }

    /// Records a newly generated token (`Event::TextToken`) and advances `emitted_cursor` if
    /// `emitted` is `true` (token delivered to the HTTP/SSE client).
    pub fn record_token(&self, request_id: RequestId, token_id: u32, emitted: bool) {
        let entry = self.lock().entries.get(&request_id).cloned();
        if let Some(entry) = entry {
            lock_entry(&entry).record_tokens(&[token_id], emitted);
        }
    }

    /// Advances `emitted_cursor` when `count` tokens have been flushed to the client stream.
    pub fn advance_emitted_cursor(&self, request_id: RequestId, count: u32) {
        let entry = self.lock().entries.get(&request_id).cloned();
        if let Some(entry) = entry {
            let mut guard = lock_entry(&entry);
            guard.cursor.emitted_cursor = guard.cursor.emitted_cursor.saturating_add(count);
        }
    }

    /// Marks the start of a trial generation, recording each active request's pre-trial
    /// `emitted_cursor` so rollback can tell with certainty whether any trial token escaped to the
    /// client stream.
    pub fn enter_trial(&self, generation: u64) {
        let mut state = self.lock();
        state.active_trial = Some(generation);
        for entry in state.entries.values() {
            let mut guard = lock_entry(entry);
            guard.cursor.trial_start_emitted = Some(guard.cursor.emitted_cursor);
            guard.cursor.trial_tainted = false;
        }
    }

    /// Commits the active trial generation: trial-generated full blocks become eligible for
    /// `ImmutableArena` publication and trial taint clears across all live requests.
    pub fn commit_trial(&self, generation: u64) {
        let mut state = self.lock();
        if state.active_trial != Some(generation) {
            return;
        }
        state.active_trial = None;
        for entry in state.entries.values() {
            let mut guard = lock_entry(entry);
            guard.cursor.trial_start_emitted = None;
            guard.cursor.trial_tainted = false;
            let total = guard.total_tokens();
            guard.cursor.promote_full_blocks(total);
        }
    }

    /// Cancels the active trial after a healthy (non-fault) rollback — such as operator `SIGINT`,
    /// controller selection of kept options, or trial deadline expiration. Clears the WAL's trial
    /// tracking state without terminating healthy in-flight streams or promoting uncommitted trial
    /// blocks to `ImmutableArena`.
    pub fn cancel_trial(&self, generation: u64) {
        let mut state = self.lock();
        if state.active_trial != Some(generation) {
            return;
        }
        state.active_trial = None;
        for entry in state.entries.values() {
            let mut guard = lock_entry(entry);
            guard.cursor.trial_start_emitted = None;
            guard.cursor.trial_tainted = false;
        }
    }

    /// Computes an honest soft-fault recovery plan (trial degradation, NaN, or explicit rollback
    /// with healthy worker CUDA context) and updates in-memory WAL entries accordingly:
    ///
    /// - Requests whose trial/corrupted tokens already crossed `emitted_cursor` are marked for
    ///   clean stream termination with an explicit error (never stitching contradictory text).
    /// - Untainted requests (or requests whose trial tokens never crossed `emitted_cursor`) roll
    ///   back their uncommitted trial tokens cleanly to `committed_blocks`, `latest_checkpoint`,
    ///   and `recompute_tail_tokens` for checkpoint restore (`KvStorage::copy_states`) and
    ///   tail recomputation on the promoted `kept` predecessor.
    pub fn plan_soft_fault_recovery(&self, reason: impl Into<String>) -> SoftFaultRecovery {
        let reason = reason.into();
        let mut state = self.lock();
        let rolled_back_trial = state.active_trial.take();
        let mut actions = Vec::with_capacity(state.entries.len());

        for entry in state.entries.values() {
            let mut guard = lock_entry(entry);
            if guard.cursor.crossed_emitted_cursor() {
                let start = guard.cursor.trial_start_emitted.unwrap_or(0);
                let msg = format!(
                    "stream terminated after soft-fault rollback ({reason}): \
                     trial tokens were already emitted past cursor {start} (emitted {})",
                    guard.cursor.emitted_cursor
                );
                guard.cursor.terminated_reason = Some(msg.clone());
                guard.terminated.notify_waiters();
                actions.push(RecoveryAction::TerminateStream {
                    request_id: guard.request_id,
                    emitted_cursor: guard.cursor.emitted_cursor,
                    trial_start_emitted: start,
                    reason: msg,
                });
            } else {
                // Trim any unemitted trial-generated tokens back to the pre-trial emitted cursor
                // so recomputation continues seamlessly from the last clean token.
                if let Some(start) = guard.cursor.trial_start_emitted {
                    if let Some(Request::Generation(generation)) = &mut guard.request {
                        generation.generated_token_ids.truncate(start as usize);
                    }
                    let clean_pos = guard
                        .total_tokens()
                        .saturating_sub(1)
                        .max(guard.cursor.committed_len);
                    guard.num_computed_tokens = guard.num_computed_tokens.min(clean_pos);
                }
                guard.cursor.trial_start_emitted = None;
                guard.cursor.trial_tainted = false;
                let committed_blocks: Vec<BlockRef> = guard.cursor.committed_blocks().collect();
                let latest_checkpoint = guard.cursor.latest_checkpoint();
                let recompute_tail_tokens = guard.collect_uncommitted_tail();
                actions.push(RecoveryAction::RestoreAndRecomputeTail {
                    request_id: guard.request_id,
                    committed_len: guard.cursor.committed_len,
                    committed_blocks,
                    latest_checkpoint,
                    recompute_tail_tokens,
                });
            }
        }

        SoftFaultRecovery {
            reason,
            rolled_back_trial,
            actions,
        }
    }

    /// Returns the termination error if `request_id` was terminated by soft-fault recovery.
    pub fn termination_reason(&self, request_id: RequestId) -> Option<String> {
        let entry = self.lock().entries.get(&request_id).cloned()?;
        lock_entry(&entry).cursor.terminated_reason.clone()
    }

    /// Returns a lightweight copy of `request_id`'s [`RecoveryCursor`] (zero token cloning).
    pub fn cursor(&self, request_id: RequestId) -> Option<RecoveryCursor> {
        let entry = self.lock().entries.get(&request_id).cloned()?;
        Some(lock_entry(&entry).cursor.clone())
    }

    /// Materializes `request_id`'s current uncommitted sub-block tail on demand.
    pub fn uncommitted_tail(&self, request_id: RequestId) -> Option<Vec<u32>> {
        let entry = self.lock().entries.get(&request_id).cloned()?;
        Some(lock_entry(&entry).collect_uncommitted_tail())
    }

    /// Removes a completed or cancelled request from host RAM so memory stays strictly bounded to
    /// live requests.
    pub fn finish_request(&self, request_id: RequestId) {
        self.lock().entries.remove(&request_id);
    }
}

/// Returns `true` when an update rollback failure indicates a soft fault or untrustworthy trial
/// execution (non-finite logits, engine/device/weights fault, stall, schedule fault, target
/// process crash, or autonomous engine rollback) that requires
/// [`Wal::plan_soft_fault_recovery`].
///
/// Healthy rollbacks — operator/submitter `Decision` (e.g. `SIGINT` or controller selecting the
/// kept configuration), trial `Deadline` expiration, and pre-serving setup refusals — keep
/// in-flight streams alive via [`Wal::cancel_trial`] because trial tokens already passed
/// sanitizer admission and computed cleanly.
pub fn requires_soft_fault_recovery(failure: Option<&proto::admin::Failure>) -> bool {
    use proto::admin::FailureKind;
    matches!(
        failure.map(|f| f.kind),
        Some(
            FailureKind::NonFiniteLogits
                | FailureKind::Fault(_)
                | FailureKind::Stalled
                | FailureKind::ScheduleRolledBack
                | FailureKind::ProcessExit
                | FailureKind::RolledBack
        )
    )
}

/// Routes a migrated request's continuation to the next serving replica target.
pub(crate) trait Router: Send + Sync {
    fn route<'a>(
        &'a self,
        request: &'a Request,
        named: Option<(u32, u32)>,
    ) -> Pin<Box<dyn Future<Output = Result<Target, SubmitError>> + Send + 'a>>;

    /// Current monotonic program-swap epoch used to detect commits racing with in-flight routing
    /// or continuation submission.
    fn program_epoch(&self) -> u64 {
        0
    }

    /// Re-evaluates a single active WAL entry after a program swap raced with its submission.
    fn reevaluate_entry<'a>(
        &'a self,
        _epoch: u64,
        _wal: &'a Wal,
        _active: ActiveRouteItem,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(std::future::ready(()))
    }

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
    pub hold: Arc<RequestHold>,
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
    hold: Arc<RequestHold>,
    /// The deployment's replicas, through whose routing every migrated request's continuation
    /// selects its target replica (`Drain`, `Transfer`, `Loss`, and `Handoff`, [`Router::route`]);
    /// a migrator outlives no deployment it serves.
    routes: Option<Weak<dyn Router>>,
    /// Migrations caused by losses or failed transfers a request survives, updated in place when
    /// `migration_config.max_migrations` changes (`Effect::Step`).
    max_migrations: AtomicU32,
    /// Optional host-RAM write-ahead log shared across the deployment's leader.
    wal: Option<Arc<Wal>>,
    /// Optional pure host-RAM replay ring buffer recording real traffic for `Sanitizer`.
    replay_buffer: Option<Arc<ReplayBuffer>>,
    /// Replica ordinal that owns this migrator (used for expected-block slot coordinates).
    replica: u32,
    /// KV block size in tokens for WAL block-boundary tracking.
    block_size: AtomicU32,
    /// Periodic recurrent-state checkpoint interval in tokens for WAL checkpoint tracking.
    checkpoint_interval: AtomicU32,
}

impl Migrator {
    /// A migrator that submits through `hold`, under which a request survives
    /// `max_migrations` migrations caused by losses or failed transfers, and that routes every
    /// migration continuation over the deployment's replicas `routes`.
    pub(crate) fn new(
        hold: Arc<RequestHold>,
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
            block_size: AtomicU32::new(proto::config::DEFAULT_BLOCK_SIZE),
            checkpoint_interval: AtomicU32::new(proto::config::DEFAULT_CHECKPOINT_INTERVAL.get()),
        }
    }

    /// Attaches the leader's host-RAM [`Wal`], [`ReplayBuffer`], replica ordinal, and KV boundary
    /// sizing to this migrator.
    pub(crate) fn with_wal_and_replay(
        mut self,
        wal: Arc<Wal>,
        replay_buffer: Arc<ReplayBuffer>,
        replica: u32,
        block_size: u32,
        checkpoint_interval: u32,
    ) -> Self {
        self.wal = Some(wal);
        self.replay_buffer = Some(replay_buffer);
        self.replica = replica;
        self.block_size.store(block_size.max(1), Ordering::Relaxed);
        self.checkpoint_interval
            .store(checkpoint_interval.max(1), Ordering::Relaxed);
        self
    }

    /// Updates the step-reloaded checkpoint interval tracked in newly opened WAL entries.
    pub(crate) fn set_checkpoint_interval(&self, checkpoint_interval: u32) {
        self.checkpoint_interval
            .store(checkpoint_interval.max(1), Ordering::Relaxed);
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
    /// Fails as `RequestHold::submit` fails.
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
        let emitted_cursor = match &record {
            Request::Generation(generation) => {
                u32::try_from(generation.generated_token_ids.len()).unwrap_or(u32::MAX)
            }
            Request::Media(_) => 0,
        };
        let cursor = RecoveryCursor {
            block_size: self.block_size.load(Ordering::Relaxed).max(1),
            checkpoint_interval: self.checkpoint_interval.load(Ordering::Relaxed).max(1),
            committed_len: 0,
            emitted_cursor,
            trial_start_emitted: None,
            trial_tainted: false,
            terminated_reason: None,
        };
        let wal_entry = WalEntry::new(
            wal_id,
            Some(record.clone()),
            placement,
            decode_coords,
            evaluated_epoch,
            0,
            cursor,
        );
        let terminated = Arc::clone(&wal_entry.terminated);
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
            terminated,
            hold: Some(Arc::clone(&self.hold)),
            routes: self.routes.clone(),
            max_migrations: self.max_migrations.load(Ordering::Relaxed),
            counted: 0,
            pending: None,
            resumed: false,
            scheduled: false,
            prompt_positions: 0,
            repeated_positions: 0,
            migrated_at: None,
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
        continuity: &Continuity,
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
        let fallback_block = self.block_size.load(Ordering::Relaxed).max(1);
        let fallback_checkpoint = self.checkpoint_interval.load(Ordering::Relaxed).max(1);
        let mut cursor = match &continuity.recovery {
            Some(inherited) => {
                let mut restored = inherited.clone();
                restored.normalize_bounds(fallback_block, fallback_checkpoint);
                restored
            }
            None => {
                let emitted_cursor = match &record {
                    Some(Request::Generation(generation)) => {
                        u32::try_from(generation.generated_token_ids.len()).unwrap_or(u32::MAX)
                    }
                    _ => 0,
                };
                RecoveryCursor {
                    block_size: fallback_block,
                    checkpoint_interval: fallback_checkpoint,
                    committed_len: 0,
                    emitted_cursor,
                    trial_start_emitted: None,
                    trial_tainted: false,
                    terminated_reason: None,
                }
            }
        };
        if let Some(Request::Generation(generation)) = &record {
            let total = u32::try_from(
                generation
                    .prompt_token_ids
                    .len()
                    .saturating_add(generation.generated_token_ids.len()),
            )
            .unwrap_or(u32::MAX);
            if !cursor.in_trial() && num_computed_tokens > 0 {
                cursor.advance_committed(num_computed_tokens, total);
            }
        }
        let wal_entry = WalEntry::new(
            wal_id,
            record,
            placement,
            continuity.decode,
            0,
            num_computed_tokens,
            cursor,
        );
        let terminated = Arc::clone(&wal_entry.terminated);
        let entry = Arc::new(Mutex::new(wal_entry));
        if let (Some(wal), true) = (&self.wal, is_generation) {
            wal.register_entry(wal_id, Arc::clone(&entry));
        }
        Ok(RequestEvents {
            stream,
            entry,
            terminated,
            hold: has_record.then(|| Arc::clone(&self.hold)),
            routes: self.routes.clone(),
            max_migrations: self.max_migrations.load(Ordering::Relaxed),
            counted: continuity.counted,
            pending,
            resumed: scheduled,
            scheduled,
            prompt_positions: usize::try_from(continuity.prompt_positions).unwrap_or(usize::MAX),
            repeated_positions: usize::try_from(continuity.repeated_positions)
                .unwrap_or(usize::MAX),
            migrated_at: None,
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
    /// ([`Continuity::migratable`]).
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
pub(crate) struct Continuity {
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
    /// Authoritative WAL recovery cursor persisted across daemon upgrades so committed-block
    /// watermarks, `emitted_cursor`, and trial/termination state survive `exec` intact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) recovery: Option<RecoveryCursor>,
}

impl Continuity {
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

/// A request's events checkpointed for the next daemon image ([`RequestEvents::checkpoint`]).
pub(crate) struct RequestSnapshot {
    /// The engine's identity of the request whose stream the next image takes over; `None` while
    /// a migration is pending, whose continuation the next image submits instead.
    pub(crate) engine_request: Option<RequestId>,
    /// The events the consumer took from that stream.
    pub(crate) consumed: u64,
    /// The request's record, the request interface's message (`hlse.request.Request`).
    pub(crate) record: Option<Vec<u8>>,
    pub(crate) continuity: Continuity,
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
    /// Notification fired by [`Wal`] whenever `entry.cursor.terminated_reason` is populated.
    terminated: Arc<tokio::sync::Notify>,
    /// The hold of the replica that serves the request now, through which a drain or a failed
    /// transfer continues it; `None` for a request this process took over without its record,
    /// which the engine that serves it admitted.
    hold: Option<Arc<RequestHold>>,
    /// The deployment's replicas, whose routing places a continuation a loss or a handoff moves.
    routes: Option<Weak<dyn Router>>,
    max_migrations: u32,
    /// Migrations counted against `max_migrations` so far: those caused by
    /// losses and by failed transfers.
    counted: u32,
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

    /// Checks whether soft-fault rollback (`emitted_cursor` crossed) or a hard GPU fault
    /// terminated this stream in [`Wal`]; when so, closes the stream and returns the terminal
    /// `Event::Error` cleanly without stitching contradictory text.
    fn take_wal_termination(&mut self) -> Option<Event> {
        let message = lock_entry(&self.entry).cursor.terminated_reason.clone()?;
        self.close(StreamCancelCause::DroppedStream);
        Some(Event::Error { message })
    }

    /// Receives the next event, carrying out any migration on the way;
    /// `None` once the request ended.
    async fn next_event(&mut self) -> Option<Event> {
        loop {
            // Register the termination waiter before reading `terminated_reason` so a concurrent
            // soft-fault or hard-fault rollback notification can never be missed.
            let notify = Arc::clone(&self.terminated);
            let terminated = notify.notified();
            tokio::pin!(terminated);
            terminated.as_mut().enable();

            if let Some(error) = self.take_wal_termination() {
                return Some(error);
            }
            if self.pending.is_some() {
                match self.carry_out().await {
                    Ok(()) => continue,
                    Err(event) => return self.deliver(Some(event)),
                }
            }
            let Some(stream) = self.stream.as_mut() else {
                return self.deliver(None);
            };
            tokio::select! {
                biased;
                () = &mut terminated => {
                    if let Some(error) = self.take_wal_termination() {
                        return Some(error);
                    }
                }
                received = stream.recv() => match received {
                    Some(event) => {
                        if let Some(error) = self.take_wal_termination() {
                            return Some(error);
                        }
                        if let Some(event) = self.pends(event) {
                            return self.deliver(Some(event));
                        }
                    }
                    None => {
                        if let Some(error) = self.take_wal_termination() {
                            return Some(error);
                        }
                        return self.deliver(None);
                    }
                }
            }
        }
    }

    /// Takes `event` as a migration or a commit boundary when it is one, and returns
    /// what the consumer receives of it otherwise ([`Self::unrepeated`]).
    fn pends(&mut self, event: Event) -> Option<Event> {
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
            event => self.unrepeated(event),
        }
    }

    /// Carries out the pending migration, which stays pending until its continuation is
    /// submitted or refused: dropping this future leaves it for the next call.
    async fn carry_out(&mut self) -> Result<(), Event> {
        let Some(migration) = self.pending.clone() else {
            return Ok(());
        };
        let carried = self.migrate(migration).await;
        self.pending = None;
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

    /// Hands `event` to the consumer, keeping the tokens it carries.
    fn deliver(&mut self, event: Option<Event>) -> Option<Event> {
        match &event {
            Some(event) => self.observe(event),
            None => self.finish(),
        }
        event
    }

    /// Keeps the tokens of `event` and counts the prompt positions it scores,
    /// and finishes on a terminal event.
    fn observe(&mut self, event: &Event) {
        match event {
            Event::Scheduled { cached_tokens, .. } => {
                self.scheduled = true;
                let cached = u32::try_from(*cached_tokens).unwrap_or(u32::MAX);
                lock_entry(&self.entry).record_scheduled(cached);
            }
            Event::PromptLogprobs { positions } => self.prompt_positions += positions.len(),
            Event::TextToken { id, .. } => self.keep(&[*id]),
            event if event.is_terminal() => self.finish(),
            _ => {}
        }
    }

    /// Appends generated tokens once to the single authoritative [`WalEntry`], lazily registers
    /// zero-copy [`WalRowRef`] ranges into [`ReplayBuffer`] when recording is enabled, and
    /// advances the recovery cursor.
    fn keep(&mut self, ids: &[u32]) {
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

        let (settled_handoff, replay_meta) = {
            let mut entry = lock_entry(&self.entry);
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
            entry.record_tokens(ids, true);
            (settled, meta)
        };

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
            entry.cancel_active_follow();
            *backing = TokenBacking::Detached { prompt, generated };
        } else {
            let mut entry = lock_entry(&self.entry);
            entry.request = None;
            entry.placement = None;
            entry.decode = None;
            entry.cancel_active_follow();
        }
    }

    /// Closes generation after the tokens received, as
    /// `EventStream::cancel_at_consumed_prefix` does; a request whose
    /// migration is pending is not submitted again.
    fn close(&mut self, cause: StreamCancelCause) {
        self.open = false;
        self.pending = None;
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
        // A loss and a failed transfer are failures the next attempt may meet
        // again; a drain and a handoff are the deployment's own decisions.
        let counted = matches!(cause, MigrationCause::Loss | MigrationCause::Transfer);
        if counted && self.counted >= self.max_migrations {
            return Err(failed(format!(
                "the request's workers were lost or its transfers failed {} times",
                self.counted + 1
            )));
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
                let target = routes
                    .route(&continuation, named)
                    .await
                    .map_err(|error| failed(format!("the request could not migrate: {error}")))?;
                drop(routes);
                let transfer = target.decode.is_some();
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
        if let Some(target) = routed {
            self.hold = Some(target.first.hold);
        }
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

    /// Ends the stream on its side.
    fn finish(&mut self) {
        self.open = false;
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
    pub fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step> {
        loop {
            if let Some(error) = self.take_wal_termination() {
                return Poll::Ready(Step::Event(error));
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
                        self.observe(&event);
                        return Poll::Ready(Step::Event(event));
                    }
                }
                None => {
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
                self.observe(&event);
                return Some(event);
            }
        }
    }

    /// Executes a pending migration discovered by [`Self::poll_step`].
    pub async fn migrate_pending(&mut self) -> Result<(), Event> {
        self.carry_out().await
    }

    /// Cancels the stream on consumer disconnect or early handler completion.
    pub fn cancel(&mut self) {
        self.close(StreamCancelCause::DroppedStream);
    }

    /// Checkpoints and detaches the request for a daemon exec, returning what the next image goes
    /// on from ([`Migrator::take_over`]): the engine stream it takes over, at the events the
    /// consumer took, the request's record, and what its events carry (including
    /// [`RecoveryCursor`]); `None` for a request that ended, or that an engine dropped before
    /// admitting it.
    pub(crate) fn checkpoint(&mut self) -> Option<RequestSnapshot> {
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
        let snapshot = RequestSnapshot {
            engine_request,
            consumed: self.stream.as_ref().map_or(0, EventStream::consumed),
            record,
            continuity: Continuity {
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
