//! Layer 4 host-RAM write-ahead log (`WriteAheadLog`) extending daemon request tracking with
//! explicit committed-block/checkpoint boundaries, `emitted_cursor` visibility tracking, and
//! honest soft-fault and hard-GPU-fault recovery plans.
//!
//! Lives exclusively in daemon control-plane host RAM and is never persisted to disk. Detached
//! from any worker CUDA context so it survives both soft generation rollbacks and sticky hard GPU
//! faults (`CUDA_ERROR_ILLEGAL_ADDRESS`).

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use proto::request::RequestId;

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

/// Authoritative per-request host-RAM WAL state maintained by [`WriteAheadLog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestLog {
    /// Daemon-side identifier of the request (or stream key).
    pub request_id: RequestId,
    /// Original prompt token IDs.
    pub prompt_tokens: Vec<u32>,
    /// All generated tokens observed so far.
    pub generated_tokens: Vec<u32>,
    /// KV block size in tokens used for committed-block boundary tracking.
    pub block_size: u32,
    /// Periodic recurrent-state checkpoint interval in tokens (`kv_cache_config.checkpoint_interval`).
    pub checkpoint_interval: u32,
    /// Total sequence length (prompt + generated) durably committed in `ImmutableArena`.
    pub committed_len: u32,
    /// Full blocks durably committed in `ImmutableArena` (`token_end <= committed_len`).
    pub committed_blocks: Vec<BlockRef>,
    /// Latest durably committed recurrent/gated-delta checkpoint in `ImmutableArena`.
    pub latest_checkpoint: Option<CheckpointRef>,
    /// Tokens strictly past the last committed full block boundary (`committed_len`), recomputed
    /// after checkpoint restore on a soft fault.
    pub uncommitted_tail: Vec<u32>,
    /// Number of generated tokens already emitted to the HTTP/SSE consumer stream.
    pub emitted_cursor: u32,
    /// Value of `emitted_cursor` when an active `Trial` generation started; `Some(c)` means any
    /// generated token emitted beyond `c` originated from the uncommitted trial.
    pub trial_start_emitted: Option<u32>,
    /// Whether any generated token was produced while an uncommitted `Trial` generation was active.
    pub trial_tainted: bool,
    /// If non-`None`, this stream MUST be terminated cleanly with this error message instead of
    /// migrating or stitching contradictory text.
    pub terminated_reason: Option<String>,
}

impl RequestLog {
    /// Total prompt + generated tokens observed so far.
    pub fn total_tokens(&self) -> u32 {
        u32::try_from(
            self.prompt_tokens
                .len()
                .saturating_add(self.generated_tokens.len()),
        )
        .unwrap_or(u32::MAX)
    }

    /// Whether corrupted or uncommitted trial tokens have already crossed `emitted_cursor` to the
    /// client stream.
    pub fn crossed_emitted_cursor(&self) -> bool {
        if !self.trial_tainted {
            return false;
        }
        match self.trial_start_emitted {
            Some(start) => self.emitted_cursor > start,
            None => self.emitted_cursor > 0,
        }
    }

    /// Recomputes `committed_blocks`, `latest_checkpoint`, and `uncommitted_tail` for a given
    /// committed token length `committed_len` (rounded down to full block boundaries when not
    /// explicitly committed).
    fn sync_committed(&mut self, committed_len: u32) {
        let block = self.block_size.max(1);
        let ckpt_interval = self.checkpoint_interval.max(1);
        let total = self.total_tokens();
        let clamped = committed_len.min(total);
        if clamped > self.committed_len {
            self.committed_len = clamped;
        }

        let full_blocks = self.committed_len / block;
        let existing_blocks = self.committed_blocks.len() as u32;
        for idx in existing_blocks..full_blocks {
            self.committed_blocks.push(BlockRef {
                block_index: idx,
                token_end: (idx + 1).saturating_mul(block),
            });
        }

        // Advance latest_checkpoint whenever committed_len crosses a checkpoint_interval aligned
        // on a committed block boundary.
        let ckpt_step = ckpt_interval.max(block);
        let ckpt_tokens = (self.committed_len / ckpt_step).saturating_mul(ckpt_step);
        if ckpt_tokens > 0 {
            let column = ckpt_tokens / block;
            if self
                .latest_checkpoint
                .is_none_or(|prev| ckpt_tokens > prev.token_len)
            {
                self.latest_checkpoint = Some(CheckpointRef {
                    column: column.max(1),
                    token_len: ckpt_tokens,
                });
            }
        }

        self.rebuild_tail();
    }

    /// Rebuilds `uncommitted_tail` from the tokens strictly beyond the last committed full block
    /// boundary (`committed_blocks.len() * block_size`), ensuring recovery recomputes only the
    /// uncommitted sub-block tail.
    fn rebuild_tail(&mut self) {
        let durable_prefix = self
            .committed_blocks
            .last()
            .map_or(0usize, |b| b.token_end as usize);
        self.uncommitted_tail.clear();
        let prompt_len = self.prompt_tokens.len();
        if durable_prefix < prompt_len {
            self.uncommitted_tail
                .extend_from_slice(&self.prompt_tokens[durable_prefix..]);
            self.uncommitted_tail
                .extend_from_slice(&self.generated_tokens);
        } else {
            let gen_start = durable_prefix.saturating_sub(prompt_len);
            if gen_start < self.generated_tokens.len() {
                self.uncommitted_tail
                    .extend_from_slice(&self.generated_tokens[gen_start..]);
            }
        }
    }
}

/// Per-request recovery action computed by [`WriteAheadLog::plan_soft_fault_recovery`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestRecoveryAction {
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
    /// `KvCacheMemory::copy_states`, and recompute only `recompute_tail_tokens`.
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
pub struct SoftFaultRecoveryPlan {
    pub reason: String,
    pub rolled_back_trial: Option<u64>,
    pub actions: Vec<RequestRecoveryAction>,
}

impl SoftFaultRecoveryPlan {
    /// Number of streams cleanly terminated because corrupted/trial tokens crossed `emitted_cursor`.
    pub fn terminated_count(&self) -> usize {
        self.actions
            .iter()
            .filter(|a| matches!(a, RequestRecoveryAction::TerminateStream { .. }))
            .count()
    }

    /// Number of streams restored cleanly from `ImmutableArena` + checkpoint + tail recompute.
    pub fn restored_count(&self) -> usize {
        self.actions
            .iter()
            .filter(|a| matches!(a, RequestRecoveryAction::RestoreAndRecomputeTail { .. }))
            .count()
    }
}

/// Complete honest hard-GPU-fault recovery plan produced when an illegal address or sticky CUDA
/// error poisons the worker's CUDA context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardFaultRecoveryPlan {
    pub reason: String,
    /// In-flight streams cleanly terminated so clients retry cleanly.
    pub terminated_requests: Vec<RequestId>,
    /// Whether the respawned `kept` worker binary should zero-copy re-import `WeightStore` and
    /// `ImmutableArena` from `StorageServer` via `ShareableHandle`.
    pub reimport_immutable_from_storage_server: bool,
}

#[derive(Default)]
struct WalState {
    active_trial: Option<u64>,
    requests: BTreeMap<RequestId, RequestLog>,
}

/// Pure host-RAM write-ahead log owned by [`super::Leader`], tracking all in-flight requests
/// independently of worker CUDA contexts.
#[derive(Default)]
pub struct WriteAheadLog {
    state: Mutex<WalState>,
}

impl WriteAheadLog {
    /// Creates an empty host-RAM WAL.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, WalState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Number of active requests tracked in host RAM.
    pub fn active_count(&self) -> usize {
        self.lock().requests.len()
    }

    /// Active trial generation, if any.
    pub fn active_trial(&self) -> Option<u64> {
        self.lock().active_trial
    }

    /// Registers a newly submitted request in host RAM.
    pub fn open_request(
        &self,
        request_id: RequestId,
        prompt_tokens: Vec<u32>,
        generated_tokens: Vec<u32>,
        block_size: u32,
        checkpoint_interval: u32,
    ) {
        let mut state = self.lock();
        let emitted_cursor = u32::try_from(generated_tokens.len()).unwrap_or(u32::MAX);
        let trial_start_emitted = state.active_trial.map(|_| emitted_cursor);
        let mut log = RequestLog {
            request_id,
            prompt_tokens,
            generated_tokens,
            block_size: block_size.max(1),
            checkpoint_interval: checkpoint_interval.max(1),
            committed_len: 0,
            committed_blocks: Vec::new(),
            latest_checkpoint: None,
            uncommitted_tail: Vec::new(),
            emitted_cursor,
            trial_start_emitted,
            trial_tainted: false,
            terminated_reason: None,
        };
        log.rebuild_tail();
        state.requests.insert(request_id, log);
    }

    /// Records `Event::Scheduled { cached_tokens }` for `request_id`: cached prefix tokens are
    /// already backed by `ImmutableArena`.
    pub fn record_scheduled(&self, request_id: RequestId, cached_tokens: u32) {
        let mut state = self.lock();
        if let Some(log) = state.requests.get_mut(&request_id) {
            log.sync_committed(cached_tokens);
        }
    }

    /// Records `Event::Commit { num_computed_tokens }` for `request_id`.
    ///
    /// While an uncommitted `Trial` generation is active, `Trial` blocks remain in `MutableArena`
    /// and never publish into `ImmutableArena` before `commit_trial`, so `committed_len` is NOT
    /// advanced past the pre-trial durable watermark during a trial.
    pub fn record_commit(&self, request_id: RequestId, num_computed_tokens: u32) {
        let mut state = self.lock();
        let in_trial = state.active_trial.is_some();
        if let Some(log) = state.requests.get_mut(&request_id) {
            if !in_trial {
                log.sync_committed(num_computed_tokens);
            } else {
                log.trial_tainted = true;
            }
        }
    }

    /// Records a newly generated token (`Event::TextToken`) and advances `emitted_cursor` if
    /// `emitted` is `true` (token delivered to the HTTP/SSE client).
    ///
    /// Outside a `Trial`, crossing full block boundaries advances `committed_len`,
    /// `committed_blocks`, and `latest_checkpoint`. Inside a `Trial`, newly generated blocks stay
    /// in `uncommitted_tail` until [`Self::commit_trial`].
    pub fn record_token(&self, request_id: RequestId, token_id: u32, emitted: bool) {
        let mut state = self.lock();
        let in_trial = state.active_trial.is_some();
        if let Some(log) = state.requests.get_mut(&request_id) {
            log.generated_tokens.push(token_id);
            if emitted {
                log.emitted_cursor = log.emitted_cursor.saturating_add(1);
            }
            if in_trial {
                log.trial_tainted = true;
                log.rebuild_tail();
            } else {
                let computed = log.total_tokens().saturating_sub(1);
                let block = log.block_size.max(1);
                let full_committed = (computed / block).saturating_mul(block);
                log.sync_committed(full_committed);
            }
        }
    }

    /// Advances `emitted_cursor` when `count` tokens have been flushed to the client stream.
    pub fn advance_emitted_cursor(&self, request_id: RequestId, count: u32) {
        let mut state = self.lock();
        if let Some(log) = state.requests.get_mut(&request_id) {
            log.emitted_cursor = log.emitted_cursor.saturating_add(count);
        }
    }

    /// Marks the start of a `Trial` generation, recording each active request's pre-trial
    /// `emitted_cursor` so rollback can tell with certainty whether any trial token escaped to the
    /// client stream.
    pub fn enter_trial(&self, generation: u64) {
        let mut state = self.lock();
        state.active_trial = Some(generation);
        for log in state.requests.values_mut() {
            log.trial_start_emitted = Some(log.emitted_cursor);
            log.trial_tainted = false;
        }
    }

    /// Commits the active `Trial` generation: trial-generated full blocks become eligible for
    /// `ImmutableArena` publication and trial taint clears across all live requests.
    pub fn commit_trial(&self, generation: u64) {
        let mut state = self.lock();
        if state.active_trial != Some(generation) {
            return;
        }
        state.active_trial = None;
        for log in state.requests.values_mut() {
            log.trial_start_emitted = None;
            log.trial_tainted = false;
            let computed = log.total_tokens().saturating_sub(1);
            let block = log.block_size.max(1);
            let full_committed = (computed / block).saturating_mul(block);
            log.sync_committed(full_committed);
        }
    }

    /// Computes an honest soft-fault recovery plan (trial degradation, NaN, or explicit rollback
    /// with healthy worker CUDA context) and updates in-memory WAL entries accordingly:
    ///
    /// - Requests whose trial/corrupted tokens already crossed `emitted_cursor` are marked for
    ///   clean stream termination with an explicit error (never stitching contradictory text).
    /// - Untainted requests (or requests whose trial tokens never crossed `emitted_cursor`) roll
    ///   back their uncommitted trial tokens cleanly to `committed_blocks` + `latest_checkpoint`
    ///   + `uncommitted_tail` for checkpoint restore (`KvCacheMemory::copy_states`) and tail
    ///     recomputation on the promoted `kept` predecessor.
    pub fn plan_soft_fault_recovery(&self, reason: impl Into<String>) -> SoftFaultRecoveryPlan {
        let reason = reason.into();
        let mut state = self.lock();
        let rolled_back_trial = state.active_trial.take();
        let mut actions = Vec::with_capacity(state.requests.len());

        for log in state.requests.values_mut() {
            if log.crossed_emitted_cursor() {
                let start = log.trial_start_emitted.unwrap_or(0);
                let msg = format!(
                    "stream terminated after soft-fault rollback ({reason}): \
                     trial tokens were already emitted past cursor {start} (emitted {})",
                    log.emitted_cursor
                );
                log.terminated_reason = Some(msg.clone());
                actions.push(RequestRecoveryAction::TerminateStream {
                    request_id: log.request_id,
                    emitted_cursor: log.emitted_cursor,
                    trial_start_emitted: start,
                    reason: msg,
                });
            } else {
                // Trim any unemitted trial-generated tokens back to the pre-trial emitted cursor
                // so recomputation continues seamlessly from the last clean token.
                if let Some(start) = log.trial_start_emitted {
                    log.generated_tokens.truncate(start as usize);
                }
                log.trial_start_emitted = None;
                log.trial_tainted = false;
                log.rebuild_tail();
                actions.push(RequestRecoveryAction::RestoreAndRecomputeTail {
                    request_id: log.request_id,
                    committed_len: log.committed_len,
                    committed_blocks: log.committed_blocks.clone(),
                    latest_checkpoint: log.latest_checkpoint,
                    recompute_tail_tokens: log.uncommitted_tail.clone(),
                });
            }
        }

        SoftFaultRecoveryPlan {
            reason,
            rolled_back_trial,
            actions,
        }
    }

    /// Computes an honest hard-GPU-fault recovery plan (sticky CUDA illegal address / hardware
    /// fault poisoning the worker context): marks every active in-flight stream for clean error
    /// termination so clients retry cleanly while the respawned `kept` worker binary zero-copy
    /// re-imports `WeightStore` + `ImmutableArena` from `StorageServer` via `ShareableHandle`.
    pub fn plan_hard_fault_recovery(&self, reason: impl Into<String>) -> HardFaultRecoveryPlan {
        let reason = reason.into();
        let mut state = self.lock();
        state.active_trial = None;
        let msg = format!(
            "stream terminated due to worker hard GPU fault ({reason}); \
             worker restarting with zero-copy ImmutableArena re-import — retry request"
        );
        let mut terminated_requests = Vec::with_capacity(state.requests.len());
        for (&id, log) in &mut state.requests {
            log.terminated_reason = Some(msg.clone());
            terminated_requests.push(id);
        }
        HardFaultRecoveryPlan {
            reason,
            terminated_requests,
            reimport_immutable_from_storage_server: true,
        }
    }

    /// Returns the termination error if `request_id` was terminated by soft-fault or hard-fault
    /// recovery.
    pub fn termination_reason(&self, request_id: RequestId) -> Option<String> {
        self.lock()
            .requests
            .get(&request_id)
            .and_then(|log| log.terminated_reason.clone())
    }

    /// Returns a cloned snapshot of `request_id`'s WAL entry, if active.
    pub fn snapshot(&self, request_id: RequestId) -> Option<RequestLog> {
        self.lock().requests.get(&request_id).cloned()
    }

    /// Removes a completed or cancelled request from host RAM so memory stays strictly bounded to
    /// live requests.
    pub fn finish_request(&self, request_id: RequestId) {
        self.lock().requests.remove(&request_id);
    }
}

/// Returns `true` when an engine failure message indicates a sticky hard GPU fault (such as
/// `CUDA_ERROR_ILLEGAL_ADDRESS` triggered by hardware write-protection or a hardware ECC fault)
/// that poisons the worker CUDA context and requires worker respawn + zero-copy re-import.
pub fn is_hard_gpu_fault(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("illegal_address")
        || lower.contains("illegal memory access")
        || lower.contains("cuda_error_illegal")
        || lower.contains("uncorrectable ecc")
        || lower.contains("hardware stack error")
        || lower.contains("context is destroyed")
        || lower.contains("device-side assert")
        || lower.contains("misaligned address")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_tracks_committed_blocks_checkpoints_and_sub_block_tail() {
        let wal = WriteAheadLog::new();
        let req = RequestId(1);
        let prompt: Vec<u32> = (0..130).collect();
        wal.open_request(req, prompt, Vec::new(), 64, 64);

        // Cached 128 prompt tokens -> 2 full committed blocks + checkpoint at 128 + 2-token tail.
        wal.record_scheduled(req, 128);
        let snap = wal.snapshot(req).unwrap();
        assert_eq!(snap.committed_len, 128);
        assert_eq!(snap.committed_blocks.len(), 2);
        assert_eq!(
            snap.latest_checkpoint,
            Some(CheckpointRef {
                column: 2,
                token_len: 128,
            })
        );
        assert_eq!(snap.uncommitted_tail, vec![128, 129]);
        assert_eq!(snap.emitted_cursor, 0);

        // Generate 3 tokens outside a trial -> still inside block 2 (tokens 128..133).
        for tok in [500, 501, 502] {
            wal.record_token(req, tok, true);
        }
        let snap = wal.snapshot(req).unwrap();
        assert_eq!(snap.emitted_cursor, 3);
        assert_eq!(snap.committed_blocks.len(), 2);
        assert_eq!(snap.uncommitted_tail, vec![128, 129, 500, 501, 502]);
    }

    #[test]
    fn soft_fault_terminates_emitted_trial_stream_and_restores_clean_stream() {
        let wal = WriteAheadLog::new();
        let emitted_req = RequestId(10);
        let clean_req = RequestId(20);

        wal.open_request(emitted_req, (0..70).collect(), Vec::new(), 64, 64);
        wal.record_scheduled(emitted_req, 64);
        wal.record_token(emitted_req, 1001, true);

        wal.open_request(clean_req, (0..70).collect(), Vec::new(), 64, 64);
        wal.record_scheduled(clean_req, 64);
        wal.record_token(clean_req, 2001, true);

        // Enter Trial generation 7: trial blocks stay uncommitted.
        wal.enter_trial(7);
        // emitted_req emits a trial-tainted token past emitted_cursor!
        wal.record_token(emitted_req, 9999, true);
        // clean_req generates a trial token that has NOT crossed emitted_cursor yet.
        wal.record_token(clean_req, 8888, false);

        // Trial blocks must NOT have advanced committed_len.
        assert_eq!(wal.snapshot(emitted_req).unwrap().committed_len, 64);
        assert_eq!(wal.snapshot(clean_req).unwrap().committed_len, 64);

        let plan = wal.plan_soft_fault_recovery("NaN detected in trial generation");
        assert_eq!(plan.rolled_back_trial, Some(7));
        assert_eq!(plan.terminated_count(), 1);
        assert_eq!(plan.restored_count(), 1);

        // emitted_req MUST be terminated cleanly instead of stitching contradictory text.
        assert!(matches!(
            &plan.actions[0],
            RequestRecoveryAction::TerminateStream {
                request_id,
                emitted_cursor: 2,
                trial_start_emitted: 1,
                ..
            } if *request_id == emitted_req
        ));
        assert!(wal.termination_reason(emitted_req).is_some());

        // clean_req restores from ImmutableArena block 0 + checkpoint at 64 + recomputes only
        // its clean uncommitted tail [64..70, 2001] (excluding unemitted trial token 8888).
        assert!(matches!(
            &plan.actions[1],
            RequestRecoveryAction::RestoreAndRecomputeTail {
                request_id,
                committed_len: 64,
                latest_checkpoint: Some(CheckpointRef { column: 1, token_len: 64 }),
                recompute_tail_tokens,
                ..
            } if *request_id == clean_req && recompute_tail_tokens == &vec![64, 65, 66, 67, 68, 69, 2001]
        ));
        assert!(wal.termination_reason(clean_req).is_none());
    }

    #[test]
    fn trial_commit_promotes_accumulated_full_blocks_to_committed() {
        let wal = WriteAheadLog::new();
        let req = RequestId(3);
        wal.open_request(req, (0..64).collect(), Vec::new(), 64, 64);
        wal.record_scheduled(req, 64);
        wal.enter_trial(2);
        // Generate 65 tokens during trial (crossing block boundary at 128).
        for tok in 0..65 {
            wal.record_token(req, 1000 + tok, true);
        }
        // Still uncommitted before commit_trial.
        assert_eq!(wal.snapshot(req).unwrap().committed_len, 64);
        assert_eq!(wal.snapshot(req).unwrap().committed_blocks.len(), 1);

        wal.commit_trial(2);
        let snap = wal.snapshot(req).unwrap();
        assert_eq!(snap.committed_len, 128);
        assert_eq!(snap.committed_blocks.len(), 2);
        assert_eq!(
            snap.latest_checkpoint,
            Some(CheckpointRef {
                column: 2,
                token_len: 128,
            })
        );
        assert!(!snap.trial_tainted);
    }

    #[test]
    fn hard_gpu_fault_terminates_all_streams_and_requests_zero_copy_reimport() {
        let wal = WriteAheadLog::new();
        wal.open_request(RequestId(1), vec![1, 2, 3], Vec::new(), 64, 64);
        wal.open_request(RequestId(2), vec![4, 5, 6], Vec::new(), 64, 64);

        assert!(is_hard_gpu_fault(
            "the engine failed: CUDA_ERROR_ILLEGAL_ADDRESS on device 0"
        ));
        assert!(is_hard_gpu_fault(
            "an illegal memory access was encountered"
        ));
        assert!(!is_hard_gpu_fault("request cancelled by client"));

        let plan = wal.plan_hard_fault_recovery("CUDA_ERROR_ILLEGAL_ADDRESS");
        assert!(plan.reimport_immutable_from_storage_server);
        assert_eq!(plan.terminated_requests, vec![RequestId(1), RequestId(2)]);
        assert!(wal.termination_reason(RequestId(1)).is_some());
        assert!(wal.termination_reason(RequestId(2)).is_some());
    }
}
