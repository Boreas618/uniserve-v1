//! Pure host-RAM ring buffer recording recent real prefill and decode batches for `Sanitizer`.
//!
//! Lives exclusively in daemon control-plane host RAM and is never persisted to disk. Strictly
//! records real served traffic with zero synthetic fallback: when empty, [`ReplayBuffer::snapshot`]
//! returns an empty `Vec` and [`ReplayBuffer::wait_non_empty`] waits until real traffic arrives
//! (or times out).

use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use proto::replay::{ReplayBatch, ReplayFilter, ReplayKind, ReplayRow};

/// Default host-RAM byte ceiling of the in-memory replay ring (64 MiB, exact byte accounting).
pub const DEFAULT_REPLAY_BUFFER_BYTES: usize = 64 << 20;

/// Maximum real follow-up tokens attached to a recorded row for teacher-forced `D = 4` replay.
pub const MAX_FOLLOWUP_TOKENS: usize = 4;

/// Maximum rows coalesced into one staged batch before auto-flushing into the committed ring.
const MAX_STAGED_ROWS: usize = 64;

#[derive(Default)]
struct RingState {
    next_seq: u64,
    used_bytes: usize,
    batches: VecDeque<ReplayBatch>,
    /// Pending real rows coalesced per step kind so concurrent requests naturally form multi-row
    /// batches (`rows.len() >= 2`) while single-request warmup traffic still snapshots cleanly.
    staged_prefill: Vec<ReplayRow>,
    staged_decode: Vec<ReplayRow>,
    /// Recent committed batch sequences per `request_id` whose row still has fewer than
    /// [`MAX_FOLLOWUP_TOKENS`] real observed subsequent tokens attached.
    followup_targets: HashMap<u64, Vec<u64>>,
}

/// Thread-safe, pure host-RAM replay ring buffer owned by [`super::Leader`].
pub struct ReplayBuffer {
    max_host_bytes: usize,
    state: Mutex<RingState>,
    non_empty: Condvar,
}

impl Default for ReplayBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_REPLAY_BUFFER_BYTES)
    }
}

impl ReplayBuffer {
    /// Creates an empty replay ring bounded strictly by `max_host_bytes` of exact host-RAM bytes.
    pub fn new(max_host_bytes: usize) -> Self {
        Self {
            max_host_bytes,
            state: Mutex::new(RingState::default()),
            non_empty: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RingState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Maximum host-RAM byte budget configured for this ring.
    pub fn max_host_bytes(&self) -> usize {
        self.max_host_bytes
    }

    /// Exact host-RAM bytes currently occupied by committed batches in the ring.
    pub fn used_bytes(&self) -> usize {
        self.lock().used_bytes
    }

    /// Number of committed plus pending non-empty batches currently held.
    pub fn len(&self) -> usize {
        let state = self.lock();
        state.batches.len()
            + usize::from(!state.staged_prefill.is_empty())
            + usize::from(!state.staged_decode.is_empty())
    }

    /// Whether zero real batches (committed or staged) have been recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Commits a complete real batch into the host-RAM ring, evicting oldest entries FIFO to stay
    /// within [`Self::max_host_bytes`]. Returns `None` if `rows` is empty or exceeds the ring
    /// ceiling by itself.
    pub fn record_batch(&self, rows: Vec<ReplayRow>) -> Option<u64> {
        if rows.is_empty() {
            return None;
        }
        let mut state = self.lock();
        let seq = self.push_committed(&mut state, rows)?;
        drop(state);
        self.non_empty.notify_all();
        Some(seq)
    }

    /// Records one real request step observed on the daemon event stream.
    ///
    /// Concurrent requests of the same [`ReplayKind`] coalesce into a multi-row batch until the
    /// same `request_id` advances to its next step or [`MAX_STAGED_ROWS`] is reached, at which
    /// point the staged batch commits into the ring. When a request generates subsequent decode
    /// tokens, up to [`MAX_FOLLOWUP_TOKENS`] real observed tokens are also attached to its most
    /// recently committed row.
    pub fn record_request_step(&self, row: ReplayRow) -> Option<u64> {
        let mut state = self.lock();

        // Attach observed real follow-up tokens to the request's latest committed row when
        // recording a decode token.
        if row.kind == ReplayKind::Decode
            && let Some(&token) = row.step_tokens.first()
        {
            self.append_followup(&mut state, row.request_id, token);
        }

        let staged = match row.kind {
            ReplayKind::Prefill => &mut state.staged_prefill,
            ReplayKind::Decode => &mut state.staged_decode,
        };
        let should_flush = staged.len() >= MAX_STAGED_ROWS
            || staged
                .iter()
                .any(|existing| existing.request_id == row.request_id);
        let mut committed = None;
        if should_flush {
            let flush = std::mem::take(staged);
            committed = self.push_committed(&mut state, flush);
        }

        let staged = match row.kind {
            ReplayKind::Prefill => &mut state.staged_prefill,
            ReplayKind::Decode => &mut state.staged_decode,
        };
        staged.push(row);
        drop(state);
        self.non_empty.notify_all();
        committed
    }

    /// Flushes any staged concurrent rows into committed ring batches.
    pub fn flush(&self) {
        let mut state = self.lock();
        let flushed = self.flush_locked(&mut state);
        drop(state);
        if flushed {
            self.non_empty.notify_all();
        }
    }

    /// Waits up to `timeout` until at least one real batch is available (no synthetic fallback).
    /// Returns `true` if the buffer is non-empty, `false` on timeout.
    pub fn wait_non_empty(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if !state.batches.is_empty()
                || !state.staged_prefill.is_empty()
                || !state.staged_decode.is_empty()
            {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, wait_res) = self
                .non_empty
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(PoisonError::into_inner);
            state = next;
            if wait_res.timed_out() {
                return !state.batches.is_empty()
                    || !state.staged_prefill.is_empty()
                    || !state.staged_decode.is_empty();
            }
        }
    }

    /// Returns a snapshot of recent real batches matching `filter`.
    ///
    /// Prioritizes real batches with `rows.len() >= 4` (so `Sanitizer`'s matched-sample
    /// `B/2 + B/2` self-calibration exercises multi-row GEMM/MoE tiling in BOTH halves) ahead of
    /// `2..=3`-row batches, falling back to single-row batches only when no multi-row batch exists
    /// (such as concurrency-1 or single-request warmup traffic). Returns empty when no real
    /// batches match (never synthesizes inputs).
    pub fn snapshot(&self, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let mut state = self.lock();
        self.flush_locked(&mut state);

        // Scan newest-first without mutating stored batches; stop as soon as `max_batches`
        // `rows >= 4` batches fit within `max_total_tokens`.
        let mut quad_plus = Vec::new();
        let mut quad_tokens = 0usize;
        let mut pair_or_triple = Vec::new();
        let mut single_row = Vec::new();
        for batch in state.batches.iter().rev() {
            let rows: Vec<ReplayRow> = batch
                .rows
                .iter()
                .filter(|row| {
                    if filter.exclude_multimodal && row.has_multimodal {
                        return false;
                    }
                    if let Some(max_row) = filter.max_row_tokens
                        && row.total_tokens() > max_row
                    {
                        return false;
                    }
                    true
                })
                .cloned()
                .collect();
            if rows.is_empty() {
                continue;
            }
            let filtered = ReplayBatch {
                seq: batch.seq,
                rows,
            };
            let batch_tokens = filtered.total_tokens();
            if batch_tokens == 0 || batch_tokens > filter.max_total_tokens {
                continue;
            }
            if filtered.rows.len() >= 4 {
                if quad_tokens.saturating_add(batch_tokens) <= filter.max_total_tokens {
                    quad_tokens = quad_tokens.saturating_add(batch_tokens);
                    quad_plus.push(filtered);
                    if quad_plus.len() >= filter.max_batches {
                        break;
                    }
                }
            } else if filtered.rows.len() >= 2 {
                if pair_or_triple.len() < filter.max_batches {
                    pair_or_triple.push(filtered);
                }
            } else if quad_plus.is_empty()
                && pair_or_triple.is_empty()
                && single_row.len() < filter.max_batches
            {
                single_row.push(filtered);
            }
        }

        // Prefer `rows >= 4`, then `2..=3` rows, falling back to single-row only when no
        // multi-row batch exists.
        let mut selected = Vec::with_capacity(filter.max_batches);
        let mut tokens_used = 0usize;
        let candidates: Vec<ReplayBatch> = if !quad_plus.is_empty() || !pair_or_triple.is_empty() {
            quad_plus.into_iter().chain(pair_or_triple).collect()
        } else {
            single_row
        };
        for batch in candidates {
            if selected.len() >= filter.max_batches {
                break;
            }
            let batch_tokens = batch.total_tokens();
            if tokens_used.saturating_add(batch_tokens) > filter.max_total_tokens {
                continue;
            }
            tokens_used = tokens_used.saturating_add(batch_tokens);
            selected.push(batch);
        }
        // Return in chronological order (oldest selected first).
        selected.sort_by_key(|batch| batch.seq);
        selected
    }

    fn flush_locked(&self, state: &mut RingState) -> bool {
        let mut any = false;
        if !state.staged_prefill.is_empty() {
            let rows = std::mem::take(&mut state.staged_prefill);
            any |= self.push_committed(state, rows).is_some();
        }
        if !state.staged_decode.is_empty() {
            let rows = std::mem::take(&mut state.staged_decode);
            any |= self.push_committed(state, rows).is_some();
        }
        any
    }

    fn push_committed(&self, state: &mut RingState, rows: Vec<ReplayRow>) -> Option<u64> {
        if rows.is_empty() {
            return None;
        }
        let seq = state.next_seq;
        let batch = ReplayBatch { seq, rows };
        let bytes = batch.host_bytes();
        if bytes > self.max_host_bytes {
            return None;
        }
        state.next_seq = state.next_seq.wrapping_add(1);
        while state.used_bytes.saturating_add(bytes) > self.max_host_bytes {
            let Some(evicted) = state.batches.pop_front() else {
                break;
            };
            state.used_bytes = state.used_bytes.saturating_sub(evicted.host_bytes());
            for row in &evicted.rows {
                if let Some(seqs) = state.followup_targets.get_mut(&row.request_id) {
                    seqs.retain(|&s| s != evicted.seq);
                    if seqs.is_empty() {
                        state.followup_targets.remove(&row.request_id);
                    }
                }
            }
        }
        for row in &batch.rows {
            state
                .followup_targets
                .entry(row.request_id)
                .or_default()
                .push(seq);
        }
        state.used_bytes = state.used_bytes.saturating_add(bytes);
        state.batches.push_back(batch);
        Some(seq)
    }

    fn append_followup(&self, state: &mut RingState, request_id: u64, token: u32) {
        let Some(target_seqs) = state.followup_targets.get(&request_id).cloned() else {
            return;
        };
        let extra = std::mem::size_of::<u32>();
        let mut remaining = Vec::with_capacity(target_seqs.len());
        for target_seq in target_seqs {
            if let Some(batch) = state.batches.iter_mut().rev().find(|b| b.seq == target_seq)
                && let Some(row) = batch.rows.iter_mut().find(|r| r.request_id == request_id)
            {
                if row.followup_tokens.len() < MAX_FOLLOWUP_TOKENS
                    && state.used_bytes.saturating_add(extra) <= self.max_host_bytes
                {
                    row.followup_tokens.push(token);
                    state.used_bytes = state.used_bytes.saturating_add(extra);
                }
                if row.followup_tokens.len() < MAX_FOLLOWUP_TOKENS {
                    remaining.push(target_seq);
                }
            }
        }
        if remaining.is_empty() {
            state.followup_targets.remove(&request_id);
        } else {
            state.followup_targets.insert(request_id, remaining);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(request_id: u64, prefix: &[u32], step: &[u32], kind: ReplayKind) -> ReplayRow {
        ReplayRow {
            request_id,
            prefix_tokens: prefix.to_vec(),
            step_tokens: step.to_vec(),
            followup_tokens: Vec::new(),
            seed: Some(request_id + 10),
            kind,
            has_multimodal: false,
        }
    }

    #[test]
    fn empty_buffer_never_synthesizes_and_times_out_cleanly() {
        let buf = ReplayBuffer::default();
        assert!(buf.is_empty());
        assert!(buf.snapshot(&ReplayFilter::default()).is_empty());
        assert!(!buf.wait_non_empty(Duration::from_millis(10)));
    }

    #[test]
    fn snapshot_prefers_multi_row_batches_and_falls_back_to_single_row() {
        let buf = ReplayBuffer::default();
        // Single warmup request (c = 1).
        buf.record_request_step(row(1, &[10, 11, 12], &[13], ReplayKind::Decode));
        let single = buf.snapshot(&ReplayFilter::default());
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].rows.len(), 1);

        // Two concurrent decode requests coalesce into one multi-row batch.
        buf.record_request_step(row(2, &[1, 2], &[3], ReplayKind::Decode));
        buf.record_request_step(row(3, &[4, 5], &[6], ReplayKind::Decode));
        let multi = buf.snapshot(&ReplayFilter::default());
        assert_eq!(multi.len(), 1);
        assert_eq!(multi[0].rows.len(), 2);
        assert_eq!(multi[0].rows[0].request_id, 2);
        assert_eq!(multi[0].rows[1].request_id, 3);

        // When a `rows >= 4` batch sits behind newer 2-row tail batches, snapshot prioritizes the
        // `rows >= 4` batch so `B/2 + B/2` self-calibration keeps >= 2 rows per half.
        let quad_seq = buf
            .record_batch(vec![
                row(10, &[1, 2], &[3], ReplayKind::Decode),
                row(11, &[4, 5], &[6], ReplayKind::Decode),
                row(12, &[7, 8], &[9], ReplayKind::Decode),
                row(13, &[10, 11], &[12], ReplayKind::Decode),
            ])
            .unwrap();
        for tail in 0..4_u64 {
            buf.record_batch(vec![
                row(20 + tail * 2, &[1, 2], &[3], ReplayKind::Decode),
                row(21 + tail * 2, &[4, 5], &[6], ReplayKind::Decode),
            ]);
        }
        let prioritized = buf.snapshot(&ReplayFilter {
            max_batches: 2,
            ..ReplayFilter::default()
        });
        assert_eq!(prioritized.len(), 2);
        assert!(
            prioritized
                .iter()
                .any(|b| b.seq == quad_seq && b.rows.len() == 4),
            "4-row batch must not be crowded out by newer 2-row tail batches"
        );
    }

    #[test]
    fn filter_excludes_multimodal_and_enforces_token_and_host_byte_bounds() {
        let single_batch = ReplayBatch {
            seq: 0,
            rows: vec![row(1, &[1, 2, 3], &[4], ReplayKind::Decode)],
        };
        let cap = single_batch.host_bytes() * 2;
        let buf = ReplayBuffer::new(cap);

        // Record 3 batches into a 2-batch byte budget -> oldest evicted FIFO.
        buf.record_batch(vec![row(1, &[1, 2, 3], &[4], ReplayKind::Decode)]);
        buf.record_batch(vec![row(2, &[5, 6, 7], &[8], ReplayKind::Decode)]);
        let mut mm = row(3, &[9, 10, 11], &[12], ReplayKind::Decode);
        mm.has_multimodal = true;
        buf.record_batch(vec![mm]);
        assert!(buf.used_bytes() <= cap);

        // Default filter excludes multimodal row -> returns request 2 only.
        let text_only = buf.snapshot(&ReplayFilter::default());
        assert_eq!(text_only.len(), 1);
        assert_eq!(text_only[0].rows[0].request_id, 2);

        // Including multimodal returns both request 2 and 3.
        let with_mm = buf.snapshot(&ReplayFilter {
            exclude_multimodal: false,
            ..ReplayFilter::default()
        });
        assert_eq!(with_mm.len(), 2);

        // max_row_tokens filters out oversized rows cleanly.
        let narrow = buf.snapshot(&ReplayFilter {
            max_row_tokens: Some(3),
            exclude_multimodal: false,
            ..ReplayFilter::default()
        });
        assert!(narrow.is_empty());
    }

    #[test]
    fn follow_up_tokens_attach_from_real_subsequent_decode_steps() {
        let buf = ReplayBuffer::default();
        buf.record_request_step(row(7, &[100, 101], &[102], ReplayKind::Prefill));
        buf.flush();
        for tok in [201, 202, 203, 204, 205] {
            buf.record_request_step(row(7, &[100, 101, 102], &[tok], ReplayKind::Decode));
        }
        let batches = buf.snapshot(&ReplayFilter::default());
        let prefill = batches
            .iter()
            .find(|b| b.rows[0].kind == ReplayKind::Prefill)
            .expect("prefill batch retained");
        assert_eq!(prefill.rows[0].followup_tokens, vec![201, 202, 203, 204]);
    }
}
