//! Pure host-RAM ring buffer recording recent real prefill and decode batches for `Sanitizer`.
//!
//! Lives exclusively in daemon control-plane host RAM and is never persisted to disk. Strictly
//! records real served traffic with zero synthetic fallback: when no matching real traffic is
//! present, [`ReplayBuffer::snapshot`] returns an empty `Vec` and
//! [`ReplayBuffer::wait_for_matching`] waits until matching real traffic arrives (or times out).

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

/// Maximum tokens kept per row when a real batch's rows individually exceed
/// `ReplayFilter::max_total_tokens` (e.g. 128K long-context requests under default
/// `replay_tokens = 8192`).
///
/// Bounding each contiguous real prefix window to 512 tokens keeps a 4-row `B/2 + B/2` batch at
/// 2,048 real tokens (matching the sanitizer's 512-token prefill chunk limit and fitting cleanly
/// within `sanitizer_config.memory_limit = 2GiB` across TP2/TP4/TP8 deployments).
const MAX_WINDOWED_ROW_TOKENS: usize = 512;

/// Target row count preserved when windowing oversized real batches so `B/2 + B/2`
/// self-calibration still exercises multi-row tiling (`2 + 2`) in both halves.
const WINDOWED_TARGET_ROWS: usize = 4;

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

    /// Waits up to `timeout` until at least one real batch matching `filter` is available (no
    /// synthetic fallback). Returns the matching batches, or an empty `Vec` if `timeout` elapses
    /// without matching real traffic.
    pub fn wait_for_matching(&self, filter: &ReplayFilter, timeout: Duration) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            let batches = self.snapshot_locked(&mut state, filter);
            if !batches.is_empty() {
                return batches;
            }
            let now = Instant::now();
            if now >= deadline {
                return Vec::new();
            }
            let (next, _) = self
                .non_empty
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(PoisonError::into_inner);
            state = next;
        }
    }

    /// Returns a snapshot of recent real batches matching `filter`.
    ///
    /// Prioritizes verbatim real multi-row batches (`rows.len() >= 4`, then `2..=3`) so
    /// `Sanitizer`'s matched-sample `B/2 + B/2` self-calibration exercises multi-row GEMM/MoE
    /// tiling in BOTH halves. When a multi-row batch (`eligible.len() >= 2`) cannot fit at least 2
    /// rows verbatim inside `filter.max_total_tokens` (such as mid-length 4K–8K concurrent requests
    /// or 128K long-context traffic under `replay_tokens = 8192`), extracts a contiguous
    /// position-0 real prefix window across up to [`WINDOWED_TARGET_ROWS`] rows (preserving `kind`
    /// and up to [`MAX_FOLLOWUP_TOKENS`] real follow-up tokens) rather than collapsing concurrent
    /// traffic to `B = 1`. Falls back to single-row verbatim/windowed batches only when no
    /// multi-row batch exists (e.g. concurrency-1 or single-request warmup traffic). Returns empty
    /// when no eligible real batches exist (never synthesizes inputs).
    pub fn snapshot(&self, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let mut state = self.lock();
        self.snapshot_locked(&mut state, filter)
    }

    fn snapshot_locked(&self, state: &mut RingState, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        self.flush_locked(state);

        // Scan newest-first without mutating stored batches; stop as soon as `max_batches`
        // verbatim `rows >= 4` batches fit within `max_total_tokens`.
        let mut quad_plus = Vec::new();
        let mut quad_tokens = 0usize;
        let mut pair_or_triple = Vec::new();
        let mut single_row = Vec::new();

        let mut windowed_quad = Vec::new();
        let mut windowed_pair = Vec::new();
        let mut windowed_single = Vec::new();

        for batch in state.batches.iter().rev() {
            let eligible: Vec<&ReplayRow> = batch
                .rows
                .iter()
                .filter(|row| {
                    if filter.exclude_multimodal && row.has_multimodal {
                        return false;
                    }
                    let total = row.total_tokens();
                    if total == 0 {
                        return false;
                    }
                    if let Some(max_row) = filter.max_row_tokens
                        && total > max_row
                    {
                        return false;
                    }
                    true
                })
                .collect();
            if eligible.is_empty() {
                continue;
            }

            // First try keeping verbatim real rows within `filter.max_total_tokens` (taking the
            // largest fitting prefix when a multi-row batch exceeds the budget in aggregate).
            let mut verbatim_rows = Vec::new();
            let mut verbatim_tokens = 0usize;
            for &row in &eligible {
                let row_tokens = row.total_tokens();
                if verbatim_tokens.saturating_add(row_tokens) <= filter.max_total_tokens {
                    verbatim_tokens = verbatim_tokens.saturating_add(row_tokens);
                    verbatim_rows.push(row.clone());
                }
            }

            if verbatim_rows.len() >= 2 {
                let filtered = ReplayBatch {
                    seq: batch.seq,
                    rows: verbatim_rows,
                };
                if filtered.rows.len() >= 4 {
                    if quad_tokens.saturating_add(verbatim_tokens) <= filter.max_total_tokens {
                        quad_tokens = quad_tokens.saturating_add(verbatim_tokens);
                        quad_plus.push(filtered);
                        if quad_plus.len() >= filter.max_batches {
                            break;
                        }
                    }
                } else if pair_or_triple.len() < filter.max_batches {
                    pair_or_triple.push(filtered);
                }
                continue;
            }

            if !verbatim_rows.is_empty() {
                if quad_plus.is_empty()
                    && pair_or_triple.is_empty()
                    && single_row.len() < filter.max_batches
                {
                    single_row.push(ReplayBatch {
                        seq: batch.seq,
                        rows: verbatim_rows,
                    });
                }
                // True single-row traffic (`eligible.len() == 1`) already fits verbatim; only
                // multi-row batches (`eligible.len() >= 2`) fall through to `window_batch` so
                // concurrent mid-length requests (e.g. 4K-8K under `replay_tokens = 8192`) stay
                // multi-row for `B/2 + B/2` calibration instead of collapsing to `B = 1`.
                if eligible.len() < 2 {
                    continue;
                }
            }

            // Either every eligible row individually exceeds `filter.max_total_tokens` (e.g. 128K
            // prompts under `replay_tokens = 8192`) or a multi-row batch (`eligible.len() >= 2`)
            // could only fit 1 row verbatim. Build a contiguous position-0 real prefix window over
            // non-multimodal rows whenever no verbatim multi-row batch is available.
            if !quad_plus.is_empty() || !pair_or_triple.is_empty() {
                continue;
            }
            let sliceable_count = eligible.iter().filter(|row| !row.has_multimodal).count();
            let projected_rows = sliceable_count
                .min(WINDOWED_TARGET_ROWS)
                .min(filter.max_total_tokens);
            let wants_window = if projected_rows >= 4 {
                windowed_quad.len() < filter.max_batches
            } else if projected_rows >= 2 {
                windowed_pair.len() < filter.max_batches
            } else {
                projected_rows == 1
                    && single_row.is_empty()
                    && windowed_quad.is_empty()
                    && windowed_pair.is_empty()
                    && windowed_single.len() < filter.max_batches
            };
            if !wants_window {
                continue;
            }
            if let Some(windowed) = window_batch(batch.seq, &eligible, filter.max_total_tokens) {
                if windowed.rows.len() >= 4 {
                    if windowed_quad.len() < filter.max_batches {
                        windowed_quad.push(windowed);
                    }
                } else if windowed.rows.len() >= 2 {
                    if windowed_pair.len() < filter.max_batches {
                        windowed_pair.push(windowed);
                    }
                } else if windowed_quad.is_empty()
                    && windowed_pair.is_empty()
                    && windowed_single.len() < filter.max_batches
                {
                    windowed_single.push(windowed);
                }
            }
        }

        // Prefer verbatim multi-row batches (`rows >= 4`, then `2..=3`), then multi-row real
        // prefix windows (`windowed_quad`, then `windowed_pair`) so concurrent traffic keeps
        // `B/2 + B/2` multi-row calibration, falling back to single-row verbatim/windowed batches
        // only when no multi-row batch exists.
        let candidates: Vec<ReplayBatch> = if !quad_plus.is_empty() || !pair_or_triple.is_empty() {
            quad_plus.into_iter().chain(pair_or_triple).collect()
        } else if !windowed_quad.is_empty() || !windowed_pair.is_empty() {
            windowed_quad.into_iter().chain(windowed_pair).collect()
        } else if !single_row.is_empty() {
            single_row
        } else {
            windowed_single
        };

        let mut selected = Vec::with_capacity(filter.max_batches);
        let mut tokens_used = 0usize;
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

/// Extracts a contiguous position-0 real prefix window of at most `budget` tokens from `row`,
/// preserving causal token order, `row.kind`, and up to [`MAX_FOLLOWUP_TOKENS`] real follow-up
/// tokens. Never slices multimodal rows (whose placeholder token spans cannot be split safely).
fn window_row(row: &ReplayRow, budget: usize) -> Option<ReplayRow> {
    if budget == 0 || row.total_tokens() == 0 {
        return None;
    }
    if row.total_tokens() <= budget {
        return Some(row.clone());
    }
    if row.has_multimodal {
        return None;
    }

    let window: Vec<u32> = row
        .prefix_tokens
        .iter()
        .chain(&row.step_tokens)
        .chain(&row.followup_tokens)
        .take(budget)
        .copied()
        .collect();
    let len = window.len();
    if len == 0 {
        return None;
    }

    // Preserve up to `MAX_FOLLOWUP_TOKENS` (4) contiguous real follow-up decode tokens whenever
    // the window retains at least 2 captured tokens before them.
    let followup_len = if len >= MAX_FOLLOWUP_TOKENS + 2 {
        MAX_FOLLOWUP_TOKENS
    } else if len >= 3 {
        len - 2
    } else {
        0
    };
    let captured_end = len - followup_len;
    let (prefix_tokens, step_tokens, followup_tokens) = match row.kind {
        ReplayKind::Decode if captured_end >= 2 => (
            window[..captured_end - 1].to_vec(),
            window[captured_end - 1..captured_end].to_vec(),
            window[captured_end..].to_vec(),
        ),
        ReplayKind::Decode | ReplayKind::Prefill => (
            Vec::new(),
            window[..captured_end].to_vec(),
            window[captured_end..].to_vec(),
        ),
    };

    Some(ReplayRow {
        request_id: row.request_id,
        prefix_tokens,
        step_tokens,
        followup_tokens,
        seed: row.seed,
        kind: row.kind,
        has_multimodal: row.has_multimodal,
    })
}

/// Builds a bounded multi-row real prefix window from oversized `eligible` rows so long-context
/// workloads (e.g. 128K `c16`) stay within `max_total_tokens` while keeping up to 4 real rows for
/// `B/2 + B/2` self-calibration.
fn window_batch(seq: u64, eligible: &[&ReplayRow], max_total_tokens: usize) -> Option<ReplayBatch> {
    let sliceable: Vec<&ReplayRow> = eligible
        .iter()
        .copied()
        .filter(|row| !row.has_multimodal)
        .collect();
    if sliceable.is_empty() || max_total_tokens == 0 {
        return None;
    }
    let target_rows = sliceable
        .len()
        .min(WINDOWED_TARGET_ROWS)
        .min(max_total_tokens);
    let row_budget = (max_total_tokens / target_rows).min(MAX_WINDOWED_ROW_TOKENS);
    let rows: Vec<ReplayRow> = sliceable
        .into_iter()
        .take(target_rows)
        .filter_map(|row| window_row(row, row_budget))
        .collect();
    if rows.is_empty() {
        return None;
    }
    Some(ReplayBatch { seq, rows })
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
        assert!(
            buf.wait_for_matching(&ReplayFilter::default(), Duration::from_millis(10))
                .is_empty()
        );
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

    #[test]
    fn snapshot_windows_128k_real_batches_within_replay_tokens_and_preserves_followup() {
        let buf = ReplayBuffer::default();
        // Simulate 16 concurrent 128K decode requests (131,071 prefix + 1 decode token each).
        let decode_rows: Vec<ReplayRow> = (0..16_u64)
            .map(|id| {
                let base = (id as u32) * 1000 + 1;
                let prefix: Vec<u32> = (0..131_071_u32).map(|i| base + (i % 997)).collect();
                row(id, &prefix, &[base + 998], ReplayKind::Decode)
            })
            .collect();
        buf.record_batch(decode_rows.clone())
            .expect("16x128K batch fits in 64 MiB host ring");

        let filter = ReplayFilter {
            max_total_tokens: 8192,
            max_row_tokens: Some(131_072 + MAX_FOLLOWUP_TOKENS),
            max_batches: 4,
            exclude_multimodal: true,
        };
        let batches = buf.snapshot(&filter);
        assert_eq!(batches.len(), 1);
        let snap = &batches[0];
        assert_eq!(snap.rows.len(), 4, "preserves 4 rows for B/2 + B/2 halves");
        assert!(snap.total_tokens() <= filter.max_total_tokens);
        for (idx, snap_row) in snap.rows.iter().enumerate() {
            assert_eq!(snap_row.request_id, idx as u64);
            assert_eq!(snap_row.kind, ReplayKind::Decode);
            assert_eq!(snap_row.total_tokens(), MAX_WINDOWED_ROW_TOKENS);
            assert_eq!(snap_row.step_tokens.len(), 1);
            assert_eq!(snap_row.followup_tokens.len(), MAX_FOLLOWUP_TOKENS);
            // Reconstructed tokens must match the exact position-0 real prefix verbatim.
            let joined: Vec<u32> = snap_row
                .prefix_tokens
                .iter()
                .chain(&snap_row.step_tokens)
                .chain(&snap_row.followup_tokens)
                .copied()
                .collect();
            assert_eq!(
                joined,
                decode_rows[idx].prefix_tokens[..MAX_WINDOWED_ROW_TOKENS]
            );
        }

        // Also verify single-request 128K prefill windowing preserves Prefill kind + D=4 follow-up.
        let prefill_buf = ReplayBuffer::default();
        let prompt: Vec<u32> = (10..131_082_u32).collect();
        prefill_buf.record_request_step(row(99, &[], &prompt, ReplayKind::Prefill));
        let prefill_batches = prefill_buf.snapshot(&filter);
        assert_eq!(prefill_batches.len(), 1);
        let prow = &prefill_batches[0].rows[0];
        assert_eq!(prow.kind, ReplayKind::Prefill);
        assert!(prow.prefix_tokens.is_empty());
        assert_eq!(
            prow.step_tokens.len(),
            MAX_WINDOWED_ROW_TOKENS - MAX_FOLLOWUP_TOKENS
        );
        assert_eq!(prow.followup_tokens.len(), MAX_FOLLOWUP_TOKENS);
        let joined: Vec<u32> = prow
            .step_tokens
            .iter()
            .chain(&prow.followup_tokens)
            .copied()
            .collect();
        assert_eq!(joined, prompt[..MAX_WINDOWED_ROW_TOKENS]);
    }

    #[test]
    fn snapshot_keeps_verbatim_row_prefix_when_individual_rows_fit() {
        let buf = ReplayBuffer::default();
        // 6 real rows of 2,000 tokens each (12,000 > 8,192 total, but each row <= 8,192).
        let rows: Vec<ReplayRow> = (0..6_u64)
            .map(|id| row(id, &vec![(id as u32) + 1; 1999], &[99], ReplayKind::Decode))
            .collect();
        buf.record_batch(rows).unwrap();

        let filter = ReplayFilter {
            max_total_tokens: 8192,
            max_row_tokens: Some(131_072),
            max_batches: 4,
            exclude_multimodal: true,
        };
        let batches = buf.snapshot(&filter);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].rows.len(), 4);
        assert_eq!(batches[0].total_tokens(), 8000);
        for snap_row in &batches[0].rows {
            assert_eq!(
                snap_row.total_tokens(),
                2000,
                "kept verbatim without slicing"
            );
        }

        // Tiny `max_total_tokens` boundary (e.g. 3) still produces a valid causal window.
        let tiny = buf.snapshot(&ReplayFilter {
            max_total_tokens: 3,
            max_row_tokens: Some(131_072),
            max_batches: 1,
            exclude_multimodal: true,
        });
        assert_eq!(tiny.len(), 1);
        assert!(tiny[0].total_tokens() <= 3);
        assert!(!tiny[0].rows.is_empty());
        for r in &tiny[0].rows {
            assert!(r.prefix_tokens.len() + r.step_tokens.len() >= 1);
        }
    }

    #[test]
    fn wait_for_matching_respects_filter_instead_of_false_wakeup_on_excluded_rows() {
        let buf = std::sync::Arc::new(ReplayBuffer::default());
        // Populate with a multimodal-only batch that does not match `exclude_multimodal = true`.
        let mut mm = row(1, &[1, 2, 3], &[4], ReplayKind::Decode);
        mm.has_multimodal = true;
        buf.record_batch(vec![mm]).unwrap();

        let filter = ReplayFilter::default();
        assert!(buf.snapshot(&filter).is_empty());

        // Must genuinely wait until timeout rather than returning immediately on non-matching rows.
        let started = Instant::now();
        let timed_out = buf.wait_for_matching(&filter, Duration::from_millis(40));
        assert!(timed_out.is_empty());
        assert!(
            started.elapsed() >= Duration::from_millis(30),
            "wait_for_matching returned prematurely on non-matching buffered rows"
        );

        // Once a matching real request arrives concurrently, wake immediately and return it.
        let producer = std::sync::Arc::clone(&buf);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            producer.record_request_step(row(2, &[10, 11], &[12], ReplayKind::Decode));
        });
        let matched = buf.wait_for_matching(&filter, Duration::from_secs(2));
        handle.join().unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].rows[0].request_id, 2);
    }

    #[test]
    fn snapshot_windows_mid_length_multi_row_batches_instead_of_collapsing_to_single_row() {
        let filter = ReplayFilter {
            max_total_tokens: 8192,
            max_row_tokens: Some(131_072 + MAX_FOLLOWUP_TOKENS),
            max_batches: 4,
            exclude_multimodal: true,
        };

        // 16 concurrent mid-length decode rows (5,000 tokens each): each row fits individually
        // inside `max_total_tokens = 8,192`, so only 1 row fits verbatim (`verbatim_rows.len() ==
        // 1`), yet `eligible.len() == 16`. Snapshot must window into a 4-row real batch rather
        // than collapsing concurrent traffic to `B = 1`.
        let buf = ReplayBuffer::default();
        let decode_rows: Vec<ReplayRow> = (0..16_u64)
            .map(|id| {
                let base = (id as u32) * 100 + 1;
                let prefix: Vec<u32> = (0..4999_u32).map(|i| base + (i % 97)).collect();
                row(id, &prefix, &[base + 98], ReplayKind::Decode)
            })
            .collect();
        let multi_seq = buf.record_batch(decode_rows.clone()).unwrap();

        let batches = buf.snapshot(&filter);
        assert_eq!(batches.len(), 1);
        let snap = &batches[0];
        assert_eq!(snap.seq, multi_seq);
        assert_eq!(
            snap.rows.len(),
            WINDOWED_TARGET_ROWS,
            "mid-length concurrent batch must window to 4 rows for B/2 + B/2 calibration"
        );
        assert_eq!(
            snap.total_tokens(),
            WINDOWED_TARGET_ROWS * MAX_WINDOWED_ROW_TOKENS
        );
        for (idx, snap_row) in snap.rows.iter().enumerate() {
            assert_eq!(snap_row.request_id, idx as u64);
            assert_eq!(snap_row.kind, ReplayKind::Decode);
            assert_eq!(snap_row.total_tokens(), MAX_WINDOWED_ROW_TOKENS);
            assert_eq!(snap_row.followup_tokens.len(), MAX_FOLLOWUP_TOKENS);
            let joined: Vec<u32> = snap_row
                .prefix_tokens
                .iter()
                .chain(&snap_row.step_tokens)
                .chain(&snap_row.followup_tokens)
                .copied()
                .collect();
            assert_eq!(
                joined,
                decode_rows[idx].prefix_tokens[..MAX_WINDOWED_ROW_TOKENS]
            );
        }

        // A newer isolated 1-row tail batch (e.g. end of a wave) must not crowd out the 4-row
        // windowed batch ahead of it.
        buf.record_batch(vec![row(99, &vec![7; 4999], &[8], ReplayKind::Decode)])
            .unwrap();
        let with_tail = buf.snapshot(&filter);
        assert_eq!(with_tail.len(), 1);
        assert_eq!(with_tail[0].seq, multi_seq);
        assert_eq!(with_tail[0].rows.len(), WINDOWED_TARGET_ROWS);

        // A 2-row mid-length batch (`[5000, 5000]`) windows into a 2-row pair instead of `B = 1`.
        let pair_buf = ReplayBuffer::default();
        pair_buf
            .record_batch(vec![
                row(10, &vec![1; 4999], &[2], ReplayKind::Decode),
                row(11, &vec![3; 4999], &[4], ReplayKind::Decode),
            ])
            .unwrap();
        let pair = pair_buf.snapshot(&filter);
        assert_eq!(pair.len(), 1);
        assert_eq!(pair[0].rows.len(), 2);
        assert_eq!(pair[0].total_tokens(), MAX_WINDOWED_ROW_TOKENS * 2);

        // Genuine single-request traffic (`eligible.len() == 1`) stays verbatim without slicing.
        let single_buf = ReplayBuffer::default();
        single_buf
            .record_batch(vec![row(50, &vec![9; 4999], &[10], ReplayKind::Decode)])
            .unwrap();
        let single = single_buf.snapshot(&filter);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].rows.len(), 1);
        assert_eq!(single[0].total_tokens(), 5000);
    }
}
