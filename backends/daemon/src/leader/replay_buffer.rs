//! Pure host-RAM ring buffer recording recent real prefill and decode batches for `Sanitizer`.
//!
//! Lives exclusively in daemon control-plane host RAM and is never persisted to disk. Strictly
//! records real served traffic with zero synthetic fallback: when no matching real traffic is
//! present, [`ReplayBuffer::snapshot`] returns an empty `Vec` and
//! [`ReplayBuffer::wait_for_matching`] waits until matching real traffic arrives (or times out).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use proto::replay::{ReplayBatch, ReplayFilter, ReplayKind, ReplayRow, TARGET_CALIBRATION_ROWS};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Default host-RAM byte ceiling of the in-memory replay ring (64 MiB, exact byte accounting).
pub const DEFAULT_REPLAY_BUFFER_BYTES: usize = 64 << 20;

/// Maximum real follow-up tokens attached to a recorded row for teacher-forced `D = 4` replay.
pub const MAX_FOLLOWUP_TOKENS: usize = 4;

/// Maximum rows coalesced into one staged batch before auto-flushing into the committed ring.
const MAX_STAGED_ROWS: usize = 64;

/// Shared backing token log for a request recorded by reference in [`ReplayBuffer`].
///
/// Implementations borrow directly from the live WAL entry while the request runs (zero prompt or
/// context copies per generated token) and take ownership of the existing `Vec<u32>` buffers by
/// pointer move when the request ends, copying only the requested slice when
/// [`ReplayBuffer::snapshot`] materializes selected rows.
pub trait TokenRangeSource: Send + Sync {
    /// Total tokens currently available in the request's log (`prompt + generated`).
    fn total_len(&self) -> usize;

    /// Appends tokens in `[start..start + len]` (clamped to `total_len()`) into `out`.
    fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>);

    /// Records the exclusive maximum token index any registered [`WalRowRef`] may ever read from
    /// this source (`prefix`, `step`, and up to [`MAX_FOLLOWUP_TOKENS`] follow-ups), allowing
    /// detached backing buffers to truncate and release all tail tokens beyond that bound.
    fn note_read_end(&self, _end: usize) {}
}

/// Zero-copy reference to one prefill or decode step inside a request's WAL token log.
#[derive(Clone)]
pub struct WalRowRef {
    pub request_id: u64,
    pub source: Arc<dyn TokenRangeSource>,
    /// Number of prefix tokens (`0..prefix_len`) preceding this step.
    pub prefix_len: usize,
    /// Start offset and length of this step's tokens (`step_start..step_start + step_len`).
    pub step_start: usize,
    pub step_len: usize,
    pub seed: Option<u64>,
    pub kind: ReplayKind,
    pub has_multimodal: bool,
}

impl WalRowRef {
    /// Exclusive upper bound of token indices this row can ever read (`prefix`, `step`, and up to
    /// [`MAX_FOLLOWUP_TOKENS`] follow-up tokens).
    pub(crate) fn max_read_end(&self) -> usize {
        self.prefix_len.max(
            self.step_start
                .saturating_add(self.step_len)
                .saturating_add(MAX_FOLLOWUP_TOKENS),
        )
    }

    fn followup_len(&self) -> usize {
        let step_end = self.step_start.saturating_add(self.step_len);
        self.source
            .total_len()
            .saturating_sub(step_end)
            .min(MAX_FOLLOWUP_TOKENS)
    }

    fn total_tokens(&self) -> usize {
        self.prefix_len
            .saturating_add(self.step_len)
            .saturating_add(self.followup_len())
    }

    fn metadata_bytes() -> usize {
        std::mem::size_of::<Self>()
    }

    /// The identity of the token log this row reads, by which the ring charges a log's backing
    /// tokens once however many of its rows it holds. A live request's rows share the one log its
    /// stream opened; the logs a successor restored ([`ReplayBuffer::restore`]) are logs of their
    /// own, even for a request that goes on recording into the live log of the same id.
    fn log_key(&self) -> usize {
        Arc::as_ptr(&self.source).cast::<()>() as usize
    }

    /// Materializes a full [`ReplayRow`] on demand from the referenced WAL token range.
    fn materialize(&self) -> ReplayRow {
        self.materialize_with_followup(self.followup_len())
    }

    /// Materializes a full [`ReplayRow`] using a pre-snapshotted `followup_len` so concurrent WAL
    /// growth cannot push a materialized row past an already-checked token budget.
    fn materialize_with_followup(&self, followup_len: usize) -> ReplayRow {
        let step_end = self.step_start.saturating_add(self.step_len);

        let mut prefix_tokens = Vec::with_capacity(self.prefix_len);
        if self.prefix_len > 0 {
            self.source
                .copy_range(0, self.prefix_len, &mut prefix_tokens);
        }

        let mut step_tokens = Vec::with_capacity(self.step_len);
        if self.step_len > 0 {
            self.source
                .copy_range(self.step_start, self.step_len, &mut step_tokens);
        }

        let mut followup_tokens = Vec::with_capacity(followup_len);
        if followup_len > 0 {
            self.source
                .copy_range(step_end, followup_len, &mut followup_tokens);
        }

        ReplayRow {
            request_id: self.request_id,
            prefix_tokens,
            step_tokens,
            followup_tokens,
            seed: self.seed,
            kind: self.kind,
            has_multimodal: self.has_multimodal,
        }
    }

    /// Materializes a contiguous trailing real token window of at most `budget` tokens without
    /// copying the full context, matching `sanitizer::replay::trim_row_to_cap`: preserves
    /// `self.kind`, the captured step and real follow-up tokens (for `Decode`), and the prompt's
    /// trailing question / chat turn boundary (for `Prefill`) rather than severing long prompts
    /// mid-prefix.
    fn materialize_window(&self, budget: usize) -> Option<ReplayRow> {
        // Snapshot `followup_len` once so concurrent WAL appends cannot shift slice lengths.
        let followup_len = self.followup_len();
        let total = self
            .prefix_len
            .saturating_add(self.step_len)
            .saturating_add(followup_len);
        if budget == 0 || total == 0 {
            return None;
        }
        if total <= budget {
            return Some(self.materialize_with_followup(followup_len));
        }
        if self.has_multimodal {
            return None;
        }

        let step_end = self.step_start.saturating_add(self.step_len);
        let (prefix_tokens, step_tokens, followup_tokens) = match self.kind {
            ReplayKind::Decode => {
                let tail_non_prefix = self.step_len.saturating_add(followup_len);
                if tail_non_prefix <= budget {
                    let keep_prefix = budget - tail_non_prefix;
                    let prefix_start = self.prefix_len.saturating_sub(keep_prefix);
                    let mut prefix = Vec::with_capacity(keep_prefix);
                    if keep_prefix > 0 {
                        self.source
                            .copy_range(prefix_start, keep_prefix, &mut prefix);
                    }
                    let mut step = Vec::with_capacity(self.step_len);
                    if self.step_len > 0 {
                        self.source
                            .copy_range(self.step_start, self.step_len, &mut step);
                    }
                    let mut followup = Vec::with_capacity(followup_len);
                    if followup_len > 0 {
                        self.source
                            .copy_range(step_end, followup_len, &mut followup);
                    }
                    (prefix, step, followup)
                } else if self.step_len <= budget {
                    let keep_followup = budget - self.step_len;
                    let mut step = Vec::with_capacity(self.step_len);
                    if self.step_len > 0 {
                        self.source
                            .copy_range(self.step_start, self.step_len, &mut step);
                    }
                    let mut followup = Vec::with_capacity(keep_followup);
                    if keep_followup > 0 {
                        self.source
                            .copy_range(step_end, keep_followup, &mut followup);
                    }
                    (Vec::new(), step, followup)
                } else {
                    let step_start = step_end.saturating_sub(budget);
                    let mut step = Vec::with_capacity(budget);
                    self.source.copy_range(step_start, budget, &mut step);
                    (Vec::new(), step, Vec::new())
                }
            }
            ReplayKind::Prefill => {
                let captured_total = self.prefix_len.saturating_add(self.step_len);
                let keep_followup = followup_len.min(budget.saturating_sub(1));
                let keep_captured = (budget - keep_followup).min(captured_total);
                let keep_start = captured_total.saturating_sub(keep_captured);
                let mut step = Vec::with_capacity(keep_captured);
                if keep_start < self.prefix_len {
                    let from_prefix = self.prefix_len - keep_start;
                    self.source.copy_range(keep_start, from_prefix, &mut step);
                    if self.step_len > 0 {
                        self.source
                            .copy_range(self.step_start, self.step_len, &mut step);
                    }
                } else if keep_captured > 0 {
                    let step_off = keep_start - self.prefix_len;
                    self.source.copy_range(
                        self.step_start.saturating_add(step_off),
                        keep_captured,
                        &mut step,
                    );
                }
                let mut followup = Vec::with_capacity(keep_followup);
                if keep_followup > 0 {
                    self.source
                        .copy_range(step_end, keep_followup, &mut followup);
                }
                (Vec::new(), step, followup)
            }
        };

        Some(ReplayRow {
            request_id: self.request_id,
            prefix_tokens,
            step_tokens,
            followup_tokens,
            seed: self.seed,
            kind: self.kind,
            has_multimodal: self.has_multimodal,
        })
    }
}

/// Internal batch row representation: owned rows (for direct `record_batch`/`record_request_step`
/// callers) or zero-copy [`WalRowRef`] references into shared request logs.
enum RecordedRow {
    Owned(ReplayRow),
    Ref(WalRowRef),
}

impl RecordedRow {
    fn request_id(&self) -> u64 {
        match self {
            Self::Owned(row) => row.request_id,
            Self::Ref(row) => row.request_id,
        }
    }

    fn kind(&self) -> ReplayKind {
        match self {
            Self::Owned(row) => row.kind,
            Self::Ref(row) => row.kind,
        }
    }

    fn has_multimodal(&self) -> bool {
        match self {
            Self::Owned(row) => row.has_multimodal,
            Self::Ref(row) => row.has_multimodal,
        }
    }

    fn total_tokens(&self) -> usize {
        match self {
            Self::Owned(row) => row.total_tokens(),
            Self::Ref(row) => row.total_tokens(),
        }
    }

    fn fixed_bytes(&self) -> usize {
        match self {
            Self::Owned(row) => row.host_bytes(),
            Self::Ref(_) => WalRowRef::metadata_bytes(),
        }
    }

    fn backing_bytes(&self) -> usize {
        match self {
            Self::Owned(_) => 0,
            Self::Ref(r) => r.max_read_end().saturating_mul(std::mem::size_of::<u32>()),
        }
    }

    fn materialize(&self) -> ReplayRow {
        match self {
            Self::Owned(row) => row.clone(),
            Self::Ref(row) => row.materialize(),
        }
    }

    fn materialize_window(&self, budget: usize) -> Option<ReplayRow> {
        match self {
            Self::Owned(row) => window_row(row, budget),
            Self::Ref(row) => row.materialize_window(budget),
        }
    }

    /// Single-snapshot length signature `(kind_tag, prefix, step, followup)` matching what a
    /// replay computes.
    ///
    /// Reads `source.total_len()` at most once for `WalRowRef` so concurrent WAL token growth
    /// during an in-flight request never produces inconsistent lengths between shape counting and
    /// hashing. Two rows can share identical replay content only when their shapes match, so rows
    /// whose snapshotted shape is unique within a batch need zero backing-token reads.
    fn content_shape(&self) -> (u8, usize, usize, usize) {
        let kind_tag = match self.kind() {
            ReplayKind::Prefill => 0,
            ReplayKind::Decode => 1,
        };
        match self {
            Self::Owned(row) => (
                kind_tag,
                row.prefix_tokens.len(),
                row.step_tokens.len(),
                row.followup_tokens.len(),
            ),
            Self::Ref(r) => {
                let total = r.source.total_len();
                let prefix = r.prefix_len.min(total);
                let step_start = r.step_start.min(total);
                let step_end = step_start.saturating_add(r.step_len).min(total);
                let step = step_end - step_start;
                let followup = total.saturating_sub(step_end).min(MAX_FOLLOWUP_TOKENS);
                (kind_tag, prefix, step, followup)
            }
        }
    }

    /// Content SHA-256 of `(kind, prefix_tokens, step_tokens, followup_tokens)` using the
    /// single-snapshot lengths in `shape`, matching `sanitizer::replay::hash_row`. Streams
    /// `WalRowRef` ranges in bounded chunks using `scratch` so long-context rows never allocate a
    /// second copy of their prompt or re-read concurrently growing `source.total_len()`.
    fn content_digest(&self, shape: (u8, usize, usize, usize), scratch: &mut Vec<u32>) -> [u8; 32] {
        let (kind_tag, prefix_len, step_len, followup_len) = shape;
        let mut hasher = Sha256::new();
        hasher.update([kind_tag]);
        match self {
            Self::Owned(row) => {
                for slice in [&row.prefix_tokens, &row.step_tokens, &row.followup_tokens] {
                    hasher.update((slice.len() as u64).to_le_bytes());
                    for &token in slice {
                        hasher.update(token.to_le_bytes());
                    }
                }
            }
            Self::Ref(r) => {
                let step_end = r.step_start.saturating_add(step_len);
                hash_source_range(&mut hasher, r.source.as_ref(), 0, prefix_len, scratch);
                hash_source_range(
                    &mut hasher,
                    r.source.as_ref(),
                    r.step_start,
                    step_len,
                    scratch,
                );
                hash_source_range(
                    &mut hasher,
                    r.source.as_ref(),
                    step_end,
                    followup_len,
                    scratch,
                );
            }
        }
        hasher.finalize().into()
    }
}

fn hash_source_range(
    hasher: &mut Sha256,
    source: &dyn TokenRangeSource,
    start: usize,
    len: usize,
    scratch: &mut Vec<u32>,
) {
    const CHUNK_TOKENS: usize = 4096;
    hasher.update((len as u64).to_le_bytes());
    let mut offset = 0usize;
    while offset < len {
        let take = (len - offset).min(CHUNK_TOKENS);
        scratch.clear();
        source.copy_range(start.saturating_add(offset), take, scratch);
        if scratch.is_empty() {
            break;
        }
        for &token in scratch.iter() {
            hasher.update(token.to_le_bytes());
        }
        offset += scratch.len();
    }
}

/// Deduplicates `eligible` by replay content `(kind, prefix, step, followup)` (keeping the first
/// occurrence of each distinct content) whenever `eligible` contains at least two distinct replay
/// contents.
///
/// Heterogeneous serving traffic frequently mixes long-context user prompts with repeated
/// identical short probes (such as 1-token health checks). Keeping every duplicate copy of a short
/// probe crowds out distinct long-context requests, inflates bisection count and KV footprint, and
/// dilutes `eps_nat_mean` across the duplicate rows. Purely homogeneous traffic (`<= 1` distinct
/// content across all rows) is kept intact so uniform-prompt workloads still exercise multi-row
/// batching and `B/2 + B/2` self-calibration.
fn deduplicate_heterogeneous<'a>(eligible: &[&'a RecordedRow]) -> Vec<&'a RecordedRow> {
    if eligible.len() <= 1 {
        return eligible.to_vec();
    }
    // Snapshot every row's shape once before counting so concurrently growing WAL backing logs
    // cannot shift a row's key between pass 1 and pass 2.
    let shapes: Vec<(u8, usize, usize, usize)> =
        eligible.iter().map(|row| row.content_shape()).collect();
    let mut shape_counts: HashMap<(u8, usize, usize, usize), usize> =
        HashMap::with_capacity(shapes.len());
    for &shape in &shapes {
        *shape_counts.entry(shape).or_insert(0) += 1;
    }

    let mut seen_digests: HashSet<[u8; 32]> = HashSet::new();
    let mut scratch = Vec::new();
    let mut distinct = Vec::with_capacity(eligible.len());
    for (&row, &shape) in eligible.iter().zip(&shapes) {
        if shape_counts.get(&shape).copied().unwrap_or(0) <= 1
            || seen_digests.insert(row.content_digest(shape, &mut scratch))
        {
            distinct.push(row);
        }
    }
    if distinct.len() >= 2 {
        distinct
    } else {
        eligible.to_vec()
    }
}

struct RecordedBatch {
    seq: u64,
    rows: Vec<RecordedRow>,
    /// Fixed bytes charged directly to this batch (all `Owned` row bytes plus `WalRowRef`
    /// metadata bytes; shared backing token slices are accounted once in `RingState::backed_logs`).
    fixed_bytes: usize,
}

#[derive(Default)]
struct RingState {
    config_enabled: bool,
    temp_enabled: usize,
    next_epoch: u64,
    next_seq: u64,
    used_bytes: usize,
    batches: VecDeque<RecordedBatch>,
    /// Pending real rows coalesced per step kind so concurrent requests naturally form multi-row
    /// batches (`rows.len() >= 2`) while single-request warmup traffic still snapshots cleanly.
    staged_prefill: Vec<RecordedRow>,
    staged_decode: Vec<RecordedRow>,
    /// Recent committed batch sequences per `request_id` whose owned row still has fewer than
    /// [`MAX_FOLLOWUP_TOKENS`] real observed subsequent tokens attached. (`WalRowRef` rows read
    /// follow-up tokens directly from their shared WAL log on snapshot without per-step mutation.)
    followup_targets: HashMap<u64, Vec<u64>>,
    /// Per token log ([`WalRowRef::log_key`]): the rows of `batches` that read it and its uniquely
    /// accounted backing token bytes, so a request's prompt/generated buffer is counted once
    /// across all its decode steps rather than multiplied by step count.
    backed_logs: HashMap<usize, (usize, usize)>,
    /// The sequence numbers [`ReplayBuffer::reserve`] set apart for a predecessor's batches,
    /// which [`ReplayBuffer::restore`] takes.
    restored: std::ops::Range<u64>,
    /// Whether a predecessor's batches are reserved for and not yet restored (or given up), which
    /// [`ReplayBuffer::settle`] waits for.
    restoring: bool,
}

impl RingState {
    fn is_recording(&self) -> bool {
        self.config_enabled || self.temp_enabled > 0
    }

    fn allocate_epoch(&mut self) -> u64 {
        self.next_epoch = self.next_epoch.wrapping_add(1);
        if self.next_epoch == 0 {
            self.next_epoch = 1;
        }
        self.next_epoch
    }

    fn clear(&mut self) {
        self.batches.clear();
        self.staged_prefill.clear();
        self.staged_decode.clear();
        self.followup_targets.clear();
        self.backed_logs.clear();
        self.used_bytes = 0;
    }
}

/// RAII guard returned by [`ReplayBuffer::enable_recording_temporarily`] that restores the prior
/// recording state on drop.
pub struct RecordingGuard {
    buffer: Arc<ReplayBuffer>,
}

impl Drop for RecordingGuard {
    fn drop(&mut self) {
        let mut state = self.buffer.lock();
        state.temp_enabled = state.temp_enabled.saturating_sub(1);
        if !state.config_enabled && state.temp_enabled == 0 {
            self.buffer.recording_epoch.store(0, Ordering::Release);
            state.clear();
        }
    }
}

/// Thread-safe, pure host-RAM replay ring buffer owned by [`super::Leader`].
pub struct ReplayBuffer {
    max_host_bytes: usize,
    /// Lock-free hot-path recording gate and epoch counter:
    /// - `0`: recording disabled (sanitizer off and no active sanitizer wait) — per-token hot path
    ///   performs zero locks, zero copies, and zero allocations;
    /// - `>= 1`: recording enabled at this epoch — each live request registers its prefill/decode
    ///   [`WalRowRef`] once per epoch and skips acquiring `state` on every subsequent decode token.
    recording_epoch: AtomicU64,
    /// Number of threads currently blocked inside [`Self::wait_for_matching`]; updated while
    /// holding `state` so producers skip `Condvar::notify_all()` on the hot path when no waiter
    /// exists.
    waiters: AtomicUsize,
    state: Mutex<RingState>,
    non_empty: Condvar,
    /// Whether an update waits in [`Self::wait_for_matching`] for real traffic, which the command
    /// that submitted the update reports while it waits.
    traffic: tokio::sync::watch::Sender<TrafficWait>,
}

/// An update's wait for real traffic in [`ReplayBuffer::wait_for_matching`], as the command that
/// submitted the update reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrafficWait {
    /// No update waits.
    Idle,
    /// An update waits for a real request, at most this long.
    Waiting(Duration),
    /// The request the update waited for arrived, after this long.
    Arrived(Duration),
    /// No request arrived within the wait; the update is refused.
    TimedOut,
}

impl Default for ReplayBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_REPLAY_BUFFER_BYTES)
    }
}

impl ReplayBuffer {
    /// Creates an empty replay ring bounded strictly by `max_host_bytes` with recording enabled.
    pub fn new(max_host_bytes: usize) -> Self {
        Self::with_recording(max_host_bytes, true)
    }

    /// Creates an empty replay ring bounded by `max_host_bytes` with explicit initial `recording`
    /// state (matching `engine.sanitizer.enabled`).
    pub fn with_recording(max_host_bytes: usize, recording: bool) -> Self {
        let initial_epoch = u64::from(recording);
        let state = RingState {
            config_enabled: recording,
            next_epoch: initial_epoch,
            ..RingState::default()
        };
        Self {
            max_host_bytes,
            recording_epoch: AtomicU64::new(initial_epoch),
            waiters: AtomicUsize::new(0),
            state: Mutex::new(state),
            non_empty: Condvar::new(),
            traffic: tokio::sync::watch::Sender::new(TrafficWait::Idle),
        }
    }

    /// Lock-free recording epoch (`0` when recording is disabled, non-zero when enabled).
    #[inline]
    pub fn recording_epoch(&self) -> u64 {
        self.recording_epoch.load(Ordering::Relaxed)
    }

    /// Whether real traffic recording is currently enabled (lock-free hot-path check).
    #[inline]
    pub fn is_recording(&self) -> bool {
        self.recording_epoch() != 0
    }

    /// Enables or disables traffic recording according to the deployment's sanitizer setting.
    /// When disabled (and no [`RecordingGuard`] is held), clears any retained batches and backing
    /// log references so disabled deployments pin zero host RAM.
    pub fn set_recording(&self, enabled: bool) {
        let mut state = self.lock();
        state.config_enabled = enabled;
        let active = state.config_enabled || state.temp_enabled > 0;
        if !active {
            self.recording_epoch.store(0, Ordering::Release);
            state.clear();
        } else if self.recording_epoch.load(Ordering::Relaxed) == 0 {
            let epoch = state.allocate_epoch();
            self.recording_epoch.store(epoch, Ordering::Release);
        }
    }

    /// Temporarily ensures recording is enabled while a sanitizer update waits for real traffic,
    /// restoring the prior disabled state (and releasing retained memory) when the guard drops.
    pub fn enable_recording_temporarily(self: &Arc<Self>) -> RecordingGuard {
        let mut state = self.lock();
        state.temp_enabled += 1;
        if self.recording_epoch.load(Ordering::Relaxed) == 0 {
            let epoch = state.allocate_epoch();
            self.recording_epoch.store(epoch, Ordering::Release);
        }
        RecordingGuard {
            buffer: Arc::clone(self),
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
    /// within [`Self::max_host_bytes`]. Returns `None` if recording is disabled, `rows` is empty,
    /// or the batch exceeds the ring ceiling by itself.
    pub fn record_batch(&self, rows: Vec<ReplayRow>) -> Option<u64> {
        if !self.is_recording() || rows.is_empty() {
            return None;
        }
        let rows: Vec<RecordedRow> = rows.into_iter().map(RecordedRow::Owned).collect();
        let mut state = self.lock();
        if !state.is_recording() {
            return None;
        }
        let seq = self.push_committed(&mut state, rows)?;
        let notify = self.waiters.load(Ordering::Relaxed) > 0;
        drop(state);
        if notify {
            self.non_empty.notify_all();
        }
        Some(seq)
    }

    /// Records one real request step by owned [`ReplayRow`].
    ///
    /// Concurrent requests of the same [`ReplayKind`] coalesce into a multi-row batch until the
    /// same `request_id` advances to its next step or [`MAX_STAGED_ROWS`] is reached, at which
    /// point the staged batch commits into the ring. When a request generates subsequent decode
    /// tokens, up to [`MAX_FOLLOWUP_TOKENS`] real observed tokens are also attached to its most
    /// recently committed owned row.
    pub fn record_request_step(&self, row: ReplayRow) -> Option<u64> {
        if !self.is_recording() || row.host_bytes() > self.max_host_bytes {
            return None;
        }
        let mut state = self.lock();
        if !state.is_recording() {
            return None;
        }

        // Attach observed real follow-up tokens to the request's latest committed owned row when
        // recording a decode token.
        if row.kind == ReplayKind::Decode
            && let Some(&token) = row.step_tokens.first()
        {
            self.append_followup(&mut state, row.request_id, token);
        }

        let committed = self.stage_locked(&mut state, RecordedRow::Owned(row));
        let notify = self.waiters.load(Ordering::Relaxed) > 0;
        drop(state);
        if notify {
            self.non_empty.notify_all();
        }
        committed
    }

    /// Records one real request step as a zero-copy WAL token range reference ([`WalRowRef`]).
    ///
    /// Performs zero token copies on the hot path; follow-up tokens are read directly from the
    /// referenced WAL log when [`Self::snapshot`] materializes selected rows. Skips condvar
    /// signaling when no thread is waiting in [`Self::wait_for_matching`].
    pub fn record_request_ref(&self, row: WalRowRef) -> Option<u64> {
        if !self.is_recording() {
            return None;
        }
        let mut state = self.lock();
        if !state.is_recording() {
            return None;
        }
        let read_end = row.max_read_end();
        let row_bytes = WalRowRef::metadata_bytes()
            .saturating_add(read_end.saturating_mul(std::mem::size_of::<u32>()));
        if row_bytes > self.max_host_bytes {
            return None;
        }
        row.source.note_read_end(read_end);
        let committed = self.stage_locked(&mut state, RecordedRow::Ref(row));
        let notify = self.waiters.load(Ordering::Relaxed) > 0;
        drop(state);
        if notify {
            self.non_empty.notify_all();
        }
        committed
    }

    fn stage_locked(&self, state: &mut RingState, row: RecordedRow) -> Option<u64> {
        let kind = row.kind();
        let request_id = row.request_id();
        let new_row_bytes = row.fixed_bytes().saturating_add(row.backing_bytes());
        if new_row_bytes > self.max_host_bytes {
            return None;
        }
        let staged = match kind {
            ReplayKind::Prefill => &mut state.staged_prefill,
            ReplayKind::Decode => &mut state.staged_decode,
        };
        let staged_bytes: usize = staged
            .iter()
            .map(|r| r.fixed_bytes().saturating_add(r.backing_bytes()))
            .fold(0usize, usize::saturating_add);
        let should_flush = staged.len() >= MAX_STAGED_ROWS
            || (!staged.is_empty()
                && staged_bytes.saturating_add(new_row_bytes) > self.max_host_bytes)
            || staged
                .iter()
                .any(|existing| existing.request_id() == request_id);
        let mut committed = None;
        if should_flush {
            let flush = std::mem::take(staged);
            committed = self.push_committed(state, flush);
        }

        let staged = match kind {
            ReplayKind::Prefill => &mut state.staged_prefill,
            ReplayKind::Decode => &mut state.staged_decode,
        };
        staged.push(row);
        committed
    }

    /// Flushes any staged concurrent rows into committed ring batches.
    pub fn flush(&self) {
        let mut state = self.lock();
        let flushed = self.flush_locked(&mut state);
        let notify = flushed && self.waiters.load(Ordering::Relaxed) > 0;
        drop(state);
        if notify {
            self.non_empty.notify_all();
        }
    }

    /// Waits up to `timeout` until at least one real batch matching `filter` is available (no
    /// synthetic fallback), however few rows it holds: the first real request recorded ends the
    /// wait. Returns the matching batches, or an empty `Vec` if `timeout` elapses without matching
    /// real traffic.
    ///
    /// While it sleeps it states [`TrafficWait::Waiting`] ([`Self::traffic`]), and on return
    /// whether the traffic arrived.
    pub fn wait_for_matching(&self, filter: &ReplayFilter, timeout: Duration) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let began = Instant::now();
        let (batches, waited) = self.wait_matching(filter, timeout, began);
        if waited {
            self.traffic.send_replace(if batches.is_empty() {
                TrafficWait::TimedOut
            } else {
                TrafficWait::Arrived(began.elapsed())
            });
        }
        batches
    }

    /// The update's wait for real traffic ([`TrafficWait`]), as it changes.
    pub fn traffic(&self) -> tokio::sync::watch::Receiver<TrafficWait> {
        self.traffic.subscribe()
    }

    fn wait_matching(
        &self,
        filter: &ReplayFilter,
        timeout: Duration,
        began: Instant,
    ) -> (Vec<ReplayBatch>, bool) {
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let deadline = began + timeout;
        let mut state = self.lock();
        // Register waiter while holding `state` so producers inspecting `waiters` under `state`
        // can never miss notifying a thread that is about to sleep in `wait_timeout`.
        self.waiters.fetch_add(1, Ordering::AcqRel);
        let _waiter = WaiterGuard(&self.waiters);
        let mut bumped_epoch = false;
        let mut waited = false;
        loop {
            let batches = self.snapshot_locked(&mut state, filter, 1);
            if !batches.is_empty() {
                return (batches, waited);
            }
            // If recording is active and nothing currently matches, bump the recording epoch once
            // so already-streaming long-context requests register their live step on the very next
            // token without having to re-lock on every steady-state token.
            if !bumped_epoch && self.recording_epoch.load(Ordering::Relaxed) != 0 {
                let epoch = state.allocate_epoch();
                self.recording_epoch.store(epoch, Ordering::Release);
                bumped_epoch = true;
            }
            let now = Instant::now();
            if now >= deadline {
                return (Vec::new(), waited);
            }
            if !waited {
                waited = true;
                self.traffic.send_replace(TrafficWait::Waiting(timeout));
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
    /// Flushes any staged rows first and ranks eligible batches across four non-mixing classes
    /// (highest non-empty class wins):
    /// 1. Verbatim multi-row (`rows >= 2`, prioritizing `rows >= TARGET_CALIBRATION_ROWS` for full
    ///    `B/2 + B/2` calibration, then newest `seq`),
    /// 2. Windowed multi-row (contiguous position-0 real prefix windows derived from
    ///    `filter.max_total_tokens / filter.max_batches` across up to [`TARGET_CALIBRATION_ROWS`]
    ///    rows when multi-row traffic exceeds the verbatim token budget),
    /// 3. Verbatim single-row,
    /// 4. Windowed single-row.
    ///
    /// Returns empty when no eligible real batches exist (never synthesizes inputs).
    pub fn snapshot(&self, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let mut state = self.lock();
        self.snapshot_locked(&mut state, filter, 1)
    }

    /// The batches an update's sanitizer verifies a candidate on and calibrates its natural-noise
    /// bound with: only batches of at least [`TARGET_CALIBRATION_ROWS`] rows while the ring holds
    /// any. Otherwise the widest real batches it holds, as [`Self::snapshot`] ranks them
    /// (multi-row before single-row), unless the ring holds rows of more distinct requests than
    /// the widest of them: then the batch of those requests' newest rows (`assemble_requests`),
    /// so the bound is calibrated on the rows of every request the ring recorded rather than on
    /// the few that happened to run together. Empty only while the ring holds no batch `filter`
    /// admits.
    pub fn calibration_snapshot(&self, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let mut state = self.lock();
        let full = self.snapshot_locked(&mut state, filter, TARGET_CALIBRATION_ROWS);
        if !full.is_empty() {
            return full;
        }
        // A deployment that served fewer concurrent requests is verified on what it served, and
        // its bound is calibrated on as many real requests as the ring recorded; the verdict
        // states the rows its bound was calibrated on (`calibration_statement`).
        let served = self.snapshot_locked(&mut state, filter, 1);
        let widest = served
            .iter()
            .map(|batch| batch.rows.len())
            .max()
            .unwrap_or(0);
        match assemble_requests(&state.batches, filter) {
            Some(assembled) if assembled.rows.len() > widest => vec![assembled],
            _ => served,
        }
    }

    fn snapshot_locked(
        &self,
        state: &mut RingState,
        filter: &ReplayFilter,
        min_rows: usize,
    ) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        // A snapshot of batches of at least `min_rows` rows commits a staged list only once it
        // holds that many: concurrent requests stage their rows one by one, and committing a
        // smaller list now would split rows that are still joining into a narrower batch.
        self.flush_staged(state, min_rows);
        select_committed(&state.batches, filter, min_rows)
    }

    fn flush_locked(&self, state: &mut RingState) -> bool {
        self.flush_staged(state, 1)
    }

    /// Commits each staged list that holds at least `min_rows` rows (every non-empty one for
    /// `1`), leaving a smaller one staged for more concurrent rows to join.
    fn flush_staged(&self, state: &mut RingState, min_rows: usize) -> bool {
        let min_rows = min_rows.max(1);
        let mut any = false;
        if state.staged_prefill.len() >= min_rows {
            let rows = std::mem::take(&mut state.staged_prefill);
            any |= self.push_committed(state, rows).is_some();
        }
        if state.staged_decode.len() >= min_rows {
            let rows = std::mem::take(&mut state.staged_decode);
            any |= self.push_committed(state, rows).is_some();
        }
        any
    }

    fn push_committed(&self, state: &mut RingState, rows: Vec<RecordedRow>) -> Option<u64> {
        if rows.is_empty() {
            return None;
        }
        let fixed_bytes: usize = rows.iter().map(RecordedRow::fixed_bytes).sum();
        // Compute unique backing token bytes required for `WalRowRef` rows in this batch.
        let mut batch_ref_logs: HashMap<usize, (usize, usize)> = HashMap::new();
        for row in &rows {
            if let RecordedRow::Ref(r) = row {
                let backing_bytes = r.max_read_end().saturating_mul(std::mem::size_of::<u32>());
                let entry = batch_ref_logs.entry(r.log_key()).or_insert((0, 0));
                entry.0 += 1;
                entry.1 = entry.1.max(backing_bytes);
            }
        }
        let standalone_bytes = fixed_bytes.saturating_add(
            batch_ref_logs
                .values()
                .map(|&(_, bytes)| bytes)
                .fold(0usize, usize::saturating_add),
        );
        if standalone_bytes > self.max_host_bytes {
            return None;
        }

        // Evict oldest committed batches FIFO until the incremental byte addition fits strictly
        // inside `self.max_host_bytes`.
        loop {
            let incremental_backing: usize = batch_ref_logs
                .iter()
                .map(
                    |(log, &(_, needed_bytes))| match state.backed_logs.get(log) {
                        Some(&(_, charged)) => needed_bytes.saturating_sub(charged),
                        None => needed_bytes,
                    },
                )
                .fold(0usize, usize::saturating_add);
            let added = fixed_bytes.saturating_add(incremental_backing);
            if state.used_bytes.saturating_add(added) <= self.max_host_bytes {
                state.used_bytes = state.used_bytes.saturating_add(added);
                for (log, (count, needed_bytes)) in batch_ref_logs {
                    let entry = state.backed_logs.entry(log).or_insert((0, 0));
                    entry.0 += count;
                    entry.1 = entry.1.max(needed_bytes);
                }
                break;
            }
            let evicted = state.batches.pop_front()?;
            self.account_evicted(state, &evicted);
        }

        let seq = state.next_seq;
        state.next_seq = state.next_seq.wrapping_add(1);
        for row in &rows {
            if let RecordedRow::Owned(owned) = row {
                state
                    .followup_targets
                    .entry(owned.request_id)
                    .or_default()
                    .push(seq);
            }
        }
        state.batches.push_back(RecordedBatch {
            seq,
            rows,
            fixed_bytes,
        });
        Some(seq)
    }

    fn account_evicted(&self, state: &mut RingState, evicted: &RecordedBatch) {
        state.used_bytes = state.used_bytes.saturating_sub(evicted.fixed_bytes);
        for row in &evicted.rows {
            match row {
                RecordedRow::Owned(owned) => {
                    if let Some(seqs) = state.followup_targets.get_mut(&owned.request_id) {
                        seqs.retain(|&s| s != evicted.seq);
                        if seqs.is_empty() {
                            state.followup_targets.remove(&owned.request_id);
                        }
                    }
                }
                RecordedRow::Ref(r) => {
                    let mut drop_entry = false;
                    let mut freed_backing = 0usize;
                    if let Some((refcount, charged)) = state.backed_logs.get_mut(&r.log_key()) {
                        *refcount = refcount.saturating_sub(1);
                        if *refcount == 0 {
                            drop_entry = true;
                            freed_backing = *charged;
                        }
                    }
                    if drop_entry {
                        state.backed_logs.remove(&r.log_key());
                        state.used_bytes = state.used_bytes.saturating_sub(freed_backing);
                    }
                }
            }
        }
    }

    fn append_followup(&self, state: &mut RingState, request_id: u64, token: u32) {
        let Some(target_seqs) = state.followup_targets.get(&request_id).cloned() else {
            return;
        };
        let extra = std::mem::size_of::<u32>();
        let mut remaining = Vec::with_capacity(target_seqs.len());
        for target_seq in target_seqs {
            if let Some(batch) = state.batches.iter_mut().rev().find(|b| b.seq == target_seq)
                && let Some(RecordedRow::Owned(row)) =
                    batch.rows.iter_mut().find(|r| r.request_id() == request_id)
            {
                if row.followup_tokens.len() < MAX_FOLLOWUP_TOKENS
                    && state.used_bytes.saturating_add(extra) <= self.max_host_bytes
                {
                    row.followup_tokens.push(token);
                    batch.fixed_bytes = batch.fixed_bytes.saturating_add(extra);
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

/// The ring's committed batches as they cross a daemon succession ([`ReplayBuffer::save`],
/// [`ReplayBuffer::restore`]): every token log a row reads, once, and the batches oldest first.
///
/// The ring lives in the daemon's memory, so without it a successor would start with no real
/// batch, and the first update after a change of the daemon's image would find nothing to verify
/// with until traffic is recorded again.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct SavedReplay {
    /// Each log's tokens up to the furthest token one of its rows reads, as little-endian `u32`.
    logs: Vec<serde_bytes::ByteBuf>,
    /// The committed batches, oldest first.
    batches: Vec<Vec<SavedRow>>,
}

impl SavedReplay {
    /// The number of batches saved.
    pub fn batches(&self) -> usize {
        self.batches.len()
    }
}

/// One row of a [`SavedReplay`] batch: owned, or a range of one of its logs.
#[derive(Debug, Serialize, Deserialize)]
enum SavedRow {
    Owned(ReplayRow),
    Ref {
        /// Index into [`SavedReplay::logs`].
        log: u32,
        request_id: u64,
        prefix_len: usize,
        step_start: usize,
        step_len: usize,
        seed: Option<u64>,
        kind: ReplayKind,
        has_multimodal: bool,
    },
}

/// A token log a successor restored: the tokens its predecessor's rows read, owned by the ring.
struct SavedLog(Vec<u32>);

impl TokenRangeSource for SavedLog {
    fn total_len(&self) -> usize {
        self.0.len()
    }

    fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        let start = start.min(self.0.len());
        let end = start.saturating_add(len).min(self.0.len());
        out.extend_from_slice(&self.0[start..end]);
    }
}

impl ReplayBuffer {
    /// The committed batches (staged rows committed first) with the tokens their rows read, for
    /// a successor of this daemon ([`Self::restore`]). Empty while recording is off.
    ///
    /// The lock is held only to take the rows and their logs' handles; the tokens are copied
    /// after it is released, so recording goes on meanwhile.
    pub fn save(&self) -> SavedReplay {
        enum Taken {
            Owned(ReplayRow),
            Ref(WalRowRef, u32),
        }
        let (taken, sources) = {
            let mut state = self.lock();
            if !state.is_recording() {
                return SavedReplay::default();
            }
            self.flush_locked(&mut state);
            let mut index: HashMap<usize, u32> = HashMap::new();
            let mut sources: Vec<(Arc<dyn TokenRangeSource>, usize)> = Vec::new();
            let taken: Vec<Vec<Taken>> = state
                .batches
                .iter()
                .map(|batch| {
                    batch
                        .rows
                        .iter()
                        .map(|row| match row {
                            RecordedRow::Owned(owned) => Taken::Owned(owned.clone()),
                            RecordedRow::Ref(r) => {
                                let log = *index.entry(r.log_key()).or_insert_with(|| {
                                    sources.push((Arc::clone(&r.source), 0));
                                    u32::try_from(sources.len() - 1).unwrap_or(u32::MAX)
                                });
                                let end = &mut sources[log as usize].1;
                                *end = (*end).max(r.max_read_end());
                                Taken::Ref(r.clone(), log)
                            }
                        })
                        .collect()
                })
                .collect();
            (taken, sources)
        };

        let logs = sources
            .into_iter()
            .map(|(source, end)| {
                let mut tokens = Vec::with_capacity(end);
                source.copy_range(0, end.min(source.total_len()), &mut tokens);
                serde_bytes::ByteBuf::from(
                    tokens
                        .iter()
                        .flat_map(|token| token.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            })
            .collect();
        let batches = taken
            .into_iter()
            .map(|rows| {
                rows.into_iter()
                    .map(|row| match row {
                        Taken::Owned(owned) => SavedRow::Owned(owned),
                        Taken::Ref(r, log) => SavedRow::Ref {
                            log,
                            request_id: r.request_id,
                            prefix_len: r.prefix_len,
                            step_start: r.step_start,
                            step_len: r.step_len,
                            seed: r.seed,
                            kind: r.kind,
                            has_multimodal: r.has_multimodal,
                        },
                    })
                    .collect()
            })
            .collect();
        SavedReplay { logs, batches }
    }

    /// Sets the sequence numbers of `batches` restored batches apart, below every batch this
    /// ring records from now on: a successor calls it before it serves, and [`Self::restore`]
    /// later places the predecessor's batches older than everything recorded meanwhile.
    pub fn reserve(&self, batches: usize) {
        let mut state = self.lock();
        let first = state.next_seq;
        state.next_seq = first.wrapping_add(batches as u64);
        state.restored = first..state.next_seq;
        state.restoring = true;
    }

    /// Gives up the batches [`Self::reserve`] set apart for, when the predecessor's batches cannot
    /// be read: whoever waits in [`Self::settle`] goes on with what the ring holds.
    pub fn abandon_restore(&self) {
        let mut state = self.lock();
        state.restoring = false;
        state.restored = 0..0;
        drop(state);
        self.non_empty.notify_all();
    }

    /// Waits until the predecessor's batches a successor reserved for are restored or given up,
    /// so a snapshot an update takes right after a succession reads them. Returns at once when no
    /// restore is pending. The restore is a local decode the successor started at its boundary,
    /// and both of its ends clear the wait.
    pub fn settle(&self) {
        let state = self.lock();
        let _settled = self
            .non_empty
            .wait_while(state, |state| state.restoring)
            .unwrap_or_else(PoisonError::into_inner);
    }

    /// Places a predecessor's batches before every batch the ring holds, newest first, as many as
    /// fit within the ring's ceiling beside what it recorded since [`Self::reserve`]: the oldest
    /// are those left out, as the ring would have evicted them first. Returns how many it placed.
    /// Places none while recording is off, or when a row names a log `saved` does not hold.
    pub fn restore(&self, saved: SavedReplay) -> usize {
        let SavedReplay { logs, batches } = saved;
        let logs: Vec<Arc<dyn TokenRangeSource>> = logs
            .into_iter()
            .map(|bytes| {
                // Each token is four little-endian bytes ([`Self::save`]).
                let (words, _) = bytes.as_chunks::<4>();
                let tokens = words.iter().map(|word| u32::from_le_bytes(*word)).collect();
                Arc::new(SavedLog(tokens)) as Arc<dyn TokenRangeSource>
            })
            .collect();
        let mut rebuilt = Vec::with_capacity(batches.len());
        for rows in batches {
            let mut batch = Vec::with_capacity(rows.len());
            for row in rows {
                batch.push(match row {
                    SavedRow::Owned(owned) => RecordedRow::Owned(owned),
                    SavedRow::Ref {
                        log,
                        request_id,
                        prefix_len,
                        step_start,
                        step_len,
                        seed,
                        kind,
                        has_multimodal,
                    } => {
                        let Some(source) = logs.get(log as usize) else {
                            self.abandon_restore();
                            return 0;
                        };
                        RecordedRow::Ref(WalRowRef {
                            request_id,
                            source: Arc::clone(source),
                            prefix_len,
                            step_start,
                            step_len,
                            seed,
                            kind,
                            has_multimodal,
                        })
                    }
                });
            }
            rebuilt.push(batch);
        }

        let mut state = self.lock();
        state.restoring = false;
        if !state.is_recording() {
            drop(state);
            self.non_empty.notify_all();
            return 0;
        }
        let restored = std::mem::replace(&mut state.restored, 0..0);
        let seqs = restored.end.wrapping_sub(restored.start) as usize;
        let mut placed = 0;
        // Newest first, each one older than everything placed before it.
        for (offset, rows) in rebuilt
            .into_iter()
            .enumerate()
            .rev()
            .filter(|(offset, _)| *offset < seqs)
        {
            let fixed_bytes: usize = rows.iter().map(RecordedRow::fixed_bytes).sum();
            let mut logs: HashMap<usize, (usize, usize)> = HashMap::new();
            for row in &rows {
                if let RecordedRow::Ref(r) = row {
                    let entry = logs.entry(r.log_key()).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 = entry
                        .1
                        .max(r.max_read_end().saturating_mul(std::mem::size_of::<u32>()));
                }
            }
            let backing: usize = logs
                .iter()
                .map(|(log, &(_, needed))| match state.backed_logs.get(log) {
                    Some(&(_, charged)) => needed.saturating_sub(charged),
                    None => needed,
                })
                .fold(0usize, usize::saturating_add);
            let added = fixed_bytes.saturating_add(backing);
            if rows.is_empty() || state.used_bytes.saturating_add(added) > self.max_host_bytes {
                break;
            }
            state.used_bytes = state.used_bytes.saturating_add(added);
            for (log, (count, needed)) in logs {
                let entry = state.backed_logs.entry(log).or_insert((0, 0));
                entry.0 += count;
                entry.1 = entry.1.max(needed);
            }
            // The batch keeps its place in the predecessor's order: the reserved numbers are
            // assigned oldest first, and this one is the `offset`-th of the saved batches. Its
            // owned rows take no follow-up tokens: their requests record into this ring anew.
            state.batches.push_front(RecordedBatch {
                seq: restored.start.wrapping_add(offset as u64),
                rows,
                fixed_bytes,
            });
            placed += 1;
        }
        drop(state);
        // Wakes an update settling on the restore ([`Self::settle`]) and, when batches were
        // placed, one waiting for traffic.
        self.non_empty.notify_all();
        placed
    }
}

/// Extracts a contiguous trailing real token window of at most `budget` tokens from `row`,
/// unified with `sanitizer::replay::trim_row_to_cap`: preserves `row.kind`, exact `step_tokens`
/// and real `followup_tokens` (for `Decode`), and the prompt's trailing question / chat turn
/// boundary plus real `followup_tokens` (for `Prefill`) without severing long prompts mid-prefix
/// or converting prompt tokens into synthetic follow-ups. Never slices multimodal rows (whose
/// placeholder token spans cannot be split safely).
fn window_row(row: &ReplayRow, budget: usize) -> Option<ReplayRow> {
    let total = row.total_tokens();
    if budget == 0 || total == 0 {
        return None;
    }
    if total <= budget {
        return Some(row.clone());
    }
    if row.has_multimodal {
        return None;
    }

    let (prefix_tokens, step_tokens, followup_tokens) = match row.kind {
        ReplayKind::Decode => {
            let tail_non_prefix = row
                .step_tokens
                .len()
                .saturating_add(row.followup_tokens.len());
            if tail_non_prefix <= budget {
                let keep_prefix = budget - tail_non_prefix;
                let prefix_start = row.prefix_tokens.len().saturating_sub(keep_prefix);
                (
                    row.prefix_tokens[prefix_start..].to_vec(),
                    row.step_tokens.clone(),
                    row.followup_tokens.clone(),
                )
            } else if row.step_tokens.len() <= budget {
                let keep_followup = budget - row.step_tokens.len();
                (
                    Vec::new(),
                    row.step_tokens.clone(),
                    row.followup_tokens[..keep_followup].to_vec(),
                )
            } else {
                let step_start = row.step_tokens.len().saturating_sub(budget);
                (
                    Vec::new(),
                    row.step_tokens[step_start..].to_vec(),
                    Vec::new(),
                )
            }
        }
        ReplayKind::Prefill => {
            let captured_total = row
                .prefix_tokens
                .len()
                .saturating_add(row.step_tokens.len());
            let keep_followup = row.followup_tokens.len().min(budget.saturating_sub(1));
            let keep_captured = (budget - keep_followup).min(captured_total);
            let keep_start = captured_total.saturating_sub(keep_captured);
            let mut tail = Vec::with_capacity(keep_captured);
            if keep_start < row.prefix_tokens.len() {
                tail.extend_from_slice(&row.prefix_tokens[keep_start..]);
                tail.extend_from_slice(&row.step_tokens);
            } else if keep_captured > 0 {
                let step_start = keep_start - row.prefix_tokens.len();
                tail.extend_from_slice(&row.step_tokens[step_start..]);
            }
            (
                Vec::new(),
                tail,
                row.followup_tokens[..keep_followup].to_vec(),
            )
        }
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

/// Derives the per-row token budget when windowing `target_rows` rows inside `filter`: splits
/// `filter.max_total_tokens` across `filter.max_batches` and `target_rows` with no hardcoded
/// token constant.
fn windowed_row_budget(filter: &ReplayFilter, target_rows: usize) -> usize {
    let per_batch = (filter.max_total_tokens / filter.max_batches.max(1)).max(target_rows);
    (per_batch.min(filter.max_total_tokens) / target_rows.max(1)).max(1)
}

/// Selects the highest-priority committed batches from `batches` matching `filter` with at least
/// `min_rows` rows per batch (`1` for a general snapshot, [`TARGET_CALIBRATION_ROWS`] for the
/// batches a sanitizer calibrates on first).
fn select_committed(
    batches: &VecDeque<RecordedBatch>,
    filter: &ReplayFilter,
    min_rows: usize,
) -> Vec<ReplayBatch> {
    // Single priority pass over newest-first real batches; keep only the highest non-empty
    // class (verbatim multi-row > windowed multi-row > verbatim single-row > windowed
    // single-row), preferring full calibration rows (`>= TARGET_CALIBRATION_ROWS`) then newest.
    let mut best_class: u8 = 0;
    let mut best_candidates: Vec<(bool, ReplayBatch)> = Vec::new();
    let mut top_full_count = 0usize;
    let mut top_full_tokens = 0usize;

    for batch in batches.iter().rev() {
        let eligible: Vec<&RecordedRow> = batch
            .rows
            .iter()
            .filter(|row| {
                if filter.exclude_multimodal && row.has_multimodal() {
                    return false;
                }
                let total = row.total_tokens();
                total > 0 && filter.max_row_tokens.is_none_or(|cap| total <= cap)
            })
            .collect();
        if eligible.len() < min_rows.max(1) {
            continue;
        }

        let Some((class, candidate)) = select_candidate(batch.seq, &eligible, filter, min_rows)
        else {
            continue;
        };
        if class < best_class {
            continue;
        }
        if class > best_class {
            best_class = class;
            best_candidates.clear();
            top_full_count = 0;
            top_full_tokens = 0;
        }
        let full_calibration = candidate.rows.len() >= TARGET_CALIBRATION_ROWS;
        if class == 3 && full_calibration {
            let batch_tokens = candidate.total_tokens();
            if top_full_tokens.saturating_add(batch_tokens) <= filter.max_total_tokens {
                top_full_tokens = top_full_tokens.saturating_add(batch_tokens);
                top_full_count += 1;
            }
        }
        best_candidates.push((full_calibration, candidate));
        if best_class == 3 && top_full_count >= filter.max_batches {
            break;
        }
    }

    // Within the winning class, rank full calibration batches first (preserving newest-first
    // order within each sub-tier).
    best_candidates.sort_by_key(|(full, batch)| (!*full, std::cmp::Reverse(batch.seq)));

    let mut selected = Vec::with_capacity(filter.max_batches);
    let mut tokens_used = 0usize;
    for (_, batch) in best_candidates {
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

/// The batch of the newest row of each distinct real request among `batches` that `filter`
/// admits, newest request first, of the step kind more requests stepped in (the newest row's kind
/// when as many stepped in each), at most [`MAX_STAGED_ROWS`] rows and selected within `filter`
/// as a committed batch is ([`select_candidate`]); `None` when no kind holds two requests.
///
/// It is the calibration batch of a deployment that served no batch of
/// [`TARGET_CALIBRATION_ROWS`] concurrent requests: every row is a real step of a real request,
/// and only the composition of the rows into one batch is the calibration's, as the composition
/// of the halves it splits every batch into is. Its sequence number is that of the batch holding
/// its newest row.
fn assemble_requests(
    batches: &VecDeque<RecordedBatch>,
    filter: &ReplayFilter,
) -> Option<ReplayBatch> {
    let mut seen = HashSet::new();
    // Each kind's rows, newest request first, with the sequence number of the batch holding each.
    let mut prefill: Vec<(u64, &RecordedRow)> = Vec::new();
    let mut decode: Vec<(u64, &RecordedRow)> = Vec::new();
    let mut newest_kind = None;
    for batch in batches.iter().rev() {
        for row in batch.rows.iter().rev() {
            if filter.exclude_multimodal && row.has_multimodal() {
                continue;
            }
            let total = row.total_tokens();
            if total == 0 || filter.max_row_tokens.is_some_and(|cap| total > cap) {
                continue;
            }
            // A request's newest step stands for it; its older steps share its prefix.
            if !seen.insert(row.request_id()) {
                continue;
            }
            newest_kind.get_or_insert(row.kind());
            match row.kind() {
                ReplayKind::Prefill => prefill.push((batch.seq, row)),
                ReplayKind::Decode => decode.push((batch.seq, row)),
            }
        }
    }
    let rows = match prefill.len().cmp(&decode.len()) {
        std::cmp::Ordering::Greater => prefill,
        std::cmp::Ordering::Less => decode,
        std::cmp::Ordering::Equal => match newest_kind? {
            ReplayKind::Prefill => prefill,
            ReplayKind::Decode => decode,
        },
    };
    let &(seq, _) = rows.first()?;
    let all_rows: Vec<&RecordedRow> = rows.into_iter().map(|(_, row)| row).collect();
    // Deduplicate heterogeneous traffic before enforcing `MAX_STAGED_ROWS` so a burst of repeated
    // identical short health probes never crowds out distinct user requests recorded just before.
    let mut rows = deduplicate_heterogeneous(&all_rows);
    rows.truncate(MAX_STAGED_ROWS);
    select_candidate(seq, &rows, filter, 2).map(|(_, batch)| batch)
}

/// Builds the highest-class candidate from one batch's `eligible` rows with at least `min_rows`:
/// - class 3: verbatim multi-row (`max(2, min_rows)` or more rows fitting inside
///   `filter.max_total_tokens`),
/// - class 2: windowed multi-row (when `eligible` cannot fit that many rows verbatim),
/// - class 1: verbatim single-row (only when `min_rows <= 1`),
/// - class 0: windowed single-row (only when `min_rows <= 1`).
fn select_candidate(
    seq: u64,
    eligible: &[&RecordedRow],
    filter: &ReplayFilter,
    min_rows: usize,
) -> Option<(u8, ReplayBatch)> {
    let working = deduplicate_heterogeneous(eligible);
    // A multi-row batch exercises multi-row tiling; a single row is the fallback of a general
    // snapshot alone.
    let min_multi = min_rows.max(2);
    let mut verbatim_refs = Vec::new();
    let mut verbatim_tokens = 0usize;
    for &row in &working {
        let row_tokens = row.total_tokens();
        if verbatim_tokens.saturating_add(row_tokens) <= filter.max_total_tokens {
            verbatim_tokens = verbatim_tokens.saturating_add(row_tokens);
            verbatim_refs.push(row);
        }
    }
    if verbatim_refs.len() >= min_multi {
        return Some((
            3,
            ReplayBatch {
                seq,
                rows: verbatim_refs
                    .into_iter()
                    .map(RecordedRow::materialize)
                    .collect(),
            },
        ));
    }
    if working.len() >= min_multi
        && let Some(windowed) = window_batch(seq, &working, filter)
        && windowed.rows.len() >= min_multi
    {
        return Some((2, windowed));
    }
    if min_rows > 1 {
        return None;
    }
    if !verbatim_refs.is_empty() {
        return Some((
            1,
            ReplayBatch {
                seq,
                rows: verbatim_refs
                    .into_iter()
                    .map(RecordedRow::materialize)
                    .collect(),
            },
        ));
    }
    window_batch(seq, &working, filter).map(|windowed| (0, windowed))
}

/// Builds a bounded multi-row real prefix window from oversized `eligible` rows so long-context
/// workloads stay within `filter.max_total_tokens` while keeping up to [`TARGET_CALIBRATION_ROWS`]
/// real rows for `B/2 + B/2` self-calibration.
fn window_batch(seq: u64, eligible: &[&RecordedRow], filter: &ReplayFilter) -> Option<ReplayBatch> {
    let sliceable: Vec<&RecordedRow> = eligible
        .iter()
        .copied()
        .filter(|row| !row.has_multimodal())
        .collect();
    if sliceable.is_empty() || filter.max_total_tokens == 0 {
        return None;
    }
    let target_rows = sliceable
        .len()
        .min(TARGET_CALIBRATION_ROWS)
        .min(filter.max_total_tokens);
    let row_budget = windowed_row_budget(filter, target_rows);
    let rows: Vec<ReplayRow> = sliceable
        .into_iter()
        .take(target_rows)
        .filter_map(|row| row.materialize_window(row_budget))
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
        let expected_quad_budget = windowed_row_budget(&filter, TARGET_CALIBRATION_ROWS);
        let batches = buf.snapshot(&filter);
        assert_eq!(batches.len(), 1);
        let snap = &batches[0];
        assert_eq!(snap.rows.len(), 4, "preserves 4 rows for B/2 + B/2 halves");
        assert!(snap.total_tokens() <= filter.max_total_tokens);
        for (idx, snap_row) in snap.rows.iter().enumerate() {
            assert_eq!(snap_row.request_id, idx as u64);
            assert_eq!(snap_row.kind, ReplayKind::Decode);
            assert_eq!(snap_row.total_tokens(), expected_quad_budget);
            assert_eq!(snap_row.step_tokens, decode_rows[idx].step_tokens);
            assert_eq!(snap_row.followup_tokens, decode_rows[idx].followup_tokens);
            // Reconstructed tokens must match the exact trailing real suffix verbatim (preserving
            // the captured decode step and trailing chat/generation boundary).
            let full: Vec<u32> = decode_rows[idx]
                .prefix_tokens
                .iter()
                .chain(&decode_rows[idx].step_tokens)
                .chain(&decode_rows[idx].followup_tokens)
                .copied()
                .collect();
            let joined: Vec<u32> = snap_row
                .prefix_tokens
                .iter()
                .chain(&snap_row.step_tokens)
                .chain(&snap_row.followup_tokens)
                .copied()
                .collect();
            assert_eq!(joined, full[full.len() - expected_quad_budget..]);
        }

        // Also verify single-request 128K prefill windowing preserves Prefill kind, trailing chat
        // boundary, and real observed D=4 follow-up tokens verbatim.
        let expected_single_budget = windowed_row_budget(&filter, 1);
        let prefill_buf = ReplayBuffer::default();
        let prompt: Vec<u32> = (10..131_082_u32).collect();
        let mut prefill_row = row(99, &[], &prompt, ReplayKind::Prefill);
        prefill_row.followup_tokens = vec![200_001, 200_002, 200_003, 200_004];
        prefill_buf.record_request_step(prefill_row.clone());
        let prefill_batches = prefill_buf.snapshot(&filter);
        assert_eq!(prefill_batches.len(), 1);
        let prow = &prefill_batches[0].rows[0];
        assert_eq!(prow.kind, ReplayKind::Prefill);
        assert!(prow.prefix_tokens.is_empty());
        assert_eq!(
            prow.step_tokens.len(),
            expected_single_budget - MAX_FOLLOWUP_TOKENS
        );
        assert_eq!(prow.followup_tokens, prefill_row.followup_tokens);
        assert_eq!(
            prow.step_tokens,
            prompt[prompt.len() - (expected_single_budget - MAX_FOLLOWUP_TOKENS)..]
        );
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

        let expected_quad_budget = windowed_row_budget(&filter, TARGET_CALIBRATION_ROWS);
        let batches = buf.snapshot(&filter);
        assert_eq!(batches.len(), 1);
        let snap = &batches[0];
        assert_eq!(snap.seq, multi_seq);
        assert_eq!(
            snap.rows.len(),
            TARGET_CALIBRATION_ROWS,
            "mid-length concurrent batch must window to 4 rows for B/2 + B/2 calibration"
        );
        assert_eq!(
            snap.total_tokens(),
            TARGET_CALIBRATION_ROWS * expected_quad_budget
        );
        for (idx, snap_row) in snap.rows.iter().enumerate() {
            assert_eq!(snap_row.request_id, idx as u64);
            assert_eq!(snap_row.kind, ReplayKind::Decode);
            assert_eq!(snap_row.total_tokens(), expected_quad_budget);
            assert_eq!(snap_row.step_tokens, decode_rows[idx].step_tokens);
            assert_eq!(snap_row.followup_tokens, decode_rows[idx].followup_tokens);
            let full: Vec<u32> = decode_rows[idx]
                .prefix_tokens
                .iter()
                .chain(&decode_rows[idx].step_tokens)
                .chain(&decode_rows[idx].followup_tokens)
                .copied()
                .collect();
            let joined: Vec<u32> = snap_row
                .prefix_tokens
                .iter()
                .chain(&snap_row.step_tokens)
                .chain(&snap_row.followup_tokens)
                .copied()
                .collect();
            assert_eq!(joined, full[full.len() - expected_quad_budget..]);
        }

        // A newer isolated 1-row tail batch (e.g. end of a wave) must not crowd out the 4-row
        // windowed batch ahead of it.
        buf.record_batch(vec![row(99, &vec![7; 4999], &[8], ReplayKind::Decode)])
            .unwrap();
        let with_tail = buf.snapshot(&filter);
        assert_eq!(with_tail.len(), 1);
        assert_eq!(with_tail[0].seq, multi_seq);
        assert_eq!(with_tail[0].rows.len(), TARGET_CALIBRATION_ROWS);

        // A 2-row mid-length batch (`[5000, 5000]`) windows into a 2-row pair instead of `B = 1`.
        let expected_pair_budget = windowed_row_budget(&filter, 2);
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
        assert_eq!(pair[0].total_tokens(), expected_pair_budget * 2);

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

    #[test]
    fn disabled_recording_skips_all_records_and_releases_host_ram_until_temporary_guard() {
        let buf = Arc::new(ReplayBuffer::with_recording(
            DEFAULT_REPLAY_BUFFER_BYTES,
            false,
        ));
        assert!(!buf.is_recording());
        assert_eq!(buf.recording_epoch(), 0);

        assert!(
            buf.record_batch(vec![row(1, &[1, 2], &[3], ReplayKind::Decode)])
                .is_none()
        );
        assert!(
            buf.record_request_step(row(2, &[4, 5], &[6], ReplayKind::Decode))
                .is_none()
        );
        assert!(buf.is_empty());
        assert_eq!(buf.used_bytes(), 0);
        assert!(buf.snapshot(&ReplayFilter::default()).is_empty());

        {
            let _guard = buf.enable_recording_temporarily();
            assert!(buf.is_recording());
            assert_ne!(buf.recording_epoch(), 0);
            buf.record_request_step(row(3, &[7, 8], &[9], ReplayKind::Decode));
            let snap = buf.snapshot(&ReplayFilter::default());
            assert_eq!(snap.len(), 1);
            assert_eq!(snap[0].rows[0].request_id, 3);
            assert!(buf.used_bytes() > 0);
        }

        // Dropping the temporary guard returns to disabled mode and frees retained host RAM.
        assert!(!buf.is_recording());
        assert_eq!(buf.recording_epoch(), 0);
        assert!(buf.is_empty());
        assert_eq!(buf.used_bytes(), 0);
    }

    #[test]
    fn wal_row_ref_materializes_only_on_snapshot_and_accounts_shared_backing_once() {
        struct CountingSource {
            tokens: Vec<u32>,
            copy_calls: AtomicUsize,
            tokens_copied: AtomicUsize,
        }
        impl TokenRangeSource for CountingSource {
            fn total_len(&self) -> usize {
                self.tokens.len()
            }
            fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>) {
                self.copy_calls.fetch_add(1, Ordering::Relaxed);
                let end = start.saturating_add(len).min(self.tokens.len());
                if start < end {
                    let slice = &self.tokens[start..end];
                    self.tokens_copied.fetch_add(slice.len(), Ordering::Relaxed);
                    out.extend_from_slice(slice);
                }
            }
        }

        let prompt_len = 32_768usize;
        let gen_len = 24usize;
        let tokens: Vec<u32> = (0..(prompt_len + gen_len) as u32)
            .map(|i| i + 100)
            .collect();
        let source = Arc::new(CountingSource {
            tokens: tokens.clone(),
            copy_calls: AtomicUsize::new(0),
            tokens_copied: AtomicUsize::new(0),
        });
        let dyn_source: Arc<dyn TokenRangeSource> =
            Arc::clone(&source) as Arc<dyn TokenRangeSource>;

        let buf = ReplayBuffer::default();
        buf.record_request_ref(WalRowRef {
            request_id: 42,
            source: Arc::clone(&dyn_source),
            prefix_len: 0,
            step_start: 0,
            step_len: prompt_len,
            seed: Some(7),
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        });
        for step in 0..20usize {
            let prefix_len = prompt_len + step;
            buf.record_request_ref(WalRowRef {
                request_id: 42,
                source: Arc::clone(&dyn_source),
                prefix_len,
                step_start: prefix_len,
                step_len: 1,
                seed: Some(7),
                kind: ReplayKind::Decode,
                has_multimodal: false,
            });
        }
        buf.flush();

        // Recording 21 steps over a 32K prompt performed ZERO token copies and counted the shared
        // backing buffer ONCE rather than multiplying by step count.
        assert_eq!(source.copy_calls.load(Ordering::Relaxed), 0);
        assert_eq!(source.tokens_copied.load(Ordering::Relaxed), 0);
        let one_backing_bytes = tokens.len() * std::mem::size_of::<u32>();
        assert!(
            buf.used_bytes() < one_backing_bytes + 4096,
            "expected shared backing accounted once (~{} B), got {} B",
            one_backing_bytes,
            buf.used_bytes()
        );

        // Windowed snapshot copies ONLY the requested `max_total_tokens` trailing window, not 32K,
        // preserving the captured decode step and its real D=4 follow-up tokens verbatim.
        let windowed = buf.snapshot(&ReplayFilter {
            max_total_tokens: 128,
            max_row_tokens: Some(prompt_len + gen_len),
            max_batches: 1,
            exclude_multimodal: true,
        });
        assert_eq!(windowed.len(), 1);
        assert_eq!(windowed[0].rows[0].total_tokens(), 128);
        assert_eq!(
            windowed[0].rows[0].step_tokens,
            vec![tokens[prompt_len + 19]]
        );
        assert_eq!(
            windowed[0].rows[0].followup_tokens,
            tokens[prompt_len + 20..prompt_len + 24]
        );
        assert!(
            source.tokens_copied.load(Ordering::Relaxed) <= 21 * 128,
            "windowed snapshot must copy only window-sized slices, copied {} tokens",
            source.tokens_copied.load(Ordering::Relaxed)
        );
        let joined: Vec<u32> = windowed[0].rows[0]
            .prefix_tokens
            .iter()
            .chain(&windowed[0].rows[0].step_tokens)
            .chain(&windowed[0].rows[0].followup_tokens)
            .copied()
            .collect();
        let expected_end = prompt_len + 24;
        assert_eq!(joined, tokens[expected_end - 128..expected_end]);

        // Full verbatim snapshot materializes exact prefix, step, and D=4 real follow-up tokens.
        let verbatim = buf.snapshot(&ReplayFilter {
            max_total_tokens: 100_000,
            max_row_tokens: Some(100_000),
            max_batches: 1,
            exclude_multimodal: true,
        });
        assert_eq!(verbatim.len(), 1);
        let last_decode = &verbatim[0].rows[0];
        assert_eq!(last_decode.kind, ReplayKind::Decode);
        assert_eq!(last_decode.prefix_tokens, tokens[..prompt_len + 19]);
        assert_eq!(last_decode.step_tokens, vec![tokens[prompt_len + 19]]);
        assert_eq!(
            last_decode.followup_tokens,
            tokens[prompt_len + 20..prompt_len + 24]
        );
    }

    /// Re-checking disabled recording under the ring lock guarantees concurrent producers
    /// can never leak rows into a disabled `ReplayBuffer`.
    #[test]
    fn concurrent_disable_never_leaks_rows_after_recording_stops() {
        use std::sync::atomic::AtomicBool;

        let buf = Arc::new(ReplayBuffer::with_recording(1024 * 1024, true));
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        for worker in 0..4u64 {
            let b = Arc::clone(&buf);
            let s = Arc::clone(&stop);
            workers.push(std::thread::spawn(move || {
                let mut i = 0u64;
                while !s.load(Ordering::Relaxed) {
                    i += 1;
                    let req_id = worker * 10_000 + i;
                    let _ = b.record_batch(vec![ReplayRow {
                        request_id: req_id,
                        prefix_tokens: vec![1, 2],
                        step_tokens: vec![3],
                        followup_tokens: Vec::new(),
                        seed: None,
                        kind: ReplayKind::Decode,
                        has_multimodal: false,
                    }]);
                    let _ = b.record_request_step(ReplayRow {
                        request_id: req_id,
                        prefix_tokens: vec![1, 2],
                        step_tokens: vec![4],
                        followup_tokens: Vec::new(),
                        seed: None,
                        kind: ReplayKind::Decode,
                        has_multimodal: false,
                    });
                }
            }));
        }

        for _ in 0..50 {
            buf.set_recording(true);
            std::thread::yield_now();
            buf.set_recording(false);
            // Immediately after `set_recording(false)` returns, no late producer may push rows
            // until re-enabled.
            assert!(
                buf.is_empty() && buf.used_bytes() == 0,
                "disabled ReplayBuffer leaked rows: len={}, used_bytes={}",
                buf.len(),
                buf.used_bytes()
            );
        }

        stop.store(true, Ordering::Relaxed);
        for w in workers {
            w.join().unwrap();
        }
        buf.set_recording(false);
        assert!(buf.is_empty());
        assert_eq!(buf.used_bytes(), 0);
    }

    /// A request's token log recorded by reference, as the WAL's live logs are.
    fn log_rows(request_id: u64, tokens: &[u32], prompt: usize) -> Vec<WalRowRef> {
        let source: Arc<dyn TokenRangeSource> = Arc::new(SavedLog(tokens.to_vec()));
        let mut rows = vec![WalRowRef {
            request_id,
            source: Arc::clone(&source),
            prefix_len: 0,
            step_start: 0,
            step_len: prompt,
            seed: Some(request_id),
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        }];
        for at in prompt..tokens.len() {
            rows.push(WalRowRef {
                request_id,
                source: Arc::clone(&source),
                prefix_len: at,
                step_start: at,
                step_len: 1,
                seed: Some(request_id),
                kind: ReplayKind::Decode,
                has_multimodal: false,
            });
        }
        rows
    }

    fn every_batch() -> ReplayFilter {
        ReplayFilter {
            max_total_tokens: 1 << 20,
            max_row_tokens: None,
            max_batches: 1 << 10,
            exclude_multimodal: false,
        }
    }

    #[test]
    fn a_successor_restores_its_predecessors_batches_older_than_its_own() {
        let predecessor = ReplayBuffer::default();
        let first: Vec<u32> = (100..140).collect();
        let second: Vec<u32> = (500..530).collect();
        for row in log_rows(1, &first, 32)
            .into_iter()
            .chain(log_rows(2, &second, 24))
        {
            predecessor.record_request_ref(row);
        }
        predecessor.record_batch(vec![row(3, &[7, 8], &[9], ReplayKind::Decode)]);
        let before = predecessor.snapshot(&every_batch());
        assert!(!before.is_empty());

        // The saved form crosses the boundary encoded, as the checkpoint passes it.
        let saved = predecessor.save();
        let batches = saved.batches();
        let encoded = service::msgpack::encode(&saved).unwrap();
        let saved: SavedReplay = service::msgpack::decode(&encoded).unwrap();

        // The successor sets the numbers apart before it serves, records a batch of its own, and
        // then places the predecessor's batches.
        let successor = ReplayBuffer::default();
        successor.reserve(batches);
        successor.record_batch(vec![row(9, &[1, 2, 3], &[4], ReplayKind::Decode)]);
        assert_eq!(successor.restore(saved), batches);

        // Every batch came over, charged as the predecessor charged it, beside the successor's
        // own; and every row a snapshot took before is one a snapshot takes now, token for token.
        let own = ReplayBuffer::default();
        own.record_batch(vec![row(9, &[1, 2, 3], &[4], ReplayKind::Decode)]);
        assert_eq!(successor.len(), predecessor.len() + 1);
        assert_eq!(
            successor.used_bytes(),
            predecessor.used_bytes() + own.used_bytes()
        );
        let after: Vec<ReplayRow> = successor
            .snapshot(&every_batch())
            .into_iter()
            .flat_map(|batch| batch.rows)
            .collect();
        for row in before.iter().flat_map(|batch| &batch.rows) {
            assert!(
                after.contains(row),
                "row of request {} is missing",
                row.request_id
            );
        }
    }

    #[test]
    fn a_snapshot_after_a_succession_reads_the_predecessors_batches() {
        let predecessor = ReplayBuffer::default();
        predecessor.record_batch(vec![row(1, &[1, 2], &[3], ReplayKind::Decode)]);
        let saved = predecessor.save();

        let successor = Arc::new(ReplayBuffer::default());
        successor.reserve(saved.batches());
        let reader = Arc::clone(&successor);
        let snapshot = std::thread::spawn(move || {
            reader.settle();
            reader.snapshot(&every_batch())
        });
        std::thread::sleep(Duration::from_millis(20));
        successor.restore(saved);
        assert_eq!(snapshot.join().unwrap().len(), 1);

        // A restore given up releases the wait as well, with what the ring holds.
        let other = Arc::new(ReplayBuffer::default());
        other.reserve(1);
        let reader = Arc::clone(&other);
        let snapshot = std::thread::spawn(move || {
            reader.settle();
            reader.snapshot(&every_batch())
        });
        other.abandon_restore();
        assert!(snapshot.join().unwrap().is_empty());
    }

    #[test]
    fn a_restore_leaves_out_the_oldest_batches_that_do_not_fit() {
        let predecessor = ReplayBuffer::default();
        for request in 0..4u64 {
            predecessor.record_batch(vec![row(request, &[1; 64], &[2], ReplayKind::Decode)]);
        }
        let one = predecessor.used_bytes() / 4;
        let saved = predecessor.save();
        assert_eq!(saved.batches(), 4);

        // Room for the successor's own batch and two of the predecessor's.
        let successor = ReplayBuffer::new(3 * one);
        successor.reserve(saved.batches());
        successor.record_batch(vec![row(9, &[1; 64], &[2], ReplayKind::Decode)]);
        assert_eq!(successor.restore(saved), 2);

        let mut kept: Vec<u64> = successor
            .snapshot(&every_batch())
            .iter()
            .flat_map(|batch| batch.rows.iter().map(|row| row.request_id))
            .collect();
        kept.sort_unstable();
        assert_eq!(kept, vec![2, 3, 9]);
        assert!(successor.used_bytes() <= successor.max_host_bytes());
    }

    #[test]
    fn a_wait_for_traffic_states_that_it_waits_and_how_it_ended() {
        let buf = Arc::new(ReplayBuffer::default());
        let mut traffic = buf.traffic();

        assert!(
            buf.wait_for_matching(&every_batch(), Duration::from_millis(20))
                .is_empty()
        );
        assert_eq!(*traffic.borrow_and_update(), TrafficWait::TimedOut);

        let recorder = Arc::clone(&buf);
        let waiting = std::thread::spawn(move || {
            recorder.wait_for_matching(&every_batch(), Duration::from_secs(30))
        });
        let mut states = Vec::new();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            traffic.changed().await.unwrap();
            states.push(*traffic.borrow_and_update());
        });
        buf.record_batch(vec![row(1, &[1, 2], &[3], ReplayKind::Decode)]);
        assert_eq!(waiting.join().unwrap().len(), 1);
        states.push(*traffic.borrow_and_update());

        assert_eq!(states[0], TrafficWait::Waiting(Duration::from_secs(30)));
        assert!(matches!(states[1], TrafficWait::Arrived(_)));

        // A batch already recorded is taken without a wait, which states nothing.
        assert_eq!(
            buf.wait_for_matching(&every_batch(), Duration::from_secs(30))
                .len(),
            1
        );
        assert!(!traffic.has_changed().unwrap());
    }

    /// A batch of `rows` concurrent decode requests numbered from `first`.
    fn concurrent(first: u64, rows: usize) -> Vec<ReplayRow> {
        (first..first + rows as u64)
            .map(|request| row(request, &[1, 2, 3], &[4], ReplayKind::Decode))
            .collect()
    }

    #[test]
    fn a_calibration_snapshot_takes_only_batches_of_enough_rows_while_the_ring_holds_one() {
        let buf = ReplayBuffer::default();
        let full_seq = buf
            .record_batch(concurrent(10, TARGET_CALIBRATION_ROWS))
            .unwrap();
        // Narrower batches recorded after it are newer, and still left out.
        buf.record_batch(concurrent(20, 2));
        buf.record_batch(concurrent(30, 1));

        let batches = buf.calibration_snapshot(&ReplayFilter::default());
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].seq, full_seq);
        assert_eq!(batches[0].rows.len(), TARGET_CALIBRATION_ROWS);
    }

    #[test]
    fn a_calibration_snapshot_without_a_full_batch_takes_the_widest_batches_served() {
        // Three concurrent requests, one of which stepped again alone: no other request ran, so
        // the three-row batch is the widest the ring can give.
        let few = ReplayBuffer::default();
        let three_seq = few.record_batch(concurrent(10, 3)).unwrap();
        few.record_batch(vec![row(10, &[1, 2, 3, 4], &[5], ReplayKind::Decode)]);
        let batches = few.calibration_snapshot(&ReplayFilter::default());
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].seq, three_seq);
        assert_eq!(batches[0].rows.len(), 3);

        // One request in all, over several steps: its single rows.
        let single = ReplayBuffer::default();
        single.record_batch(vec![row(1, &[1, 2, 3], &[4], ReplayKind::Decode)]);
        single.record_batch(vec![row(1, &[1, 2, 3, 4], &[5], ReplayKind::Decode)]);
        let batches = single.calibration_snapshot(&ReplayFilter::default());
        assert!(!batches.is_empty());
        assert!(batches.iter().all(|batch| batch.rows.len() == 1));

        // Rows still staged by concurrent requests that have not reached their next step are
        // taken together as one batch.
        let staged = ReplayBuffer::default();
        staged.record_request_step(row(1, &[1, 2, 3], &[4], ReplayKind::Decode));
        staged.record_request_step(row(2, &[5, 6, 7], &[8], ReplayKind::Decode));
        let batches = staged.calibration_snapshot(&ReplayFilter::default());
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].rows.len(), 2);

        // A ring that recorded nothing hands out nothing.
        assert!(
            ReplayBuffer::default()
                .calibration_snapshot(&ReplayFilter::default())
                .is_empty()
        );
    }

    #[test]
    fn a_calibration_snapshot_calibrates_on_every_request_the_ring_recorded() {
        // Requests served one at a time, each over two decode steps, beside one prefill row.
        let buf = ReplayBuffer::default();
        buf.record_batch(vec![row(90, &[], &[1, 2, 3], ReplayKind::Prefill)]);
        for request in 1..=5_u64 {
            buf.record_batch(vec![row(request, &[1, 2, 3], &[4], ReplayKind::Decode)]);
            buf.record_batch(vec![row(request, &[1, 2, 3, 4], &[5], ReplayKind::Decode)]);
        }

        let batches = buf.calibration_snapshot(&ReplayFilter::default());
        assert_eq!(batches.len(), 1);
        let assembled = &batches[0];
        // Each decode request once, newest first, with its newest step.
        let ids: Vec<u64> = assembled.rows.iter().map(|row| row.request_id).collect();
        assert_eq!(ids, vec![5, 4, 3, 2, 1]);
        assert!(
            assembled
                .rows
                .iter()
                .all(|row| row.kind == ReplayKind::Decode && row.prefix_tokens == [1, 2, 3, 4])
        );
        assert!(assembled.rows.len() >= TARGET_CALIBRATION_ROWS);
    }

    #[test]
    fn the_first_request_recorded_during_a_wait_ends_it() {
        let buf = Arc::new(ReplayBuffer::default());
        let mut traffic = buf.traffic();
        let waiter = Arc::clone(&buf);
        let waiting = std::thread::spawn(move || {
            waiter.wait_for_matching(&ReplayFilter::default(), Duration::from_secs(30))
        });
        // Wait until the waiter states that it waits, so the row is recorded during the wait.
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(traffic.changed())
            .unwrap();
        buf.record_request_step(row(7, &[1, 2, 3], &[4], ReplayKind::Prefill));

        let batches = waiting.join().unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].rows.len(), 1);
        assert_eq!(batches[0].rows[0].request_id, 7);
    }

    #[test]
    fn heterogeneous_batch_deduplicates_repeated_probes_and_windows_distinct_long_requests() {
        // Reproduce a live heterogeneous batch: 16 distinct ~5K-token user requests plus 47
        // identical 1-token health probes (`[50572]`). Without heterogeneous deduplication, greedy
        // verbatim selection packs 1 long request + 47 identical probes into a 48-row batch and
        // never windows the other 15 distinct long requests.
        let buf = ReplayBuffer::default();
        let mut rows = Vec::new();
        for id in 1..=16_u64 {
            let prefix: Vec<u32> = (0..5000_u32).map(|k| (id as u32) * 10_000 + k).collect();
            rows.push(row(id, &prefix, &[99_000 + id as u32], ReplayKind::Prefill));
        }
        for probe in 0..47_u64 {
            rows.push(row(100 + probe, &[], &[50_572], ReplayKind::Prefill));
        }
        buf.record_batch(rows)
            .expect("heterogeneous batch fits in 64 MiB ring");

        let filter = ReplayFilter {
            max_total_tokens: 8192,
            max_row_tokens: Some(131_072),
            max_batches: 4,
            exclude_multimodal: true,
        };
        let batches = buf.calibration_snapshot(&filter);
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0].rows.len(),
            TARGET_CALIBRATION_ROWS,
            "calibration snapshot must window TARGET_CALIBRATION_ROWS distinct long requests rather \
             than flooding with 47 identical 1-token probes"
        );
        let ids: Vec<u64> = batches[0].rows.iter().map(|r| r.request_id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4]);
        assert!(batches[0].total_tokens() <= filter.max_total_tokens);
    }

    #[test]
    fn cold_start_batch_with_two_real_requests_and_repeated_probes_collapses_duplicates() {
        // Reproduce cold-start `seq = 0`: 1x 5437-token prompt, 1x 19-token prompt, and 47x
        // identical 1-token `[50572]` health probes. Deduplication collapses the 47 duplicate
        // probes to 1, leaving 3 distinct rows (never 49 rows).
        let buf = ReplayBuffer::default();
        let long_prefix: Vec<u32> = (1..=5436_u32).collect();
        let short_prefix: Vec<u32> = (1..=18_u32).collect();
        let mut rows = vec![
            row(1, &long_prefix, &[5437], ReplayKind::Prefill),
            row(2, &short_prefix, &[19], ReplayKind::Prefill),
        ];
        for probe in 0..47_u64 {
            rows.push(row(100 + probe, &[], &[50_572], ReplayKind::Prefill));
        }
        buf.record_batch(rows).expect("cold-start batch fits");

        let filter = ReplayFilter {
            max_total_tokens: 8192,
            max_row_tokens: Some(131_072),
            max_batches: 4,
            exclude_multimodal: true,
        };
        let batches = buf.calibration_snapshot(&filter);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].rows.len(), 3);
        let probe_rows = batches[0]
            .rows
            .iter()
            .filter(|r| r.prefix_tokens.is_empty() && r.step_tokens == [50_572])
            .count();
        assert_eq!(probe_rows, 1);
    }

    #[test]
    fn deduplicate_heterogeneous_handles_concurrently_growing_wal_sources() {
        // Reproduces live in-flight WAL token growth between shape counting and deduplication:
        // `total_len()` advances on every call (as a streaming request generates follow-up tokens).
        // Single-snapshot shape capture must never panic with "no entry found for key".
        struct GrowingSource {
            tokens: Vec<u32>,
            visible: AtomicUsize,
        }
        impl TokenRangeSource for GrowingSource {
            fn total_len(&self) -> usize {
                let prev = self.visible.fetch_add(1, Ordering::Relaxed);
                prev.min(self.tokens.len())
            }
            fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>) {
                let end = start.saturating_add(len).min(self.tokens.len());
                let start = start.min(end);
                out.extend_from_slice(&self.tokens[start..end]);
            }
        }

        let buf = ReplayBuffer::default();
        for id in 1..=4_u64 {
            let source = Arc::new(GrowingSource {
                tokens: (0..20_u32).map(|k| (id as u32) * 100 + k).collect(),
                visible: AtomicUsize::new(10),
            });
            buf.record_request_ref(WalRowRef {
                request_id: id,
                source,
                prefix_len: 9,
                step_start: 9,
                step_len: 1,
                seed: Some(id),
                kind: ReplayKind::Decode,
                has_multimodal: false,
            });
        }
        for probe in 0..8_u64 {
            let source = Arc::new(GrowingSource {
                tokens: vec![50_572, 1, 2, 3, 4],
                visible: AtomicUsize::new(1),
            });
            buf.record_request_ref(WalRowRef {
                request_id: 100 + probe,
                source,
                prefix_len: 0,
                step_start: 0,
                step_len: 1,
                seed: Some(probe),
                kind: ReplayKind::Decode,
                has_multimodal: false,
            });
        }
        buf.flush();

        let batches = buf.calibration_snapshot(&ReplayFilter::default());
        assert_eq!(batches.len(), 1);
        assert!(batches[0].rows.len() >= TARGET_CALIBRATION_ROWS);
        assert!(
            batches[0].rows.len() <= 5,
            "duplicate growing probes must collapse rather than panic or flood: got {} rows",
            batches[0].rows.len()
        );
    }

    #[test]
    fn wal_row_ref_and_owned_window_agree_on_trailing_chat_boundary_and_followups() {
        struct SliceSource(Vec<u32>);
        impl TokenRangeSource for SliceSource {
            fn total_len(&self) -> usize {
                self.0.len()
            }
            fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>) {
                let end = start.saturating_add(len).min(self.0.len());
                let start = start.min(end);
                out.extend_from_slice(&self.0[start..end]);
            }
        }

        // Long chat prompt with shared leading system prefix (0..1000) and distinct trailing
        // question + `<|im_end|><|im_start|>assistant` boundary (1000..1024), followed by 4 real
        // generated tokens (9000..9004).
        let mut prefill_log: Vec<u32> = (0..1024_u32).collect();
        prefill_log.extend_from_slice(&[9000, 9001, 9002, 9003]);
        let prefill_ref = WalRowRef {
            request_id: 7,
            source: Arc::new(SliceSource(prefill_log.clone())),
            prefix_len: 0,
            step_start: 0,
            step_len: 1024,
            seed: Some(42),
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        };
        let prefill_owned = prefill_ref.materialize();
        for budget in [128, 64, 5, 3, 1] {
            let from_ref = prefill_ref.materialize_window(budget).unwrap();
            let from_owned = window_row(&prefill_owned, budget).unwrap();
            assert_eq!(
                from_ref, from_owned,
                "Prefill WAL and owned tail window must match for budget={budget}"
            );
            assert_eq!(from_ref.total_tokens(), budget);
            assert!(from_ref.prefix_tokens.is_empty());
            let expected_followup = MAX_FOLLOWUP_TOKENS.min(budget - 1);
            let expected_step = budget - expected_followup;
            assert_eq!(
                from_ref.followup_tokens,
                &prefill_log[1024..1024 + expected_followup]
            );
            assert_eq!(
                from_ref.step_tokens,
                &prefill_log[1024 - expected_step..1024],
                "tail window must preserve the prompt's trailing boundary for budget={budget}"
            );
        }

        // Long decode row with 1023 prefix tokens, 1 captured decode token (7777), and 3 real
        // follow-up tokens (8001..8004).
        let mut decode_log: Vec<u32> = (100..1123_u32).collect();
        decode_log.push(7777);
        decode_log.extend_from_slice(&[8001, 8002, 8003]);
        let decode_ref = WalRowRef {
            request_id: 8,
            source: Arc::new(SliceSource(decode_log.clone())),
            prefix_len: 1023,
            step_start: 1023,
            step_len: 1,
            seed: Some(99),
            kind: ReplayKind::Decode,
            has_multimodal: false,
        };
        let decode_owned = decode_ref.materialize();
        for budget in [128, 10, 4, 2, 1] {
            let from_ref = decode_ref.materialize_window(budget).unwrap();
            let from_owned = window_row(&decode_owned, budget).unwrap();
            assert_eq!(
                from_ref, from_owned,
                "Decode WAL and owned tail window must match for budget={budget}"
            );
            assert_eq!(from_ref.total_tokens(), budget);
            assert_eq!(from_ref.step_tokens, vec![7777]);
            if budget >= 4 {
                let keep_prefix = budget - 4;
                assert_eq!(
                    from_ref.prefix_tokens,
                    &decode_log[1023 - keep_prefix..1023]
                );
                assert_eq!(from_ref.followup_tokens, vec![8001, 8002, 8003]);
            } else {
                assert!(from_ref.prefix_tokens.is_empty());
                assert_eq!(
                    from_ref.followup_tokens,
                    &decode_log[1024..1024 + budget - 1]
                );
            }
        }
    }
}
