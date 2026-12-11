//! Pure host-RAM ring buffer recording recent real prefill and decode batches for `Sanitizer`.
//!
//! Lives exclusively in daemon control-plane host RAM and is never persisted to disk. Strictly
//! records real served traffic with zero synthetic fallback: when no matching real traffic is
//! present, [`ReplayBuffer::snapshot`] returns an empty `Vec` and
//! [`ReplayBuffer::wait_for_matching`] waits until matching real traffic arrives (or times out).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use proto::replay::{ReplayBatch, ReplayFilter, ReplayKind, ReplayRow};
use tokio::sync::Notify;

/// Default host-RAM byte ceiling of the in-memory replay ring (64 MiB, exact byte accounting).
pub const DEFAULT_REPLAY_BUFFER_BYTES: usize = 64 << 20;

/// Maximum real follow-up tokens attached to a recorded row for teacher-forced `D = 4` replay.
pub const MAX_FOLLOWUP_TOKENS: usize = 4;

/// Maximum rows coalesced into one staged batch before auto-flushing into the committed ring.
const MAX_STAGED_ROWS: usize = 64;

/// Two matched halves (`B/2 + B/2`) used by sanitizer self-calibration, with at least two rows per
/// half so both halves exercise multi-row tiling when concurrent traffic is available.
const CALIBRATION_HALVES: usize = 2;
const MIN_ROWS_PER_HALF: usize = 2;
const TARGET_CALIBRATION_ROWS: usize = CALIBRATION_HALVES * MIN_ROWS_PER_HALF;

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

    /// Materializes a full [`ReplayRow`] on demand from the referenced WAL token range.
    fn materialize(&self) -> ReplayRow {
        let step_end = self.step_start.saturating_add(self.step_len);
        let followup_len = self.followup_len();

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

    /// Materializes only a contiguous position-0 prefix window of at most `budget` tokens without
    /// copying the full context.
    fn materialize_window(&self, budget: usize) -> Option<ReplayRow> {
        let total = self.total_tokens();
        if budget == 0 || total == 0 {
            return None;
        }
        if total <= budget {
            return Some(self.materialize());
        }
        if self.has_multimodal {
            return None;
        }

        // Copy only `budget` contiguous tokens from position 0 rather than the full context.
        let mut window = Vec::with_capacity(budget);
        self.source.copy_range(0, budget, &mut window);
        split_window_row(
            self.request_id,
            self.seed,
            self.kind,
            self.has_multimodal,
            window,
        )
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
    /// Per-request reference count and uniquely accounted backing token bytes for `WalRowRef` rows
    /// currently live in `batches`, so a single request's prompt/generated buffer is counted once
    /// across all its decode steps rather than multiplied by step count.
    backed_logs: HashMap<u64, (usize, usize)>,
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
    async_notify: Notify,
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
            async_notify: Notify::new(),
        }
    }

    /// Returns an async future that resolves whenever new real traffic is recorded into the ring
    /// (zero polling for steady-state async `GoldenRef` pre-publishing).
    pub fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.async_notify.notified()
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
        self.async_notify.notify_waiters();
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
        self.async_notify.notify_waiters();
        committed
    }

    /// Records one real request step as a zero-copy WAL token range reference ([`WalRowRef`]).
    ///
    /// Performs zero token copies on the hot path; follow-up tokens are read directly from the
    /// referenced WAL log when [`Self::snapshot`] materializes selected rows. Skips condvar
    /// signaling when no thread is waiting in [`Self::wait_for_matching`], while waking any async
    /// [`Self::notified`] listener (such as steady-state `GoldenRef` pre-publishing).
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
        self.async_notify.notify_waiters();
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
        if flushed {
            self.async_notify.notify_waiters();
        }
    }

    /// Waits up to `timeout` until at least one real batch matching `filter` is available (no
    /// synthetic fallback). Returns the matching batches, or an empty `Vec` if `timeout` elapses
    /// without matching real traffic.
    pub fn wait_for_matching(&self, filter: &ReplayFilter, timeout: Duration) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        // Register waiter while holding `state` so producers inspecting `waiters` under `state`
        // can never miss notifying a thread that is about to sleep in `wait_timeout`.
        self.waiters.fetch_add(1, Ordering::AcqRel);
        let _waiter = WaiterGuard(&self.waiters);
        let mut bumped_epoch = false;
        loop {
            let batches = self.snapshot_locked(&mut state, filter);
            if !batches.is_empty() {
                return batches;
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
        self.snapshot_locked(&mut state, filter)
    }

    /// Non-flushing snapshot for steady-state background `GoldenRef` pre-publishing: inspects only
    /// already-committed ring batches and returns only full calibration batches
    /// (`rows >= TARGET_CALIBRATION_ROWS`) so speculative pre-publishing never prematurely flushes
    /// coalescing staged rows and never pins an epoch onto a degraded `B == 1` (`halves == 1`)
    /// baseline while concurrent traffic is arriving.
    pub fn snapshot_calibrated(&self, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        let state = self.lock();
        select_committed(&state.batches, filter, TARGET_CALIBRATION_ROWS)
    }

    fn snapshot_locked(&self, state: &mut RingState, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        if filter.max_batches == 0 || filter.max_total_tokens == 0 {
            return Vec::new();
        }
        self.flush_locked(state);
        select_committed(&state.batches, filter, 1)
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

    fn push_committed(&self, state: &mut RingState, rows: Vec<RecordedRow>) -> Option<u64> {
        if rows.is_empty() {
            return None;
        }
        let fixed_bytes: usize = rows.iter().map(RecordedRow::fixed_bytes).sum();
        // Compute unique backing token bytes required for `WalRowRef` rows in this batch.
        let mut batch_ref_logs: HashMap<u64, (usize, usize)> = HashMap::new();
        for row in &rows {
            if let RecordedRow::Ref(r) = row {
                let backing_bytes = r.max_read_end().saturating_mul(std::mem::size_of::<u32>());
                let entry = batch_ref_logs.entry(r.request_id).or_insert((0, 0));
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
                    |(req_id, &(_, needed_bytes))| match state.backed_logs.get(req_id) {
                        Some(&(_, charged)) => needed_bytes.saturating_sub(charged),
                        None => needed_bytes,
                    },
                )
                .fold(0usize, usize::saturating_add);
            let added = fixed_bytes.saturating_add(incremental_backing);
            if state.used_bytes.saturating_add(added) <= self.max_host_bytes {
                state.used_bytes = state.used_bytes.saturating_add(added);
                for (req_id, (count, needed_bytes)) in batch_ref_logs {
                    let entry = state.backed_logs.entry(req_id).or_insert((0, 0));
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
                    if let Some((refcount, charged)) = state.backed_logs.get_mut(&r.request_id) {
                        *refcount = refcount.saturating_sub(1);
                        if *refcount == 0 {
                            drop_entry = true;
                            freed_backing = *charged;
                        }
                    }
                    if drop_entry {
                        state.backed_logs.remove(&r.request_id);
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

/// Splits a contiguous position-0 prefix `window` into `(prefix, step, followup)` while preserving
/// up to [`MAX_FOLLOWUP_TOKENS`] contiguous real follow-up decode tokens whenever at least two
/// captured tokens precede them.
fn split_window_row(
    request_id: u64,
    seed: Option<u64>,
    kind: ReplayKind,
    has_multimodal: bool,
    window: Vec<u32>,
) -> Option<ReplayRow> {
    let len = window.len();
    if len == 0 {
        return None;
    }

    let followup_len = if len >= MAX_FOLLOWUP_TOKENS + 2 {
        MAX_FOLLOWUP_TOKENS
    } else if len >= 3 {
        len - 2
    } else {
        0
    };
    let captured_end = len - followup_len;
    let (prefix_tokens, step_tokens, followup_tokens) = match kind {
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
        request_id,
        prefix_tokens,
        step_tokens,
        followup_tokens,
        seed,
        kind,
        has_multimodal,
    })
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
    split_window_row(
        row.request_id,
        row.seed,
        row.kind,
        row.has_multimodal,
        window,
    )
}

/// Derives the per-row token budget when windowing `target_rows` rows inside `filter`: splits
/// `filter.max_total_tokens` across `filter.max_batches` and `target_rows` with no hardcoded
/// token constant.
fn windowed_row_budget(filter: &ReplayFilter, target_rows: usize) -> usize {
    let per_batch = (filter.max_total_tokens / filter.max_batches.max(1)).max(target_rows);
    (per_batch.min(filter.max_total_tokens) / target_rows.max(1)).max(1)
}

/// Selects the highest-priority committed batches from `batches` matching `filter` with at least
/// `min_rows` rows per batch (`1` for on-demand snapshots, [`TARGET_CALIBRATION_ROWS`] for
/// non-flushing background pre-publishing).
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
        if eligible.len() < min_rows {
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

/// Builds the highest-class candidate from one batch's `eligible` rows with at least `min_rows`:
/// - class 3: verbatim multi-row (`>= max(2, min_rows)` rows fitting inside `filter.max_total_tokens`),
/// - class 2: windowed multi-row (when `eligible` cannot fit `>= max(2, min_rows)` verbatim),
/// - class 1: verbatim single-row (only when `min_rows <= 1`),
/// - class 0: windowed single-row (only when `min_rows <= 1`).
fn select_candidate(
    seq: u64,
    eligible: &[&RecordedRow],
    filter: &ReplayFilter,
    min_rows: usize,
) -> Option<(u8, ReplayBatch)> {
    let min_multi = min_rows.max(2);
    let mut verbatim_refs = Vec::new();
    let mut verbatim_tokens = 0usize;
    for &row in eligible {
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
    if eligible.len() >= min_multi
        && let Some(windowed) = window_batch(seq, eligible, filter)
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
    window_batch(seq, eligible, filter).map(|windowed| (0, windowed))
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
                decode_rows[idx].prefix_tokens[..expected_quad_budget]
            );
        }

        // Also verify single-request 128K prefill windowing preserves Prefill kind + D=4 follow-up.
        let expected_single_budget = windowed_row_budget(&filter, 1);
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
            expected_single_budget - MAX_FOLLOWUP_TOKENS
        );
        assert_eq!(prow.followup_tokens.len(), MAX_FOLLOWUP_TOKENS);
        let joined: Vec<u32> = prow
            .step_tokens
            .iter()
            .chain(&prow.followup_tokens)
            .copied()
            .collect();
        assert_eq!(joined, prompt[..expected_single_budget]);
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
                decode_rows[idx].prefix_tokens[..expected_quad_budget]
            );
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

    #[tokio::test]
    async fn notified_wakes_immediately_on_record_batch_and_record_request_step() {
        struct SliceSource(Vec<u32>);
        impl TokenRangeSource for SliceSource {
            fn total_len(&self) -> usize {
                self.0.len()
            }
            fn copy_range(&self, start: usize, len: usize, out: &mut Vec<u32>) {
                let end = start.saturating_add(len).min(self.0.len());
                if start < end {
                    out.extend_from_slice(&self.0[start..end]);
                }
            }
        }

        let buf = Arc::new(ReplayBuffer::default());
        let woken = buf.notified();
        tokio::pin!(woken);
        woken.as_mut().enable();

        let writer = Arc::clone(&buf);
        let producer = tokio::spawn(async move {
            writer
                .record_batch(vec![row(1, &[10, 20], &[30], ReplayKind::Decode)])
                .expect("batch recorded");
        });
        tokio::time::timeout(Duration::from_millis(200), woken)
            .await
            .expect("notified must wake immediately on record_batch");
        producer.await.unwrap();

        let woken_step = buf.notified();
        tokio::pin!(woken_step);
        woken_step.as_mut().enable();
        buf.record_request_step(row(2, &[11, 22], &[33], ReplayKind::Prefill));
        tokio::time::timeout(Duration::from_millis(200), woken_step)
            .await
            .expect("notified must wake immediately on record_request_step");

        let woken_ref = buf.notified();
        tokio::pin!(woken_ref);
        woken_ref.as_mut().enable();
        buf.record_request_ref(WalRowRef {
            request_id: 3,
            source: Arc::new(SliceSource(vec![100, 101, 102])),
            prefix_len: 0,
            step_start: 0,
            step_len: 3,
            seed: None,
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        });
        tokio::time::timeout(Duration::from_millis(200), woken_ref)
            .await
            .expect("notified must wake immediately on record_request_ref");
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

        // Windowed snapshot copies ONLY the requested `max_total_tokens` prefix window, not 32K.
        let windowed = buf.snapshot(&ReplayFilter {
            max_total_tokens: 128,
            max_row_tokens: Some(prompt_len + gen_len),
            max_batches: 1,
            exclude_multimodal: true,
        });
        assert_eq!(windowed.len(), 1);
        assert_eq!(windowed[0].rows[0].total_tokens(), 128);
        assert_eq!(
            windowed[0].rows[0].followup_tokens.len(),
            MAX_FOLLOWUP_TOKENS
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
        assert_eq!(joined, tokens[..128]);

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

    /// Regression for `#2208` Defect 4a: disabling recording re-checked under the ring lock
    /// guarantees concurrent producers can never leak rows into a disabled `ReplayBuffer`.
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

    #[test]
    fn snapshot_calibrated_does_not_prematurely_flush_or_select_under_target_rows() {
        let buf = ReplayBuffer::default();
        let filter = ReplayFilter::default();

        // Recording request 1's prefill stages 1 row; `snapshot_calibrated` must neither flush it
        // nor emit a degraded `B == 1` batch while concurrent requests are arriving.
        buf.record_request_step(row(1, &[], &[10, 11, 12], ReplayKind::Prefill));
        assert!(buf.snapshot_calibrated(&filter).is_empty());

        // Requests 2..=4 arrive and coalesce into the exact same staged prefill batch because
        // `snapshot_calibrated` did not prematurely flush row 1.
        for req_id in 2..=4_u64 {
            buf.record_request_step(row(
                req_id,
                &[],
                &[10 + req_id as u32, 20, 30],
                ReplayKind::Prefill,
            ));
        }
        assert!(
            buf.snapshot_calibrated(&filter).is_empty(),
            "staged rows are not prematurely flushed by snapshot_calibrated"
        );

        // A committed batch smaller than `TARGET_CALIBRATION_ROWS` (e.g. 2 rows) is also skipped
        // by speculative pre-publishing while on-demand `snapshot()` still accepts it.
        buf.record_batch(vec![
            row(10, &[1, 2], &[3], ReplayKind::Decode),
            row(11, &[4, 5], &[6], ReplayKind::Decode),
        ]);
        assert!(buf.snapshot_calibrated(&filter).is_empty());

        // Once concurrent decode step 2 commits a `>= TARGET_CALIBRATION_ROWS` batch naturally,
        // `snapshot_calibrated` immediately returns it (and preserves the coalesced 4-row staged
        // prefill until an explicit flush / on-demand snapshot).
        for req_id in 1..=4_u64 {
            buf.record_request_step(row(
                req_id,
                &[10 + req_id as u32, 20, 30],
                &[40 + req_id as u32],
                ReplayKind::Decode,
            ));
        }
        // Step 2 of request 1 naturally commits the 4-row decode batch.
        buf.record_request_step(row(1, &[11, 20, 30, 41], &[51], ReplayKind::Decode));

        let calibrated = buf.snapshot_calibrated(&filter);
        assert_eq!(calibrated.len(), 1);
        assert_eq!(calibrated[0].rows.len(), TARGET_CALIBRATION_ROWS);

        // On-demand `snapshot()` flushes the untouched 4-row coalesced prefill batch intact (not
        // chopped into `1 + 3` by earlier `snapshot_calibrated` calls).
        let on_demand = buf.snapshot(&filter);
        assert!(
            on_demand
                .iter()
                .any(|batch| batch.rows.len() == TARGET_CALIBRATION_ROWS
                    && batch.rows[0].kind == ReplayKind::Prefill),
            "coalesced 4-row staged prefill must remain intact: {on_demand:?}"
        );
    }

    #[test]
    fn snapshot_calibrated_windows_oversized_four_row_batch_when_verbatim_fits_fewer() {
        let buf = ReplayBuffer::default();
        // 4 concurrent 600-token rows (2400 total > 2048): verbatim fits only 3 rows (< 4), so
        // `snapshot_calibrated` must select a 4-row windowed batch rather than returning empty.
        let rows: Vec<ReplayRow> = (1..=4_u64)
            .map(|id| {
                row(
                    id,
                    &vec![id as u32; 599],
                    &[id as u32 + 100],
                    ReplayKind::Decode,
                )
            })
            .collect();
        buf.record_batch(rows).unwrap();

        let filter = ReplayFilter {
            max_total_tokens: 2048,
            max_batches: 1,
            ..ReplayFilter::default()
        };
        let calibrated = buf.snapshot_calibrated(&filter);
        assert_eq!(calibrated.len(), 1);
        assert_eq!(calibrated[0].rows.len(), TARGET_CALIBRATION_ROWS);
        assert!(calibrated[0].total_tokens() <= filter.max_total_tokens);
    }
}
