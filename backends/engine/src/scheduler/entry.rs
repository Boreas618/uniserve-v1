//! The execution cache: what the scheduler keeps of each request beside the serving machine, to
//! perform its effects (`hlse_core::serving::Admit` inserts an entry, `Forget` removes it).
//!
//! An entry holds what the daemon submitted, which is immutable (the prompt, the sampling
//! parameters, the stop facts, the event window), the request's owner at the buffer pool, and the
//! bookkeeping of the effects in progress: the model's question held for the consumer's credit,
//! the scores of the tokens a row returned until their `Emit`, the clocks the statistics and
//! probes read. It holds no progress: what a request computed, holds and generated is the
//! machine's ([`hlse_core::serving::Serving::view`], `Requests`' record), and nothing here
//! decides what a request computes next.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use hlse::request::Media;
use hlse_core::serving::{Launch, LaunchRow, RequestView, RowOutcome};
use proto::request::{
    CacheResume, Event, FinishReason, GenerationRequest, MigrationCause, RequestId, TokenLogprob,
};
use storage::Key;
use storage::runtime::{GroupId, OwnerId};

use crate::batch::MediaRow;
use crate::package::Waiting;

/// The requests and shared blocks a scheduler names to the machine and the pool.
#[derive(Default)]
pub(super) struct Blocks {
    /// The identity of each published block by its key, and the key, context class, and
    /// publication time of each identity.
    ids: HashMap<Key, usize>,
    keys: BTreeMap<usize, (Key, u8, Instant)>,
    next: usize,
    /// The eviction order of the published blocks, per context class: each block by the sequence
    /// of its last use (its publication, a release of a cell holding it, or a read that found it
    /// held), least recent first. Entries go stale (the block was reclaimed or used again later)
    /// and are dropped as a read meets them, so a release and a read of the oldest unheld blocks
    /// cost O(1) amortised instead of a walk of every published block
    /// ([`Blocks::oldest_unheld`]).
    unheld: HashMap<u8, VecDeque<(u64, usize)>>,
    /// The sequence and time of each block's last entry in [`Blocks::unheld`].
    released: HashMap<usize, (u64, Instant)>,
    sequence: u64,
    /// The decode checkpoints a later checkpoint of the same request's decode replaced
    /// ([`Blocks::supersede`]): each enters the eviction order at its oldest end, whenever it is
    /// used, until another request maps it ([`Blocks::reused`]).
    superseded: HashSet<usize>,
    /// Published sub-block tail identities (`tokens < block_size`): tails are never stored to a
    /// host tier and always reclaim directly via `Input::Reclaim`.
    tails: HashSet<usize>,
    /// Maps an overwritten snapshot block key to the appended-context block key ending at the same
    /// token boundary so eviction order can protect shared-prefix branch checkpoints while
    /// multiple running requests hold that prefix (`holder_count >= 2`).
    snapshot_anchors: HashMap<Key, Key>,
    /// Count of currently published blocks per context class for O(1) residency checks.
    class_counts: HashMap<u8, usize>,
    /// Whether the blocks published before the index kept order have entered it.
    seeded: bool,
}

impl Blocks {
    /// The identity of the block published under `key` for context class `class`, given the first
    /// time it is.
    pub(super) fn identity(&mut self, key: Key, class: u8) -> usize {
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }
        let id = self.next;
        self.next += 1;
        self.ids.insert(key, id);
        self.keys.insert(id, (key, class, Instant::now()));
        *self.class_counts.entry(class).or_default() += 1;
        // A block enters the eviction order at its publication, which may come after the request
        // that computed it left.
        self.release(id);
        id
    }

    /// Number of currently published device blocks belonging to context class `class`.
    pub(super) fn class_count(&self, class: u8) -> usize {
        self.class_counts.get(&class).copied().unwrap_or(0)
    }

    /// The identity of a published block by its key, if currently tracked.
    pub(super) fn id_of(&self, key: &Key) -> Option<usize> {
        self.ids.get(key).copied()
    }

    /// The key of a published block by its identity, if currently tracked.
    pub(super) fn key_of(&self, id: usize) -> Option<Key> {
        self.keys.get(&id).map(|(key, ..)| *key)
    }

    /// The number of published blocks currently tracked.
    pub(super) fn len(&self) -> usize {
        self.keys.len()
    }

    /// The context class recorded for block `id`, if still published.
    pub(super) fn class_of(&self, id: usize) -> Option<u8> {
        self.keys.get(&id).map(|&(_, class, _)| class)
    }

    /// The identities of every block published and not reclaimed.
    pub(super) fn published(&self) -> Vec<usize> {
        self.keys.keys().copied().collect()
    }

    /// The identity and key of every block published and not reclaimed.
    pub(super) fn published_keys(&self) -> Vec<(usize, Key)> {
        self.keys
            .iter()
            .map(|(&id, (key, ..))| (id, *key))
            .collect()
    }

    /// Forgets the block `id`, returning its key.
    pub(super) fn forget(&mut self, id: usize) -> Option<Key> {
        let (key, class, _) = self.keys.remove(&id)?;
        if let Some(count) = self.class_counts.get_mut(&class) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.class_counts.remove(&class);
            }
        }
        self.ids.remove(&key);
        self.released.remove(&id);
        self.superseded.remove(&id);
        self.tails.remove(&id);
        Some(key)
    }

    /// Marks published block `id` as a sub-block tail (`tokens < block_size`).
    pub(super) fn mark_tail(&mut self, id: usize) {
        if self.keys.contains_key(&id) {
            self.tails.insert(id);
        }
    }

    /// Whether block `id` is a published sub-block tail (`tokens < block_size`).
    pub(super) fn is_tail(&self, id: usize) -> bool {
        self.tails.contains(&id)
    }

    /// Associates an overwritten snapshot key with the appended-context block key ending at the
    /// same token boundary.
    pub(super) fn anchor_snapshot(&mut self, snapshot: Key, appended: Key) {
        self.snapshot_anchors.insert(snapshot, appended);
    }

    /// Whether `key` is anchored to an appended prefix block currently shared by at least two
    /// running requests (`holders(anchor) >= 2`), regardless of whether `key` is currently
    /// resident on device or only in the host tier.
    pub(super) fn is_anchored_shared_key(
        &self,
        key: &Key,
        holders: impl Fn(&Key) -> usize,
    ) -> bool {
        self.snapshot_anchors
            .get(key)
            .is_some_and(|anchor| holders(anchor) >= 2)
    }

    /// Whether block `id` is a non-superseded overwritten snapshot whose anchored appended prefix
    /// block is actively shared by at least two running requests (`holders(anchor) >= 2`).
    pub(super) fn is_shared_prefix_snapshot(
        &self,
        id: usize,
        holders: impl Fn(&Key) -> usize,
    ) -> bool {
        if self.superseded.contains(&id) {
            return false;
        }
        self.keys
            .get(&id)
            .is_some_and(|(key, ..)| self.is_anchored_shared_key(key, holders))
    }

    /// Bounds `snapshot_anchors` by dropping entries neither currently resident on device nor kept
    /// by `keep` (for example, keys still present in the host tier).
    pub(super) fn prune_snapshot_anchors(&mut self, keep: impl Fn(&Key) -> bool) {
        let cap = self.keys.len().saturating_mul(4).max(4096);
        if self.snapshot_anchors.len() <= cap {
            return;
        }
        let ids = &self.ids;
        self.snapshot_anchors
            .retain(|snapshot, _| ids.contains_key(snapshot) || keep(snapshot));
    }

    /// Block `id` was used now: a cell holding it was released (it may have lost its last
    /// holder), or a read found it held. It moves to the newest end of the eviction order, or to
    /// its oldest end while it is a superseded decode checkpoint ([`Blocks::supersede`]).
    pub(super) fn release(&mut self, id: usize) {
        let Some(&(_, class, published)) = self.keys.get(&id) else {
            return;
        };
        self.sequence += 1;
        let order = self.unheld.entry(class).or_default();
        if self.superseded.contains(&id) {
            // Its last use is stated as its publication, so a relief lending the block to the
            // schedule's shortage policy orders it as old as it is placed here.
            self.released.insert(id, (self.sequence, published));
            order.push_front((self.sequence, id));
        } else {
            self.released.insert(id, (self.sequence, Instant::now()));
            order.push_back((self.sequence, id));
        }
    }

    /// Whether block `id` is a superseded decode checkpoint ([`Blocks::supersede`]).
    pub(super) fn is_superseded(&self, id: usize) -> bool {
        self.superseded.contains(&id)
    }

    /// The checkpoint block `id` a request's decode published was replaced by a later checkpoint
    /// of the same decode: it moves to the oldest end of the eviction order and stays there
    /// whenever its holders release it, until another request maps it ([`Blocks::reused`]).
    ///
    /// A recurrent state's checkpoint is written at every block boundary a decode crosses, and
    /// is many times the size of the appended blocks it closes, so a decode publishes most of
    /// the cache's checkpoints. A prefix match resumes from the checkpoint its prefix ends at:
    /// one of a prompt (each prefill chunk's, kept by last use) or a request's latest. The
    /// checkpoints a decode left behind are the ones a later prompt rarely ends at, and
    /// evicting them first keeps the checkpoints prefix matches resume from.
    pub(super) fn supersede(&mut self, id: usize) {
        if self.keys.contains_key(&id) && self.superseded.insert(id) {
            self.release(id);
        }
    }

    /// Another request mapped block `id`: a superseded decode checkpoint is in use again, and
    /// its next release enters it at the newest end of the eviction order.
    pub(super) fn reused(&mut self, id: usize) {
        self.superseded.remove(&id);
    }

    /// Enters every published block in the eviction order once, by publication: the blocks a
    /// scheduler published before the order was first read, or imported from the epoch it took
    /// over, whose releases it never saw.
    pub(super) fn seed(&mut self) {
        if std::mem::replace(&mut self.seeded, true) {
            return;
        }
        let mut published: Vec<(Instant, usize)> = self
            .keys
            .iter()
            .filter(|(id, _)| !self.released.contains_key(id))
            .map(|(&id, &(_, _, at))| (at, id))
            .collect();
        published.sort_unstable();
        for (_, id) in published {
            self.release(id);
        }
    }

    /// Up to `limit` blocks of context class `class` that `holders` counts no holder of, least
    /// recently used first, each with the time of its last use: the eviction order a reserve
    /// refill or a shortage's relief reads. Stale entries leave the order as the read passes
    /// them. A block the read finds held is in use now: it moves to the newest end, so it stays
    /// in the order whether or not its holders' releases are seen (a request's last cells may be
    /// released after the scheduler forgot it), and the next read does not pass it again. A held
    /// superseded decode checkpoint keeps its place at the oldest end.
    #[cfg(test)]
    pub(super) fn oldest_unheld(
        &mut self,
        class: u8,
        limit: usize,
        holders: impl Fn(&Key) -> usize,
    ) -> Vec<(usize, Instant)> {
        self.oldest_unheld_skipping(class, limit, holders, |_| false)
    }

    /// Like [`Blocks::oldest_unheld`], additionally skipping keys where `skip(key)` holds (for
    /// example, blocks already queued for host-tier demotion) and deferring non-superseded
    /// overwritten snapshots whose anchored appended prefix is actively shared by multiple running
    /// requests (`holders(anchor) >= 2`) behind ordinary unheld blocks.
    pub(super) fn oldest_unheld_skipping(
        &mut self,
        class: u8,
        limit: usize,
        holders: impl Fn(&Key) -> usize,
        skip: impl Fn(&Key) -> bool,
    ) -> Vec<(usize, Instant)> {
        let mut oldest = Vec::new();
        if limit == 0 {
            return oldest;
        }
        let Some(mut order) = self.unheld.remove(&class) else {
            return oldest;
        };
        // Pop from the front in O(1) so skipping held or stale entries behind kept blocks never
        // shifts the `VecDeque` (`O(k * N)` -> `O(scanned)`). Each entry present when the read
        // began is met at most once.
        let mut unread = order.len();
        let mut kept = Vec::new();
        let mut deferred = Vec::new();
        let mut used = Vec::new();
        while unread > 0 && oldest.len() < limit {
            let Some((sequence, id)) = order.pop_front() else {
                break;
            };
            unread -= 1;
            let current = self
                .released
                .get(&id)
                .filter(|(last, _)| *last == sequence)
                .map(|&(_, released)| released);
            let key = self.keys.get(&id).map(|(key, ..)| *key);
            match (current, key) {
                (Some(_), Some(key)) if skip(&key) => {
                    kept.push((sequence, id));
                }
                (Some(released), Some(key)) if holders(&key) == 0 => {
                    let shared_branch = !self.superseded.contains(&id)
                        && self
                            .snapshot_anchors
                            .get(&key)
                            .is_some_and(|anchor| holders(anchor) >= 2);
                    if shared_branch {
                        // Actively shared prefix branch checkpoint: move to the newest end like a
                        // held block and use only if ordinary unheld blocks cannot cover `limit`.
                        deferred.push((id, released));
                        used.push(id);
                    } else {
                        oldest.push((id, released));
                        kept.push((sequence, id));
                    }
                }
                (Some(_), Some(_)) if self.superseded.contains(&id) => {
                    kept.push((sequence, id));
                }
                (Some(_), Some(_)) => {
                    used.push(id);
                }
                _ => {}
            }
        }
        for (id, released) in deferred {
            if oldest.len() >= limit {
                break;
            }
            oldest.push((id, released));
        }
        // Restore kept entries (unheld, skipped, and held superseded checkpoints) to the front in
        // their original relative order.
        for entry in kept.into_iter().rev() {
            order.push_front(entry);
        }
        if !used.is_empty() {
            // Re-append held blocks directly into `order` with one clock read, avoiding per-block
            // `Instant::now()` calls, `BTreeMap` lookups, and `HashMap::entry` probes.
            let now = Instant::now();
            for id in used {
                self.sequence += 1;
                self.released.insert(id, (self.sequence, now));
                order.push_back((self.sequence, id));
            }
        }
        self.unheld.insert(class, order);
        oldest
    }
}

/// Tracks shared blocks held in-place by migrated continuations (`Request::Take` -> duplicate
/// `Cell::Own` in `core::contexts`) so every holder-count and unheld-block query in the scheduler
/// agrees with the BufferPool's reference counts without altering `core/`.
#[derive(Default)]
pub(super) struct AdoptedHolders {
    /// `(group, key) -> (ctx, holder_count)` for active in-place adopted `Cell::Own` cells.
    counts: HashMap<(usize, Key), (usize, usize)>,
    /// `(group, ctx) -> keys` with `holder_count > 0`, enabling O(1) fast-path unheld checks.
    by_ctx: HashMap<(usize, usize), HashSet<Key>>,
}

impl AdoptedHolders {
    /// Records one in-place adopted holder of `key` in `(group, ctx)`.
    pub(super) fn increment(&mut self, group: usize, ctx: usize, key: Key) {
        match self.counts.get_mut(&(group, key)) {
            Some((_, count)) => {
                *count = count.saturating_add(1);
            }
            None => {
                self.counts.insert((group, key), (ctx, 1));
                self.by_ctx.entry((group, ctx)).or_default().insert(key);
            }
        }
    }

    /// Removes one in-place adopted holder of `key` in `(group, ctx)`, pruning zero-count entries.
    pub(super) fn decrement(&mut self, group: usize, ctx: usize, key: Key) {
        let remove_ctx = match self.counts.get_mut(&(group, key)) {
            Some((recorded_ctx, count)) => {
                *count = count.saturating_sub(1);
                (*count == 0).then_some(*recorded_ctx)
            }
            None => return,
        };
        if let Some(recorded_ctx) = remove_ctx {
            self.counts.remove(&(group, key));
            let empty = if let Some(keys) = self.by_ctx.get_mut(&(group, recorded_ctx)) {
                keys.remove(&key);
                keys.is_empty()
            } else {
                false
            };
            if empty {
                self.by_ctx.remove(&(group, recorded_ctx));
            }
        }
        let _ = ctx;
    }

    /// Number of active in-place adopted `Cell::Own` holders of `key` on `group`.
    pub(super) fn holder_count(&self, group: usize, key: &Key) -> usize {
        if self.counts.is_empty() {
            return 0;
        }
        self.counts
            .get(&(group, *key))
            .map_or(0, |&(_, count)| count)
    }

    /// Combined holder count across `core::contexts` (`Cell::Shared`) and in-place adopted
    /// continuations (`Cell::Own` in `Contexts`, shared `Request::Take` in `BufferPool`).
    pub(super) fn effective_holder_count(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        key: &Key,
    ) -> usize {
        contexts
            .holder_count(group, &hlse_core::key::Key(key.0))
            .saturating_add(self.holder_count(group, key))
    }

    /// Number of published blocks in `(group, ctx)` that `contexts` currently counts as unheld
    /// (`contexts.holder_count == 0`) while at least one in-place adopted continuation holds them.
    pub(super) fn unheld_overlap(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        ctx: usize,
    ) -> usize {
        let Some(keys) = self.by_ctx.get(&(group, ctx)) else {
            return 0;
        };
        keys.iter()
            .filter(|key| contexts.holder_count(group, &hlse_core::key::Key(key.0)) == 0)
            .count()
    }

    /// Exact count of named published blocks in `(group, ctx)` with zero effective holders.
    pub(super) fn effective_unheld_named_count(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        ctx: usize,
    ) -> usize {
        let raw = contexts.unheld_named_count(group, ctx);
        if raw == 0 || self.counts.is_empty() {
            return raw;
        }
        raw.saturating_sub(self.unheld_overlap(contexts, group, ctx))
    }

    /// Whether `(group, ctx)` has at least one named published block with zero effective holders,
    /// using an O(1) pigeonhole fast path whenever `raw > adopted_keys.len()`.
    pub(super) fn has_effective_unheld_named(
        &self,
        contexts: &hlse_core::contexts::Contexts,
        group: usize,
        ctx: usize,
    ) -> bool {
        let raw = contexts.unheld_named_count(group, ctx);
        if raw == 0 {
            return false;
        }
        let Some(keys) = self.by_ctx.get(&(group, ctx)) else {
            return true;
        };
        if raw > keys.len() {
            return true;
        }
        let mut remaining_possible = keys.len();
        let mut overlap = 0usize;
        for key in keys {
            if contexts.holder_count(group, &hlse_core::key::Key(key.0)) == 0 {
                overlap += 1;
            } else {
                remaining_possible -= 1;
                if raw > remaining_possible {
                    return true;
                }
            }
        }
        raw > overlap
    }

    /// Whether no in-place adopted holders are currently tracked.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.counts.is_empty() && self.by_ctx.is_empty()
    }
}

/// A group's launched step: the machine's token, the outcome of each row as its part's output
/// returns, and the parts still running.
pub(super) struct Launched {
    launch: Launch,
    outcomes: Vec<Option<RowOutcome>>,
    parts: usize,
}

impl Launched {
    /// Constructs a launched-step tracker for `launch`, its initial per-row outcomes, and the
    /// number of batch parts still in flight.
    pub(super) fn new(launch: Launch, outcomes: Vec<Option<RowOutcome>>, parts: usize) -> Self {
        Self {
            launch,
            outcomes,
            parts,
        }
    }

    /// The serving machine step number at which this launch was formed.
    pub(super) fn step(&self) -> u64 {
        self.launch.step()
    }

    /// Copies the launched rows at `positions` in order, skipping any out-of-range index.
    pub(super) fn rows_at(&self, positions: &[usize]) -> Vec<LaunchRow> {
        let rows = self.launch.rows();
        positions
            .iter()
            .filter_map(|&position| rows.get(position).cloned())
            .collect()
    }

    /// The summed position bounds of `request` in this launch when it preceded `before_step`
    /// (or unconditionally when `before_step` is `None`).
    pub(super) fn pending_bound(&self, request: u64, before_step: Option<u64>) -> usize {
        if before_step.is_some_and(|step| self.launch.step() >= step) {
            return 0;
        }
        self.launch
            .rows()
            .iter()
            .filter(|row| row.request == request)
            .map(|row| row.bound)
            .sum()
    }

    /// Records the outcomes of one finished batch part and decrements the remaining part count,
    /// returning `true` once all parts have completed.
    pub(super) fn record_part(
        &mut self,
        positions: impl IntoIterator<Item = usize>,
        outcomes: impl IntoIterator<Item = RowOutcome>,
    ) -> bool {
        for (position, outcome) in positions.into_iter().zip(outcomes) {
            if let Some(slot) = self.outcomes.get_mut(position) {
                *slot = Some(outcome);
            }
        }
        self.parts = self.parts.saturating_sub(1);
        self.parts == 0
    }

    /// Consumes the completed launch into its machine token and finalized row outcomes (defaulting
    /// any missing slot to [`RowOutcome::Failed`]).
    pub(super) fn into_finish(self) -> (Launch, Vec<RowOutcome>) {
        let outcomes = self
            .outcomes
            .into_iter()
            .map(|outcome| outcome.unwrap_or(RowOutcome::Failed))
            .collect();
        (self.launch, outcomes)
    }
}

/// One image's block in a request's record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ImageBlock {
    /// The record position of the block's first row.
    pub(super) offset: usize,
    /// The block's rows: one record position each.
    pub(super) rows: usize,
    /// The logical position every row of the block rotates from.
    pub(super) start: u32,
    /// The logical positions the image takes: the text after it continues this much later.
    pub(super) positions: u32,
    /// The client's digest of the image (`ImageInput::digest`).
    pub(super) digest: [u8; 32],
    /// The image's encoded file.
    pub(super) image: Arc<[u8]>,
}

impl ImageBlock {
    /// The record position after the block's last row.
    pub(super) fn end(&self) -> usize {
        self.offset + self.rows
    }
}

/// The phases a media request's client hears (`Event::MediaProgress`): its calls before its
/// schedule's denoising steps, the steps, and the calls after them.
const PREPARING: &str = "preparing";
const DENOISING: &str = "denoising";
const DECODING: &str = "decoding";

/// What the driver keeps of a media request beside its entry.
pub(super) struct MediaWork {
    /// The request's record, which every call and every `next` reads.
    record: Arc<Media>,
    /// The containers of its conditions, in condition order, which its ranks decode as each
    /// condition states (`hlse::request::Condition::decode`) when its first call runs there.
    conditions: Vec<Arc<proto::MappedMedia>>,
    /// The number of each call's function in the function table, in order: the request's
    /// prompt as the machine records it.
    calls: Vec<u32>,
    /// The function of the schedule's denoising steps: the function the plan calls
    /// `record.steps` times in a row and nowhere else; `None` when no such run is found.
    steps: Option<u32>,
    /// The denoising steps that landed.
    landed: u32,
    /// Whether the call the model named last may run while its predecessor is in flight: the
    /// model stated more than one consecutive call of its function.
    overlaps: bool,
}

impl MediaWork {
    /// Constructs a media request's execution state from its record, condition containers, and
    /// planned function sequence.
    pub(super) fn new(
        record: Arc<Media>,
        conditions: Vec<Arc<proto::MappedMedia>>,
        calls: Vec<u32>,
    ) -> Self {
        let steps = steps_function(&calls, record.steps);
        Self {
            record,
            conditions,
            calls,
            steps,
            landed: 0,
            overlaps: false,
        }
    }

    /// The planned function numbers in call order.
    pub(super) fn calls(&self) -> &[u32] {
        &self.calls
    }

    /// Builds the package `Waiting` query for this media request over `view`.
    pub(super) fn waiting(&self, view: RequestView) -> Waiting {
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let issued = view.computed.saturating_add(view.in_flight);
        Waiting {
            prompt: count(view.prompt),
            generated: count(view.generated),
            computed: count(view.computed),
            in_flight: count(view.in_flight),
            uncomputed: count(view.prompt.saturating_sub(issued)),
            media: Some(Arc::clone(&self.record)),
        }
    }

    /// Builds a `MediaRow` for call `base` of `request` on `slot`.
    pub(super) fn row(&self, request: RequestId, slot: u32, base: usize) -> Option<MediaRow> {
        Some(MediaRow {
            request,
            slot,
            conditioning: Vec::new(),
            // The containers ride the request's first call alone: each rank of the group
            // decodes them there and holds what it decoded until the slot is cleared.
            media: match base {
                0 => self.conditions.clone(),
                _ => Vec::new(),
            },
            step: 0,
            steps: 0,
            seed: self.record.seed,
            width: self.record.width,
            height: self.record.height,
            frames: self.record.frames,
            rounds: 0,
            unit: 0,
            rank: None,
            results: Vec::new(),
            reads: 0,
            record: Some(Arc::clone(&self.record)),
            call: u32::try_from(base).ok()?,
            calls: u32::try_from(self.calls.len()).ok()?,
        })
    }

    /// Whether the next call may overlap an in-flight predecessor.
    pub(super) fn overlaps(&self) -> bool {
        self.overlaps
    }

    /// Records whether the next call may overlap an in-flight predecessor.
    pub(super) fn set_overlaps(&mut self, overlaps: bool) {
        self.overlaps = overlaps;
    }

    /// Records that the call at `index` landed, returning `(phase, completed_steps)` for client
    /// progress reporting.
    pub(super) fn land_call(&mut self, index: usize) -> (&'static str, u32) {
        if self.steps.is_some() && self.calls.get(index).copied() == self.steps {
            self.landed = self.landed.saturating_add(1).min(self.record.steps);
        }
        (self.phase(index), self.landed)
    }

    /// The phase of a request whose call at `index` landed.
    fn phase(&self, index: usize) -> &'static str {
        let Some(steps) = self.steps else {
            return PREPARING;
        };
        let first = self.calls.iter().position(|call| *call == steps);
        match first {
            Some(first) if index < first => PREPARING,
            _ if self.calls.get(index) == Some(&steps) => DENOISING,
            _ => DECODING,
        }
    }
}

/// The function of `calls` called `steps` times in a row and nowhere else: the schedule's
/// denoising steps, one call of the network each (`hlse::request::Media::steps`).
fn steps_function(calls: &[u32], steps: u32) -> Option<u32> {
    if steps == 0 {
        return None;
    }
    let mut start = 0;
    while start < calls.len() {
        let function = calls[start];
        let run = calls[start..]
            .iter()
            .take_while(|call| **call == function)
            .count();
        let everywhere = calls.iter().filter(|call| **call == function).count();
        if run == steps as usize && everywhere == run {
            return Some(function);
        }
        start += run;
    }
    None
}

/// The events a request's window keeps free for its terminal events.
pub(super) const TERMINAL_RESERVE: u32 = 2;

/// A request's entry in the execution cache, from its arrival to its `Forget`.
pub(super) struct Entry {
    /// What the daemon submitted: prompt, sampling, limits, priority, cache policy, and what a
    /// resumed request generated. Immutable.
    pub(super) input: GenerationRequest,
    /// The prompt as the machine records it: the prompt's tokens with the rows of each image's
    /// block at its place ([`super::images`]), then those a resumed request generated before it
    /// came here.
    pub(super) prompt: Vec<u32>,
    /// The blocks of the request's input images in `prompt`, in record order; empty for a
    /// request without images.
    pub(super) images: Vec<ImageBlock>,
    pub(super) arrival: Instant,
    /// When the machine admitted it.
    pub(super) admitted: Option<Instant>,
    /// When its last token was sent.
    pub(super) emitted: Instant,
    /// Its owner at the buffer pool and the group it is attached to, from its `Admit` on.
    pub(super) owner: Option<(OwnerId, GroupId)>,
    /// Whether the group's slot started the request's sampling state (`NewSlot`).
    pub(super) seen: bool,
    /// The positions its admission found cached (`Map::prefix`).
    pub(super) cached: u32,
    /// How deep its admission found the blocks of every appended context cached (`Map::reach`):
    /// past `cached` when no snapshot of its overwritten contexts was cached there, so its prompt
    /// steps end there once, and the commit of that step takes the snapshot.
    pub(super) reach: u32,
    /// Whether its commits publish the blocks they fill (`Arrival::no_write` negated): its cache
    /// policy writes, narrowed at its admission to whether the deployment then caches prefixes
    /// (`kv_cache.prefix_caching`). A request that publishes nothing takes no checkpoint of its
    /// overwritten contexts either, so every page it needs follows from this as the machine
    /// holds it.
    pub(super) writes: bool,
    /// The checkpoint of its overwritten contexts to restore before its first row, by its
    /// position in the request's state table, when its admission (or resumption) mapped a cached
    /// prefix, no import has since written the state past it into the live page, and no
    /// preemption has given the mapped checkpoint back.
    pub(super) restore: Option<u32>,
    /// The prompt positions a launched chunk scored, from the first: a chunk computed again
    /// scores none of them twice.
    pub(super) scored: usize,
    /// Events the consumer can still take, and the most it holds.
    pub(super) credit: u32,
    pub(super) window: u32,
    /// The model's question about the request with the model's answer, held while its
    /// consumer's window lacks room for the events its next step may add; answered once credit
    /// returns.
    pub(super) held: Option<(hlse_core::serving::Next, Option<(u32, u32)>)>,
    /// The function the model stated for its next step, by its number in the function table.
    pub(super) function: Option<u32>,
    /// The scores of the tokens its last finished row returned, in order, taken as `Emit` sends
    /// the tokens `Requests` committed.
    pub(super) scores: VecDeque<Vec<TokenLogprob>>,
    /// The tokens committed and not yet sent: sent at the end of the pass that committed them, the
    /// last one judged against the end that follows it.
    pub(super) unsent: Vec<u32>,
    /// Tokens sent to the client on this engine.
    pub(super) sent: u32,
    /// Whether its `Scheduled` event was sent.
    pub(super) scheduled: bool,
    /// The reason a cancellation stated, which its end reports.
    pub(super) cancelled: Option<FinishReason>,
    /// The terminal the scheduler chose for it in place of the machine's end: a request a
    /// prerequisite of whose step the pool refused, or a drain's migration.
    pub(super) terminal: Option<Event>,
    /// Whether its terminal was sent.
    pub(super) ended: bool,
    /// A warm-up request of the engine: its events are dropped.
    pub(super) warm_up: bool,
    /// The lend of its committed positions the pool took for the replica that continues it, with
    /// the cause its end names (`Migratable { cause, lend }`): `Handoff` for P/D, the drain's
    /// cause for a drain's lend; its owner is the lend's from then.
    pub(super) lent: Option<(proto::request::Lend, MigrationCause)>,
    /// P/D: the pool refused to lend its positions, so it runs on here and lends nothing.
    pub(super) keeps: bool,
    /// The shared blocks the machine maps in its table, by `(context, index)`: those its
    /// admission and its commits mapped and those it published, until released.
    pub(super) shared: BTreeMap<(usize, usize), Key>,
    /// Subset of `shared` cells that entered the owner's BufferPool table via in-place
    /// `Request::Take` while `core::contexts` retained them as duplicate `Cell::Own`, storing
    /// `(group_index, key)` so release/forget/migration symmetrically decrements
    /// [`AdoptedHolders`].
    pub(super) adopted_shared: BTreeMap<(usize, usize), (usize, Key)>,
    /// Whether its positions are being copied to another group of the scheduler (`Migrate`):
    /// it forms no step until the copy ends.
    pub(super) moving: bool,
    /// The tokens `Requests` committed to its record on this engine, in order: with `prompt`,
    /// its record, which a published block's event states.
    pub(super) generated: Vec<u32>,
    /// The runs of shared blocks its maps named that wait for their keys' commits, its
    /// admission map's pins the pool has not answered, and its clones not copied: it forms no
    /// step until none is left.
    pub(super) pins: u32,
    /// Whether an admission map of the request found blocks the pool no longer holds and the
    /// request was admitted again without them ([`Scheduler::map_settled`]).
    pub(super) missed: bool,
    /// The runs of its admission map the pool answered short, until every run is answered:
    /// each its class, the positions `[first, end)` the pool did not pin, and the machine's
    /// identities of the blocks there ([`Scheduler::map_short`]).
    pub(super) missing: Vec<(u8, u32, u32, Vec<usize>)>,
    /// The `(class, position)` of the blocks the host tier's loads put in the owner's pages
    /// before its admission: its admission's map pins none of them again.
    pub(super) loaded: Vec<(u8, u32)>,
    /// The prompt's tokens its first load from the host tier put in its pages, each once over
    /// its contexts: its host hit, counted once as its hit is; 0 before any load.
    pub(super) hosted: u32,
    /// Its `Pin`s and clones submitted whose answers have not been read: the executor's tables
    /// do not hold the blocks they map yet, so no batch of it reaches the executor until they
    /// are read ([`super::Scheduler::submit_queued`]).
    pub(super) unanswered: u32,
    /// The positions of its overwritten contexts the pool placed for its current owner of which
    /// the machine has no cell, as `(class, position)`: each live page (position 0) a `Grow` or
    /// an import placed, and each checkpoint a `Grow` placed that no commit snapshotted yet (a
    /// step whose drafts were taken back before the block's end its checkpoint names leaves one).
    /// A later commit that crosses that end snapshots into the checkpoint, making it the
    /// machine's cell; a preemption releases every position left here
    /// ([`super::Scheduler::release`]). Only a placement the pool answered enters it, so a
    /// release never names a position the owner was not granted.
    pub(super) strays: std::collections::BTreeSet<(u8, u32)>,
    /// The checkpoint block its decode published last, past its prompt: the one its next
    /// decode checkpoint supersedes (`Blocks::supersede`).
    pub(super) decode_checkpoint: Option<usize>,
    /// A media request's record and calls (`MediaWork`); `None` for a token request, whose
    /// `input` is what the daemon submitted. A media request's `input` is the record the machine
    /// keeps of it: a generation of nothing whose prompt is its calls.
    pub(super) media: Option<Box<MediaWork>>,
}

impl Entry {
    /// The entry of `input`, which arrived at `arrival` under the event window `window`: a request
    /// that arrives without a continuation is named for one under `epoch`.
    pub(super) fn new(
        mut input: GenerationRequest,
        epoch: u64,
        arrival: Instant,
        window: u32,
        warm_up: bool,
    ) -> Self {
        if input.cache.resume.is_none() {
            input.cache.resume = Some(CacheResume {
                epoch,
                request_id: input.request_id.0,
                num_computed_tokens: 0,
            });
        }
        let mut prompt = input.prompt_token_ids.clone();
        prompt.extend_from_slice(&input.generated_token_ids);
        let writes = input.cache.write;
        Self {
            input,
            prompt,
            images: Vec::new(),
            arrival,
            admitted: None,
            emitted: arrival,
            owner: None,
            seen: false,
            cached: 0,
            reach: 0,
            writes,
            restore: None,
            scored: 0,
            credit: window,
            window,
            held: None,
            function: None,
            scores: VecDeque::new(),
            unsent: Vec::new(),
            sent: 0,
            scheduled: false,
            cancelled: None,
            terminal: None,
            ended: false,
            warm_up,
            lent: None,
            keeps: false,
            shared: BTreeMap::new(),
            adopted_shared: BTreeMap::new(),
            moving: false,
            generated: Vec::new(),
            pins: 0,
            missed: false,
            missing: Vec::new(),
            loaded: Vec::new(),
            hosted: 0,
            unanswered: 0,
            strays: std::collections::BTreeSet::new(),
            decode_checkpoint: None,
            media: None,
        }
    }

    /// The request's id.
    pub(super) fn id(&self) -> RequestId {
        self.input.request_id
    }

    /// The events one token may add: the token, and its scores when the request asks for them.
    pub(super) fn events_per_token(&self) -> u32 {
        if self.input.sampling.generated_logprobs_requested() {
            2
        } else {
            1
        }
    }

    /// Whether the consumer's window holds the events of `tokens` more tokens beside the terminal
    /// events.
    pub(super) fn has_room(&self, tokens: u32) -> bool {
        let needed = tokens
            .saturating_mul(self.events_per_token())
            .saturating_add(TERMINAL_RESERVE);
        self.credit >= needed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The schedule's denoising steps are the function called that many times in a row and
    /// nowhere else; a run of another length, or one whose function the plan calls elsewhere
    /// too, is not.
    #[test]
    fn the_denoising_steps_are_the_one_run_of_the_schedule_s_length() {
        // encode, noise, start, condition, 4 × denoise, decode_audio, 2 × (gather, decode, splice).
        let calls = [0, 1, 2, 3, 4, 4, 4, 4, 5, 6, 7, 8, 6, 7, 8];
        assert_eq!(steps_function(&calls, 4), Some(4));
        assert_eq!(steps_function(&calls, 3), None);
        // A function called once in a row but again later is no schedule of one step.
        assert_eq!(steps_function(&calls, 1), Some(0));
        assert_eq!(steps_function(&[0, 1, 0], 1), Some(1));
        assert_eq!(steps_function(&calls, 0), None);
    }

    /// A request's phase is `preparing` before its first denoising step, `denoising` at its
    /// steps and `decoding` after them.
    #[test]
    fn a_request_s_phase_follows_its_denoising_steps() {
        let work = MediaWork {
            record: Arc::new(Media::default()),
            conditions: Vec::new(),
            calls: vec![0, 1, 4, 4, 5, 6],
            steps: Some(4),
            landed: 0,
            overlaps: false,
        };
        let phases: Vec<&str> = (0..6).map(|index| work.phase(index)).collect();
        assert_eq!(
            phases,
            [
                PREPARING, PREPARING, DENOISING, DENOISING, DECODING, DECODING
            ]
        );
    }

    #[test]
    fn oldest_unheld_skips_zero_limit_and_stops_at_limit_preserving_order() {
        let key_of = |n: u64| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            Key(bytes)
        };
        let mut blocks = Blocks::default();
        let class = 0u8;

        // Publish 2 held blocks, 1 superseded held checkpoint, 2 unheld blocks, and 2000 held
        // blocks behind them.
        let held_front_a = blocks.identity(key_of(1), class);
        let held_front_b = blocks.identity(key_of(2), class);
        let unheld_a = blocks.identity(key_of(3), class);
        let superseded_held = blocks.identity(key_of(4), class);
        blocks.supersede(superseded_held);
        let unheld_b = blocks.identity(key_of(5), class);
        let mut held_keys: HashSet<Key> = [key_of(1), key_of(2), key_of(4)].into_iter().collect();
        for n in 6u64..2006 {
            let k = key_of(n);
            let _ = blocks.identity(k, class);
            held_keys.insert(k);
        }

        // `limit == 0` performs zero holder probes.
        let probes = std::cell::Cell::new(0usize);
        let empty = blocks.oldest_unheld(class, 0, |k| {
            probes.set(probes.get() + 1);
            usize::from(held_keys.contains(k))
        });
        assert!(empty.is_empty());
        assert_eq!(probes.get(), 0);

        // Requesting `limit == 2` must stop once the 2 unheld blocks are found, skipping the
        // 2000 held blocks behind them while keeping the superseded checkpoint and unheld
        // blocks at the front and rotating only the 2 scanned held blocks to the back.
        let found = blocks.oldest_unheld(class, 2, |k| {
            probes.set(probes.get() + 1);
            usize::from(held_keys.contains(k))
        });
        let found_ids: Vec<usize> = found.into_iter().map(|(id, _)| id).collect();
        assert_eq!(found_ids, vec![unheld_a, unheld_b]);
        assert_eq!(
            probes.get(),
            5,
            "expected probes only for [superseded, held_a, held_b, unheld_a, unheld_b]"
        );

        // On a subsequent read, the 2 front held blocks were rotated to the back so the
        // unheld blocks are found immediately behind the superseded checkpoint in original order.
        let second_probes = std::cell::Cell::new(0usize);
        let again = blocks.oldest_unheld(class, 2, |k| {
            second_probes.set(second_probes.get() + 1);
            usize::from(held_keys.contains(k))
        });
        let again_ids: Vec<usize> = again.into_iter().map(|(id, _)| id).collect();
        assert_eq!(again_ids, vec![unheld_a, unheld_b]);
        assert_eq!(
            second_probes.get(),
            3,
            "expected probes only for [superseded, unheld_a, unheld_b] after held rotation"
        );
        // Once the rotated held blocks become unheld, they remain tracked in the eviction order.
        held_keys.remove(&key_of(1));
        held_keys.remove(&key_of(2));
        let all = blocks.oldest_unheld(class, 4, |k| usize::from(held_keys.contains(k)));
        let all_ids: Vec<usize> = all.into_iter().map(|(id, _)| id).collect();
        assert_eq!(
            all_ids,
            vec![unheld_a, unheld_b, held_front_a, held_front_b]
        );
    }

    #[test]
    fn oldest_unheld_protects_shared_prefix_snapshots_behind_private_blocks() {
        let key_of = |n: u64| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            Key(bytes)
        };
        let mut blocks = Blocks::default();
        let snapshot_class = 1u8;

        // Publish oldest-first: a shared-prefix branch snapshot, an ordinary unanchored snapshot,
        // a single-lane private snapshot, and a superseded decode checkpoint.
        let shared_snap = blocks.identity(key_of(10), snapshot_class);
        let shared_app_anchor = key_of(100);
        blocks.anchor_snapshot(key_of(10), shared_app_anchor);

        let plain_snap = blocks.identity(key_of(11), snapshot_class);

        let private_snap = blocks.identity(key_of(12), snapshot_class);
        let private_app_anchor = key_of(101);
        blocks.anchor_snapshot(key_of(12), private_app_anchor);

        let superseded_snap = blocks.identity(key_of(13), snapshot_class);
        blocks.anchor_snapshot(key_of(13), shared_app_anchor);
        blocks.supersede(superseded_snap);

        let mut holder_counts: HashMap<Key, usize> =
            HashMap::from([(shared_app_anchor, 2), (private_app_anchor, 1)]);

        // Even though `shared_snap` is the oldest unheld non-superseded snapshot, requesting 3
        // victims picks superseded -> plain -> private and protects `shared_snap`.
        let three = blocks.oldest_unheld(snapshot_class, 3, |k| {
            holder_counts.get(k).copied().unwrap_or(0)
        });
        let three_ids: Vec<usize> = three.into_iter().map(|(id, _)| id).collect();
        assert_eq!(three_ids, vec![superseded_snap, plain_snap, private_snap]);
        assert!(blocks.is_shared_prefix_snapshot(shared_snap, |k| {
            holder_counts.get(k).copied().unwrap_or(0)
        }));
        assert!(!blocks.is_shared_prefix_snapshot(private_snap, |k| {
            holder_counts.get(k).copied().unwrap_or(0)
        }));
        assert!(!blocks.is_shared_prefix_snapshot(superseded_snap, |k| {
            holder_counts.get(k).copied().unwrap_or(0)
        }));

        // Under extreme pressure (`limit = 4`), `shared_snap` is still returned last as a
        // fallback victim so eviction never stalls.
        let four = blocks.oldest_unheld(snapshot_class, 4, |k| {
            holder_counts.get(k).copied().unwrap_or(0)
        });
        let four_ids: Vec<usize> = four.into_iter().map(|(id, _)| id).collect();
        assert_eq!(
            four_ids,
            vec![superseded_snap, plain_snap, private_snap, shared_snap]
        );

        // Skipping an already-demoting key omits it without dropping its ordering.
        let skipping = blocks.oldest_unheld_skipping(
            snapshot_class,
            2,
            |k| holder_counts.get(k).copied().unwrap_or(0),
            |k| *k == key_of(13) || *k == key_of(11),
        );
        let skipping_ids: Vec<usize> = skipping.into_iter().map(|(id, _)| id).collect();
        assert_eq!(skipping_ids, vec![private_snap, shared_snap]);

        // Once the shared prefix loses its second holder (`holders < 2`), `shared_snap` ceases to
        // be protected and becomes an ordinary LRU victim.
        holder_counts.insert(shared_app_anchor, 1);
        assert!(!blocks.is_shared_prefix_snapshot(shared_snap, |k| {
            holder_counts.get(k).copied().unwrap_or(0)
        }));
    }
}
