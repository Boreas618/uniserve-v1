//! Published prefix-cache block catalogue and LRU eviction order per context class.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;
use std::time::Instant;

use storage::Key;

/// Fast, non-cryptographic SplitMix64 hasher seeded once per process for internal scheduler lookup
/// tables keyed by cryptographic SHA-256 [`Key`] digests and dense integer block IDs.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::scheduler) struct FastBuildHasher;

pub(in crate::scheduler) struct FastHasher(u64);

fn fast_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| {
        BuildHasher::hash_one(
            &std::collections::hash_map::RandomState::new(),
            0x9e37_79b9_7f4a_7c15u64,
        )
    })
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(fast_hash_seed())
    }
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, value: u64) {
        let mut z = self
            .0
            .wrapping_add(value)
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // `storage::Key([u8; 32])` is already a cryptographic SHA-256 digest: mixing its leading
        // 8 bytes provides full 64-bit entropy in a single load on 64-bit targets.
        if bytes.len() == 32 {
            let head = u64::from_ne_bytes(bytes[..8].try_into().unwrap_or([0; 8]));
            self.mix(head);
            return;
        }
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail ^ (rem.len() as u64));
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Consolidated per-block metadata stored in one dense table entry per published block identity.
struct BlockEntry {
    key: Key,
    class: u8,
    published: Instant,
    /// Unique position key in `Blocks::evictable[class]`: negative for superseded checkpoints
    /// (front/oldest end), positive for normal blocks (back/newest end).
    order_key: i64,
    released_at: Instant,
    /// Whether this decode checkpoint was replaced by a later checkpoint of the same request's
    /// decode ([`Blocks::supersede`]): enters the eviction order at its oldest end until reused.
    superseded: bool,
    /// Whether this block is a published sub-block tail (`tokens < block_size`): never stored to
    /// a host tier and always reclaimed directly via `Input::Reclaim`.
    tail: bool,
    /// Whether every caching group currently holds this block (`holder_count > 0`), excluding it
    /// from `Blocks::evictable[class]` until a holder release drops a group to zero holders.
    held: bool,
    /// Whether an in-flight host-tier demotion (`eviction_demotes` or `storing.store.demotes()`)
    /// currently covers this block, excluding it from `Blocks::evictable[class]` until forgotten
    /// or the demoting store ends without reclaiming the block.
    demoting: bool,
    /// Number of active non-yielding host-tier `Loading` operations pinning this block as part of
    /// their resident prefix, excluding it from `Blocks::evictable[class]` while `> 0`.
    load_protected: u32,
}

impl BlockEntry {
    /// Whether this block belongs in `Blocks::evictable[class]`.
    #[inline]
    const fn is_evictable(&self) -> bool {
        !self.held && !self.demoting && self.load_protected == 0
    }
}

/// The requests and shared blocks a scheduler names to the machine and the pool.
#[derive(Default)]
pub(super) struct Blocks {
    /// The identity of each published block by its key.
    ids: HashMap<Key, usize, FastBuildHasher>,
    /// Consolidated metadata per published block identity.
    entries: HashMap<usize, BlockEntry, FastBuildHasher>,
    next: usize,
    /// Ordered eviction index of currently evictable published blocks (`!held && !demoting &&
    /// load_protected == 0`), indexed by `usize::from(class)`. Each eligible block holds exactly
    /// one `(order_key, id)` slot (negative keys for superseded checkpoints at the oldest end,
    /// positive keys for ordinary LRU blocks), so held, demoting, and load-protected blocks are
    /// excluded in O(log N) on state transitions and never scanned on eviction passes.
    evictable: Vec<BTreeSet<(i64, usize)>>,
    /// Monotonically decreasing negative key generator for front/oldest superseded insertions.
    front_seq: i64,
    /// Monotonically increasing positive key generator for back/newest LRU insertions.
    back_seq: i64,
    /// Maps an overwritten snapshot block key to the appended-context block key ending at the same
    /// token boundary so eviction order can protect shared-prefix branch checkpoints while
    /// multiple running requests hold that prefix (`holder_count >= 2`).
    snapshot_anchors: HashMap<Key, Key, FastBuildHasher>,
    /// Count of currently published blocks per context class (indexed by `usize::from(class)`)
    /// for O(1) residency checks.
    class_counts: Vec<usize>,
}

impl Blocks {
    /// Ensures class-indexed vectors hold slot `idx`.
    #[inline]
    fn ensure_class_slot(&mut self, idx: usize) {
        if self.evictable.len() <= idx {
            self.evictable.resize_with(idx + 1, BTreeSet::new);
        }
        if self.class_counts.len() <= idx {
            self.class_counts.resize(idx + 1, 0);
        }
    }

    #[inline]
    fn next_back_seq(&mut self) -> i64 {
        self.back_seq += 1;
        self.back_seq
    }

    #[inline]
    fn next_front_seq(&mut self) -> i64 {
        self.front_seq -= 1;
        self.front_seq
    }

    /// The identity of the block published under `key` for context class `class`, given the first
    /// time it is, using a caller-supplied timestamp `now` to avoid per-block clock reads across
    /// large batches.
    pub(super) fn identity_at(&mut self, key: Key, class: u8, now: Instant) -> usize {
        if let Some(&id) = self.ids.get(&key) {
            return id;
        }
        let id = self.next;
        self.next += 1;
        let idx = usize::from(class);
        self.ensure_class_slot(idx);
        let order_key = self.next_back_seq();
        self.ids.insert(key, id);
        self.entries.insert(
            id,
            BlockEntry {
                key,
                class,
                published: now,
                order_key,
                released_at: now,
                superseded: false,
                tail: false,
                held: false,
                demoting: false,
                load_protected: 0,
            },
        );
        self.class_counts[idx] += 1;
        // A block enters the eviction order at its publication, which may come after the request
        // that computed it left; callers that immediately bind it to a running request mark it
        // held via [`Blocks::set_held`].
        self.evictable[idx].insert((order_key, id));
        id
    }

    /// The identity of the block published under `key` for context class `class`, given the first
    /// time it is.
    pub(super) fn identity(&mut self, key: Key, class: u8) -> usize {
        if let Some(&id) = self.ids.get(&key) {
            return id;
        }
        self.identity_at(key, class, Instant::now())
    }

    /// Number of currently published device blocks belonging to context class `class`.
    pub(super) fn class_count(&self, class: u8) -> usize {
        self.class_counts
            .get(usize::from(class))
            .copied()
            .unwrap_or(0)
    }

    /// Number of currently evictable (unheld, non-demoting, non-load-protected) published blocks
    /// belonging to context class `class` in O(1).
    pub(super) fn evictable_len(&self, class: u8) -> usize {
        self.evictable
            .get(usize::from(class))
            .map_or(0, BTreeSet::len)
    }

    /// Whether block `id` is currently marked held across every caching group.
    #[inline]
    pub(super) fn is_held(&self, id: usize) -> bool {
        self.entries.get(&id).is_some_and(|entry| entry.held)
    }

    /// Updates whether block `id` is currently held on every caching group, removing it from or
    /// restoring it to `Blocks::evictable[class]` in O(log N) on state transitions.
    pub(super) fn set_held(&mut self, id: usize, held: bool) {
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        if entry.held == held {
            return;
        }
        let was_evictable = entry.is_evictable();
        entry.held = held;
        let now_evictable = entry.is_evictable();
        let idx = usize::from(entry.class);
        let order_key = entry.order_key;
        if was_evictable && !now_evictable {
            self.evictable[idx].remove(&(order_key, id));
        } else if !was_evictable && now_evictable {
            self.evictable[idx].insert((order_key, id));
        }
    }

    /// Updates whether block `id` currently has an in-flight host-tier demotion (`eviction_demotes`
    /// or `storing.store.demotes()`), excluding it from `Blocks::evictable[class]` while demoting
    /// and restoring it at its preserved LRU position if the store fails without reclaiming it.
    pub(super) fn set_demoting(&mut self, id: usize, demoting: bool) {
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        if entry.demoting == demoting {
            return;
        }
        let was_evictable = entry.is_evictable();
        entry.demoting = demoting;
        let now_evictable = entry.is_evictable();
        let idx = usize::from(entry.class);
        let order_key = entry.order_key;
        if was_evictable && !now_evictable {
            self.evictable[idx].remove(&(order_key, id));
        } else if !was_evictable && now_evictable {
            self.evictable[idx].insert((order_key, id));
        }
    }

    /// Key-addressed wrapper for [`Blocks::set_demoting`].
    pub(super) fn set_demoting_by_key(&mut self, key: &Key, demoting: bool) {
        if let Some(&id) = self.ids.get(key) {
            self.set_demoting(id, demoting);
        }
    }

    /// Increments the active non-yielding host-tier load protection count for `key`, removing it
    /// from `Blocks::evictable[class]` in O(log N) on the `0 -> 1` transition.
    pub(super) fn protect_for_load(&mut self, key: &Key) {
        let Some(&id) = self.ids.get(key) else {
            return;
        };
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        let was_evictable = entry.is_evictable();
        entry.load_protected = entry.load_protected.saturating_add(1);
        if was_evictable {
            let idx = usize::from(entry.class);
            let order_key = entry.order_key;
            self.evictable[idx].remove(&(order_key, id));
        }
    }

    /// Decrements the active non-yielding host-tier load protection count for `key`, restoring it
    /// to `Blocks::evictable[class]` in O(log N) once no load pins it and it is neither held nor
    /// demoting.
    pub(super) fn unprotect_for_load(&mut self, key: &Key) {
        let Some(&id) = self.ids.get(key) else {
            return;
        };
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        if entry.load_protected == 0 {
            return;
        }
        entry.load_protected -= 1;
        if entry.is_evictable() {
            let idx = usize::from(entry.class);
            let order_key = entry.order_key;
            self.evictable[idx].insert((order_key, id));
        }
    }

    /// The identity of a published block by its key, if currently tracked.
    pub(super) fn id_of(&self, key: &Key) -> Option<usize> {
        self.ids.get(key).copied()
    }

    /// The key of a published block by its identity, if currently tracked.
    pub(super) fn key_of(&self, id: usize) -> Option<Key> {
        self.entries.get(&id).map(|entry| entry.key)
    }

    /// The number of published blocks currently tracked.
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether at least one published block is currently tracked (O(1)).
    pub(super) fn has_published(&self) -> bool {
        !self.entries.is_empty()
    }

    /// The context class recorded for block `id`, if still published.
    /// When block `id` was published, for the record of an eviction that names which blocks it
    /// took.
    pub(super) fn published_at(&self, id: usize) -> Option<Instant> {
        self.entries.get(&id).map(|entry| entry.published)
    }

    pub(super) fn class_of(&self, id: usize) -> Option<u8> {
        self.entries.get(&id).map(|entry| entry.class)
    }

    /// Next monotonically increasing block identity to be assigned to a newly published block.
    ///
    /// Any currently published block has `id < next_id()`, and any block published afterwards
    /// receives `id >= next_id()`.
    pub(super) fn next_id(&self) -> usize {
        self.next
    }

    /// O(1) lookup of `(block_id, class)` for published `key`.
    pub(super) fn id_and_class_of(&self, key: &Key) -> Option<(usize, u8)> {
        let &id = self.ids.get(key)?;
        let entry = self.entries.get(&id)?;
        Some((id, entry.class))
    }

    /// The identities of every block published and not reclaimed.
    pub(super) fn published(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.entries.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// The identities of every block published and not reclaimed in arbitrary hash-table order,
    /// avoiding an O(N log N) sort when draining large catalogues (250K+ blocks).
    pub(super) fn published_unsorted(&self) -> Vec<usize> {
        self.entries.keys().copied().collect()
    }

    /// The identity and key of every block published and not reclaimed.
    /// The published blocks of classes in `classes` (each `(block_id, key)`), in ascending block
    /// id order.
    pub(super) fn published_keys_in(&self, classes: &HashSet<u8>) -> Vec<(usize, Key)> {
        let mut pairs: Vec<(usize, Key)> = self
            .entries
            .iter()
            .filter(|(_, entry)| classes.contains(&entry.class))
            .map(|(&id, entry)| (id, entry.key))
            .collect();
        pairs.sort_unstable_by_key(|&(id, _)| id);
        pairs
    }

    /// Forgets the block `id`, returning its key and immediately removing its single slot from
    /// the class's eviction order if present.
    pub(super) fn forget(&mut self, id: usize) -> Option<Key> {
        let entry = self.entries.remove(&id)?;
        let idx = usize::from(entry.class);
        if entry.is_evictable()
            && let Some(order) = self.evictable.get_mut(idx)
        {
            order.remove(&(entry.order_key, id));
        }
        if let Some(count) = self.class_counts.get_mut(idx) {
            *count = count.saturating_sub(1);
        }
        self.ids.remove(&entry.key);
        Some(entry.key)
    }

    /// Marks published block `id` as a sub-block tail (`tokens < block_size`).
    pub(super) fn mark_tail(&mut self, id: usize) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.tail = true;
        }
    }

    /// Whether block `id` is a published sub-block tail (`tokens < block_size`).
    pub(super) fn is_tail(&self, id: usize) -> bool {
        self.entries.get(&id).is_some_and(|entry| entry.tail)
    }

    /// Whether block `id` is either a superseded decode checkpoint or a published sub-block tail
    /// (single catalogue lookup).
    pub(super) fn is_superseded_or_tail(&self, id: usize) -> bool {
        self.entries
            .get(&id)
            .is_some_and(|entry| entry.superseded || entry.tail)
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
        self.entries.get(&id).is_some_and(|entry| {
            !entry.superseded && self.is_anchored_shared_key(&entry.key, holders)
        })
    }

    /// Bounds `snapshot_anchors` by dropping entries neither currently resident on device nor kept
    /// by `keep` (for example, keys still present in the host tier).
    pub(super) fn prune_snapshot_anchors(&mut self, keep: impl Fn(&Key) -> bool) {
        let cap = self.entries.len().saturating_mul(4).max(4096);
        if self.snapshot_anchors.len() <= cap {
            return;
        }
        let ids = &self.ids;
        self.snapshot_anchors
            .retain(|snapshot, _| ids.contains_key(snapshot) || keep(snapshot));
    }

    /// Block `id` was used at `now`: a cell holding it lost its last holder (or was released),
    /// or a read found it held. Marks it unheld and moves its single slot to the newest end of the
    /// eviction order (or to its oldest end while it is a superseded decode checkpoint,
    /// [`Blocks::supersede`]), inserting it into `Blocks::evictable[class]` iff neither demoting
    /// nor load-protected.
    pub(super) fn release_at(&mut self, id: usize, now: Instant) {
        let Some((idx, old_key, superseded, was_evictable)) = self.entries.get(&id).map(|entry| {
            (
                usize::from(entry.class),
                entry.order_key,
                entry.superseded,
                entry.is_evictable(),
            )
        }) else {
            return;
        };
        let new_key = if superseded {
            self.next_front_seq()
        } else {
            self.next_back_seq()
        };
        if was_evictable {
            self.evictable[idx].remove(&(old_key, id));
        }
        let now_evictable = if let Some(entry) = self.entries.get_mut(&id) {
            entry.held = false;
            entry.order_key = new_key;
            if superseded {
                // Its last use is stated as its publication, so a relief lending the block to the
                // schedule's shortage policy orders it as old as it is placed here.
                entry.released_at = entry.published;
            } else {
                entry.released_at = now;
            }
            entry.is_evictable()
        } else {
            false
        };
        if now_evictable {
            self.evictable[idx].insert((new_key, id));
        }
    }

    /// Releases the block published under `key` at timestamp `now`, returning whether `key` was
    /// tracked in the catalogue.
    pub(super) fn release_by_key(&mut self, key: &Key, now: Instant) -> bool {
        let Some(&id) = self.ids.get(key) else {
            return false;
        };
        self.release_at(id, now);
        true
    }

    /// Whether block `id` is a superseded decode checkpoint ([`Blocks::supersede`]).
    pub(super) fn is_superseded(&self, id: usize) -> bool {
        self.entries.get(&id).is_some_and(|entry| entry.superseded)
    }

    /// The checkpoint block `id` a request's decode published was replaced by a later checkpoint
    /// of the same decode: it moves to the oldest end of the eviction order and stays there
    /// whenever its holders release it, until another request maps it ([`Blocks::reused`]).
    pub(super) fn supersede(&mut self, id: usize) {
        let Some((idx, old_key, already, was_evictable)) = self.entries.get(&id).map(|entry| {
            (
                usize::from(entry.class),
                entry.order_key,
                entry.superseded,
                entry.is_evictable(),
            )
        }) else {
            return;
        };
        if !already {
            let new_key = self.next_front_seq();
            if was_evictable {
                self.evictable[idx].remove(&(old_key, id));
                self.evictable[idx].insert((new_key, id));
            }
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.superseded = true;
                entry.order_key = new_key;
                entry.released_at = entry.published;
            }
        }
    }

    /// Another request mapped block `id`: a superseded decode checkpoint is in use again, and
    /// its next release enters it at the newest end of the eviction order.
    pub(super) fn reused(&mut self, id: usize) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.superseded = false;
        }
    }

    /// Up to `limit` blocks of context class `class` that `holders` counts no holder of, least
    /// recently used first, each with the time of its last use, skipping keys where `skip(key)`
    /// holds (for example, blocks already queued for host-tier demotion) and deferring
    /// non-superseded overwritten snapshots whose anchored appended prefix is actively shared by
    /// multiple running requests (`holders(anchor) >= 2`) behind ordinary unheld blocks.
    ///
    /// Iterates strictly `self.evictable[class]` (which excludes held, demoting, and
    /// load-protected blocks in O(log N) on state transitions). Any remaining held/skipped block
    /// (for example on multi-group schedulers where another group still holds a shared key) is
    /// only rotated when the pass actually yields victims, so zero-progress calls never churn the
    /// ordered set.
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
        let idx = usize::from(class);
        let Some(order) = self.evictable.get(idx) else {
            return oldest;
        };
        if order.is_empty() {
            return oldest;
        }
        let mut skipped = Vec::new();
        let mut deferred = Vec::new();
        let mut used = Vec::new();
        for &(_, id) in order.iter() {
            if oldest.len() >= limit {
                break;
            }
            let Some(entry) = self.entries.get(&id) else {
                continue;
            };
            let key = entry.key;
            let released = entry.released_at;
            let superseded = entry.superseded;
            if skip(&key) {
                if !superseded {
                    skipped.push(id);
                }
            } else if holders(&key) == 0 {
                let shared_branch = !superseded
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
                }
            } else if !superseded {
                used.push(id);
            }
        }
        for (id, released) in deferred {
            if oldest.len() >= limit {
                break;
            }
            oldest.push((id, released));
        }
        if oldest.is_empty() {
            // Every inspected entry was held or skipped: rotating the entire set to the back
            // preserves its exact relative order while burning O(N log N) CPU.
            return oldest;
        }
        for id in skipped {
            let Some(old_key) = self.entries.get(&id).map(|entry| entry.order_key) else {
                continue;
            };
            let new_key = self.next_back_seq();
            self.evictable[idx].remove(&(old_key, id));
            self.evictable[idx].insert((new_key, id));
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.order_key = new_key;
            }
        }
        if !used.is_empty() {
            // Reposition held/protected blocks to the back with one clock read, avoiding per-block
            // `Instant::now()` calls.
            let now = Instant::now();
            for id in used {
                let Some(old_key) = self.entries.get(&id).map(|entry| entry.order_key) else {
                    continue;
                };
                let new_key = self.next_back_seq();
                self.evictable[idx].remove(&(old_key, id));
                self.evictable[idx].insert((new_key, id));
                if let Some(entry) = self.entries.get_mut(&id) {
                    entry.order_key = new_key;
                    entry.released_at = now;
                }
            }
        }
        oldest
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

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

        // `limit == 0` yields no blocks.
        let empty = blocks.oldest_unheld_skipping(
            class,
            0,
            |k| usize::from(held_keys.contains(k)),
            |_| false,
        );
        assert!(empty.is_empty());

        // Requesting `limit == 2` returns the 2 unheld blocks in release order while preserving
        // the held blocks behind them.
        let found = blocks.oldest_unheld_skipping(
            class,
            2,
            |k| usize::from(held_keys.contains(k)),
            |_| false,
        );
        let found_ids: Vec<usize> = found.into_iter().map(|(id, _)| id).collect();
        assert_eq!(found_ids, vec![unheld_a, unheld_b]);

        // A subsequent read returns the same unheld blocks in order.
        let again = blocks.oldest_unheld_skipping(
            class,
            2,
            |k| usize::from(held_keys.contains(k)),
            |_| false,
        );
        let again_ids: Vec<usize> = again.into_iter().map(|(id, _)| id).collect();
        assert_eq!(again_ids, vec![unheld_a, unheld_b]);
        // Once the previously held blocks become unheld, they appear behind the older unheld ones.
        held_keys.remove(&key_of(1));
        held_keys.remove(&key_of(2));
        let all = blocks.oldest_unheld_skipping(
            class,
            4,
            |k| usize::from(held_keys.contains(k)),
            |_| false,
        );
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
        let three = blocks.oldest_unheld_skipping(
            snapshot_class,
            3,
            |k| holder_counts.get(k).copied().unwrap_or(0),
            |_| false,
        );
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
        let four = blocks.oldest_unheld_skipping(
            snapshot_class,
            4,
            |k| holder_counts.get(k).copied().unwrap_or(0),
            |_| false,
        );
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

    #[test]
    fn oldest_unheld_skipping_rotates_demoting_blocks_past_front() {
        let key_of = |n: u64| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            Key(bytes)
        };
        let mut blocks = Blocks::default();
        let class = 0u8;
        let ids: Vec<usize> = (0u64..100)
            .map(|n| blocks.identity(key_of(n), class))
            .collect();

        // Mark the oldest 50 blocks as currently demoting (`skip == true`).
        let demoting: HashSet<Key> = (0u64..50).map(key_of).collect();
        let first_pass = blocks.oldest_unheld_skipping(class, 2, |_| 0, |k| demoting.contains(k));
        assert_eq!(
            first_pass.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![ids[50], ids[51]]
        );

        // Second pass preserves the exact non-demoting victims, and once demoting completes
        // those earlier blocks remain available behind the non-demoting ones.
        let second_pass = blocks.oldest_unheld_skipping(class, 2, |_| 0, |k| demoting.contains(k));
        assert_eq!(
            second_pass.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![ids[50], ids[51]]
        );
        let after_demote = blocks.oldest_unheld_skipping(class, 4, |_| 0, |_| false);
        assert_eq!(
            after_demote.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![ids[50], ids[51], ids[52], ids[53]]
        );
    }

    #[test]
    fn eviction_order_keeps_single_slot_per_live_block_without_unbounded_growth() {
        let key_of = |n: u64| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            Key(bytes)
        };
        let mut blocks = Blocks::default();
        let class = 0u8;
        let ids: Vec<usize> = (0u64..64)
            .map(|n| blocks.identity(key_of(n), class))
            .collect();
        let now = Instant::now();

        // Repeatedly release, supersede, reuse, and release without any eviction pass:
        // each live block must occupy strictly one slot in the eviction order.
        for round in 0..200 {
            let id = ids[round % ids.len()];
            blocks.release_at(id, now);
            if round % 5 == 0 {
                blocks.supersede(id);
                blocks.release_at(id, now);
                blocks.reused(id);
                blocks.release_at(id, now);
            }
            assert_eq!(
                blocks.evictable[0].len(),
                blocks.class_count(class),
                "eviction order must never accumulate duplicate entries (round {round})"
            );
        }

        // Forgetting blocks immediately shrinks the eviction order to zero with no ghost entries.
        for &id in &ids[..32] {
            assert!(blocks.forget(id).is_some());
        }
        assert_eq!(blocks.class_count(class), 32);
        assert_eq!(blocks.evictable[0].len(), 32);

        for &id in &ids[32..] {
            assert!(blocks.forget(id).is_some());
        }
        assert_eq!(blocks.class_count(class), 0);
        assert!(blocks.evictable[0].is_empty());
    }

    #[test]
    fn evictable_excludes_held_demoting_and_load_protected_blocks_in_o1() {
        let key_of = |n: u64| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            Key(bytes)
        };
        let mut blocks = Blocks::default();
        let class = 0u8;
        let now = Instant::now();

        // Populate 20_000 held blocks, 300 demoting blocks, and 64 load-protected blocks.
        for n in 0u64..20_000 {
            let id = blocks.identity_at(key_of(n), class, now);
            blocks.set_held(id, true);
        }
        let demoting_ids: Vec<usize> = (20_000u64..20_300)
            .map(|n| {
                let id = blocks.identity_at(key_of(n), class, now);
                blocks.set_demoting(id, true);
                id
            })
            .collect();
        let protected_keys: Vec<Key> = (20_300u64..20_364)
            .map(|n| {
                let k = key_of(n);
                let _ = blocks.identity_at(k, class, now);
                blocks.protect_for_load(&k);
                k
            })
            .collect();

        assert_eq!(blocks.class_count(class), 20_364);
        assert_eq!(blocks.evictable_len(class), 0);

        // With zero evictable blocks, `oldest_unheld_skipping` never inspects any held/demoting
        // block.
        let inspected = std::cell::Cell::new(0usize);
        let empty = blocks.oldest_unheld_skipping(
            class,
            304,
            |_| {
                inspected.set(inspected.get() + 1);
                0
            },
            |_| {
                inspected.set(inspected.get() + 1);
                false
            },
        );
        assert!(empty.is_empty());
        assert_eq!(inspected.get(), 0);

        // Clearing demoting on one block and load-protection on another restores them into
        // `evictable` in their exact original LRU order without scanning the 20_000 held blocks.
        blocks.set_demoting(demoting_ids[5], false);
        blocks.unprotect_for_load(&protected_keys[3]);
        assert_eq!(blocks.evictable_len(class), 2);
        let found = blocks.oldest_unheld_skipping(
            class,
            4,
            |_| {
                inspected.set(inspected.get() + 1);
                0
            },
            |_| false,
        );
        assert_eq!(
            found.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![demoting_ids[5], blocks.id_of(&protected_keys[3]).unwrap()]
        );
        assert_eq!(inspected.get(), 2);

        // Releasing a held block appends it to `evictable`, and forgetting a held or demoting
        // block leaves `evictable_len` exact.
        let released_id = blocks.id_of(&key_of(42)).unwrap();
        blocks.release_at(released_id, now);
        assert_eq!(blocks.evictable_len(class), 3);
        assert!(blocks.forget(blocks.id_of(&key_of(0)).unwrap()).is_some());
        assert!(blocks.forget(demoting_ids[0]).is_some());
        assert_eq!(blocks.evictable_len(class), 3);
    }

    #[test]
    fn zero_progress_oldest_unheld_does_not_churn_order_keys() {
        let key_of = |n: u64| {
            let mut bytes = [0u8; 32];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            Key(bytes)
        };
        let mut blocks = Blocks::default();
        let class = 0u8;
        let ids: Vec<usize> = (0u64..16)
            .map(|n| blocks.identity(key_of(n), class))
            .collect();
        let before_seq = blocks.back_seq;
        let before_keys: Vec<i64> = ids.iter().map(|id| blocks.entries[id].order_key).collect();

        // When every candidate is skipped or held, `oldest_unheld_skipping` must return empty
        // without removing/re-inserting any entries or advancing `back_seq`.
        let empty_skip = blocks.oldest_unheld_skipping(class, 8, |_| 0, |_| true);
        assert!(empty_skip.is_empty());
        assert_eq!(blocks.back_seq, before_seq);
        let after_keys: Vec<i64> = ids.iter().map(|id| blocks.entries[id].order_key).collect();
        assert_eq!(after_keys, before_keys);

        let empty_held = blocks.oldest_unheld_skipping(class, 8, |_| 1, |_| false);
        assert!(empty_held.is_empty());
        assert_eq!(blocks.back_seq, before_seq);
    }
}
