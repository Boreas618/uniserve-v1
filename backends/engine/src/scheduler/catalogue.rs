//! Published prefix-cache block catalogue and LRU eviction order per context class.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::Instant;

use storage::Key;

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

    /// Whether at least one published block is currently tracked (O(1)).
    pub(super) fn has_published(&self) -> bool {
        !self.keys.is_empty()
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

#[cfg(test)]
mod tests {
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
