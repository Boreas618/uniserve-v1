//! Shared prefix-cache blocks, publishing, pinning, releases, P/D handoff (lend/import), and
//! cross-group migration.

use std::collections::{BTreeMap, HashMap, HashSet};

use hlse_core::serving::{Input, Map, Publish, Reclaim, Release};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;
use super::super::probes::{BlockEvent, DEVICE};
use super::super::types::Error;

/// A `Publish` whose commits the pool has not all answered: its token, per block its owner,
/// class, index, key and the identity the pool's answer gave it (`Some(None)`: not published),
/// and the count of commits still unanswered.
pub(in crate::scheduler) struct Publishing {
    publish: Publish,
    blocks: Vec<Committing>,
    pending: usize,
}

/// A block a `Publish` commits: its owner, class, position and key, and the identity the pool's
/// answer gave it (`Some(None)`: not published; `None`: not answered yet).
type Committing = (OwnerId, u8, u32, Key, Option<Option<usize>>);

/// A run of shared blocks an admission's `Map` names for a request's owner, from position `at`
/// of `class`, waiting for the commits of its keys (`blocking`) when it cannot be pinned yet. A
/// tail an admission continues from is a run of one key that is cloned into the owner's own pages
/// there (`clone`) rather than pinned.
pub(in crate::scheduler) struct Pinning {
    request: RequestId,
    owner: OwnerId,
    class: u8,
    at: u32,
    keys: Vec<Key>,
    clone: bool,
    blocking: HashSet<Key>,
}

/// A request's move to another group (`Migrate`) under way: the pool lends its old owner, the
/// new owner imports every position it holds, and commits the shared blocks the new group did not
/// know under their keys.
pub(in crate::scheduler) struct Moving {
    migrate: hlse_core::serving::Migrate,
    /// The old owner, lent for the import.
    from: OwnerId,
    /// What the new owner imports: `(class, first block, blocks)`.
    tables: Vec<(u8, u32, u32)>,
    /// The copied shared blocks to commit once imported, `(class, position, key)`, in the order
    /// of `Migrate::copied`, each with the identity its commit gave (`Some(None)`: not
    /// published; `None`: not answered yet).
    commits: Vec<(u8, u32, Key, Option<Option<usize>>)>,
}

impl Scheduler {
    /// `Publish`: a `Commit` of each block under its key, the block's identity learned once every
    /// commit is answered.
    pub(super) fn publish(&mut self, publish: Publish) {
        let id = RequestId(publish.request());
        let owner = self
            .cache
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner);
        let Some(owner) = owner else {
            self.take(publish.learned(Vec::new()));
            return;
        };
        // A tail holds the request's positions past its last full block; it stays the request's
        // own cell, so it names no checkpoint, no shared cell of the request and no offer.
        let tail = publish.tokens();
        let tokens = u16::try_from(tail.unwrap_or(self.block_size)).unwrap_or(u16::MAX);
        let snapshots = if tail.is_none()
            && !self.overwritten.is_empty()
            && self
                .cache
                .get(&id)
                .is_some_and(|entry| !entry.strays.is_empty())
        {
            self.cells(publish.blocks().iter().map(|(c, k, _)| (*c, *k)))
        } else {
            Vec::new()
        };
        if tail.is_none()
            && let Some(entry) = self.cache.get_mut(&id)
        {
            for place in snapshots {
                entry.strays.remove(&place);
            }
            entry.shared.reserve(publish.blocks().len());
            entry.shared.extend(
                publish
                    .blocks()
                    .iter()
                    .map(|(context, index, key)| ((*context, *index), Key(key.digest.0))),
            );
        }
        if tail.is_none()
            && self.block_events_observed()
            && let Some(first) = self.first_appended()
        {
            self.offers.extend(
                publish
                    .blocks()
                    .iter()
                    .filter(|(context, ..)| *context == first)
                    .map(|(context, index, key)| (id, *context, *index, Key(key.digest.0))),
            );
        }
        if tail.is_none()
            && !self.overwritten.is_empty()
            && let Some(first_appended) = self.first_appended()
            && let Some(entry) = self.cache.get(&id)
        {
            for (context, index, key) in publish.blocks() {
                if self
                    .contexts
                    .get(*context)
                    .is_some_and(|class| self.overwritten.contains(class))
                    && let Some(&app_key) = entry.shared.get(&(first_appended, *index))
                {
                    self.blocks.anchor_snapshot(Key(key.digest.0), app_key);
                }
            }
        }
        let group_index = usize::try_from(publish.group()).ok();
        let slot = publish.slot();
        let mut in_place = self.in_place.remove(&owner);
        let mut blocks = Vec::with_capacity(publish.blocks().len());
        let mut all_in_place = true;
        let mut adopted_own: Vec<(usize, usize, Key)> = Vec::new();
        for (context, index, key) in publish.blocks() {
            let Some(&class) = self.contexts.get(*context) else {
                continue;
            };
            let at = self.position(class, *index);
            let key = Key(key.digest.0);
            // A block the owner took in place from its lent owner was committed on the predecessor
            // already: it is published as it lies, as a commit answered `Duplicate` would be. The
            // pool takes no commit of a block the owner holds shared.
            let taken = in_place
                .as_mut()
                .is_some_and(|taken| taken.remove(&(class, at)));
            if tail.is_none() && taken {
                let identity = self.blocks.identity(key, class);
                if self.overwritten.contains(&class) {
                    self.checkpoint_published(owner, at, identity);
                }
                // When the block was already in the group's catalogue before this import commit,
                // `core::contexts` keeps the cell as `Cell::Own` (duplicate) without incrementing
                // `holder_count`, even though `Request::Take` holds a shared reference (`refs >=
                // 2`) in the BufferPool. Record it in a single batched update below so large
                // same-layout imports avoid thousands of per-block cache/holder lookups.
                let is_own_in_contexts = self
                    .serving
                    .contexts()
                    .requests()
                    .get(slot)
                    .and_then(|req| req.tab.get(*context))
                    .and_then(|row| row.get(*index))
                    .is_some_and(|cell| matches!(cell, hlse_core::contexts::Cell::Own));
                if is_own_in_contexts && group_index.is_some() {
                    adopted_own.push((*context, *index, key));
                }
                blocks.push((owner, class, at, key, Some(Some(identity))));
                continue;
            }
            all_in_place = false;
            blocks.push((owner, class, at, key, None));
            self.pair.submit(runtime::Request::Commit {
                owner,
                class,
                at,
                key,
                tokens,
                after: Vec::new(),
            });
        }
        if let Some(remaining) = in_place
            && !remaining.is_empty()
        {
            self.in_place.insert(owner, remaining);
        }
        if !adopted_own.is_empty()
            && let Some(group) = group_index
        {
            self.track_adopted_holders(id, group, &adopted_own);
        }
        if blocks.is_empty() {
            self.take(publish.learned(Vec::new()));
            return;
        }
        // Every block was pinned in place: the machine learns their identities at once, within
        // the outputs being performed. Their host tier offers were the lender's publication's.
        if all_in_place {
            let ids: Vec<usize> = blocks
                .into_iter()
                .filter_map(|block| block.4.flatten())
                .collect();
            self.take(publish.learned(ids));
            return;
        }
        let pub_id = self.next_publish;
        self.next_publish = self.next_publish.wrapping_add(1);
        let mut pending = 0usize;
        for (block_idx, &(block_owner, class, at, key, identity)) in blocks.iter().enumerate() {
            if identity.is_none() {
                pending += 1;
                self.publishing_by_commit
                    .entry((block_owner, class, at))
                    .or_default()
                    .push_back((pub_id, block_idx));
                *self.publishing_by_owner.entry(block_owner).or_insert(0) += 1;
                self.record_committing_key(key);
            }
        }
        self.publishing.insert(
            pub_id,
            Publishing {
                publish,
                blocks,
                pending,
            },
        );
    }

    /// Increments the O(1) in-flight commit count for `key`.
    fn record_committing_key(&mut self, key: Key) {
        *self.committing_keys.entry(key).or_insert(0) += 1;
    }

    /// Decrements the O(1) in-flight commit count for `key`, waking waiting pins if it reached 0.
    fn finish_committing_key(&mut self, key: Key) {
        let cleared = match self.committing_keys.get_mut(&key) {
            Some(count) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => {
                self.committing_keys.remove(&key);
                true
            }
            None => false,
        };
        if cleared {
            self.wake_pins_for_key(key);
        }
    }

    /// The request of `owner` published checkpoint `block` at column `at` of an overwritten
    /// class. Past its prompt, the checkpoint is its decode's, and supersedes the checkpoint its
    /// decode published before (`Blocks::supersede`); a prompt's checkpoints supersede nothing.
    fn checkpoint_published(&mut self, owner: OwnerId, at: u32, block: usize) {
        let block_size = self.block_size as u64;
        let Some(entry) = self
            .request_of(owner)
            .and_then(|id| self.cache.get_mut(&id))
        else {
            return;
        };
        // Column `at` holds the state after `at` blocks of positions.
        if u64::from(at).saturating_mul(block_size) <= entry.prompt.len() as u64 {
            return;
        }
        let previous = entry.decode_checkpoint.replace(block);
        if let Some(previous) = previous
            && previous != block
        {
            self.blocks.supersede(previous);
            self.pending_superseded_reclaims.push(previous);
        }
    }

    /// The pool's answer to a block's `Commit`: `Committed` and `Duplicate` publish it under its
    /// key, anything else does not. A `Publish` whose commits are all answered learns the
    /// identities of its blocks, up to the first not published.
    pub(super) fn committed(&mut self, request: &runtime::Request, completion: &Completion) {
        let runtime::Request::Commit {
            owner,
            class,
            at,
            key,
            tokens,
            ..
        } = request
        else {
            return;
        };
        let published = matches!(completion, Completion::Committed | Completion::Duplicate);
        if published {
            self.clear_evict_retry_key(key);
        }
        let identity = published.then(|| self.blocks.identity(*key, *class));
        if let Some(block) = identity {
            if usize::from(*tokens) < self.block_size {
                self.blocks.mark_tail(block);
            }
            if self.overwritten.contains(class) {
                self.checkpoint_published(*owner, *at, block);
            }
        }
        // Every page a commit names was placed by the step's `Grow` (a checkpoint as the reach
        // of its overwritten class), so a refusal is no lack of a page: the machine took the
        // block as published, and the request cannot run on a block the pool did not take. It
        // ends with the refusal's cause; its `Publish` learns the block unpublished.
        if let Completion::Refused { cause } = completion
            && let Some(id) = self.request_of(*owner)
        {
            self.refuse(
                id,
                format!(
                    "the buffer pool refused the commit of the block at position {at} of class \
                     {class}: {cause:?}"
                ),
            );
            self.perform();
        }
        // The block's event: stored on the device, or its publication ended unstored. A
        // duplicate is the block another commit stored.
        if self.block_events_observed()
            && self
                .first_appended()
                .and_then(|context| self.contexts.get(context))
                == Some(class)
        {
            match completion {
                Completion::Committed => self.block_event(BlockEvent::Changed {
                    key: key.0,
                    tiers: DEVICE,
                }),
                Completion::Duplicate => {}
                _ => self.block_event(BlockEvent::Settled { key: key.0 }),
            }
        }
        // A move's commit of a copied block.
        if let Some(moving) = self.moving.get_mut(owner)
            && let Some(commit) = moving
                .commits
                .iter_mut()
                .find(|commit| commit.0 == *class && commit.1 == *at && commit.3.is_none())
        {
            let commit_key = commit.2;
            commit.3 = Some(identity);
            let done = moving.commits.iter().all(|commit| commit.3.is_some());
            if done {
                self.moved(*owner);
            }
            self.finish_committing_key(commit_key);
            return;
        }
        let next = match self.publishing_by_commit.entry((*owner, *class, *at)) {
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let entry = slot.get_mut().pop_front();
                if slot.get().is_empty() {
                    slot.remove();
                }
                entry
            }
            std::collections::hash_map::Entry::Vacant(_) => None,
        };
        let Some((pub_id, block_idx)) = next else {
            return;
        };
        let (commit_key, completed) = {
            let Some(waiting) = self.publishing.get_mut(&pub_id) else {
                return;
            };
            let block = &mut waiting.blocks[block_idx];
            block.4 = Some(identity);
            waiting.pending = waiting.pending.saturating_sub(1);
            (block.3, waiting.pending == 0)
        };
        if let Some(count) = self.publishing_by_owner.get_mut(owner) {
            if *count <= 1 {
                self.publishing_by_owner.remove(owner);
            } else {
                *count -= 1;
            }
        }
        // Wake only the waiting pins that blocked on this key, then finish the `Publish` if all of
        // its commits have answered and flush any migration terminals waiting on this owner.
        self.finish_committing_key(commit_key);
        if completed && let Some(waiting) = self.publishing.remove(&pub_id) {
            let ids: Vec<usize> = waiting
                .blocks
                .iter()
                .map_while(|block| block.4.flatten())
                .collect();
            // The blocks published, with their identities, which the host tier's write policy
            // offers once the machine knows them; a tail is never stored.
            let request = RequestId(waiting.publish.request());
            let offered: Vec<(usize, usize, Key, usize)> = match waiting.publish.tokens() {
                Some(_) => Vec::new(),
                None => waiting
                    .publish
                    .blocks()
                    .iter()
                    .zip(&ids)
                    .map(|((context, index, key), id)| (*context, *index, Key(key.digest.0), *id))
                    .collect(),
            };
            self.take(waiting.publish.learned(ids));
            self.perform();
            self.offer(request, offered);
        }
        // The terminals that waited for these commits leave once the machine knows the blocks'
        // identities: a shrinking drain answered then reclaims every block it published.
        if !self.migrations.is_empty() {
            self.send_migrations();
        }
        self.flush_deferred_lends();
    }

    /// `Map`: the cached prefix an admission (or a resumption) continues from: a `Pin` of each
    /// run of consecutive shared blocks of a context. A map whose overwritten contexts continue a
    /// cached prefix restores the checkpoint the prefix ends at before the request's first row.
    /// A commit maps nothing: a block it fills whose key the group holds stays the request's
    /// own, so no commit gives up pages the request reads for a block the pool may no longer
    /// hold.
    pub(super) fn map(&mut self, map: &Map) {
        let id = RequestId(map.request());
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        let Some((owner, _)) = entry.owner else {
            return;
        };
        entry.reach = u32::try_from(map.reach()).unwrap_or(u32::MAX);
        if map.prefix() > 0 {
            if entry.cached == 0 {
                entry.cached = u32::try_from(map.prefix()).unwrap_or(u32::MAX);
                self.stats.prefix_cache_stats.base.hits = self
                    .stats
                    .prefix_cache_stats
                    .base
                    .hits
                    .saturating_add(map.prefix() as u64);
            }
            // The overwritten contexts continue from the checkpoint the prefix ends at: the
            // state table's column `prefix / block` ([`Scheduler::position`]).
            if !map.live().is_empty() && self.block_size > 0 {
                let checkpoint = map.prefix() / self.block_size;
                entry.restore = (checkpoint > 0)
                    .then(|| u32::try_from(checkpoint).ok())
                    .flatten();
            }
        }

        let mut runs: Vec<(u8, u32, Vec<Key>)> = Vec::new();
        let mut blocks: Vec<(usize, usize, Key)> = map
            .blocks()
            .iter()
            .map(|(context, index, key)| (*context, *index, Key(key.0)))
            .collect();
        blocks.sort_by_key(|(context, index, _)| (*context, *index));
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.shared.extend(
                blocks
                    .iter()
                    .map(|(context, index, key)| ((*context, *index), *key)),
            );
        }
        // A superseded decode checkpoint another request's prefix ends at is in use again, and
        // any mapped overwritten snapshot anchors to the appended block at the same index.
        let first_appended = self.first_appended();
        for &(context, index, key) in &blocks {
            if let Some(block) = self.blocks.id_of(&key) {
                self.blocks.reused(block);
            }
            if let Some(app_ctx) = first_appended
                && self
                    .contexts
                    .get(context)
                    .is_some_and(|class| self.overwritten.contains(class))
                && let Some(&app_key) = self
                    .cache
                    .get(&id)
                    .and_then(|entry| entry.shared.get(&(app_ctx, index)))
            {
                self.blocks.anchor_snapshot(key, app_key);
            }
        }
        // An admission's blocks its loads already put in the owner's pages are not pinned
        // again.
        let loaded: HashSet<(u8, u32)> = match self.cache.get_mut(&id) {
            Some(entry) => std::mem::take(&mut entry.loaded).into_iter().collect(),
            None => HashSet::new(),
        };
        // A block a load put in the owner's pages that the map does not reach (a block of the
        // prefix before it left the device while the load waited, so the prefix ends short of
        // it) is a position the request computes and writes: the owner gives the loaded block
        // back, which stays cached under its key, before its first step grows over that
        // position, so the step's `Grow` places a page of its own there and no write lands in
        // the loaded block (A4).
        let mapped: HashSet<(u8, u32)> = blocks
            .iter()
            .filter_map(|(context, index, _)| {
                let class = *self.contexts.get(*context)?;
                Some((class, self.position(class, *index)))
            })
            .collect();
        for &(class, at) in loaded.iter().filter(|block| !mapped.contains(block)) {
            self.pair.submit(runtime::Request::Release {
                owner,
                class,
                at,
                count: 1,
                after: Vec::new(),
            });
        }
        for (context, index, key) in blocks {
            let Some(&class) = self.contexts.get(context) else {
                continue;
            };
            let at = self.position(class, index);
            if loaded.contains(&(class, at)) {
                continue;
            }
            match runs.last_mut() {
                Some((last, start, keys))
                    if *last == class
                        && u32::try_from(keys.len())
                            .ok()
                            .and_then(|len| start.checked_add(len))
                            == Some(at) =>
                {
                    keys.push(key);
                }
                _ => runs.push((class, at, vec![key])),
            }
        }
        // Each tail the admission continues from is cloned into the owner's own pages at the
        // block where its prefix ends: the request writes its next positions into the copy.
        let clones = map.cloned().iter().filter_map(|(context, index, key)| {
            let class = *self.contexts.get(*context)?;
            Some((class, self.position(class, *index), vec![Key(key.0)], true))
        });
        let runs: Vec<(u8, u32, Vec<Key>, bool)> = runs
            .into_iter()
            .map(|(class, at, keys)| (class, at, keys, false))
            .chain(clones)
            .collect();
        let mut skipped_unmapped = false;
        for (class, at, keys, clone) in runs {
            if self.class_exceeds_mapped(class) {
                let _ = self.map_short(owner, class, at, &keys, 0);
                skipped_unmapped = true;
                continue;
            }
            // A block the machine took as published may still be committing at the pool (its
            // `Commit` waits for the batches that write it): a pin of its key would find no
            // block there. Such a run waits for those commits, and its request forms no step
            // meanwhile ([`Scheduler::holds`]).
            let blocking: HashSet<Key> = keys
                .iter()
                .copied()
                .filter(|key| self.committing(key))
                .collect();
            let run = Pinning {
                request: id,
                owner,
                class,
                at,
                keys,
                clone,
                blocking,
            };
            if !run.blocking.is_empty() {
                if let Some(entry) = self.cache.get_mut(&id) {
                    entry.pins += 1;
                }
                let pin_id = self.next_pin;
                self.next_pin = self.next_pin.wrapping_add(1);
                for &key in &run.blocking {
                    self.pin_waiters.entry(key).or_default().push(pin_id);
                }
                self.pinning.insert(pin_id, run);
            } else {
                self.pin(run);
            }
        }
        if skipped_unmapped {
            self.deferred_misses.insert(owner);
        }
    }

    /// Submits `run`'s pin. The request's batches formed meanwhile reach the executor only once
    /// the pin's answer is read ([`Entry::unanswered`]).
    fn pin(&mut self, run: Pinning) {
        let Pinning {
            request,
            owner,
            class,
            at,
            keys,
            clone,
            ..
        } = run;
        // A clone's copy fills the owner's pages at `at` before the request grows past them:
        // the pool grows no position a copy writes, so the request forms no step until the
        // copy's `Finish` is answered ([`Scheduler::holds`], [`Scheduler::copied`]).
        if clone {
            for key in keys {
                self.pair.submit(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                });
                // Its `Finish` enters the filled pages in the executor's tables when its answer
                // is read, as a pin's answer does: the request's batches wait for it.
                if let Some(entry) = self.cache.get_mut(&request) {
                    entry.pins += 1;
                    entry.unanswered += 1;
                }
                // The map settles once the clone is answered whole ([`Scheduler::copied`]).
                self.mapping_pins.insert((owner, class, at));
            }
            return;
        }
        self.pair.submit(runtime::Request::Pin {
            owner,
            class,
            at,
            keys,
        });
        if let Some(entry) = self.cache.get_mut(&request) {
            entry.unanswered += 1;
            // An admission's map holds the request until its answer, so that a map the pool
            // answers short finds it with no step formed ([`Scheduler::map_settled`]).
            entry.pins += 1;
            self.mapping_pins.insert((owner, class, at));
        }
    }

    /// The pool answered the pin of `owner`'s run at `(class, at)`. Returns whether it was an
    /// admission's map, which then holds the request no more.
    pub(super) fn map_answered(&mut self, owner: OwnerId, class: u8, at: u32) -> bool {
        if !self.mapping_pins.remove(&(owner, class, at)) {
            return false;
        }
        if let Some(entry) = self
            .request_of(owner)
            .and_then(|id| self.cache.get_mut(&id))
        {
            entry.pins = entry.pins.saturating_sub(1);
        }
        true
    }

    /// An admission's map of `owner` at `(class, at)` named `keys` and the pool pinned the first
    /// `pinned` of them: it holds no device copy of the rest, which another session sharing the
    /// regions evicted after this scheduler learned them (the pool pins up to the first key no
    /// device copy serves). The run is kept with the request's other short runs until every
    /// run of its map is answered ([`Scheduler::map_settled`]).
    ///
    /// Every short run is a miss, however often the request missed before: each miss forgets the
    /// blocks it found vanished, so the request's next map names none of them. A vanished key the
    /// machine no longer knows was forgotten already, and the miss forgets nothing for it.
    /// Returns `false` only for an owner of no request.
    pub(super) fn map_short(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: &[Key],
        pinned: usize,
    ) -> bool {
        let Some(id) = self.request_of(owner) else {
            return false;
        };
        let vanished: Vec<usize> = keys
            .iter()
            .skip(pinned)
            .filter_map(|key| self.blocks.id_of(key))
            .collect();
        let Some(entry) = self.cache.get_mut(&id) else {
            return false;
        };
        let named = u32::try_from(keys.len()).unwrap_or(u32::MAX);
        let held = u32::try_from(pinned).unwrap_or(u32::MAX);
        entry.missing.push((
            class,
            at.saturating_add(held),
            at.saturating_add(named),
            vanished,
        ));
        true
    }

    /// Whether `id` has submitted admission-map pins, clones, or takes whose answers have not
    /// been read from the buffer pool yet. Preempting while such requests are in flight would
    /// submit a `Release` before the pool's short/full `Pinned` count is known, causing
    /// `Cause::Position` refusals and stale `mapping_pins` collisions on resumption.
    pub(super) fn has_in_flight_pins(&self, id: RequestId) -> bool {
        let Some(entry) = self.cache.get(&id) else {
            return false;
        };
        if entry.unanswered > 0 {
            return true;
        }
        entry
            .owner
            .is_some_and(|(owner, _)| self.mapping_pins.iter().any(|(of, ..)| *of == owner))
    }

    /// Every run of `owner`'s admission map answered (its pins, and its clones' copies), the
    /// request goes on. With every block mapped, it forms its steps once nothing else holds it.
    /// With runs short of blocks another session evicted ([`Scheduler::map_short`]), or a tail
    /// whose clone failed ([`Scheduler::copied`]), the map is a miss: the request, which formed
    /// no step meanwhile, is preempted, giving back what it holds (the pinned blocks, not the
    /// positions the pool never pinned); the machine forgets each vanished block, keeping its
    /// host copy when the tier holds one (`Demote`; `Reclaim` otherwise), without an eviction;
    /// and the request is resumed as preempted requests are, mapping what the device and the
    /// host tier still hold and computing the rest. A request that cannot be preempted ends as
    /// for any other short pin.
    pub(super) fn map_settled(&mut self, owner: OwnerId) {
        if self.mapping_pins.iter().any(|(of, ..)| *of == owner) {
            return;
        }
        let Some(id) = self.request_of(owner) else {
            return;
        };
        // A run of the map that waits for its blocks' commits is pinned, and answered, later.
        // If a shortage already marked this request to give way and every submitted pin/clone has
        // answered, preempt it immediately without waiting for other owners' commits.
        if self.pinning.values().any(|run| run.request == id) {
            if self.yielding.contains(&id) && !self.has_in_flight_pins(id) {
                self.preempt_yielding();
            }
            return;
        }
        let missing = match self.cache.get_mut(&id) {
            Some(entry) => std::mem::take(&mut entry.missing),
            None => return,
        };
        if missing.is_empty() {
            if self.yielding.contains(&id) && !self.has_in_flight_pins(id) {
                self.preempt_yielding();
                return;
            }
            if self.cache.get(&id).is_some_and(|entry| entry.pins == 0) {
                self.release_held(id);
            }
            return;
        }
        // A request that cannot be preempted yet (its lent positions still import, or a step of
        // it is in flight) keeps the miss and forms no step ([`Scheduler::holds`]) until it can:
        // the miss is settled then ([`Scheduler::settle_deferred_misses`]).
        if !self.serving.preemptible().contains(&id.0) {
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.missing = missing;
            }
            if self.deferred_misses.insert(owner) {
                tracing::info!(
                    request = id.0,
                    "an admission's map found blocks the pool no longer holds: the request waits \
                     until it can be admitted again without them"
                );
            }
            return;
        }

        let vanished: usize = missing.iter().map(|(.., blocks)| blocks.len()).sum();
        tracing::info!(
            request = id.0,
            vanished,
            "an admission's map found blocks the pool no longer holds: the request is \
             admitted again without them"
        );
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.missed = true;
        }
        self.yielding.remove(&id);
        let spans = self.unpinned.entry(owner).or_default();
        spans.extend(
            missing
                .iter()
                .map(|(class, first, end, _)| (*class, *first, *end)),
        );
        self.preempt(id);

        let tier: std::collections::HashSet<hlse_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .map(|(digest, _)| digest)
            .collect();
        let mut evict_tier = Vec::new();
        for block in missing.into_iter().flat_map(|(.., blocks)| blocks) {
            let Some(key) = self.blocks.key_of(block) else {
                continue;
            };
            self.vanished.insert(block);
            let digest = hlse_core::key::Key(key.0);
            let class = self.blocks.class_of(block);
            let hosted =
                class.is_some_and(|c| self.hosted.contains(&c) || self.switch_hosted.contains(&c));
            if self.unfilled_loaded.remove(&key) || !hosted {
                // Either this block entered `shared` via an empty `Completion::Loaded` (neither
                // device nor host held it) or its class has no host tier attached: forget it from
                // both device and host tier so resumption cannot livelock re-loading a missing
                // block.
                self.take(Input::Reclaim { block });
                if tier.contains(&digest) {
                    evict_tier.push(digest);
                }
            } else if tier.contains(&digest) {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
        }
        if !evict_tier.is_empty() {
            self.take(Input::ForgetTier {
                digests: evict_tier,
            });
        }
        self.perform();
    }

    /// Settles each deferred miss ([`Scheduler::map_settled`]) whose request can be preempted
    /// now; a request that ended meanwhile is forgotten.
    pub(super) fn settle_deferred_misses(&mut self) {
        if self.deferred_misses.is_empty() {
            return;
        }
        let preemptible: std::collections::HashSet<u64> =
            self.serving.preemptible().into_iter().collect();
        let owners: Vec<OwnerId> = self.deferred_misses.iter().copied().collect();
        for owner in owners {
            let Some(id) = self.request_of(owner) else {
                self.deferred_misses.remove(&owner);
                continue;
            };
            if preemptible.contains(&id.0) {
                self.deferred_misses.remove(&owner);
                self.map_settled(owner);
            }
        }
    }

    /// Whether a `Commit` of `owner` waits for the pool's answer.
    pub(super) fn commits_pending(&self, owner: OwnerId) -> bool {
        self.publishing_by_owner.contains_key(&owner)
    }

    /// Sends each held migration terminal whose owner's commits have all completed.
    pub(super) fn send_migrations(&mut self) {
        let ready: Vec<RequestId> = self
            .migrations
            .iter()
            .filter(|(_, (owner, _))| !self.commits_pending(*owner))
            .map(|(id, _)| *id)
            .collect();
        for id in ready {
            if let Some((_, terminal)) = self.migrations.remove(&id) {
                self.send_event(id, terminal);
            }
        }
        self.respond_to_drain();
    }

    /// Whether a block published under `key` waits for the pool's answer to its `Commit`.
    pub(super) fn committing(&self, key: &Key) -> bool {
        self.committing_keys.contains_key(key)
    }

    /// Wakes only the waiting pins that were blocked on `key`, submitting each run whose last
    /// committing key just finished (and giving its request its held answer once all pins are
    /// submitted).
    fn wake_pins_for_key(&mut self, key: Key) {
        let Some(waiters) = self.pin_waiters.remove(&key) else {
            return;
        };
        let mut ready = Vec::new();
        for pin_id in waiters {
            if let Some(run) = self.pinning.get_mut(&pin_id) {
                run.blocking.remove(&key);
                if run.blocking.is_empty()
                    && let Some(run) = self.pinning.remove(&pin_id)
                {
                    ready.push(run);
                }
            }
        }
        let mut released = Vec::new();
        for run in ready {
            let gone = self
                .cache
                .get(&run.request)
                .is_none_or(|entry| entry.owner.map(|(owner, _)| owner) != Some(run.owner));
            if gone {
                continue;
            }
            let id = run.request;
            self.pin(run);
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.pins = entry.pins.saturating_sub(1);
                if entry.pins == 0 {
                    released.push(id);
                }
            }
        }
        for id in released {
            self.release_held(id);
        }
    }

    /// The index of the first appended context, whose blocks' events the scheduler states.
    pub(in crate::scheduler) fn first_appended(&self) -> Option<usize> {
        self.contexts
            .iter()
            .position(|class| !self.overwritten.contains(class))
    }

    /// States `event` and marks the pass for a `flush` event.
    fn block_event(&mut self, event: BlockEvent) {
        self.close_block_event(&event);
        self.block_events = true;
    }

    /// States the offers of the blocks this pass published, now that the tokens the pass
    /// committed are recorded: each block's own tokens, the key of the block before it, and its
    /// request's isolation key. An offer carries one block's tokens whatever its position, so a
    /// prompt's offers cost the scheduler and the KV event probes time linear in its length; the
    /// probes chain a block's hash from the block before it, which they were offered first.
    pub(super) fn offer_blocks(&mut self) {
        let block = self.block_size.max(1);
        for (id, context, index, key) in std::mem::take(&mut self.offers) {
            let Some(entry) = self.cache.get(&id) else {
                continue;
            };
            let generated = self
                .serving
                .requests()
                .get(id.0)
                .map_or(&[][..], |record| record.generated.as_slice());
            let start = index.saturating_mul(block);
            let tokens: Vec<u32> = entry
                .prompt
                .iter()
                .chain(generated)
                .skip(start)
                .take(block)
                .copied()
                .collect();
            if tokens.len() < block {
                continue;
            }
            let previous = index
                .checked_sub(1)
                .and_then(|before| entry.shared.get(&(context, before)))
                .map(|key| key.0);
            let event = BlockEvent::Offer {
                key: key.0,
                previous,
                position: index,
                tokens,
                isolation: entry.input.cache.isolation_key,
            };
            self.block_event(event);
        }
    }

    /// The position in the pool's table of `class` (and the device's) of the machine's cell
    /// `index` of the context of that class.
    ///
    /// An appended context's cell `i` is block `i`. An overwritten context's table holds its live
    /// page at position 0 and the checkpoint after `k` blocks at position `k` (the state table's
    /// column `k`, which `prepare_inputs` reads), while the machine numbers the snapshot after
    /// `k` blocks as its cell `k - 1`: the cell is at position `index + 1`.
    pub(super) fn position(&self, class: u8, index: usize) -> u32 {
        let index = if self.overwritten.contains(&class) {
            index.saturating_add(1)
        } else {
            index
        };
        u32::try_from(index).unwrap_or(u32::MAX)
    }

    /// The `(class, position)` of each cell `(context, index)` of an overwritten context, as
    /// [`Scheduler::position`] translates it: the checkpoints those cells name.
    fn cells(&self, cells: impl Iterator<Item = (usize, usize)>) -> Vec<(u8, u32)> {
        cells
            .filter_map(|(context, index)| {
                let class = *self.contexts.get(context)?;
                self.overwritten
                    .contains(&class)
                    .then(|| (class, self.position(class, index)))
            })
            .collect()
    }

    /// `Release`: a `Release` of each run of consecutive blocks of a context.
    pub(super) fn release(&mut self, release: &Release) {
        let id = RequestId(release.request());
        // A lent owner's cells are the lend's: the pool releases them when the lend ends.
        let Some((owner, _)) = self
            .cache
            .get(&id)
            .filter(|entry| entry.lent.is_none())
            .and_then(|entry| entry.owner)
        else {
            return;
        };
        let mut cells: Vec<(usize, usize)> = release.cells().clone();
        cells.sort_unstable();
        let home = self.homes.get(&id).copied();
        let mut unheld_shared = false;
        if let Some(entry) = self.cache.get_mut(&id) {
            let contexts = self.serving.contexts();
            // Release in descending `(context, index)` order so leaf/tail blocks enter the oldest
            // end of each class's LRU queue ahead of earlier prefix blocks (protecting block 0 of
            // a prefix hash chain when a request releases its full range together). `cells` stays
            // sorted ascending for coalesced span release below.
            for cell in cells.iter().rev() {
                if let Some((adopted_group, adopted_key)) = entry.adopted_shared.remove(cell) {
                    self.adopted_holders.decrement(adopted_group, adopted_key);
                }
                // A shared block whose cell leaves may have lost its last holder: it enters the
                // eviction order the reserve and the relief read.
                if let Some(key) = entry.shared.remove(cell)
                    && let Some(block) = self.blocks.id_of(&key)
                {
                    self.blocks.release(block);
                    if home.is_some_and(|h| {
                        self.adopted_holders
                            .effective_holder_count(contexts, h, &key)
                            == 0
                    }) {
                        unheld_shared = true;
                    }
                }
            }
        }
        if unheld_shared && let Some(home) = home {
            self.notify_group_ro_donor_freed(home);
        }
        // The checkpoints the machine releases leave the request's strays; a preempted request
        // also gives back every stray left, the checkpoints no commit snapshotted and the live
        // pages the pool placed, of none of which the machine has a cell: it computes its record
        // again when it resumes, and its next `Grow` places the live pages anew. A live page no
        // placement gave (a `Grow` answered `Shortage`) is no stray, so no release names it.
        let released = self.cells(cells.iter().copied());
        let preempted = self.serving.preempted().contains(&id.0);
        if preempted {
            // The runs of shared blocks its maps named that wait for their commits are the
            // preempted request's no more: the machine took back every cell they would enter,
            // and a pin submitted once the commit lands would map those blocks into the slot
            // again, under the positions its resumption places anew. Because these runs were
            // never submitted to the buffer pool, record their positions in `self.unpinned` so
            // the `Release` below leaves them out rather than failing with `Cause::Position`
            // (which would leave any adjacent pinned prefix stuck in the pool while
            // `PageTable::apply_request` clears it on the device).
            let mut dropped_spans = Vec::new();
            self.pinning.retain(|_, run| {
                if run.request != id {
                    return true;
                }
                let len = u32::try_from(run.keys.len()).unwrap_or(u32::MAX);
                dropped_spans.push((run.class, run.at, run.at.saturating_add(len)));
                false
            });
            // Also drain any short-pin spans recorded before preemption (for instance when a
            // yielding request preempted while another run still waited in `self.pinning`).
            self.deferred_misses.remove(&owner);
            // The checkpoint its admission's map pinned leaves with every other cell, so no row
            // restores it: a resumption's map that continues a cached prefix names the
            // checkpoint it pins anew ([`Scheduler::map`]), and one that maps none computes the
            // state from the record's start.
            if let Some(entry) = self.cache.get_mut(&id) {
                for (class, first, end, _) in std::mem::take(&mut entry.missing) {
                    dropped_spans.push((class, first, end));
                }
                entry.pins = 0;
                entry.restore = None;
            }
            if !dropped_spans.is_empty() {
                self.unpinned
                    .entry(owner)
                    .or_default()
                    .extend(dropped_spans);
            }
        }
        let mut strays: Vec<(u8, u32)> = Vec::new();
        if let Some(entry) = self.cache.get_mut(&id) {
            for place in released {
                entry.strays.remove(&place);
            }
            if preempted {
                strays = std::mem::take(&mut entry.strays).into_iter().collect();
            }
        }
        let mut runs: Vec<(u8, u32, u32)> = strays
            .into_iter()
            .map(|(class, at)| (class, at, 1))
            .collect();
        for (context, index) in cells {
            let Some(&class) = self.contexts.get(context) else {
                continue;
            };
            let at = self.position(class, index);
            match runs.last_mut() {
                Some((last, start, count))
                    if *last == class && start.checked_add(*count) == Some(at) =>
                {
                    *count += 1;
                }
                _ => runs.push((class, at, 1)),
            }
        }
        // The positions a short admission map named and the pool never pinned are not the
        // owner's: each run leaves them out.
        if let Some(unpinned) = self.unpinned.remove(&owner) {
            runs = runs
                .into_iter()
                .flat_map(|run| without(run, &unpinned))
                .collect();
        }
        let releases = runs
            .into_iter()
            .map(|(class, at, count)| runtime::Request::Release {
                owner,
                class,
                at,
                count,
                after: Vec::new(),
            });
        // A pin of the request answered after a release names positions the release took
        // enters none of them in the executor's tables (`queue`'s superseded entries).
        for release in releases {
            self.pair.submit(release);
        }
    }

    /// Notifies [`DualExpandPolicy`] that cached blocks became unheld in every dual-arena `ro`
    /// partner belonging to group `home`.
    pub(super) fn notify_group_ro_donor_freed(&mut self, home: usize) {
        let mut ro_arenas = Vec::new();
        if let Some(group) = self.groups.get(home) {
            for &class in &self.contexts {
                if let Some(&reg) = group.regions(class).first()
                    && let Some((_, ro)) = self.dual_pair(self.arena(reg))
                    && !ro_arenas.contains(&ro)
                {
                    ro_arenas.push(ro);
                }
            }
        }
        for ro in ro_arenas {
            self.expand_donor_freed(ro);
        }
    }

    /// `Reclaim`: a granted block is queued for batched eviction under its key; returns `true`
    /// when the machine granted the reclaim.
    pub(super) fn reclaimed(&mut self, reclaim: &Reclaim) -> bool {
        let vanished = self.vanished.remove(&reclaim.block());
        if !reclaim.granted() {
            return false;
        }
        if let Some(key) = self.blocks.forget(reclaim.block()) {
            self.eviction_demotes.remove(&key);
            if self.block_events_observed() {
                self.block_event(BlockEvent::Changed {
                    key: key.0,
                    tiers: 0,
                });
                self.block_event(BlockEvent::Settled { key: key.0 });
            }
            // A block whose device copy the pool no longer holds has nothing to evict.
            if vanished {
                return true;
            }
            // A store under way copies the block from its device pages, which the pool keeps
            // until the copy ends: the eviction waits for it.
            if self.storing.contains_key(&key) {
                self.behind_stores.push(key);
                return true;
            }
            self.pending_evicts.push(key);
        }
        true
    }

    /// Whether a dual-arena engine has in-flight `kv_rw -> kv_ro` publish promotions (`publishing`
    /// commits, queued `Completion::Move`s, pending empty carriers, or running batches carrying a
    /// move) whose completion lets a same-layout successor adopt the committed blocks zero-copy
    /// via `Request::Take`.
    pub(in crate::scheduler) fn has_pending_dual_promotions(&self) -> bool {
        let is_dual = self
            .context_arenas()
            .into_iter()
            .any(|arena| self.dual_pair(arena).is_some());
        if !is_dual {
            return false;
        }
        !self.publishing.is_empty()
            || self.pair.has_moves()
            || !self.pending_carriers.is_empty()
            || self.groups.iter().any(|group| group.in_flight > 0)
    }

    /// Submits any `Output::Lend`s deferred during a same-layout dual-arena drain once pending
    /// `kv_rw -> kv_ro` publish promotions finish or [`DRAIN_PROMOTION_FLUSH_CAP`] elapses.
    pub(in crate::scheduler) fn flush_deferred_lends(&mut self) {
        let now = self.clock.now();
        let ready = match self.draining.as_ref() {
            Some(drain) if !drain.deferred_lends.is_empty() => {
                !self.has_pending_dual_promotions()
                    || drain.deferred_lends_since.is_some_and(|since| {
                        now.saturating_duration_since(since)
                            >= super::super::DRAIN_PROMOTION_FLUSH_CAP
                    })
            }
            _ => false,
        };
        if !ready {
            return;
        }
        let Some(drain) = self.draining.as_mut() else {
            return;
        };
        let deferred = std::mem::take(&mut drain.deferred_lends);
        drain.deferred_lends_since = None;
        for lend in deferred {
            self.submit_lend(lend);
        }
    }

    /// `Lend` (P/D's prefill side, or a drain's lend): the owner's `Lend` for the replica that
    /// continues the request, stamped behind the batches that may still write its pages, for the
    /// deployment's lease. The machine lends only once the request's steps in flight landed, so
    /// a drain's lend marks the request's last step on this engine.
    pub(super) fn lend(&mut self, lend: hlse_core::serving::Lend) {
        // On a same-layout dual-arena lending drain (`!drain.shrink`), defer submitting
        // `Request::Lend` briefly while pending `kv_rw -> kv_ro` publish promotions complete
        // (bounded by `DRAIN_PROMOTION_FLUSH_CAP`) so newly committed GDN checkpoints and KV
        // blocks land in shared `kv_ro` before the successor runs `Request::Take`.
        if lend.drains()
            && self
                .draining
                .as_ref()
                .is_some_and(|drain| drain.lend && !drain.shrink)
            && self.has_pending_dual_promotions()
        {
            let now = self.clock.now();
            let should_defer = self.draining.as_mut().is_some_and(|drain| {
                let since = *drain.deferred_lends_since.get_or_insert(now);
                now.saturating_duration_since(since) < super::super::DRAIN_PROMOTION_FLUSH_CAP
            });
            if should_defer {
                if let Some(drain) = self.draining.as_mut() {
                    drain.deferred_lends.push(lend);
                }
                return;
            }
        }
        self.submit_lend(lend);
    }

    fn submit_lend(&mut self, lend: hlse_core::serving::Lend) {
        let id = RequestId(lend.request());
        // A drain does not lend a media request (its continuation never imports a lend:
        // `scheduler/media.rs` clears `lend`, and the daemon drops `lend` for `Request::Media`,
        // so lending would only pin a doomed 30s lease and stall drain), a request whose
        // positions are still being copied to another group (`Migrate`), or a request whose
        // overwritten live state page (position 0) was never placed on this engine (for example,
        // a request that only mapped a cached prefix and hit `Shortage` on its first `Grow`, so
        // `BufferPool::import` would fail looking up position 0). The refusal evicts it cleanly
        // without pinning a doomed lend lease.
        let Some((owner, _)) = self
            .cache
            .get(&id)
            .filter(|entry| {
                !(lend.drains()
                    && (entry.media.is_some()
                        || entry.moving
                        || !self
                            .overwritten
                            .iter()
                            .all(|&class| entry.strays.contains(&(class, 0)))))
            })
            .and_then(|entry| entry.owner)
        else {
            self.take(lend.refused());
            return;
        };
        // A drain's lend has the KV cache's lease, as a P/D lend has: the continuation imports
        // once the replica that serves next has room for its pages, which that replica's arena
        // grows into only as this epoch gives its memory back.
        let lease = u64::try_from(self.config.lease.as_nanos()).unwrap_or(u64::MAX);
        self.pair.submit(runtime::Request::Lend {
            owner,
            lease,
            after: Vec::new(),
        });
        // The wall clock in milliseconds places the stage on an epoch switch's timeline, which
        // the log's whole-second stamps cannot.
        tracing::info!(
            request = id.0,
            drains = lend.drains(),
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "a request lends its committed positions to its continuation"
        );
        self.lending.insert(owner, lend);
    }

    /// `Import` (P/D's decode side): the owner's `Import` of the positions `[base, top)` the
    /// prefill replica computed from the owner its lend names, which the pool places and fills.
    /// An appended context imports the blocks through `top`, an overwritten one its live value
    /// (position 0, the state after the lent positions) and the checkpoint the imported step's
    /// commit publishes ([`Scheduler::checkpoint`]).
    pub(super) fn import(&mut self, import: hlse_core::serving::Import) {
        let id = RequestId(import.request());
        let Some(entry) = self.cache.get(&id) else {
            self.count_import(None);
            self.take(import.failed());
            return;
        };
        let (Some((owner, _)), Some(lend)) = (entry.owner, entry.input.lend.clone()) else {
            self.count_import(None);
            self.take(import.failed());
            return;
        };
        let trace = entry.input.trace;
        // A lend of this pool runs one in-place `Take` pass first so same-layout continuations
        // zero-copy adopt shared `kv_ro` blocks even when a pre-copy holder already populated
        // private `kv_rw` blocks (`Minimal-Copy Dual-Arena Partition`); both sets are unioned in
        // `self.adopted` so `Import` copies only the remaining dirty tail.
        if self.lent_here(&lend) && !self.adoptions_done.contains(&owner) {
            self.adopt_in_place(owner, &lend, import);
            return;
        }
        // The pages are read over the first transport the session's Storage Server crosses
        // hosts by; a server that states none imports nothing, and the request computes its
        // prompt here.
        let Some(&transport) = self.transports.first() else {
            tracing::warn!(
                request = id.0,
                "the Storage Server states no handoff transport: the request computes its \
                 prompt here"
            );
            self.count_import(None);
            self.release_adopted(owner);
            self.take(import.failed());
            return;
        };
        let (base, top) = import.positions();
        let block = self.block_size.max(1);
        // The imported step's commit snapshots the state at the last block boundary below `top`,
        // as a step that computed the positions here would: the import brings that checkpoint
        // from the lender's table beside the live value.
        let checkpoint = self.checkpoint(id, base, top);
        // The positions the request's owner holds already, from a pre-copy holder it took or its
        // in-place adoption's pins, are its own: the import names only the others.
        let held = self.adopted.get(&owner);
        let mut tables: Vec<(u8, u32, u32)> = Vec::new();
        for &class in &self.contexts {
            if self.overwritten.contains(&class) {
                tables.push((class, 0, 1));
                let held = held.and_then(|held| held.get(&class));
                if checkpoint > 0 && held.is_none_or(|held| !held.contains(&checkpoint)) {
                    tables.push((class, checkpoint, 1));
                }
                continue;
            }
            let first = u32::try_from(base / block).unwrap_or(u32::MAX);
            let end = u32::try_from(top.div_ceil(block)).unwrap_or(u32::MAX);
            let held = held.and_then(|held| held.get(&class));
            tables.extend(super::precopy::lacking(held, class, first, end));
        }
        // Every position is the owner's already: nothing moves, and the step lands as imported, as a
        // copy that landed does ([`Scheduler::complete_import`]).
        if tables.is_empty() {
            self.complete_import(owner, import, &[], None);
            return;
        }
        // Every lend names the Storage Server of its lender's host when that server listens at a
        // TCP endpoint. A lend that names this scheduler's own server lies in the pool this
        // import is submitted to, which reaches it by its session and owner alone: the import
        // names no endpoint, as the pool's `Import` states a lend of its own. Naming the endpoint
        // would have this host's server borrow from itself and its Transfer Server read its own
        // registrations as another host's.
        let endpoint = lend
            .endpoint
            .filter(|at| Some(at) != self.config.storage.as_ref());
        let wire_transport = endpoint
            .as_ref()
            .map(|_| runtime::transport_from_code(transport));
        tracing::info!(
            request = id.0,
            lender = ?endpoint,
            session = lend.session,
            owner = lend.owner,
            positions = ?(base, top),
            transport = %match wire_transport {
                None => "local".to_owned(),
                Some(wire) => format!("{wire:?}"),
            },
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "a handoff's import starts"
        );
        let index = import.group() as usize;
        let needs = self.import_needs(index, &tables);
        let request = runtime::Request::Import {
            owner,
            tables,
            lender: runtime::Lender {
                endpoint,
                session: lend.session,
                owner: OwnerId(lend.owner),
            },
            // The importer's host reads the lent pages (a device copy on one host).
            push: false,
            transport,
            trace,
        };
        self.importing.insert(
            owner,
            super::super::PendingImport {
                token: import,
                request,
                began: self.clock.now(),
                submitted_at: None,
                needs,
            },
        );
        self.submit_roomed_imports();
    }

    /// Lands a completed (or zero-copy already-held) handoff import into the serving machine,
    /// clearing restore/stray state and adoption tracking uniformly across both completion paths.
    pub(super) fn complete_import(
        &mut self,
        owner: OwnerId,
        import: hlse_core::serving::Import,
        tables: &[(u8, u32, u32)],
        timing: Option<(std::time::Instant, Option<std::time::Instant>)>,
    ) {
        let id = RequestId(import.request());
        let (_, top) = import.positions();
        let record = self.cache.get(&id).map_or(0, |entry| entry.prompt.len());
        let blocks: u64 = tables.iter().map(|(_, _, count)| u64::from(*count)).sum();
        let input = if top < record {
            if let Some((began, submitted_at)) = timing {
                // The wait for room, from the import's beginning to its submission, and the copy,
                // from the submission to the pool's answer.
                let now = self.clock.now();
                let submitted = submitted_at.unwrap_or(began);
                let waited_ms = submitted.saturating_duration_since(began).as_millis() as u64;
                let elapsed_ms = now.saturating_duration_since(submitted).as_millis() as u64;
                tracing::info!(
                    request = id.0,
                    blocks,
                    waited_ms,
                    elapsed_ms,
                    realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                    "a handoff's import landed"
                );
            }
            self.count_import(Some(blocks));
            // The import wrote the state after the lent positions into each overwritten context's
            // live page: the request continues from its live page and restores no checkpoint. A
            // failed import keeps the restore, since the request then computes from the mapped
            // prefix's checkpoint.
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.restore = None;
                entry.strays.extend(
                    tables
                        .iter()
                        .filter(|(class, at, _)| *at == 0 && self.overwritten.contains(class))
                        .map(|(class, at, _)| (*class, *at)),
                );
            }
            self.adopted.remove(&owner);
            self.adoptions_done.remove(&owner);
            import.imported(Vec::new())
        } else {
            self.count_import(None);
            self.release_adopted(owner);
            import.failed()
        };
        self.take(input);
    }

    /// Per-arena byte sum of currently submitted in-flight imports.
    fn in_flight_import_needs(&self) -> HashMap<u32, u64> {
        let mut in_flight: HashMap<u32, u64> = HashMap::new();
        for pending in self.importing.values() {
            if self.serving.is_import_submitted(pending.token.request()) {
                for (&arena, &bytes) in &pending.needs {
                    *in_flight.entry(arena).or_insert(0) += bytes;
                }
            }
        }
        in_flight
    }

    /// Exact byte needs per target arena for an `Import`'s `tables` on group `index`:
    /// `BufferPool::import` always allocates into `group.regions(class)[0]` (`rw` in dual-arena
    /// mode), never across `joint_usage(rw + ro)`.
    fn import_needs(&self, index: usize, tables: &[(u8, u32, u32)]) -> HashMap<u32, u64> {
        let mut needs = HashMap::new();
        let Some(group) = self.groups.get(index) else {
            return needs;
        };
        for &(class, _, count) in tables {
            let Some(&region) = group.regions(class).first() else {
                continue;
            };
            let arena = self.arena(region);
            let bytes = u64::from(count).saturating_mul(self.class_block_bytes(class));
            if bytes > 0 {
                *needs.entry(arena).or_insert(0) += bytes;
            }
        }
        needs
    }

    /// Wakes shortage-parked imports and ready requests in `Serving` after an arena grows or pages
    /// free so they are reconsidered on the next step.
    pub(in crate::scheduler) fn wake_short_imports(&mut self) {
        self.take(Input::WakeShortage { group: None });
        self.perform();
    }

    /// Submits pending imports in `Serving::pending_import_order()` (most-progressed first) whose
    /// target arenas hold their pages now, subtracting already-submitted in-flight imports so
    /// dual-arena `rw` pipelines imports cleanly.
    ///
    /// - Any unsubmitted import (including one parked in `shortage_wait`) that has waited past
    ///   `self.config.lease` is failed cleanly so it computes its prompt here and never pins
    ///   `has_pending_imports()` (or blocks waiting non-continuations) forever.
    /// - When a pending import's nominal needs exceed current `rw` room, asks the verified
    ///   [`DualExpandPolicy`] to expand `kv_rw` (from `free_pool` or from `kv_ro` whenever `ro`
    ///   holds more than its 1-segment floor).
    /// - When no `rw` expansion was just launched and no import is in flight on its arenas, a
    ///   local cross-representation import still probes `BufferPool::import` so session-scoped
    ///   `imported_sources` deduplication can land the import without waiting on nominal full
    ///   size (and, if it genuinely falls short, `BufferPool` reclaims unheld `imported_sources`
    ///   and `import_short` parks it via `Input::DeferShortage` with zero spin).
    pub(in crate::scheduler) fn submit_roomed_imports(&mut self) {
        if !self.serving.has_pending_imports() {
            return;
        }
        let now = self.clock.now();
        let lease = self.config.lease;
        let mut expired: Vec<(u64, OwnerId)> = self
            .importing
            .iter()
            .filter_map(|(&owner, pending)| {
                let req_id = pending.token.request();
                (!self.serving.is_import_submitted(req_id)
                    && now.saturating_duration_since(pending.began) >= lease)
                    .then_some((req_id, owner))
            })
            .collect();
        expired.sort_unstable_by_key(|&(req_id, _)| req_id);
        let expired_any = !expired.is_empty();
        for (req_id, owner) in expired {
            if let Some(pending) = self.importing.remove(&owner) {
                let waited_ms = now.saturating_duration_since(pending.began).as_millis() as u64;
                tracing::warn!(
                    request = req_id,
                    waited_ms,
                    "an import waited past the lend lease for room: the request computes its \
                     prompt here"
                );
                self.count_import(None);
                self.release_adopted(owner);
                self.take(pending.token.failed());
                self.perform();
            }
        }
        if expired_any && !self.serving.has_pending_imports() {
            self.admit();
            return;
        }

        let mut in_flight = self.in_flight_import_needs();

        let order = self.serving.pending_import_order();
        let mut short_groups: Vec<usize> = Vec::new();
        for (req_id, group, top) in order {
            let index = group as usize;
            let Some(owner) = self
                .cache
                .get(&RequestId(req_id))
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner)
            else {
                continue;
            };
            let never = !self.numbered_holds(index, top, true) || self.draining.is_some();
            if never {
                if let Some(pending) = self.importing.remove(&owner) {
                    tracing::warn!(
                        request = pending.token.request(),
                        "no room will hold the pages of an import: the request computes its \
                         prompt here"
                    );
                    self.count_import(None);
                    self.release_adopted(owner);
                    self.take(pending.token.failed());
                    self.perform();
                }
                if !self.serving.has_pending_imports() {
                    self.admit();
                }
                continue;
            }
            let fits_now = self.importing.get(&owner).is_some_and(|pending| {
                pending.needs.iter().all(|(&arena, &need)| {
                    let (held, capacity) = self.allocator.usage(arena);
                    let reserved = in_flight.get(&arena).copied().unwrap_or(0);
                    need <= capacity.saturating_sub(held).saturating_sub(reserved)
                })
            });
            if !fits_now {
                let (needs, local_import, zero_in_flight) = match self.importing.get(&owner) {
                    Some(pending) => {
                        let local = matches!(
                            &pending.request,
                            runtime::Request::Import { lender, .. } if lender.endpoint.is_none()
                        );
                        let idle = pending
                            .needs
                            .keys()
                            .all(|arena| in_flight.get(arena).copied().unwrap_or(0) == 0);
                        (pending.needs.clone(), local, idle)
                    }
                    None => continue,
                };
                let expanded = self.expand_for_import_shortage(&needs, &in_flight);
                let any_expanding = needs.keys().any(|&arena| self.expand.is_expanding(arena));
                let cross_repr = self.cache.get(&RequestId(req_id)).is_some_and(|entry| {
                    entry
                        .input
                        .lend
                        .as_ref()
                        .is_some_and(|lend| lend.root != Some(self.lend_root(index)))
                });
                let probe_dedup =
                    !expanded && !any_expanding && local_import && cross_repr && zero_in_flight;
                if !probe_dedup {
                    if !short_groups.contains(&index) {
                        short_groups.push(index);
                    }
                    continue;
                }
            }
            let Some(pending) = self.importing.get_mut(&owner) else {
                continue;
            };
            for (&arena, &bytes) in &pending.needs {
                *in_flight.entry(arena).or_insert(0) += bytes;
            }
            pending.submitted_at = Some(now);
            let rpc = pending.request.clone();
            self.pair.submit(rpc);
            self.take(Input::ImportSubmitted { request: req_id });
        }
        for index in short_groups {
            self.yield_non_continuations_for_imports(index);
        }
    }

    /// Asks the verified [`DualExpandPolicy`] to expand any dual-arena mutable partner (`rw`)
    /// whose remaining free bytes fall short of an import's `needs`, whether from `free_pool` or
    /// by shifting segments across the frontier from `ro` when `ro` holds more than its 1-segment
    /// floor. Returns `true` if any `Output::ExpandArena` was emitted.
    fn expand_for_import_shortage(
        &mut self,
        needs: &HashMap<u32, u64>,
        in_flight: &HashMap<u32, u64>,
    ) -> bool {
        let mut deficits: BTreeMap<u32, u64> = BTreeMap::new();
        for (&arena, &need) in needs {
            let (held, capacity) = self.allocator.usage(arena);
            let reserved = in_flight.get(&arena).copied().unwrap_or(0);
            let avail = capacity.saturating_sub(held).saturating_sub(reserved);
            let deficit = need.saturating_sub(avail);
            if deficit == 0 {
                continue;
            }
            if let Some((rw, ro)) = self.dual_pair(arena)
                && arena == rw
                && (self.free_pool_bytes(rw, ro) > 0 || self.allocator.bytes(ro) > self.part(ro))
            {
                let entry = deficits.entry(rw).or_default();
                *entry = (*entry).max(deficit);
            }
        }
        let mut emitted = false;
        for (rw, deficit) in deficits {
            if self.request_arena_expansion(rw, deficit, false, 0) {
                emitted = true;
            }
        }
        emitted
    }

    /// The pool answered the import of `owner` short of room for its pages, which it gave up
    /// whole: park the import in `Serving` until a room-increasing completion (`Resized`, `Freed`,
    /// `Imported`, or `Evicted`) wakes it, while requesting dual-arena `rw` expansion and yielding
    /// non-continuations if needed.
    pub(super) fn import_short(&mut self, owner: OwnerId) {
        let info = self.importing.get_mut(&owner).map(|pending| {
            pending.submitted_at = None;
            (
                pending.token.request(),
                pending.token.group() as usize,
                pending.needs.clone(),
            )
        });
        if let Some((req_id, index, needs)) = info {
            self.take(Input::DeferShortage { request: req_id });
            let in_flight = self.in_flight_import_needs();
            self.expand_for_import_shortage(&needs, &in_flight);
            self.yield_non_continuations_for_imports(index);
        }
    }

    /// The table position of the checkpoint a step of request `id` over the positions
    /// `[base, top)` writes, which its commit snapshots: the state after the last whole block the
    /// step crosses (the machine's cell `k - 1`, the overwritten table's position `k`). `0`, the
    /// live page's position, when the step crosses no block's end or the request writes nothing
    /// to the cache.
    pub(super) fn checkpoint(&self, id: RequestId, base: usize, top: usize) -> u32 {
        let block = self.block_size.max(1);
        let crossed = top / block;
        let writes = self.cache.get(&id).is_some_and(|entry| entry.writes);
        if writes && crossed * block > base {
            u32::try_from(crossed).unwrap_or(u32::MAX)
        } else {
            0
        }
    }

    /// `Migrate`: request `id` moved to another group of this scheduler with every position it
    /// holds. A new owner on the new group imports each of them from the old owner, which the pool
    /// lends for it (an appended context's blocks through its committed positions, an overwritten
    /// context's live value), then commits the shared blocks the new group did not know under
    /// their keys; the old owner is the lend's from then on, released when the import ends. The
    /// request forms no step until the copy ends ([`Scheduler::moved`]); its sampling state starts
    /// again on the new group's slot.
    pub(super) fn migrate(&mut self, migrate: hlse_core::serving::Migrate) {
        let id = RequestId(migrate.request());
        let to = migrate.to() as usize;
        let computed = self.serving.view(id.0).map_or(0, |view| view.computed);
        let (Some(group), Some(entry)) = (
            self.groups.get(to).map(|group| group.id()),
            self.cache.get(&id),
        ) else {
            return;
        };
        let Some((from, _)) = entry.owner else {
            return;
        };

        // Every position the request holds, by class: appended blocks through its committed
        // positions (a windowed context's from the first block its window still reads), and
        // each overwritten context's live value the pool placed.
        let block = self.block_size.max(1);
        let mut tables: Vec<(u8, u32, u32)> = Vec::new();
        for (context, &class) in self.contexts.iter().enumerate() {
            if self.overwritten.contains(&class) {
                if entry.strays.contains(&(class, 0)) {
                    tables.push((class, 0, 1));
                }
                continue;
            }
            let window = self.windows.get(context).copied().unwrap_or(0);
            let first = if window == 0 {
                0
            } else {
                computed.saturating_sub(window) / block
            };
            let end = computed.div_ceil(block);
            if end > first {
                let at = u32::try_from(first).unwrap_or(u32::MAX);
                let count = u32::try_from(end - first).unwrap_or(u32::MAX);
                tables.push((class, at, count));
            }
        }
        // The copied shared blocks, by the cells the request holds them in.
        let shared_by_digest: HashMap<[u8; 32], (usize, usize)> = entry
            .shared
            .iter()
            .map(|(&cell, key)| (key.0, cell))
            .collect();
        let commits: Vec<(u8, u32, Key, Option<Option<usize>>)> = migrate
            .copied()
            .iter()
            .filter_map(|digest| {
                let &(context, index) = shared_by_digest.get(&digest.0)?;
                let class = *self.contexts.get(context)?;
                Some((class, self.position(class, index), Key(digest.0), None))
            })
            .collect();

        let owner = self.alloc_owner();
        self.set_entry_owner(id, owner, group);
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.moving = true;
            entry.seen = false;
            // The new owner holds nothing until its import lands; the old owner's strays are the
            // lend's, released with it.
            entry.strays.clear();
        }
        for &(_, _, key, _) in &commits {
            self.record_committing_key(key);
        }
        // The old owner, lent for the import, holds its slot row of the group it leaves until
        // the pool takes the import, which gives the lend back: the group counts it held until
        // the import is answered ([`Scheduler::detached`]).
        if let Some(home) = self.homes.get(&id).copied() {
            self.detaching.insert(from, home);
        }
        self.homes.insert(id, to);
        if let Some(joined) = self.groups.get_mut(to) {
            joined.held += 1;
        }

        let lease = u64::try_from(self.config.lease.as_nanos()).unwrap_or(u64::MAX);
        self.pair.submit(runtime::Request::Lend {
            owner: from,
            lease,
            after: Vec::new(),
        });
        self.pair.submit(runtime::Request::Attach { owner, group });
        self.moving.insert(
            owner,
            Moving {
                migrate,
                from,
                tables,
                commits,
            },
        );
    }

    /// The end of a move's copy: the machine learns the identities of the blocks committed in
    /// the new group, and the request's held answer is given.
    pub(super) fn moved(&mut self, owner: OwnerId) {
        let Some(moving) = self.moving.remove(&owner) else {
            return;
        };
        let id = RequestId(moving.migrate.request());
        let ids: Vec<usize> = moving
            .commits
            .iter()
            .map_while(|(.., identity)| identity.flatten())
            .collect();
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.moving = false;
        }
        self.take(moving.migrate.migrated(ids));
        self.perform();
        self.release_held(id);
    }

    /// An effect the machine asks only after an input this driver never gives (the host tier's
    /// `Store`/`Demote`/`Prefetch`): one that arrives is a fault of the machine's composition
    /// with this driver.
    pub(super) fn unasked(&mut self, effect: &str, request: u64) {
        self.fail(Error::Executor(format!(
            "the serving machine asked to {effect} (request {request}), which this scheduler \
             never asked of it"
        )));
    }

    /// A move's old owner `from` was lent: submits the new owner's `Import` of its positions.
    pub(super) fn move_lent(&mut self, from: OwnerId) {
        let found = self
            .moving
            .iter()
            .find(|(_, moving)| moving.from == from)
            .map(|(new, moving)| (*new, moving.tables.clone(), moving.migrate.request()));
        if let Some((new, tables, request)) = found {
            let Some(&transport) = self.transports.first() else {
                tracing::warn!(
                    request,
                    "the Storage Server states no transport: cross-group move failed"
                );
                self.move_failed(from);
                return;
            };
            self.pair.lent(from);
            let trace = self
                .cache
                .get(&RequestId(request))
                .map_or(0, |entry| entry.input.trace);
            self.pair.submit(runtime::Request::Import {
                owner: new,
                tables,
                lender: runtime::Lender {
                    endpoint: None,
                    session: self.session,
                    owner: from,
                },
                push: false,
                transport,
                trace,
            });
        }
    }

    /// A move's import on `owner` landed: commits every copied shared block under its key, or
    /// completes the move immediately if none were copied.
    pub(super) fn move_imported(&mut self, owner: OwnerId) {
        // The import placed the live page of each overwritten context it named for the new
        // owner, of which the machine has no cell.
        let moving = &self.moving[&owner];
        let live: Vec<(u8, u32)> = moving
            .tables
            .iter()
            .filter(|(class, at, _)| *at == 0 && self.overwritten.contains(class))
            .map(|(class, at, _)| (*class, *at))
            .collect();
        let moving_req = RequestId(moving.migrate.request());
        if let Some(entry) = self.cache.get_mut(&moving_req) {
            entry.strays.extend(live);
        }
        // The cross-group import released the old owner's lend on the source group; any in-place
        // adopted shared references it held on that source group are now gone.
        self.clear_adopted_holders_for_request(moving_req);
        let commits: Vec<(u8, u32, Key)> = self.moving[&owner]
            .commits
            .iter()
            .map(|(class, at, key, _)| (*class, *at, *key))
            .collect();
        if commits.is_empty() {
            self.moved(owner);
            return;
        }
        let tokens = u16::try_from(self.block_size).unwrap_or(u16::MAX);
        for (class, at, key) in commits {
            self.pair.submit(runtime::Request::Commit {
                owner,
                class,
                at,
                key,
                tokens,
                after: Vec::new(),
            });
        }
    }

    /// Handles a failed or refused `Lend`/`Import` for `owner` when it belongs to an active
    /// group migration, returning `true` if a move was matched and refused.
    pub(super) fn move_failed(&mut self, owner: OwnerId) -> bool {
        let found = self
            .moving
            .iter()
            .find(|(new, moving)| **new == owner || moving.from == owner)
            .map(|(new, moving)| (*new, moving.migrate.request()));
        let Some((new, request)) = found else {
            return false;
        };
        if let Some(moving) = self.moving.remove(&new) {
            for (_, _, key, identity) in moving.commits {
                if identity.is_none() {
                    self.finish_committing_key(key);
                }
            }
        }
        self.clear_adopted_holders_for_request(RequestId(request));
        if let Some(entry) = self.cache.get_mut(&RequestId(request)) {
            entry.moving = false;
        }
        self.refuse(
            RequestId(request),
            "the buffer pool could not copy the request's positions to another group".to_owned(),
        );
        self.perform();
        true
    }
}

/// The parts of the release run `(class, at, count)` outside every span `(class, first, end)`
/// of `spans` of its class, as runs of the same form.
fn without(run: (u8, u32, u32), spans: &[(u8, u32, u32)]) -> Vec<(u8, u32, u32)> {
    let (class, at, count) = run;
    let mut parts = vec![(at, at.saturating_add(count))];
    for &(_, first, end) in spans.iter().filter(|(of, ..)| *of == class) {
        parts = parts
            .into_iter()
            .flat_map(|(start, stop)| [(start, stop.min(first)), (start.max(end), stop)])
            .filter(|(start, stop)| start < stop)
            .collect();
    }
    parts
        .into_iter()
        .map(|(start, stop)| (class, start, stop - start))
        .collect()
}
