//! Shared prefix-cache blocks, publishing, pinning, releases, P/D handoff (lend/import), and
//! cross-group migration.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use hlse_core::Machine as _;
use hlse_core::serving::{Input, Map, Publish, Reclaim, Release, Seal};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::super::block_tracker::Pinning;
use super::super::handoff::{AfterReturn, BlockRanges, ImportPhase, ImportTransfer, MoveStage};
use super::super::probes::{BlockEvent, DEVICE};
use super::super::types::Error;
use super::super::{PendingImport, Scheduler};
use super::reserve::Places;

impl Scheduler {
    /// `Publish`: a `Commit` of each block under its key, the block's identity learned once every
    /// commit is answered.
    pub(super) fn publish(&mut self, publish: Publish) {
        if self.control.is_generation_trial() {
            self.take(publish.learned(Vec::new()));
            return;
        }
        let id = publish.request();
        let owner = self
            .requests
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
        let tokens = match tail {
            Some(n) => u16::try_from(n).unwrap_or_else(|_| self.arenas.block_tokens()),
            None => self.arenas.block_tokens(),
        };
        let snapshots = if tail.is_none()
            && !self.arenas.overwritten.is_empty()
            && self
                .requests
                .get(&id)
                .is_some_and(|entry| !entry.binding.strays.is_empty())
        {
            self.cells(publish.blocks().iter().map(|(c, k, _)| (*c, *k)))
        } else {
            Vec::new()
        };
        if tail.is_none()
            && let Some(entry) = self.requests.get_mut(&id)
        {
            for place in snapshots {
                entry.binding.strays.remove(&place);
            }
            entry.binding.shared.extend(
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
            self.blocks.offers.extend(
                publish
                    .blocks()
                    .iter()
                    .filter(|(context, ..)| *context == first)
                    .map(|(context, index, key)| (id, *context, *index, Key(key.digest.0))),
            );
        }
        if tail.is_none()
            && !self.arenas.overwritten.is_empty()
            && let Some(first_appended) = self.first_appended()
            && let Some(entry) = self.requests.get(&id)
        {
            for (context, index, key) in publish.blocks() {
                if self
                    .arenas
                    .contexts
                    .get(*context)
                    .is_some_and(|class| self.arenas.overwritten.contains(class))
                    && let Some(&app_key) = entry.binding.shared.get(&(first_appended, *index))
                {
                    self.blocks
                        .catalogue
                        .anchor_snapshot(Key(key.digest.0), app_key);
                }
            }
        }
        let first_appended = (!self.arenas.overwritten.is_empty())
            .then(|| self.first_appended())
            .flatten();
        // If any context arena of `id`'s home group holds an active handover fence AND `owner`
        // currently holds a private page overlapping that fenced range (allocated before the fence
        // arrived), immediately mark the newly published block key fenced in `Contexts` so no new
        // arrival/resumption can pin a page inside the fenced range.
        if !self.arenas.fences.is_empty()
            && let Some(&home) = self.requests.homes.get(&id)
        {
            let mut to_fence: Vec<(u32, Key)> = Vec::new();
            for (context, _, key) in publish.blocks() {
                let Some(&class) = self.arenas.contexts.get(*context) else {
                    continue;
                };
                for &region in self.groups[home].regions(class) {
                    let arena = self.arena(region);
                    if let Some(ranges) = self.arenas.fences.get(&arena)
                        && self
                            .allocator
                            .owner_has_page_in_ranges(arena, owner, ranges)
                    {
                        to_fence.push((arena, Key(key.digest.0)));
                    }
                }
            }
            for (arena, key) in to_fence {
                self.fence_arena_key(arena, key);
            }
        }
        let mut touched_first_appended = false;
        let mut in_place = self.handoff.in_place.remove(&owner);
        let mut blocks = Vec::with_capacity(publish.blocks().len());
        let mut all_in_place = true;
        let now = Instant::now();
        for (context, index, key) in publish.blocks() {
            let Some(&class) = self.arenas.contexts.get(*context) else {
                continue;
            };
            let at = self.position(class, *index);
            let key = Key(key.digest.0);
            // A block the owner took in place from its lent owner was committed on the predecessor
            // already: it is published as it lies, as a commit answered `Duplicate` would be. The
            // pool takes no commit of a block the owner holds shared.
            let taken = in_place
                .as_mut()
                .is_some_and(|taken| taken.remove_pos(class, at));
            if tail.is_none() && taken {
                let identity = self.blocks.catalogue.identity_at(key, class, now);
                if self.arenas.overwritten.contains(&class) {
                    self.checkpoint_published(owner, at, identity);
                }
                if first_appended == Some(*context) {
                    touched_first_appended = true;
                }
                blocks.push(super::super::block_tracker::Committing {
                    owner,
                    class,
                    at,
                    key,
                    identity: Some(Some(identity)),
                    in_place: true,
                });
                continue;
            }
            all_in_place = false;
            blocks.push(super::super::block_tracker::Committing {
                owner,
                class,
                at,
                key,
                identity: None,
                in_place: false,
            });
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
            self.handoff.in_place.insert(owner, remaining);
        }
        if touched_first_appended {
            self.blocks.shared_snapshot_anchors_dirty = true;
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
                .filter_map(|block| block.identity.flatten())
                .collect();
            self.note_cache_blocks(&ids);
            self.take(publish.learned(ids.clone()));
            self.sync_catalogue_held_ids(&ids);
            return;
        }
        self.blocks.publishes.insert(publish, blocks);
    }

    /// `Seal`: finalizes newly filled private blocks of a non-publishing request (`no_write = true`
    /// or `!publishing`) via `Request::Seal` so handover (`Owners`, `Follow`, `Take`) can stream or
    /// adopt them without writing to the shared prefix cache.
    pub(super) fn seal_blocks(&mut self, seal: Seal) {
        if !self.handoff.can_seal {
            return;
        }
        let id = seal.request();
        let Some(owner) = self
            .requests
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner)
        else {
            return;
        };
        let mut in_place = self.handoff.in_place.remove(&owner);
        let mut already_sealed = self.handoff.already_sealed.remove(&owner);
        for (context, index) in seal.blocks() {
            let Some(&class) = self.arenas.contexts.get(*context) else {
                continue;
            };
            let at = self.position(class, *index);
            // A block taken in place from a lent owner or already mounted as committed by a
            // handoff import/follow (`BufferPool::imported`) is finalized in the pool already.
            let skip_in_place = in_place
                .as_mut()
                .is_some_and(|taken| taken.remove_pos(class, at));
            let skip_imported = already_sealed
                .as_mut()
                .is_some_and(|sealed| sealed.remove_pos(class, at));
            if skip_in_place || skip_imported {
                continue;
            }
            self.pair.submit(runtime::Request::Seal {
                owner,
                class,
                at,
                after: Vec::new(),
            });
        }
        if let Some(remaining) = in_place
            && !remaining.is_empty()
        {
            self.handoff.in_place.insert(owner, remaining);
        }
        if let Some(remaining) = already_sealed
            && !remaining.is_empty()
        {
            self.handoff.already_sealed.insert(owner, remaining);
        }
    }

    /// Increments the O(1) in-flight commit count for `key`.
    fn record_committing_key(&mut self, key: Key) {
        self.blocks.publishes.record_key(key);
    }

    /// Decrements the O(1) in-flight commit count for `key`, waking waiting pins if it reached 0.
    fn finish_committing_key(&mut self, key: Key) {
        if self.blocks.publishes.finish_key(key) {
            self.wake_pins_for_key(key);
        }
    }

    /// The request of `owner` published checkpoint `block` at column `at` of an overwritten
    /// class. Past its prompt, the checkpoint is its decode's, and supersedes the checkpoint its
    /// decode published before (`Blocks::supersede`), immediately reclaiming that superseded
    /// checkpoint when no group holds it; a prompt's checkpoints supersede nothing.
    fn checkpoint_published(&mut self, owner: OwnerId, at: u32, block: usize) -> bool {
        let block_size = self.arenas.block_size as u64;
        let Some(entry) = self
            .request_of(owner)
            .and_then(|id| self.requests.get_mut(&id))
        else {
            return false;
        };
        // Column `at` holds the state after `at` blocks of positions.
        if u64::from(at).saturating_mul(block_size) <= entry.prompt.len() as u64 {
            return false;
        }
        let previous = entry.binding.decode_checkpoint.replace(block);
        if let Some(previous) = previous
            && previous != block
        {
            self.blocks.catalogue.supersede(previous);
            if let Some(key) = self.blocks.catalogue.key_of(previous)
                && (0..self.groups.len()).all(|group| {
                    self.serving
                        .contexts()
                        .holder_count(group, &hlse_core::key::Key(key.0))
                        == 0
                })
            {
                self.take(Input::Reclaim { block: previous });
                return true;
            }
        }
        false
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
        let identity = published.then(|| self.blocks.catalogue.identity(*key, *class));
        if let Some(block) = identity {
            if usize::from(*tokens) < self.arenas.block_size {
                self.blocks.catalogue.mark_tail(block);
            }
            if self.arenas.overwritten.contains(class)
                && self.checkpoint_published(*owner, *at, block)
            {
                self.perform();
                self.flush_evicts();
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
                .and_then(|context| self.arenas.contexts.get(context))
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
        if let Some(entry) = self.handoff.imports.get_mut(owner)
            && let ImportPhase::Moving {
                commits,
                stage: MoveStage::Committing,
                ..
            } = &mut entry.phase
            && let Some(commit) = commits
                .iter_mut()
                .find(|commit| commit.0 == *class && commit.1 == *at && commit.3.is_none())
        {
            let commit_key = commit.2;
            commit.3 = Some(identity);
            let done = commits.iter().all(|commit| commit.3.is_some());
            if done {
                self.moved(*owner);
            }
            self.finish_committing_key(commit_key);
            return;
        }
        let Some(resolved) = self
            .blocks
            .publishes
            .complete_commit(*owner, *class, *at, identity)
        else {
            return;
        };
        if resolved.key_cleared {
            self.wake_pins_for_key(resolved.key);
        }
        if let Some(waiting) = resolved.completed {
            let ids: Vec<usize> = waiting
                .blocks
                .iter()
                .map_while(|block| block.identity.flatten())
                .collect();
            // The blocks newly published (excluding blocks taken in place, whose host tier offers
            // were the lender's publication's), with their identities, which the host tier's write
            // policy offers once the machine knows them; a tail is never stored.
            let request = waiting.publish.request();
            let offered: Vec<(usize, usize, Key, usize)> = match waiting.publish.tokens() {
                Some(_) => Vec::new(),
                None => waiting
                    .publish
                    .blocks()
                    .iter()
                    .zip(&waiting.blocks)
                    .map_while(|((context, index, key), block)| {
                        let id = block.identity.flatten()?;
                        Some((!block.in_place, *context, *index, Key(key.digest.0), id))
                    })
                    .filter_map(|(should_offer, context, index, key, id)| {
                        should_offer.then_some((context, index, key, id))
                    })
                    .collect(),
            };
            self.note_cache_blocks(&ids);
            self.take(waiting.publish.learned(ids.clone()));
            self.sync_catalogue_held_ids(&ids);
            self.perform();
            if !offered.is_empty() {
                self.offer(request, offered);
            }
        }
        // The terminals that waited for these commits leave once the machine knows the blocks'
        // identities: a shrinking drain answered then reclaims every block it published.
        if !self.handoff.migrations.is_empty() {
            self.send_migrations();
        }
        self.flush_deferred_lends();
        self.note_publish_drained();
    }

    /// `Map`: the cached prefix an admission (or a resumption) continues from: a `Pin` of each
    /// run of consecutive shared blocks of a context. A map whose overwritten contexts continue a
    /// cached prefix restores the checkpoint the prefix ends at before the request's first row.
    /// A commit maps nothing: a block it fills whose key the group holds stays the request's
    /// own, so no commit gives up pages the request reads for a block the pool may no longer
    /// hold.
    pub(super) fn map(&mut self, map: &Map) {
        let id = map.request();
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        let Some((owner, _)) = entry.owner else {
            return;
        };
        entry.binding.reach = u32::try_from(map.reach()).unwrap_or(u32::MAX);
        if map.prefix() > 0 {
            if entry.binding.cached == 0 {
                entry.binding.cached = u32::try_from(map.prefix()).unwrap_or(u32::MAX);
                self.obs.stats.prefix_cache_stats.hits = self
                    .obs
                    .stats
                    .prefix_cache_stats
                    .hits
                    .saturating_add(map.prefix() as u64);
            }
            // The overwritten contexts continue from the checkpoint the prefix ends at: the
            // state table's column `prefix / block` ([`Scheduler::position`]).
            if !map.live().is_empty() && self.arenas.block_size > 0 {
                let checkpoint = map.prefix() / self.arenas.block_size;
                entry.binding.restore = (checkpoint > 0)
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
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.binding.shared.extend(
                blocks
                    .iter()
                    .map(|(context, index, key)| ((*context, *index), *key)),
            );
        }
        // A superseded decode checkpoint another request's prefix ends at is in use again, and
        // any mapped overwritten snapshot anchors to the appended block at the same index.
        let first_appended = self.first_appended();
        for &(context, index, key) in &blocks {
            if let Some(block) = self.blocks.catalogue.id_of(&key) {
                self.blocks.catalogue.reused(block);
                self.sync_catalogue_held(block);
            }
            if let Some(app_ctx) = first_appended
                && self
                    .arenas
                    .contexts
                    .get(context)
                    .is_some_and(|class| self.arenas.overwritten.contains(class))
                && let Some(&app_key) = self
                    .requests
                    .get(&id)
                    .and_then(|entry| entry.binding.shared.get(&(app_ctx, index)))
            {
                self.blocks.catalogue.anchor_snapshot(key, app_key);
            }
        }
        // An admission's blocks its loads already put in the owner's pages are not pinned
        // again.
        let loaded: HashSet<(u8, u32)> = match self.requests.get_mut(&id) {
            Some(entry) => std::mem::take(&mut entry.binding.admission.loaded)
                .into_iter()
                .collect(),
            None => HashSet::new(),
        };
        // A block a load put in the owner's pages that the map does not reach (a block of the
        // prefix before it left the device while the load waited, so the prefix ends short of
        // it) is a position the request computes and writes: the owner gives the loaded block
        // back, which stays cached under its key, before its first step grows over that
        // position, so the step's `Grow` places a page of its own there and no write lands in
        // the loaded block.
        let mapped: HashSet<(u8, u32)> = blocks
            .iter()
            .filter_map(|(context, index, _)| {
                let class = *self.arenas.contexts.get(*context)?;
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
            let Some(&class) = self.arenas.contexts.get(context) else {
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
            let class = *self.arenas.contexts.get(*context)?;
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
                if let Some(entry) = self.requests.get_mut(&id) {
                    entry.binding.admission.pins += 1;
                }
                self.blocks.pins.insert(run);
            } else {
                self.pin(run);
            }
        }
        if skipped_unmapped {
            self.blocks.deferred_misses.insert(owner);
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
                if let Some(entry) = self.requests.get_mut(&request) {
                    entry.binding.admission.pins += 1;
                    entry.binding.admission.unanswered += 1;
                }
                // The map settles once the clone is answered whole ([`Scheduler::copied`]).
                self.blocks.mapping_pins.insert((owner, class, at));
            }
            return;
        }
        self.pair.submit(runtime::Request::Pin {
            owner,
            class,
            at,
            keys,
        });
        if let Some(entry) = self.requests.get_mut(&request) {
            entry.binding.admission.unanswered += 1;
            // An admission's map holds the request until its answer, so that a map the pool
            // answers short finds it with no step formed ([`Scheduler::map_settled`]).
            entry.binding.admission.pins += 1;
            self.blocks.mapping_pins.insert((owner, class, at));
        }
    }

    /// The pool answered the pin of `owner`'s run at `(class, at)`. Returns whether it was an
    /// admission's map, which then holds the request no more.
    pub(super) fn map_answered(&mut self, owner: OwnerId, class: u8, at: u32) -> bool {
        if !self.blocks.mapping_pins.remove(&(owner, class, at)) {
            return false;
        }
        if let Some(entry) = self
            .request_of(owner)
            .and_then(|id| self.requests.get_mut(&id))
        {
            entry.binding.admission.pins = entry.binding.admission.pins.saturating_sub(1);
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
            .filter_map(|key| self.blocks.catalogue.id_of(key))
            .collect();
        let Some(entry) = self.requests.get_mut(&id) else {
            return false;
        };
        let named = u32::try_from(keys.len()).unwrap_or(u32::MAX);
        let held = u32::try_from(pinned).unwrap_or(u32::MAX);
        entry.binding.admission.missing.push((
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
        let Some(entry) = self.requests.get(&id) else {
            return false;
        };
        if entry.binding.admission.unanswered > 0 {
            return true;
        }
        entry
            .owner
            .is_some_and(|(owner, _)| self.blocks.mapping_pins.iter().any(|(of, ..)| *of == owner))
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
        if self.blocks.mapping_pins.iter().any(|(of, ..)| *of == owner) {
            return;
        }
        let Some(id) = self.request_of(owner) else {
            return;
        };
        // A run of the map that waits for its blocks' commits is pinned, and answered, later.
        // If a shortage already marked this request to give way and every submitted pin/clone has
        // answered, preempt it immediately without waiting for other owners' commits.
        if self.blocks.pins.has_pending_for(id) {
            if self.control.is_yielding(id) && !self.has_in_flight_pins(id) {
                self.preempt_yielding_one(id);
            }
            return;
        }
        let missing = match self.requests.get_mut(&id) {
            Some(entry) => std::mem::take(&mut entry.binding.admission.missing),
            None => return,
        };
        if missing.is_empty() {
            if self.control.is_yielding(id) && !self.has_in_flight_pins(id) {
                self.preempt_yielding_one(id);
                return;
            }
            if self
                .requests
                .get(&id)
                .is_some_and(|entry| entry.binding.admission.pins == 0)
            {
                self.release_held(id);
            }
            return;
        }
        // A request that cannot be preempted yet (its lent positions still import, or a step of
        // it is in flight) keeps the miss and forms no step ([`Scheduler::holds`]) until it can:
        // the miss is settled then ([`Scheduler::settle_deferred_misses`]).
        if !self.serving.preemptible().contains(&id) {
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.binding.admission.missing = missing;
            }
            if self.blocks.deferred_misses.insert(owner) {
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
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.binding.admission.missed = true;
        }
        self.control
            .take(hlse_core::serving::ControlInput::ClearYielding { request: id });
        let spans = self.blocks.unpinned.entry(owner).or_default();
        spans.extend(
            missing
                .iter()
                .map(|(class, first, end, _)| (*class, *first, *end)),
        );
        self.preempt(id);

        let mut evict_tier = Vec::new();
        for block in missing.into_iter().flat_map(|(.., blocks)| blocks) {
            let Some(key) = self.blocks.catalogue.key_of(block) else {
                continue;
            };
            self.blocks.evicts.vanished.insert(block);
            let digest = hlse_core::key::Key(key.0);
            let in_tier = self.serving.contexts().has_tier_block(&digest);
            let class = self.blocks.catalogue.class_of(block);
            let hosted = class.is_some_and(|c| {
                self.tier.hosted.contains(&c) || self.tier.switch_hosted.contains(&c)
            });
            if self.tier.unfilled_loaded.remove(&key) || !hosted {
                // Either this block entered `shared` via an empty `Completion::Loaded` (neither
                // device nor host held it) or its class has no host tier attached: forget it from
                // both device and host tier so resumption cannot livelock re-loading a missing
                // block.
                self.take(Input::Reclaim { block });
                if in_tier {
                    evict_tier.push(digest);
                }
            } else if in_tier {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
        }
        self.forget_tier(evict_tier);
        self.perform();
    }

    /// Settles each deferred miss ([`Scheduler::map_settled`]) whose request can be preempted
    /// now; a request that ended meanwhile is forgotten.
    pub(super) fn settle_deferred_misses(&mut self) {
        if self.blocks.deferred_misses.is_empty() {
            return;
        }
        let preemptible: std::collections::HashSet<RequestId> =
            self.serving.preemptible().into_iter().collect();
        let owners: Vec<OwnerId> = self.blocks.deferred_misses.iter().copied().collect();
        for owner in owners {
            let Some(id) = self.request_of(owner) else {
                self.blocks.deferred_misses.remove(&owner);
                continue;
            };
            if preemptible.contains(&id) {
                self.blocks.deferred_misses.remove(&owner);
                self.map_settled(owner);
            }
        }
    }

    /// Whether a `Commit` of `owner` waits for the pool's answer.
    pub(super) fn commits_pending(&self, owner: OwnerId) -> bool {
        self.blocks.publishes.owner_has_pending(owner)
    }

    /// Sends each held migration terminal whose owner's commits have all completed.
    pub(super) fn send_migrations(&mut self) {
        let ready: Vec<RequestId> = self
            .handoff
            .migrations
            .iter()
            .filter(|(_, (owner, _))| !self.commits_pending(*owner))
            .map(|(id, _)| *id)
            .collect();
        for id in ready {
            if let Some((_, terminal)) = self.handoff.migrations.remove(&id) {
                self.send_event(id, terminal);
            }
        }
        self.respond_to_drain();
    }

    /// Whether a block published under `key` waits for the pool's answer to its `Commit`.
    pub(super) fn committing(&self, key: &Key) -> bool {
        self.blocks.publishes.is_committing(key)
    }

    /// Wakes only the waiting pins that were blocked on `key`, submitting each run whose last
    /// committing key just finished (and giving its request its held answer once all pins are
    /// submitted).
    fn wake_pins_for_key(&mut self, key: Key) {
        let ready = self.blocks.pins.wake_key(key);
        let mut released = Vec::new();
        for run in ready {
            let gone = self
                .requests
                .get(&run.request)
                .is_none_or(|entry| entry.owner.map(|(owner, _)| owner) != Some(run.owner));
            if gone {
                continue;
            }
            let id = run.request;
            self.pin(run);
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.binding.admission.pins = entry.binding.admission.pins.saturating_sub(1);
                if entry.binding.admission.pins == 0 {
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
        self.arenas
            .contexts
            .iter()
            .position(|class| !self.arenas.overwritten.contains(class))
    }

    /// States `event` and marks the pass for a `flush` event.
    fn block_event(&mut self, event: BlockEvent) {
        self.close_block_event(&event);
        self.blocks.block_events = true;
    }

    /// States the offers of the blocks this pass published, now that the tokens the pass
    /// committed are recorded: each block's own tokens, the key of the block before it, and its
    /// request's isolation key. An offer carries one block's tokens whatever its position, so a
    /// prompt's offers cost the scheduler and the KV event probes time linear in its length; the
    /// probes chain a block's hash from the block before it, which they were offered first.
    pub(super) fn offer_blocks(&mut self) {
        let block = self.arenas.block_size.max(1);
        for (id, context, index, key) in std::mem::take(&mut self.blocks.offers) {
            let Some(entry) = self.requests.get(&id) else {
                continue;
            };
            let generated = self
                .serving
                .requests()
                .get(id)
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
                .and_then(|before| entry.binding.shared.get(&(context, before)))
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
        let index = if self.arenas.overwritten.contains(&class) {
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
                let class = *self.arenas.contexts.get(context)?;
                self.arenas
                    .overwritten
                    .contains(&class)
                    .then(|| (class, self.position(class, index)))
            })
            .collect()
    }

    /// `Release`: a `Release` of each run of consecutive blocks of a context.
    pub(super) fn release(&mut self, release: &Release) {
        let id = release.request();
        // A lent owner's cells are the lend's: the pool releases them when the lend ends.
        let Some((owner, _)) = self
            .requests
            .get(&id)
            .filter(|entry| entry.handoff.lent.is_none())
            .and_then(|entry| entry.owner)
        else {
            return;
        };
        let raw_cells = release.cells();
        let sorted_owned: Vec<(usize, usize)>;
        let cells: &[(usize, usize)] = if raw_cells.windows(2).all(|w| w[0] <= w[1]) {
            raw_cells.as_slice()
        } else {
            let mut copy = raw_cells.clone();
            copy.sort_unstable();
            sorted_owned = copy;
            sorted_owned.as_slice()
        };
        let home = self.requests.homes.get(&id).copied();
        let now = Instant::now();
        let has_bounds = !self.arenas.bounds.is_empty();
        let mut unheld_shared = false;
        let mut unheld_for_bounds: Vec<Key> = Vec::new();
        if let Some(entry) = self.requests.get_mut(&id) {
            let contexts = self.serving.contexts();
            // Release in descending `(context, index)` order so leaf/tail blocks enter the oldest
            // end of each class's LRU queue ahead of earlier prefix blocks (protecting block 0 of
            // a prefix hash chain when a request releases its full range together). `cells` stays
            // sorted ascending for coalesced span release below.
            for cell in cells.iter().rev() {
                if let Some(key) = entry.binding.shared.remove(cell) {
                    // Only touch the global LRU catalogue when the block actually drops to zero
                    // holders (or when `home` is unknown), avoiding O(shared_prefix) redundant
                    // `VecDeque` pushes and catalogue probes while sibling requests still hold the
                    // shared prefix.
                    let now_unheld = match home {
                        Some(h) => contexts.holder_count(h, &hlse_core::key::Key(key.0)) == 0,
                        None => true,
                    };
                    if now_unheld && self.blocks.catalogue.release_by_key(&key, now) {
                        if home.is_some() {
                            unheld_shared = true;
                        }
                        if has_bounds {
                            unheld_for_bounds.push(key);
                        }
                    }
                }
            }
        }
        for key in unheld_for_bounds {
            self.note_unheld_key_for_bounds(key);
        }
        // The checkpoints the machine releases leave the request's strays; a preempted request
        // also gives back every stray left, the checkpoints no commit snapshotted and the live
        // pages the pool placed, of none of which the machine has a cell: it computes its record
        // again when it resumes, and its next `Grow` places the live pages anew. A live page no
        // placement gave (a `Grow` answered `Shortage`) is no stray, so no release names it.
        let has_strays = self
            .requests
            .get(&id)
            .is_some_and(|entry| !entry.binding.strays.is_empty());
        let released = if has_strays && !self.arenas.overwritten.is_empty() {
            self.cells(cells.iter().copied())
        } else {
            Vec::new()
        };
        let preempted = self.serving.preempted().contains(&id);
        if preempted {
            // The runs of shared blocks its maps named that wait for their commits are the
            // preempted request's no more: the machine took back every cell they would enter,
            // and a pin submitted once the commit lands would map those blocks into the slot
            // again, under the positions its resumption places anew. Because these runs were
            // never submitted to the buffer pool, record their positions in `self.unpinned` so
            // the `Release` below leaves them out rather than failing with `Cause::Position`
            // (which would leave any adjacent pinned prefix stuck in the pool while
            // `PageTable::apply_request` clears it on the device).
            let mut dropped_spans = self.blocks.pins.cancel_request(id);
            // Also drain any short-pin spans recorded before preemption (for instance when a
            // yielding request preempted while another run still waited in `self.pinning`).
            self.blocks.deferred_misses.remove(&owner);
            // The checkpoint its admission's map pinned leaves with every other cell, so no row
            // restores it: a resumption's map that continues a cached prefix names the
            // checkpoint it pins anew ([`Scheduler::map`]), and one that maps none computes the
            // state from the record's start.
            if let Some(entry) = self.requests.get_mut(&id) {
                dropped_spans.extend(entry.binding.clear_on_preempt());
            }
            if !dropped_spans.is_empty() {
                self.blocks
                    .unpinned
                    .entry(owner)
                    .or_default()
                    .extend(dropped_spans);
            }
        }
        let mut strays: Vec<(u8, u32)> = Vec::new();
        if let Some(entry) = self.requests.get_mut(&id) {
            for place in released {
                entry.binding.strays.remove(&place);
            }
            if preempted {
                strays = std::mem::take(&mut entry.binding.strays)
                    .into_iter()
                    .collect();
            }
        }
        let mut runs: Vec<(u8, u32, u32)> = strays
            .into_iter()
            .map(|(class, at)| (class, at, 1))
            .collect();
        for &(context, index) in cells {
            let Some(&class) = self.arenas.contexts.get(context) else {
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
        if let Some(unpinned) = self.blocks.unpinned.remove(&owner) {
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
        let mut submitted_release = false;
        for release in releases {
            self.pair.submit(release);
            submitted_release = true;
        }
        if unheld_shared && let Some(home) = home {
            if submitted_release {
                self.arenas.ro_releasing_owners.insert(owner, home);
            }
            self.notify_group_ro_donor_freed(home);
        }
    }

    /// Notifies [`DualExpandPolicy`] that cached blocks became unheld in every dual-arena `ro`
    /// partner belonging to group `home`.
    pub(super) fn notify_group_ro_donor_freed(&mut self, home: usize) {
        let mut ro_arenas = Vec::new();
        if let Some(group) = self.groups.get(home) {
            for &class in &self.arenas.contexts {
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
        let vanished = self.blocks.evicts.vanished.remove(&reclaim.block());
        if !reclaim.granted() {
            return false;
        }
        if let Some(key) = self.blocks.catalogue.forget(reclaim.block()) {
            self.clear_eviction_demote(&key);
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
            if self.tier.storing.contains_key(&key) {
                if let Some(group_idx) = reclaim.group() {
                    self.blocks.evicts.record_group(key, group_idx);
                }
                let is_maintenance = self.blocks.evicts.maintenance.contains(&key);
                self.tier
                    .behind_stores
                    .entry(key)
                    .and_modify(|maint| *maint &= is_maintenance)
                    .or_insert(is_maintenance);
                return true;
            }
            if let Some(group_idx) = reclaim.group() {
                self.blocks.evicts.record_group(key, group_idx);
            }
            self.blocks.evicts.pending_evicts.push(key);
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
        !self.blocks.publishes.is_empty()
            || self.pair.has_moves()
            || self.control.has_pending_carriers()
            || self.groups.iter().any(|group| group.in_flight > 0)
    }

    /// Submits any `Output::Lend`s deferred during a same-layout dual-arena drain once pending
    /// `kv_rw -> kv_ro` publish promotions finish.
    pub(in crate::scheduler) fn flush_deferred_lends(&mut self) {
        let ready =
            !self.control.drain_deferred_lends_is_empty() && !self.has_pending_dual_promotions();
        if !ready {
            return;
        }
        self.control
            .take(hlse_core::serving::ControlInput::FlushDeferredLends);
        let mut deferred = Vec::new();
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::SubmitLend(lend) = out {
                deferred.push(lend);
            }
        }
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
        // `Request::Lend` strictly until pending `kv_rw -> kv_ro` publish promotions settle so
        // newly committed recurrent-state checkpoints and KV blocks land in shared `kv_ro` before
        // the successor runs `Request::Take`.
        let defer_for_promotions = self.has_pending_dual_promotions();
        self.control
            .take(hlse_core::serving::ControlInput::SubmitOrDeferLend {
                lend,
                defer_for_promotions,
            });
        let mut ready = Vec::new();
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::SubmitLend(lend) = out {
                ready.push(lend);
            }
        }
        for lend in ready {
            self.submit_lend(lend);
        }
    }

    fn submit_lend(&mut self, lend: hlse_core::serving::Lend) {
        let id = lend.request();
        // A drain does not lend a media request (its continuation never imports a lend:
        // `scheduler/media.rs` clears `lend`, and the daemon drops `lend` for `Request::Media`,
        // so lending would only pin a doomed 30s lease and stall drain), a request whose
        // positions are still being copied to another group (`Migrate`), or a request whose
        // overwritten live state page (position 0) was never placed on this engine (for example,
        // a request that only mapped a cached prefix and hit `Shortage` on its first `Grow`, so
        // `BufferPool::import` would fail looking up position 0). The refusal evicts it cleanly
        // without pinning a doomed lend lease.
        // A hand over's lend migrates the request as a drain's does, and is refused alike.
        let migrates = lend.drains() || self.lends_for_hand(id);
        let Some((owner, _)) = self
            .requests
            .get(&id)
            .filter(|entry| {
                !(migrates
                    && (entry.media.is_some()
                        || entry.handoff.moving
                        || !self
                            .arenas
                            .overwritten
                            .iter()
                            .all(|&class| entry.binding.strays.contains(&(class, 0)))))
            })
            .and_then(|entry| entry.owner)
        else {
            self.hand_lent(id, None);
            self.take(lend.refused());
            return;
        };
        // A drain's lend has the KV cache's lease, as a P/D lend has: the continuation imports
        // once the replica that serves next has room for its pages, which that replica's arena
        // grows into only as this epoch gives its memory back.
        let lease = self.policy.config.lease.map_or(u64::MAX, |duration| {
            u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
        });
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
        self.handoff.lending.insert(owner, lend);
    }

    /// `Import` (P/D's decode side): the owner's `Import` of the positions `[base, top)` the
    /// prefill replica computed from the owner its lend names, which the pool places and fills.
    /// An appended context imports the blocks through `top`, an overwritten one its live value
    /// (position 0, the state after the lent positions) and the checkpoint the imported step's
    /// commit publishes ([`Scheduler::checkpoint`]).
    pub(super) fn import(&mut self, import: hlse_core::serving::Import) {
        let id = import.request();
        // The request ended before its import reached the pool (a cancellation while its lent
        // blocks were taken in place): the import is given up, and its lend answered.
        if self.serving.view(id).is_none() {
            let owner = self
                .requests
                .get(&id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner);
            match owner {
                Some(owner) => self.give_up_import(owner, import),
                None => self.take(import.failed()),
            }
            return;
        }
        let Some(entry) = self.requests.get(&id) else {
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
        // private `kv_rw` blocks; both sets are unioned in `self.adopted` so `Import` copies only
        // the remaining dirty tail.
        if self.lent_here(&lend) && !self.handoff.adoptions_done.contains(&owner) {
            self.adopt_in_place(owner, &lend, import);
            return;
        }
        let (base, top) = import.positions();
        let block = self.arenas.block_size.max(1);
        // The imported step's commit snapshots the state at the last block boundary below `top`,
        // as a step that computed the positions here would: the import brings that checkpoint
        // from the lender's table beside the live value.
        let checkpoint = self.checkpoint(id, base, top);
        // The positions the request's owner holds already, from a pre-copy holder it took or its
        // in-place adoption's pins, are its own: the import names only the others.
        let held = self.handoff.adopted.get(&owner);
        let mut tables: Vec<(u8, u32, u32)> = Vec::new();
        for &class in &self.arenas.contexts {
            if self.arenas.overwritten.contains(&class) {
                tables.push((class, 0, 1));
                if checkpoint > 0 && held.is_none_or(|held| !held.contains(class, checkpoint)) {
                    tables.push((class, checkpoint, 1));
                }
                continue;
            }
            let first = u32::try_from(base / block).unwrap_or(u32::MAX);
            let end = u32::try_from(top.div_ceil(block)).unwrap_or(u32::MAX);
            tables.extend(super::precopy::lacking(held, class, first, end));
        }
        // The pages are read over the first transport the session's Storage Server crosses
        // hosts by; a server that states none imports nothing when bytes must copy, and the
        // request computes its prompt here. Either way the lend is answered: when `tables` is
        // empty (every prompt block was already streamed or adopted), or when no transport
        // copies them, the zero-page `Request::Import` is submitted so the Storage Server
        // explicitly returns the standing lend (same-host `give_back` or cross-host
        // `Request::Return`), which with no lease nothing else ends.
        let transport = match self.handoff.transports.first().copied() {
            Some(transport) => transport,
            None if tables.is_empty() => runtime::TransportCode(0),
            None => {
                tracing::warn!(
                    request = id.0,
                    "the Storage Server states no handoff transport: the lend is returned and \
                     the request computes its prompt here"
                );
                let request = runtime::Request::Import {
                    owner,
                    tables,
                    lender: self.runtime_lender(&lend),
                    follow: false,
                    transport: runtime::TransportCode(0),
                    trace,
                };
                self.return_failed_handoff(
                    owner,
                    import.group() as usize,
                    Some((lend.session, OwnerId(lend.owner))),
                    import,
                    request,
                );
                return;
            }
        };
        // Every lend names the Storage Server of its lender's host when that server listens at a
        // TCP endpoint. A lend that names this scheduler's own server lies in the pool this
        // import is submitted to, which reaches it by its session and owner alone: the import
        // names no endpoint, as the pool's `Import` states a lend of its own. Naming the endpoint
        // would have this host's server borrow from itself and its Transfer Server read its own
        // registrations as another host's.
        let endpoint = lend
            .endpoint
            .filter(|at| Some(at) != self.policy.config.storage.as_ref());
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
                Some(Some(wire)) => format!("{wire:?}"),
                Some(None) => format!("unknown({})", transport.0),
            },
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "a handoff's import starts"
        );
        let index = import.group() as usize;
        let places = self.import_places(index, &tables);
        let needs = places.bytes();
        let request = runtime::Request::Import {
            owner,
            tables,
            lender: runtime::Lender {
                endpoint,
                session: lend.session,
                owner: OwnerId(lend.owner),
            },
            // The importer's host reads the lent pages (a device copy on one host).
            follow: false,
            transport,
            trace,
        };
        self.handoff.imports.insert(
            owner,
            PendingImport {
                owner,
                home: index,
                lender: Some((lend.session, OwnerId(lend.owner))),
                held: BlockRanges::default(),
                phase: ImportPhase::Handoff {
                    token: import,
                    transfer: ImportTransfer {
                        request,
                        began: self.clock.now(),
                        submitted_at: None,
                        shortage_wait: false,
                        places,
                        needs,
                        submitted_avail: Vec::new(),
                    },
                },
            },
        );
        self.submit_roomed_imports();
    }

    /// `Return` (the borrower's side of a lend): the request imports none of the positions its
    /// lend holds, because the lend holds none or the request maps them all, so no import of the
    /// machine names the lend and it would stand at its lender, whose drain waits for an answer
    /// to every lend it made. The request's owner submits the zero-page `Request::Import` that
    /// has the Storage Server give the lend back (same-host `give_back` or cross-host
    /// `Request::Return`), as an import whose every block was taken in place does. The owner
    /// takes no other request until the pool answered, and the machine asks the model about the
    /// request only then ([`hlse_core::serving::Return::returned`]).
    pub(super) fn give_lend_back(&mut self, token: hlse_core::serving::Return) {
        let id = token.request();
        let named = self.requests.get(&id).and_then(|entry| {
            let (owner, _) = entry.owner?;
            let lend = entry.input.lend.clone()?;
            Some((owner, lend, entry.input.trace))
        });
        let Some((owner, lend, trace)) = named else {
            self.take(token.returned());
            return;
        };

        // The positions the owner holds from a pre-copy holder it took are not the request's:
        // it computes its positions here, and its steps' `Grow`s place them anew.
        self.release_adopted(owner);

        let lender = self.runtime_lender(&lend);
        let transport = self
            .handoff
            .transports
            .first()
            .copied()
            .unwrap_or(runtime::TransportCode(0));
        tracing::info!(
            request = id.0,
            session = lend.session,
            owner = lend.owner,
            tokens = lend.tokens,
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "a handoff's lend is returned: the request imports none of its positions"
        );
        self.pair.submit(runtime::Request::Import {
            owner,
            tables: Vec::new(),
            lender,
            follow: false,
            transport,
            trace,
        });
        self.handoff.imports.insert(
            owner,
            PendingImport {
                owner,
                home: token.group() as usize,
                lender: Some((lend.session, OwnerId(lend.owner))),
                held: BlockRanges::default(),
                phase: ImportPhase::Returning {
                    then: AfterReturn::Resume(token),
                },
            },
        );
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
        let id = import.request();
        let (_, top) = import.positions();
        let record = self.requests.get(&id).map_or(0, |entry| entry.prompt.len());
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
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.binding.restore = None;
                entry.binding.strays.extend(
                    tables
                        .iter()
                        .filter(|(class, at, _)| {
                            *at == 0 && self.arenas.overwritten.contains(class)
                        })
                        .map(|(class, at, _)| (*class, *at)),
                );
                // When a lending handoff (such as a same-layout `lent_here` drain migration)
                // bypassed `Map` via `skip_reading_prefix_cache`, `count_admitted` still counted
                // `prompt.len() - 1` into `prefix_cache_stats.queries`. Credit the preserved
                // `0..top` tokens into `entry.binding.cached` and `prefix_cache_stats.hits` (only
                // the delta above any tokens `Map` already credited, so hits stay bounded by
                // queries and never double-count).
                let preserved = u32::try_from(top).unwrap_or(u32::MAX);
                let added_hits = preserved.saturating_sub(entry.binding.cached);
                if added_hits > 0 {
                    entry.binding.cached = preserved;
                    self.obs.stats.prefix_cache_stats.hits = self
                        .obs
                        .stats
                        .prefix_cache_stats
                        .hits
                        .saturating_add(u64::from(added_hits));
                }
            }
            let adopted_ranges: Vec<hlse_core::serving::CellRange> = self
                .handoff
                .in_place
                .get(&owner)
                .map(|ranges| {
                    self.arenas
                        .contexts
                        .iter()
                        .enumerate()
                        .filter(|(_, class)| !self.arenas.overwritten.contains(class))
                        .flat_map(|(context, &class)| {
                            ranges.class_runs(class).map(move |(start, end)| {
                                hlse_core::serving::CellRange {
                                    context,
                                    start: start as usize,
                                    end: end as usize,
                                }
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            let writes = self
                .requests
                .get(&id)
                .is_none_or(|entry| entry.binding.writes);
            let adopted_sealed = self.handoff.adopted.remove(&owner);
            self.handoff.adoptions_done.remove(&owner);
            if !writes {
                let block = self.arenas.block_size.max(1);
                let full_end = u32::try_from(top / block).unwrap_or(u32::MAX);
                let mut sealed = adopted_sealed.unwrap_or_default();
                for &(class, at, count) in tables {
                    if self.arenas.overwritten.contains(&class) || count == 0 {
                        continue;
                    }
                    let end = at.saturating_add(count).min(full_end);
                    if end > at {
                        sealed.insert_range(class, at, end - at);
                    }
                }
                if !sealed.is_empty() {
                    self.handoff.already_sealed.insert(owner, sealed);
                }
            }
            import.imported(Vec::new(), adopted_ranges)
        } else {
            self.count_import(None);
            self.release_adopted(owner);
            import.failed()
        };
        self.take(input);
    }

    /// Per-arena byte sum of currently submitted in-flight imports across both cross-replica
    /// handoffs and intra-engine group migrations.
    pub(super) fn in_flight_import_needs(&self) -> HashMap<u32, u64> {
        let mut in_flight: HashMap<u32, u64> = HashMap::new();
        for pending in self.handoff.imports.values() {
            if let Some(transfer) = pending.transfer()
                && transfer.submitted_at.is_some()
            {
                for (&arena, &bytes) in &transfer.needs {
                    *in_flight.entry(arena).or_insert(0) += bytes;
                }
            }
        }
        in_flight
    }

    /// Per-size-class page demand of currently submitted in-flight imports across both
    /// cross-replica handoffs and intra-engine group migrations.
    pub(super) fn in_flight_import_places(&self) -> Places {
        let mut in_flight = Places::default();
        for pending in self.handoff.imports.values() {
            if let Some(transfer) = pending.transfer()
                && transfer.submitted_at.is_some()
            {
                in_flight.add_all(&transfer.places, 1);
            }
        }
        in_flight
    }

    /// Per-size-class page demand targeting `arena` across all active unsubmitted (room-waiting
    /// or shortage-parked) `ImportTransfer`s, skipping cancelled cross-replica handoffs whose
    /// request has already left `Serving`.
    pub(in crate::scheduler) fn unsubmitted_import_places_in(&self, arena: u32) -> Places {
        let mut places = Places::default();
        for pending in self.handoff.imports.values() {
            match &pending.phase {
                ImportPhase::Handoff { token, transfer }
                    if transfer.submitted_at.is_none()
                        && self.serving.view(token.request()).is_some() =>
                {
                    places.add_all(&transfer.places.for_arena(arena), 1);
                }
                ImportPhase::Moving {
                    stage: MoveStage::Importing(transfer),
                    ..
                } if transfer.submitted_at.is_none() => {
                    places.add_all(&transfer.places.for_arena(arena), 1);
                }
                _ => {}
            }
        }
        places
    }

    /// Exact per-size-class page demand per target arena for an `Import`'s `tables` on group
    /// `index`: `BufferPool::import` always allocates into `group.regions(class)[0]` (`rw` in
    /// dual-arena mode), never across `joint_usage(rw + ro)`.
    fn import_places(&self, index: usize, tables: &[(u8, u32, u32)]) -> Places {
        let mut places = Places::default();
        for &(class, _, count) in tables {
            if count > 0
                && let Some(each) = self.class_places(index, class)
            {
                places.add_all(&each, u64::from(count));
            }
        }
        places
    }

    /// Whether `places` fits right now alongside `in_flight_places` under the native slab
    /// allocator's per-`(arena, bytes, align)` slot capacity (`Fit::now`), falling back to raw
    /// per-arena byte subtraction only for custom WebAssembly allocators.
    fn import_fits_now(
        &self,
        places: &Places,
        needs: &HashMap<u32, u64>,
        in_flight_places: &Places,
        in_flight: &HashMap<u32, u64>,
    ) -> bool {
        if places.is_empty() {
            return true;
        }
        let mut combined = in_flight_places.clone();
        combined.add_all(places, 1);
        if let Some(room_now) = self.room_readonly_places(&combined) {
            return combined.beyond(&room_now).is_empty();
        }
        needs.iter().all(|(&arena, &need)| {
            let (held, capacity) = self.allocator.usage(arena);
            let reserved = in_flight.get(&arena).copied().unwrap_or(0);
            need <= capacity.saturating_sub(held).saturating_sub(reserved)
        })
    }

    /// Wakes shortage-parked imports (both cross-replica handoffs and intra-engine group moves)
    /// and ready requests in `Serving` after an arena grows or pages free so they are reconsidered
    /// on the next step.
    pub(in crate::scheduler) fn wake_short_imports(&mut self) {
        for entry in self.handoff.imports.values_mut() {
            if let Some(transfer) = entry.transfer_mut() {
                transfer.shortage_wait = false;
            }
        }
        self.take(Input::WakeShortage { group: None });
        self.perform();
    }

    /// Whether `input` is a cross-epoch drain continuation carrying a standing lend (as opposed to
    /// a same-epoch P/D `MigrationCause::Handoff` whose `resume.epoch == self.policy.epoch`). Only
    /// cross-epoch drain continuations should trigger `Output::DrainFailed` (`FaultKind::Drain`)
    /// so an oversized same-epoch P/D client request never rolls back an unrelated `Stage::Trial`.
    pub(super) fn is_cross_epoch_handoff(&self, input: &proto::request::GenerationRequest) -> bool {
        input.lend.is_some()
            && input
                .cache
                .resume
                .as_ref()
                .is_some_and(|resume| resume.epoch != self.policy.epoch)
    }

    /// Whether request `req_id` is currently tracked as a cross-epoch drain continuation.
    pub(super) fn is_cross_epoch_request(&self, req_id: RequestId) -> bool {
        self.requests
            .get(&req_id)
            .is_some_and(|entry| self.is_cross_epoch_handoff(&entry.input))
    }

    /// Normalizes a `proto::request::Lend` into a storage runtime `Lender` (`endpoint: None` when
    /// it names this scheduler's own Storage Server).
    fn runtime_lender(&self, lend: &proto::request::Lend) -> runtime::Lender {
        let endpoint = lend
            .endpoint
            .clone()
            .filter(|at| Some(at) != self.policy.config.storage.as_ref());
        runtime::Lender {
            endpoint,
            session: lend.session,
            owner: OwnerId(lend.owner),
        }
    }

    /// Ends a standing lend of this scheduler's own session that no continuation is to take:
    /// the lend of a drain that `Scheduler::resume()` cancelled. The lender detaches the lent
    /// owner, and the pool ends the lend with it, releasing the owner's pages and its slot row
    /// under `kv_cache_config.lease == None` too. The `Detach` needs no slot row of its own: at
    /// a rollback under full load every row of the group is a lent owner's, and the rows come
    /// free only as these lends end. The row counts on its group until the pool answered
    /// ([`Scheduler::detached`], [`HandoffState::standing`]).
    pub(in crate::scheduler) fn end_own_lend(&mut self, lent_owner: OwnerId) {
        self.pair.submit(runtime::Request::Detach {
            owner: lent_owner,
            after: Vec::new(),
        });
    }

    /// The pool ended the standing lend of `owner`: by its importer's return
    /// (`Completion::Returned`), or by this scheduler's `Detach` of the owner. A drain no longer
    /// waits for it: the machine's rolling-wave lending drain advances, the newly unpinned tail
    /// can be given back, and the drain may now enter its final shrink. Its pages name no request
    /// as their holder in a release plan any more.
    pub(in crate::scheduler) fn lend_ended(&mut self, owner: OwnerId) {
        self.forget_lent(owner);
        self.control
            .take(hlse_core::serving::ControlInput::DrainLendReturned { owner: owner.0 });
        let mut returned_request = None;
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::DrainLendReturned { request } = out {
                returned_request = Some(request);
            }
        }
        if let Some(request) = returned_request {
            self.take(Input::LendReturned { request });
            self.perform();
            self.respond_to_drain();
            self.give_back();
        }
    }

    /// Explicitly returns a standing lend of another session carried by a request that was
    /// rejected or cancelled before ever attaching a borrower owner (`admit.rs::arrive`,
    /// `exceeds_capacity`, schedule rejection, waiting `cancel`, or `end_waiting`). Queues the
    /// lend and drains via [`Self::flush_pending_returns`] whenever a worker group has an open
    /// slot (`group_slot_demand < open_slots`), ensuring zero slot overbooking and zero leaked
    /// lends (same-host `give_back` or cross-host `Request::Return`).
    pub(in crate::scheduler) fn return_unattached_lend(&mut self, lend: &proto::request::Lend) {
        self.handoff.pending_returns.push_back(lend.clone());
        self.flush_pending_returns();
    }

    /// Launches transient zero-page `Attach` + `Import { tables: [] }` + `Detach` return cycles
    /// for queued lends while session admission is open and any worker group has an open slot
    /// beyond `group_slot_demand`. A return waits as every attach does: while session admission is
    /// closed (`BufferPool::attach` refuses every `Attach` with `Cause::Request`), while its
    /// group's region holds rows past the backed slots, and while every row is taken, the rows of
    /// this scheduler's own standing lends included, which the pool frees only as those lends end.
    /// A transient owner the pool attached nowhere would have its return refused.
    pub(in crate::scheduler) fn flush_pending_returns(&mut self) {
        if self.control.is_admission_closed() {
            return;
        }
        while let Some(home) = (0..self.groups.len())
            .find(|&idx| self.group_slot_demand(idx) < self.groups[idx].open_slots())
        {
            let Some(lend) = self.handoff.pending_returns.pop_front() else {
                break;
            };
            let group = self.groups[home].id();
            self.groups[home].held = self.groups[home].held.saturating_add(1);
            let owner = self.alloc_owner();
            let lender = self.runtime_lender(&lend);
            let transport = self
                .handoff
                .transports
                .first()
                .copied()
                .unwrap_or(runtime::TransportCode(0));
            self.pair.submit(runtime::Request::Attach { owner, group });
            self.pair.submit(runtime::Request::Import {
                owner,
                tables: Vec::new(),
                lender,
                follow: false,
                transport,
                trace: 0,
            });
            self.handoff.imports.insert(
                owner,
                PendingImport {
                    owner,
                    home,
                    lender: Some((lend.session, OwnerId(lend.owner))),
                    held: BlockRanges::default(),
                    phase: ImportPhase::Returning {
                        then: AfterReturn::Detach(lend),
                    },
                },
            );
        }
    }

    /// Gives up the import `token` of a request that ended before the import reached the pool,
    /// on the owner `owner` it took its lent blocks with. The lend the request names stands
    /// until this scheduler answers it, so the request's owner, which it keeps until the machine
    /// forgets it, returns the lend, and the import fails in the machine once the pool answered
    /// ([`Self::return_failed_handoff`]). An owner that is the request's no more holds only
    /// what it took: that is released, and the import fails at once.
    pub(super) fn give_up_import(&mut self, owner: OwnerId, token: hlse_core::serving::Import) {
        let named = self.requests.get(&token.request()).and_then(|entry| {
            let (held, _) = entry.owner?;
            let lend = entry.input.lend.clone()?;
            (held == owner).then_some((lend, entry.input.trace))
        });
        let Some((lend, trace)) = named else {
            self.release_adopted(owner);
            self.take(token.failed());
            return;
        };

        let request = runtime::Request::Import {
            owner,
            tables: Vec::new(),
            lender: self.runtime_lender(&lend),
            follow: false,
            transport: self
                .handoff
                .transports
                .first()
                .copied()
                .unwrap_or(runtime::TransportCode(0)),
            trace,
        };
        self.return_failed_handoff(
            owner,
            token.group() as usize,
            Some((lend.session, OwnerId(lend.owner))),
            token,
            request,
        );
    }

    /// Returns a lender's standing lend through a zero-page `Request::Import { tables: Vec::new(),
    /// follow: false }` before failing `token` in `Serving`, so a cancelled, expired, or
    /// unrecoverable handoff never strands the lender waiting on a lease timeout (especially when
    /// `kv_cache_config.lease` is unset).
    pub(super) fn return_failed_handoff(
        &mut self,
        owner: OwnerId,
        home: usize,
        lender: Option<(u32, OwnerId)>,
        token: hlse_core::serving::Import,
        request: runtime::Request,
    ) {
        if let runtime::Request::Import {
            owner: rpc_owner,
            lender: rpc_lender,
            transport,
            trace,
            ..
        } = request
        {
            self.pair.submit(runtime::Request::Import {
                owner: rpc_owner,
                tables: Vec::new(),
                lender: rpc_lender,
                follow: false,
                transport,
                trace,
            });
            self.handoff.imports.insert(
                owner,
                PendingImport {
                    owner,
                    home,
                    lender,
                    held: BlockRanges::default(),
                    phase: ImportPhase::Returning {
                        then: AfterReturn::Fail(token),
                    },
                },
            );
        } else {
            self.count_import(None);
            self.release_adopted(owner);
            self.take(token.failed());
            self.perform();
        }
    }

    /// Returns `true` when an unsubmitted handoff import on group `index` with byte `needs` can
    /// never fit even after all available arena growth, dual-arena expansion and eviction have
    /// been exhausted.
    fn import_cannot_fit_settled(
        &self,
        index: usize,
        places: &Places,
        needs: &HashMap<u32, u64>,
        in_flight_places: &Places,
        in_flight: &HashMap<u32, u64>,
        pool_rejected: bool,
    ) -> Result<bool, Error> {
        // A demand without an answer still gives the arena the bytes it asked for.
        if needs.is_empty()
            || self.below_reach(index)
            || self.demanding(needs)
            || needs.keys().any(|&arena| {
                self.resizing(arena)
                    || self.arenas.is_pair_expanding(arena)
                    || self
                        .dual_pair(arena)
                        .is_some_and(|(rw, ro)| self.resizing(rw) || self.resizing(ro))
            })
        {
            return Ok(false);
        }
        if !pool_rejected && self.import_fits_now(places, needs, in_flight_places, in_flight) {
            return Ok(false);
        }
        // (a) Single import exceeds total mapped capacity of an arena that cannot expand further:
        // even draining every running request and cached block on the engine can never fit it.
        for (&arena, &need) in needs {
            let (_, capacity) = self.allocator.usage(arena);
            if need <= capacity {
                continue;
            }
            if let Some((rw, ro)) = self.dual_pair(arena)
                && arena == rw
            {
                let ro_above_floor = self.allocator.bytes(ro) > self.arenas.part_bytes_of(ro)?;
                if !self.can_grow_dual_mutable(rw, ro, ro_above_floor)? {
                    return Ok(true);
                }
            } else {
                return Ok(true);
            }
        }
        // (b) Arena is at steady state with zero in-flight imports, zero pending evictions,
        // stores, detaches (e.g. just-abandoned followers or preempted requests whose
        // `Completion::Freed` is still in flight), or pool moves, zero speculative followers on
        // `index`, and zero running/in-flight requests anywhere on this scheduler that could
        // release held pages.
        let zero_in_flight = needs
            .keys()
            .all(|arena| in_flight.get(arena).copied().unwrap_or(0) == 0);
        let no_followers = !self
            .handoff
            .imports
            .values()
            .any(|pending| pending.home == index && pending.is_following());
        let no_other_active = self.serving.held().into_iter().all(|(id, _)| {
            self.handoff.imports.values().any(|pending| {
                matches!(pending.phase, ImportPhase::Handoff { .. })
                    && pending.transfer_request_id() == Some(id)
            })
        });
        Ok(zero_in_flight
            && self.control.detaching_is_empty()
            && !self.pair.has_moves()
            && !self.pair.evicting()
            && self.blocks.evicts.pending_evicts.is_empty()
            && self.tier.storing.is_empty()
            && no_followers
            && no_other_active
            && self
                .groups
                .iter()
                .all(|group| group.in_flight == 0 && group.queued.is_empty()))
    }

    /// Submits pending room-gated imports (both cross-replica `Handoff` imports in
    /// `Serving::pending_import_order()` and intra-engine `Moving` imports ordered most-progressed
    /// first) whose target arenas hold their pages now, subtracting already-submitted in-flight
    /// imports so dual-arena `rw` pipelines imports cleanly.
    ///
    /// - Any unsubmitted import (including one parked in `shortage_wait`) that has waited past
    ///   `self.config.lease` is failed cleanly so it never pins pending-import state or leaks
    ///   lent source owners forever.
    /// - When a pending import's nominal needs exceed current arena room, asks
    ///   [`DualExpandPolicy`] to expand `kv_rw` (dual-arena) or evicts unheld cached blocks
    ///   (single-arena) to relieve pressure.
    /// - When no `rw` expansion was just launched and no import is in flight on its arenas, a
    ///   local cross-representation handoff import still probes `BufferPool::import` so
    ///   session-scoped `imported_sources` deduplication can land the import without waiting on
    ///   nominal full size.
    pub(in crate::scheduler) fn submit_roomed_imports(&mut self) {
        if !self.serving.has_pending_imports()
            && !self.handoff.has_pending_transfers()
            && !self.handoff.has_waiting_move_slots()
        {
            return;
        }
        let now = self.clock.now();
        // Reclaim any unsubmitted cross-replica handoff whose request was cancelled while waiting
        // for room or parked in `shortage_wait` (`Serving` defers `Output::Forget` until the
        // `Import` token returns).
        let mut cancelled_handoffs: Vec<(RequestId, OwnerId)> = self
            .handoff
            .imports
            .iter()
            .filter_map(|(&owner, pending)| match &pending.phase {
                ImportPhase::Handoff { token, transfer }
                    if transfer.submitted_at.is_none()
                        && self.serving.view(token.request()).is_none() =>
                {
                    Some((token.request(), owner))
                }
                _ => None,
            })
            .collect();
        cancelled_handoffs.sort_unstable_by_key(|&(req_id, _)| req_id);
        let mut dropped_handoff = !cancelled_handoffs.is_empty();
        for (_, owner) in cancelled_handoffs {
            if let Some(pending) = self.handoff.imports.remove(&owner) {
                if let ImportPhase::Handoff { token, transfer } = pending.phase {
                    self.return_failed_handoff(
                        owner,
                        pending.home,
                        pending.lender,
                        token,
                        transfer.request,
                    );
                } else {
                    self.handoff.imports.insert(owner, pending);
                }
            }
        }
        let mut expired: Vec<(RequestId, OwnerId, bool, bool)> =
            if let Some(lease) = self.policy.config.lease {
                self.handoff
                    .imports
                    .iter()
                    .filter_map(|(&owner, pending)| {
                        if let ImportPhase::Moving {
                            migrate,
                            stage: MoveStage::WaitingSlot { began },
                            ..
                        } = &pending.phase
                        {
                            return (now.saturating_duration_since(*began) >= lease).then_some((
                                migrate.request(),
                                owner,
                                true,
                                true,
                            ));
                        }
                        let transfer = pending.transfer()?;
                        let req_id = pending.transfer_request_id()?;
                        let is_move = matches!(pending.phase, ImportPhase::Moving { .. });
                        let unsubmitted = if is_move {
                            transfer.submitted_at.is_none()
                        } else {
                            !self.serving.is_import_submitted(req_id)
                        };
                        (unsubmitted && now.saturating_duration_since(transfer.began) >= lease)
                            .then_some((req_id, owner, is_move, false))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        expired.sort_unstable_by_key(|&(req_id, _, _, _)| req_id);
        for (req_id, owner, is_move, waiting_slot) in expired {
            if is_move && waiting_slot {
                if let Some(waited_ms) =
                    self.handoff
                        .imports
                        .get(&owner)
                        .and_then(|entry| match &entry.phase {
                            ImportPhase::Moving {
                                stage: MoveStage::WaitingSlot { began },
                                ..
                            } => Some(now.saturating_duration_since(*began).as_millis() as u64),
                            _ => None,
                        })
                {
                    tracing::warn!(
                        request = %req_id,
                        waited_ms,
                        "a group move waited past the lend lease for a free target slot: \
                         the request ends"
                    );
                    self.fail_group_move(
                        owner,
                        "the buffer pool had no free slot to copy the request's positions to \
                         another group within the lend lease"
                            .to_owned(),
                    );
                }
            } else if is_move {
                if let Some(waited_ms) = self
                    .handoff
                    .imports
                    .get(&owner)
                    .and_then(PendingImport::transfer)
                    .map(|transfer| {
                        now.saturating_duration_since(transfer.began).as_millis() as u64
                    })
                {
                    tracing::warn!(
                        request = %req_id,
                        waited_ms,
                        "a group move waited past the lend lease for room: the request ends"
                    );
                    self.fail_group_move(
                        owner,
                        "the buffer pool had no room to copy the request's positions to another \
                         group within the lend lease"
                            .to_owned(),
                    );
                }
            } else if let Some(pending) = self.handoff.imports.remove(&owner) {
                if let ImportPhase::Handoff { token, transfer } = pending.phase {
                    dropped_handoff = true;
                    let waited_ms =
                        now.saturating_duration_since(transfer.began).as_millis() as u64;
                    tracing::warn!(
                        request = %req_id,
                        waited_ms,
                        "an import waited past the lend lease for room: the request computes its \
                         prompt here"
                    );
                    self.return_failed_handoff(
                        owner,
                        pending.home,
                        pending.lender,
                        token,
                        transfer.request,
                    );
                } else {
                    self.handoff.imports.insert(owner, pending);
                }
            }
        }
        if dropped_handoff && !self.serving.has_pending_imports() {
            self.admit();
        }
        if !self.serving.has_pending_imports() && !self.handoff.has_pending_transfers() {
            return;
        }

        let mut in_flight = self.in_flight_import_needs();
        let mut in_flight_places = self.in_flight_import_places();

        // Collect both cross-replica handoffs (in Serving's priority order) and unsubmitted
        // intra-engine moves (most-progressed first) into one candidate pass.
        let mut candidates: Vec<(OwnerId, RequestId, usize, usize, bool)> = Vec::new();
        for (req_id, group, top) in self.serving.pending_import_order() {
            let Some(owner) = self
                .requests
                .get(&req_id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner)
            else {
                continue;
            };
            if matches!(
                self.handoff.imports.get(&owner).map(|entry| &entry.phase),
                Some(ImportPhase::Handoff { .. })
            ) {
                candidates.push((owner, req_id, group as usize, top, false));
            }
        }
        let mut move_candidates: Vec<(OwnerId, RequestId, usize, usize)> = self
            .handoff
            .imports
            .values()
            .filter_map(|entry| match &entry.phase {
                ImportPhase::Moving {
                    migrate,
                    stage: MoveStage::Importing(transfer),
                    ..
                } if transfer.submitted_at.is_none() && !transfer.shortage_wait => {
                    let req_id = migrate.request();
                    let top = self.serving.view(req_id).map_or(0, |view| view.computed);
                    Some((entry.owner, req_id, entry.home, top))
                }
                _ => None,
            })
            .collect();
        move_candidates.sort_unstable_by(|a, b| b.3.cmp(&a.3).then_with(|| a.1.cmp(&b.1)));
        candidates.extend(
            move_candidates
                .into_iter()
                .map(|(owner, req_id, index, top)| (owner, req_id, index, top, true)),
        );

        struct ShortHandoff {
            owner: OwnerId,
            request: RequestId,
            group: usize,
            places: Places,
            needs: HashMap<u32, u64>,
            pool_rejected: bool,
        }
        let mut short_handoff_groups: Vec<usize> = Vec::new();
        let mut short_single_arena: Vec<(usize, HashMap<u32, u64>)> = Vec::new();
        let mut short_handoffs: Vec<ShortHandoff> = Vec::new();
        for (owner, req_id, index, top, is_move) in candidates {
            let writes = if is_move {
                self.requests
                    .get(&req_id)
                    .is_none_or(|entry| entry.binding.writes)
            } else {
                true
            };
            let has_needs = self
                .handoff
                .imports
                .get(&owner)
                .and_then(PendingImport::transfer)
                .is_some_and(|transfer| !transfer.needs.is_empty());
            let exceeds_numbered = if has_needs {
                match self.holds_alone(index, top, writes, super::relief::Extent::Numbered) {
                    Ok(holds) => !holds,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                }
            } else {
                false
            };
            let never = exceeds_numbered || self.control.is_draining();
            if never {
                if is_move {
                    tracing::warn!(
                        request = %req_id,
                        "no room will hold the pages of a group move: the request ends"
                    );
                    self.fail_group_move(
                        owner,
                        "no room will hold the request's pages on the target group".to_owned(),
                    );
                } else {
                    if let Some(pending) = self.handoff.imports.remove(&owner) {
                        if let ImportPhase::Handoff { token, transfer } = pending.phase {
                            if exceeds_numbered && self.is_cross_epoch_request(req_id) {
                                self.emit(super::super::types::Output::DrainFailed(format!(
                                    "target group {index} cannot fit migrated cache for \
                                     request {}: exceeds arena capacity",
                                    req_id.0
                                )));
                            }
                            tracing::warn!(
                                request = %token.request(),
                                "no room will hold the pages of an import: returning lend and \
                                 failing import"
                            );
                            self.return_failed_handoff(
                                owner,
                                pending.home,
                                pending.lender,
                                token,
                                transfer.request,
                            );
                        } else {
                            self.handoff.imports.insert(owner, pending);
                        }
                    }
                    if !self.serving.has_pending_imports() {
                        self.admit();
                    }
                }
                continue;
            }
            let fits_now = self
                .handoff
                .imports
                .get(&owner)
                .and_then(PendingImport::transfer)
                .is_some_and(|transfer| {
                    self.import_fits_now(
                        &transfer.places,
                        &transfer.needs,
                        &in_flight_places,
                        &in_flight,
                    )
                });
            if !fits_now {
                let (places, needs, local_import, zero_in_flight) = match self
                    .handoff
                    .imports
                    .get(&owner)
                    .and_then(PendingImport::transfer)
                {
                    Some(transfer) => {
                        let local = matches!(
                            &transfer.request,
                            runtime::Request::Import { lender, .. } if lender.endpoint.is_none()
                        );
                        let idle = transfer
                            .needs
                            .keys()
                            .all(|arena| in_flight.get(arena).copied().unwrap_or(0) == 0);
                        (transfer.places.clone(), transfer.needs.clone(), local, idle)
                    }
                    None => continue,
                };
                if self.expand_for_import_shortage(&places, &needs, &in_flight_places, &in_flight) {
                    continue;
                }
                // A continuation of the leaving epoch lacks bytes only the leaving epoch holds:
                // the import asks for exactly those and waits for the answer, which judges it
                // again, while the group's pre-copy holders keep what continuations import.
                if !is_move
                    && self.is_cross_epoch_request(req_id)
                    && self.demand_room(&needs, &in_flight, None)
                {
                    continue;
                }
                let cross_repr = !is_move
                    && self.requests.get(&req_id).is_some_and(|entry| {
                        entry
                            .input
                            .lend
                            .as_ref()
                            .is_some_and(|lend| lend.root != Some(self.lend_root(index)))
                    });
                let probe_dedup = local_import && cross_repr && zero_in_flight;
                if !probe_dedup {
                    if !is_move {
                        if !short_handoff_groups.contains(&index) {
                            short_handoff_groups.push(index);
                        }
                        short_handoffs.push(ShortHandoff {
                            owner,
                            request: req_id,
                            group: index,
                            places,
                            needs: needs.clone(),
                            pool_rejected: false,
                        });
                    }
                    short_single_arena.push((index, needs));
                    continue;
                }
            }
            let submitted_avail: Vec<(u32, u64)> = self
                .handoff
                .imports
                .get(&owner)
                .and_then(PendingImport::transfer)
                .map(|transfer| {
                    transfer
                        .needs
                        .keys()
                        .map(|&arena| {
                            let (held, capacity) = self.allocator.usage(arena);
                            (arena, capacity.saturating_sub(held))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let Some(transfer) = self
                .handoff
                .imports
                .get_mut(&owner)
                .and_then(PendingImport::transfer_mut)
            else {
                continue;
            };
            for (&arena, &bytes) in &transfer.needs {
                *in_flight.entry(arena).or_insert(0) += bytes;
            }
            in_flight_places.add_all(&transfer.places, 1);
            transfer.submitted_avail = submitted_avail;
            transfer.submitted_at = Some(now);
            let rpc = transfer.request.clone();
            self.pair.submit(rpc);
            if !is_move {
                self.take(Input::ImportSubmitted { request: req_id });
            }
        }
        // Note: never call `yield_non_continuations_for_imports` for intra-engine `Moving`
        // imports, because `Serving` already places the moving non-continuation on the target
        // group with zero steps in flight, which would self-preempt the moving request.
        // A pre-copy holder on a short group is the very data a continuation imports: it is kept,
        // and the import waits for the room the leaving epoch hands over request by request.
        for index in short_handoff_groups {
            self.yield_non_continuations_for_imports(index);
        }
        for (index, needs) in short_single_arena {
            self.reclaim_unheld_for_import(index, &needs, &in_flight, false);
        }
        // Also evaluate handoffs parked in `shortage_wait` after a `Completion::Shortage` now
        // that the full completion batch (including any trailing `Completion::Freed` from
        // `imported_sources` reclamation) has been drained.
        let mut parked_short: Vec<ShortHandoff> = self
            .handoff
            .imports
            .iter()
            .filter_map(|(&owner, pending)| match &pending.phase {
                ImportPhase::Handoff { token, transfer }
                    if transfer.submitted_at.is_none()
                        && transfer.shortage_wait
                        && !short_handoffs.iter().any(|entry| entry.owner == owner) =>
                {
                    Some(ShortHandoff {
                        owner,
                        request: token.request(),
                        group: pending.home,
                        places: transfer.places.clone(),
                        needs: transfer.needs.clone(),
                        pool_rejected: true,
                    })
                }
                _ => None,
            })
            .collect();
        parked_short.sort_unstable_by_key(|entry| entry.request);
        short_handoffs.extend(parked_short);
        for ShortHandoff {
            owner,
            request: req_id,
            group: index,
            places,
            needs,
            pool_rejected,
        } in short_handoffs
        {
            let cannot_fit = match self.import_cannot_fit_settled(
                index,
                &places,
                &needs,
                &in_flight_places,
                &in_flight,
                pool_rejected,
            ) {
                Ok(v) => v,
                Err(error) => {
                    self.fail(error);
                    return;
                }
            };
            if cannot_fit && let Some(pending) = self.handoff.imports.remove(&owner) {
                if let ImportPhase::Handoff { token, transfer } = pending.phase {
                    if self.is_cross_epoch_request(req_id) {
                        let reason = format!(
                            "target group {index} cannot fit migrated cache for request {}: \
                             insufficient arena room after growth and reclamation",
                            req_id.0
                        );
                        tracing::warn!(request = %req_id, group = index, "{reason}");
                        self.emit(super::super::types::Output::DrainFailed(reason));
                    } else {
                        tracing::warn!(
                            request = %req_id,
                            group = index,
                            "same-epoch handoff cannot fit in settled arena: returning lend and \
                             failing import without FaultKind::Drain"
                        );
                    }
                    self.return_failed_handoff(
                        owner,
                        pending.home,
                        pending.lender,
                        token,
                        transfer.request,
                    );
                } else {
                    self.handoff.imports.insert(owner, pending);
                }
            }
        }
    }

    /// Evicts oldest unheld cached blocks on single-arena classes of group `index` whose arena
    /// lacks room for an import's `needs` (skipping dual-arena `rw`, whose cached blocks live in
    /// `ro` and are relieved through [`Scheduler::expand_for_import_shortage`]).
    fn reclaim_unheld_for_import(
        &mut self,
        index: usize,
        needs: &HashMap<u32, u64>,
        in_flight: &HashMap<u32, u64>,
        force_on_shortage: bool,
    ) {
        let mut classes: Vec<u8> = self.arenas.contexts.clone();
        classes.sort_unstable();
        classes.dedup();
        let mut unheld: Vec<usize> = Vec::new();
        for class in classes {
            let Some(region) = self
                .groups
                .get(index)
                .and_then(|group| group.regions(class).first().copied())
            else {
                continue;
            };
            let arena = self.arena(region);
            // In dual-arena mode, published cache blocks live in `ro`, not `rw`.
            if self.dual_pair(arena).is_some_and(|(rw, _)| arena == rw) {
                continue;
            }
            let Some(&need) = needs.get(&arena) else {
                continue;
            };
            let (held, capacity) = self.allocator.usage(arena);
            let reserved = in_flight.get(&arena).copied().unwrap_or(0);
            let avail = capacity.saturating_sub(held).saturating_sub(reserved);
            let deficit = need.saturating_sub(avail);
            if deficit == 0 && !force_on_shortage {
                continue;
            }
            let block_bytes = self.class_block_bytes(class).max(1);
            let target_bytes = if deficit > 0 { deficit } else { need };
            let want = usize::try_from(target_bytes.div_ceil(block_bytes)).unwrap_or(usize::MAX);
            if self.arenas.overwritten.contains(&class) {
                self.ensure_shared_prefix_snapshots_anchored();
            }
            let contexts = self.serving.contexts();
            let eviction_demotes = &self.tier.eviction_demotes;
            let storing = &self.tier.storing;
            let oldest = self.blocks.catalogue.oldest_unheld_skipping(
                class,
                want.max(1),
                |key| contexts.holder_count(index, &hlse_core::key::Key(key.0)),
                |key| {
                    eviction_demotes.contains(key)
                        || storing
                            .get(key)
                            .is_some_and(|storing| storing.store.demotes())
                },
            );
            unheld.extend(oldest.into_iter().map(|(block, _)| block));
        }
        if unheld.is_empty() {
            return;
        }
        let mut demote_keys = Vec::new();
        for &block in &unheld {
            if let Some(key) = self.can_demote_on_evict(block) {
                if self.tier.storing.contains_key(&key) {
                    self.mark_eviction_demote(key);
                } else {
                    self.tier.offered.insert(key);
                    self.take(Input::Demote { block });
                    demote_keys.push(key);
                }
            } else {
                self.take(Input::Reclaim { block });
            }
        }
        self.perform();
        for key in demote_keys {
            if self.tier.storing.contains_key(&key) {
                self.mark_eviction_demote(key);
            }
        }
        self.flush_evicts();
        self.flush_stores();
    }

    /// Asks the verified [`DualExpandPolicy`] to expand any dual-arena mutable partner (`rw`)
    /// whose per-size-class slab capacity falls short of queued imports and active writable
    /// working set (coalescing all pending imports and running next-block/checkpoint needs on
    /// `rw` into one multi-segment expansion flight), whether from `free_pool`, epoch-private
    /// quota under shared `ro`, or by shifting segments across the frontier from `ro` when `ro`
    /// holds more than its 1-segment floor. Returns `true` while an expansion for any required
    /// arena is outstanding, including one requested by a concurrent handoff.
    fn expand_for_import_shortage(
        &mut self,
        places: &Places,
        needs: &HashMap<u32, u64>,
        in_flight_places: &Places,
        in_flight: &HashMap<u32, u64>,
    ) -> bool {
        let mut deficits: BTreeMap<u32, u64> = BTreeMap::new();
        for (&arena, &need) in needs {
            let Some((rw, ro)) = self.dual_pair(arena) else {
                continue;
            };
            if arena != rw {
                continue;
            }
            let ro_part = match self.arenas.part_bytes_of(ro) {
                Ok(part) => part,
                Err(error) => {
                    self.fail(error);
                    return false;
                }
            };
            let can_grow =
                match self.can_grow_dual_mutable(rw, ro, self.allocator.bytes(ro) > ro_part) {
                    Ok(v) => v,
                    Err(error) => {
                        self.fail(error);
                        return false;
                    }
                };
            if !can_grow {
                continue;
            }
            let returning_rw = self.dual_rw_returning(rw);
            let mut single_demand = in_flight_places.for_arena(rw);
            single_demand.add_all(&places.for_arena(rw), 1);
            let deficit = match self.dual_rw_slot_deficit_bytes(rw, &single_demand, &returning_rw) {
                Some(single_deficit) => {
                    let active_rw = self.dual_rw_active_demand(rw);
                    let coalesced = self
                        .dual_rw_slot_deficit_bytes(rw, &active_rw, &returning_rw)
                        .unwrap_or(0);
                    let base = single_deficit.max(coalesced);
                    if base > 0 {
                        self.dual_rw_expand_bytes(rw, base, &returning_rw)
                    } else {
                        0
                    }
                }
                None => {
                    let (held, capacity) = self.allocator.usage(arena);
                    let reserved = in_flight.get(&arena).copied().unwrap_or(0);
                    let avail = capacity.saturating_sub(held).saturating_sub(reserved);
                    need.saturating_sub(avail)
                }
            };
            if deficit > 0 {
                let entry = deficits.entry(rw).or_default();
                *entry = (*entry).max(deficit);
            }
        }
        for (rw, deficit) in deficits {
            self.expand_arena(rw, deficit);
        }
        needs
            .keys()
            .any(|&arena| self.arenas.is_pair_expanding(arena))
    }

    /// The pool answered the import of `owner` short of room for its pages, which it gave up
    /// whole: park the import (cross-replica handoff or intra-engine group move) until a
    /// room-increasing completion (`Resized`, `Freed`, `Imported`, `Detach`, or `Evicted`) wakes
    /// it via [`Scheduler::wake_short_imports`], while requesting dual-arena `rw` expansion,
    /// single-arena unheld cache eviction, and (for handoffs) non-continuation yield if needed.
    ///
    /// For intra-engine moves, `BufferPool` keeps the old owner lent on `Shortage`, so the old
    /// group's slot stays held until the retried import reaches a final outcome.
    pub(super) fn import_short(&mut self, owner: OwnerId, reclaimed_rollback: bool) {
        let info = self.handoff.imports.get_mut(&owner).and_then(|pending| {
            let index = pending.home;
            let (is_move, req_id, places, needs, submitted_avail) = match &mut pending.phase {
                ImportPhase::Handoff { token, transfer } => {
                    transfer.submitted_at = None;
                    (
                        false,
                        token.request(),
                        transfer.places.clone(),
                        transfer.needs.clone(),
                        std::mem::take(&mut transfer.submitted_avail),
                    )
                }
                ImportPhase::Moving {
                    migrate,
                    stage: MoveStage::Importing(transfer),
                    ..
                } => {
                    transfer.submitted_at = None;
                    (
                        true,
                        migrate.request(),
                        transfer.places.clone(),
                        transfer.needs.clone(),
                        std::mem::take(&mut transfer.submitted_avail),
                    )
                }
                _ => return None,
            };
            Some((is_move, req_id, index, places, needs, submitted_avail))
        });
        let Some((is_move, req_id, index, places, needs, submitted_avail)) = info else {
            return;
        };
        let in_flight = self.in_flight_import_needs();
        let in_flight_places = self.in_flight_import_places();
        // Only fast-retry on `Shortage { rollback_pages }` when rollback strictly increased net
        // available bytes compared to when `Request::Import` was submitted (e.g. `BufferPool`
        // reclaimed unheld `imported_sources` blocks). When `rollback_pages` merely undoes this
        // attempt's own tentative allocations (zero net gain), park in `shortage_wait` and run
        // relief so fragmentation/pinned-page failures can never livelock.
        let net_room_gained = reclaimed_rollback
            && needs.keys().any(|&arena| {
                let (held, capacity) = self.allocator.usage(arena);
                let avail_after = capacity.saturating_sub(held);
                let avail_before = submitted_avail
                    .iter()
                    .find_map(|&(a, bytes)| (a == arena).then_some(bytes))
                    .unwrap_or(u64::MAX);
                avail_after > avail_before
            });
        let fits_now =
            net_room_gained && self.import_fits_now(&places, &needs, &in_flight_places, &in_flight);
        if fits_now {
            // `Completion::Undone` / `Completion::Shortage` reclaimed enough tentative pages for
            // an immediate retry of this import alone without broadcast-waking unrelated
            // shortage-parked requests in any group.
            if let Some(transfer) = self
                .handoff
                .imports
                .get_mut(&owner)
                .and_then(PendingImport::transfer_mut)
            {
                transfer.shortage_wait = false;
            }
            if !is_move {
                self.take(Input::ImportShort {
                    request: req_id,
                    park: false,
                });
                self.perform();
            }
            return;
        }
        if let Some(transfer) = self
            .handoff
            .imports
            .get_mut(&owner)
            .and_then(PendingImport::transfer_mut)
        {
            transfer.shortage_wait = true;
        }
        if !is_move {
            self.take(Input::ImportShort {
                request: req_id,
                park: true,
            });
        }
        if self.expand_for_import_shortage(&places, &needs, &in_flight_places, &in_flight) {
            return;
        }
        // The group's pre-copy holders stay: each holds what a continuation imports, so giving
        // them up frees no room the imports need without making them copy everything again. A
        // continuation of the leaving epoch asks it for exactly the bytes the import lacks and
        // stays parked until the answer wakes it.
        if !is_move
            && self.is_cross_epoch_request(req_id)
            && self.demand_room(&needs, &in_flight, Some(&needs))
        {
            return;
        }
        if !is_move {
            self.yield_non_continuations_for_imports(index);
        }
        self.reclaim_unheld_for_import(index, &needs, &in_flight, true);
    }

    /// The table position of the checkpoint a step of request `id` over the positions
    /// `[base, top)` writes, which its commit snapshots: the state after the last whole block the
    /// step crosses (the machine's cell `k - 1`, the overwritten table's position `k`) when
    /// [`Serving::checkpoint_position`] decides the step takes a snapshot under the active
    /// `checkpoint_interval` (interval multiples, prompt end / deepest reusable boundary, shared
    /// branch reach, or decode). Returns `0` otherwise so neither `Grow` nor `Commit` creates
    /// intermediate overwritten checkpoints.
    pub(super) fn checkpoint(&self, id: RequestId, base: usize, top: usize) -> u32 {
        let writes = self
            .requests
            .get(&id)
            .is_some_and(|entry| entry.binding.writes);
        if !writes {
            return 0;
        }
        self.serving.checkpoint_position(id, base, top)
    }

    /// `Migrate`: request `id` moved to another group of this scheduler with every position it
    /// holds. The request keeps its old owner, home group, and live state until `Request::Lend`
    /// takes effect ([`Scheduler::move_lent`]); only then does the scheduler attach the new owner
    /// on the target group and drive `Request::Import` through the shared room-gated
    /// [`ImportTransfer`] machine. The old group's slot is released only once `Import` lands (or
    /// via explicit `Detach` if cancelled/failed), and copied shared blocks are registered in
    /// `blocks.publishes` only when `Request::Commit` is actually submitted.
    pub(super) fn migrate(&mut self, migrate: hlse_core::serving::Migrate) {
        let id = migrate.request();
        let to = migrate.to() as usize;
        let computed = self.serving.view(id).map_or(0, |view| view.computed);
        let (Some(group), Some(from_home), Some(entry)) = (
            self.groups.get(to).map(|group| group.id()),
            self.requests.homes.get(&id).copied(),
            self.requests.get(&id),
        ) else {
            return;
        };
        let Some((from, _)) = entry.owner else {
            return;
        };

        // Every position the request holds, by class: appended blocks through its committed
        // positions (a windowed context's from the first block its window still reads), and
        // each overwritten context's live value the pool placed.
        let block = self.arenas.block_size.max(1);
        let mut tables: Vec<(u8, u32, u32)> = Vec::new();
        for (context, &class) in self.arenas.contexts.iter().enumerate() {
            if self.arenas.overwritten.contains(&class) {
                if entry.binding.strays.contains(&(class, 0)) {
                    tables.push((class, 0, 1));
                }
                continue;
            }
            let window = self.arenas.windows.get(context).copied().unwrap_or(0);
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
            .binding
            .shared
            .iter()
            .map(|(cell, key)| (key.0, cell))
            .collect();
        let commits: Vec<(u8, u32, Key, Option<Option<usize>>)> = migrate
            .copied()
            .iter()
            .filter_map(|digest| {
                let &(context, index) = shared_by_digest.get(&digest.0)?;
                let class = *self.arenas.contexts.get(context)?;
                Some((class, self.position(class, index), Key(digest.0), None))
            })
            .collect();

        // A request holding zero computed positions needs no lend or import: swap owners directly.
        if tables.is_empty() {
            let new_owner = self.alloc_owner();
            self.control
                .take(hlse_core::serving::ControlInput::StartDetach {
                    owner: from.0,
                    home: from_home,
                });
            self.pair.submit(runtime::Request::Detach {
                owner: from,
                after: Vec::new(),
            });
            self.requests.homes.insert(id, to);
            if let Some(joined) = self.groups.get_mut(to) {
                joined.held += 1;
            }
            self.pair.submit(runtime::Request::Attach {
                owner: new_owner,
                group,
            });
            self.set_entry_owner(id, new_owner, group);
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.apply_group_move_owner();
            }
            self.take(migrate.migrated(Vec::new()));
            self.perform();
            self.release_held(id);
            return;
        }

        if self.handoff.transports.is_empty() {
            tracing::warn!(
                request = id.0,
                "the Storage Server states no transport: cross-group move failed"
            );
            self.refuse(
                id,
                "the buffer pool states no transport to copy the request's positions to another \
                 group"
                    .to_owned(),
            );
            self.perform();
            return;
        }

        // Keep `MoveStage::Lending` keyed under `from` and defer `alloc_owner()` until
        // `move_lent()` is actually ready to submit `Request::Attach` on the target group.
        // Allocating the destination `OwnerId` before `Request::Lend` completes lets a concurrent
        // arrival advance `BufferPool::numbers` past it and causes `Attach` to be refused with
        // `Cause::Owner`.
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.begin_group_move();
        }
        let lease = self.policy.config.lease.map_or(u64::MAX, |duration| {
            u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
        });
        self.pair.submit(runtime::Request::Lend {
            owner: from,
            lease,
            after: Vec::new(),
        });
        self.handoff.imports.insert(
            from,
            PendingImport {
                owner: from,
                home: to,
                lender: Some((self.handoff.session, from)),
                held: BlockRanges::default(),
                phase: ImportPhase::Moving {
                    migrate,
                    from_home,
                    tables,
                    commits,
                    stage: MoveStage::Lending,
                },
            },
        );
    }

    /// The end of a move's copy: the machine learns the identities of the blocks committed in
    /// the new group, and the request's held answer is given.
    pub(super) fn moved(&mut self, owner: OwnerId) {
        let Some(pending) = self.handoff.imports.remove(&owner) else {
            return;
        };
        let ImportPhase::Moving {
            migrate, commits, ..
        } = pending.phase
        else {
            self.handoff.imports.insert(owner, pending);
            return;
        };
        let id = migrate.request();
        let ids: Vec<usize> = commits
            .iter()
            .map_while(|(.., identity)| identity.flatten())
            .collect();
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.handoff.moving = false;
        }
        self.note_cache_blocks(&ids);
        self.take(migrate.migrated(ids.clone()));
        self.sync_catalogue_held_ids(&ids);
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

    /// A move's old owner `from` was lent: holds `from` in `exec.detaching` until the import
    /// reaches a final outcome, adopts any completed intra-group follower on the target group, or
    /// parks in `MoveStage::WaitingSlot` if the target group currently has no free mapped slot,
    /// and enters the shared room-gated [`ImportTransfer`] path once attached.
    pub(super) fn move_lent(&mut self, from: OwnerId) {
        let found = self
            .handoff
            .imports
            .get(&from)
            .and_then(|entry| match &entry.phase {
                ImportPhase::Moving {
                    from_home,
                    stage: MoveStage::Lending,
                    ..
                } if entry.lender == Some((self.handoff.session, from)) => {
                    Some((entry.home, *from_home))
                }
                _ => None,
            });
        let Some((to, from_home)) = found else {
            return;
        };

        self.pair.lent(from);
        // The old owner, now lent, holds its slot row on `from_home` until the import lands (or
        // an explicit `Detach` cleans it up on failure or cancellation).
        self.control
            .take(hlse_core::serving::ControlInput::StartDetach {
                owner: from.0,
                home: from_home,
            });
        // If an intra-group streaming follower on target group `to` already followed `from` and
        // finished (its follow was closed by `Lend`), adopt its already-attached owner and omit
        // every block it already holds from the final move `Import`.
        let adopted_follower = self
            .handoff
            .follower_owner_for(None, self.handoff.session, from.0)
            .and_then(|follower_owner| {
                let entry = self.handoff.imports.get(&follower_owner)?;
                let usable = entry.home == to && !entry.is_follow_active();
                if usable {
                    self.handoff.imports.remove(&follower_owner)
                } else {
                    self.release_holder(follower_owner);
                    None
                }
            });

        let Some(moving_entry) = self.handoff.imports.remove(&from) else {
            return;
        };
        let began = self.clock.now();
        self.start_move_import(from, moving_entry, adopted_follower, began);
    }

    /// Attaches a target-group owner (or adopts `adopted_follower`) for a lent intra-engine move
    /// and transitions it into `MoveStage::Importing`, or parks it in `MoveStage::WaitingSlot`
    /// without overbooking the slots `groups[to]` has open when no target slot is free yet.
    fn start_move_import(
        &mut self,
        from: OwnerId,
        mut moving_entry: PendingImport,
        adopted_follower: Option<PendingImport>,
        began: Instant,
    ) {
        let to = moving_entry.home;
        let ImportPhase::Moving {
            migrate, tables, ..
        } = &moving_entry.phase
        else {
            self.handoff.imports.insert(from, moving_entry);
            return;
        };
        let request = migrate.request();
        let tables = tables.clone();

        let Some(&transport) = self.handoff.transports.first() else {
            self.handoff.imports.insert(from, moving_entry);
            tracing::warn!(
                %request,
                "the Storage Server states no transport: cross-group move failed"
            );
            self.fail_group_move(
                from,
                "the buffer pool states no transport to copy the request's positions to another \
                 group"
                    .to_owned(),
            );
            return;
        };
        let Some(to_group) = self.groups.get(to).map(|group| group.id()) else {
            self.handoff.imports.insert(from, moving_entry);
            self.fail_group_move(
                from,
                "the target worker group is no longer available for cross-group move".to_owned(),
            );
            return;
        };

        let taken = self.groups[to].held.saturating_add(self.lent_rows(to));
        if adopted_follower.is_none() && taken >= self.groups[to].open_slots() {
            if let ImportPhase::Moving { stage, .. } = &mut moving_entry.phase {
                *stage = MoveStage::WaitingSlot { began };
            }
            self.handoff.imports.insert(from, moving_entry);
            // Abandon speculative streaming followers on `to` so they detach and wake this move
            // promptly via `unhold` -> `flush_waiting_move_slots`.
            self.abandon_followers_on_group(to);
            return;
        }

        let (owner, mut move_tables) = if let Some(follower) = adopted_follower {
            let mut trimmed = Vec::new();
            for &(class, at, count) in &tables {
                if self.arenas.overwritten.contains(&class) {
                    trimmed.push((class, at, count));
                } else {
                    trimmed.extend(super::precopy::lacking(
                        Some(&follower.held),
                        class,
                        at,
                        at.saturating_add(count),
                    ));
                }
            }
            // Re-key the `ImportPhase::Moving` entry from `from` to the adopted `follower.owner`
            // (which is already attached and counted in `self.groups[to].held`).
            moving_entry.owner = follower.owner;
            moving_entry.held = follower.held;
            self.handoff.imports.insert(follower.owner, moving_entry);
            (follower.owner, trimmed)
        } else {
            // Allocate `new_owner` strictly right before submitting `Request::Attach` so the
            // buffer pool sees strictly monotonic owner IDs even when another request attached
            // while `Request::Lend` was in flight or waiting for a slot.
            let new_owner = self.alloc_owner();
            self.groups[to].held += 1;
            self.pair.submit(runtime::Request::Attach {
                owner: new_owner,
                group: to_group,
            });
            moving_entry.owner = new_owner;
            self.handoff.imports.insert(new_owner, moving_entry);
            (new_owner, tables)
        };

        let id = request;
        self.set_entry_owner(id, owner, to_group);
        self.requests.homes.insert(id, to);
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.apply_group_move_owner();
        }
        // Even when `move_tables` is empty (every block was already streamed by the intra-group
        // follower), submit the zero-page `Request::Import` through `MoveStage::Importing` so
        // `BufferPool::import` explicitly returns `from`'s lend (`give_back`) and
        // `Completion::Imported` advances cleanly through `move_imported`.
        let trace = self.requests.get(&id).map_or(0, |entry| entry.input.trace);
        let places = self.import_places(to, &move_tables);
        let needs = places.bytes();
        let import_req = runtime::Request::Import {
            owner,
            tables: std::mem::take(&mut move_tables),
            lender: runtime::Lender {
                endpoint: None,
                session: self.handoff.session,
                owner: from,
            },
            follow: false,
            transport,
            trace,
        };
        if let Some(entry) = self.handoff.imports.get_mut(&owner)
            && let ImportPhase::Moving { stage, .. } = &mut entry.phase
        {
            *stage = MoveStage::Importing(Box::new(ImportTransfer {
                request: import_req,
                began,
                submitted_at: None,
                shortage_wait: false,
                places,
                needs,
                submitted_avail: Vec::new(),
            }));
        }
        self.submit_roomed_imports();
    }

    /// Advances intra-engine group migrations parked in `MoveStage::WaitingSlot` (oldest first)
    /// once their target group frees or maps a slot row (`held < open_slots`).
    pub(in crate::scheduler) fn flush_waiting_move_slots(&mut self) {
        let mut waiting: Vec<(Instant, OwnerId, usize)> = self
            .handoff
            .imports
            .iter()
            .filter_map(|(&owner, entry)| match &entry.phase {
                ImportPhase::Moving {
                    stage: MoveStage::WaitingSlot { began },
                    ..
                } => Some((*began, owner, entry.home)),
                _ => None,
            })
            .collect();
        if waiting.is_empty() {
            return;
        }
        waiting.sort_unstable_by_key(|&(began, owner, _)| (began, owner.0));
        for (began, from, to) in waiting {
            let lent = self.lent_rows(to);
            if self
                .groups
                .get(to)
                .is_none_or(|group| group.held.saturating_add(lent) >= group.open_slots())
            {
                continue;
            }
            let Some(moving_entry) = self.handoff.imports.remove(&from) else {
                continue;
            };
            self.start_move_import(from, moving_entry, None, began);
        }
    }

    /// A move's import on `owner` landed: releases the old owner's source-group slot, registers
    /// and submits commits for every copied shared block (or completes the move immediately if
    /// none were copied), and wakes shortage-waiting imports.
    pub(super) fn move_imported(&mut self, owner: OwnerId) {
        let Some(pending) = self.handoff.imports.get(&owner) else {
            return;
        };
        let from = pending.lender.map(|(_, lender)| lender);
        let ImportPhase::Moving {
            migrate,
            tables,
            commits,
            stage: MoveStage::Importing(_),
            ..
        } = &pending.phase
        else {
            return;
        };
        let moving_req = migrate.request();
        // The import placed the live page of each overwritten context it named for the new
        // owner, of which the machine has no cell.
        let live: Vec<(u8, u32)> = tables
            .iter()
            .filter(|(class, at, _)| *at == 0 && self.arenas.overwritten.contains(class))
            .map(|(class, at, _)| (*class, *at))
            .collect();
        let imported_runs = tables.clone();
        let commit_list: Vec<(u8, u32, Key)> = commits
            .iter()
            .map(|(class, at, key, _)| (*class, *at, *key))
            .collect();

        // Only now that `Completion::Imported` succeeded has `BufferPool` given back the old
        // owner's lend and released its slot row on the source group.
        if let Some(from) = from {
            self.detached(from, &[]);
        }
        if let Some(entry) = self.requests.get_mut(&moving_req) {
            entry.binding.strays.extend(live);
        }
        if let Some(pending) = self.handoff.imports.get_mut(&owner) {
            for (class, at, count) in imported_runs {
                pending.held.insert_range(class, at, count);
            }
            if !commit_list.is_empty()
                && let ImportPhase::Moving { stage, .. } = &mut pending.phase
            {
                *stage = MoveStage::Committing;
            }
        }
        if commit_list.is_empty() {
            self.moved(owner);
            self.wake_short_imports();
            return;
        }
        let tokens = self.arenas.block_tokens();
        for (class, at, key) in commit_list {
            self.record_committing_key(key);
            self.pair.submit(runtime::Request::Commit {
                owner,
                class,
                at,
                key,
                tokens,
                after: Vec::new(),
            });
        }
        self.wake_short_imports();
    }

    /// Single reclamation entry point for all active request-owned imports in `HandoffState::imports`
    /// (`Adopting`, `Handoff`, a request's `Returning`, and `Moving` across `Lending`,
    /// `WaitingSlot`, `Importing`, and `Committing`), called from [`Scheduler::forget`].
    ///
    /// Returns `(dropped_handoff, dropped_active_transfer)` so `forget` can wake shortage-waiting
    /// transfers or admit waiting requests once pending handoff imports clear.
    pub(super) fn cleanup_request_import(
        &mut self,
        id: RequestId,
        owner: Option<OwnerId>,
    ) -> (bool, bool) {
        let key_owner = owner
            .filter(|o| {
                self.handoff.imports.get(o).is_some_and(|entry| {
                    matches!(
                        entry.phase,
                        ImportPhase::Adopting { .. }
                            | ImportPhase::Handoff { .. }
                            | ImportPhase::Moving { .. }
                    ) || matches!(
                        &entry.phase,
                        ImportPhase::Returning { then } if then.request().is_some()
                    )
                })
            })
            .or_else(|| owner.and_then(|o| self.handoff.move_owner_matching(o)))
            .or_else(|| self.handoff.request_import_owner(id));
        let Some(key_owner) = key_owner else {
            return (false, false);
        };
        let Some(pending) = self.handoff.imports.remove(&key_owner) else {
            return (false, false);
        };
        match pending.phase {
            ImportPhase::Adopting { .. } | ImportPhase::Returning { .. } => {
                self.handoff.adopted.remove(&key_owner);
                self.handoff.adoptions_done.remove(&key_owner);
                self.handoff.in_place.remove(&key_owner);
                self.handoff.already_sealed.remove(&key_owner);
                (true, false)
            }
            ImportPhase::Handoff { transfer, .. } => {
                self.handoff.adopted.remove(&key_owner);
                self.handoff.adoptions_done.remove(&key_owner);
                self.handoff.in_place.remove(&key_owner);
                self.handoff.already_sealed.remove(&key_owner);
                (true, transfer.submitted_at.is_some())
            }
            ImportPhase::Moving { commits, stage, .. } => match stage {
                MoveStage::Lending => {
                    // `from` is still `entry.owner`, so `forget` detaches it cleanly and no
                    // target-group slot or committing prefix key was ever claimed.
                    (false, false)
                }
                MoveStage::WaitingSlot { .. } => {
                    // `from` is already lent and tracked in `exec.detaching` on `from_home`, and
                    // remains `entry.owner` while `forget` runs: `forget` submits the single
                    // `Request::Detach { owner: from }` when `entry` exists (`owner == Some(from)`).
                    // Detach here only if no live entry was passed to `cleanup_request_import`.
                    if let Some((_, from)) = pending.lender
                        && owner != Some(from)
                    {
                        self.pair.submit(runtime::Request::Detach {
                            owner: from,
                            after: Vec::new(),
                        });
                    }
                    (false, false)
                }
                MoveStage::Importing(transfer) => {
                    // `from` is already lent and tracked in `exec.detaching` on `from_home`:
                    // detach it explicitly so its KV and source-group slot reclaim immediately
                    // even with an infinite lease (`lease = None` -> `u64::MAX`).
                    if let Some((_, from)) = pending.lender {
                        self.pair.submit(runtime::Request::Detach {
                            owner: from,
                            after: Vec::new(),
                        });
                    }
                    (false, transfer.submitted_at.is_some())
                }
                MoveStage::Committing => {
                    for (_, _, key, identity) in commits {
                        if identity.is_none() {
                            self.finish_committing_key(key);
                        }
                    }
                    (false, false)
                }
            },
            other => {
                self.handoff.imports.insert(
                    key_owner,
                    PendingImport {
                        phase: other,
                        ..pending
                    },
                );
                (false, false)
            }
        }
    }

    /// Ends an intra-engine group migration on failure or lease expiration through the single
    /// cancellation/reclamation path (`refuse` -> `forget` -> `cleanup_request_import`).
    pub(super) fn fail_group_move(&mut self, owner: OwnerId, message: String) -> bool {
        let Some(new_owner) = self.handoff.move_owner_matching(owner) else {
            return false;
        };
        let Some(request) =
            self.handoff
                .imports
                .get(&new_owner)
                .and_then(|entry| match &entry.phase {
                    ImportPhase::Moving { migrate, .. } => Some(migrate.request()),
                    _ => None,
                })
        else {
            return false;
        };
        let id = request;
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.handoff.moving = false;
        }
        self.refuse(id, message);
        self.perform();
        if self.handoff.imports.contains_key(&new_owner) {
            let _ = self.cleanup_request_import(id, Some(new_owner));
        }
        self.wake_short_imports();
        self.admit();
        true
    }

    /// Handles a failed or refused `Lend`/`Import` for `owner` when it belongs to an active
    /// group migration, returning `true` if a move was matched and refused.
    pub(super) fn move_failed(&mut self, owner: OwnerId) -> bool {
        self.fail_group_move(
            owner,
            "the buffer pool could not copy the request's positions to another group".to_owned(),
        )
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
