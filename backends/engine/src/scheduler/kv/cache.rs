//! What a scheduler knows of the cache: the [`Cached`] row of every cached block it knows of,
//! in `Kv::cache` by [`Cached::id`], and per region the set of cached blocks no request holds
//! (`Kv::unpinned`). Eviction ordering belongs solely to `Schedule::preempt`: [`Kv`] tracks
//! reference counts, pins, and unpinned candidate sets without imposing an eviction policy.
//!
//! Every completion read from the queue pair is applied here ([`Kv::learn`]), one dropped for a
//! forgotten owner too, since what it states of the buffer pool's cache holds all the same; a
//! request gives up the blocks it holds by [`Kv::unpin`]. Before a step's requests are written,
//! `Scheduler::install_victims` asks `Schedule::preempt` for a batch of `Victim::Block`s whenever
//! a region's planned batch needs replenishment, installs the prefix covering the step's reserve
//! via `Victims`, and asks for a `List` when the buffer pool counts evictable units the scheduler
//! cannot account for.

use std::collections::HashSet;
use std::time::Instant;

use proto::config::SchedulerConfig;
use storage::Key;
use storage::runtime::{self, Cause, Completion, GroupId, Groups, Medium};
use evoserve::schedule::{Block, BlockId};
use evoserve::time::Instant as Moment;

use super::super::types::base_nanos;
use super::super::{Request, WorkerGroup, monotonic_nanos};
use super::{DEVICE, HOST, Kv, REMOTE};

/// The low watermark: blocks of each class a running request holds beyond its next call (SD
/// §4.4).
pub(crate) const LOW_WATERMARK: u32 = 1;

/// The bytes of a `Victims` record besides its keys (`storage::runtime`).
const VICTIMS_RECORD: usize = 14;

/// The bytes of an `Evict` record besides its keys (`storage::runtime`): the request's number,
/// its variant and the length of its key list.
const EVICT_RECORD: usize = 13;

/// Maximum blocks stated in a single `Schedule::preempt` call so each Wasm invocation stays
/// well within `DEFAULT_SCHEDULE_FUEL` regardless of cache size.
pub(crate) const SHORTAGE_BLOCKS: usize = 512;

/// Maximum keys installed in one buffer-pool `Victims` head (`8 * SHORTAGE_BLOCKS = 4,096`
/// blocks).
///
/// Bounding the installed head keeps `Schedule::preempt` chunk counts, `Victims` record sizes,
/// and `Kv::refresh_head_cache` scans strictly bounded even when a 64 MiB ring and hundreds of
/// thousands of cached prefix blocks are active.
pub(crate) const MAX_VICTIM_HEAD: usize = SHORTAGE_BLOCKS * 8;

/// The most blocks one step offers to the host KV cache: a long context's blocks leave over the
/// steps after it.
pub(crate) const OFFERS_PER_STEP: usize = 256;

/// A cached block the scheduler knows of.
///
/// Invariant: it is in the order of each region that holds a copy of it on this scheduler's
/// side (a device region of its class in a group of `groups`, its class's host region) exactly
/// when `pins == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cached {
    pub key: Key,
    pub class: u8,
    /// The tokens the block holds: the class's block size, or fewer for a request's tail; 0 when
    /// the scheduler learned only that the key is cached.
    pub tokens: u16,
    /// The tiers that hold a copy: [`DEVICE`], [`HOST`], [`REMOTE`].
    pub tiers: u8,
    /// The worker groups that hold its device copy, a set of [`Groups`]: the copy lies in the
    /// group's region of its class, valid in the memory the group reads it in, so a `Pin` of the
    /// group finds it and the group's orders may evict it.
    pub groups: Groups,
    /// Requests of this scheduler holding it.
    pub pins: u32,
    /// Its last use, in nanoseconds of the host's monotonic clock (`monotonic_nanos`): its rank
    /// in the eviction order.
    pub last_used: u64,
    /// Where its host region stood when a `Store` of it to the host last stored nothing for it:
    /// the region's count of `Store`s that stored a block (`Kv::stores`), and after a `Full` the
    /// region's `available` word. It is offered to the host again only once one of them has
    /// moved ([`Kv::store_refused`]); `None` when no `Store` of it failed.
    pub refused: Option<(u64, Option<u32>)>,
}

impl Cached {
    /// The number the scheduler knows a cached block by: its key's leading eight bytes,
    /// big-endian. It is a schedule's `BlockId` of the block, a KV page, a checkpoint or an
    /// encoder output alike, so a schedule's victim finds its block in one lookup.
    pub(crate) fn id(key: &Key) -> u64 {
        let mut leading = [0; 8];
        leading.copy_from_slice(&key.0[..8]);
        u64::from_be_bytes(leading)
    }

    /// Whether its device copy is in the eviction order of `group`'s regions of its class: valid
    /// in the group's memory, and held by no request of this scheduler.
    fn ordered_in(&self, group: GroupId) -> bool {
        self.pins == 0 && self.tiers & DEVICE != 0 && self.groups & group.bit() != 0
    }
}

/// What each completion states of the cache (SD §4.5).
impl Kv {
    /// Applies what the completion `completion` of `asked` states of the cache, and returns how many blocks it lists as evicted. `holder` is
    /// the request of the owner `asked` acts for, `None` once that owner is forgotten. The response
    /// to a `Finish` speaks for the copy's request as the scheduler kept it, narrowed to the keys
    /// the copy covers ([`covered`]): the caller passes that request as `asked`, with `copy` the
    /// groups that stamped the `Finish` (the copy's group), as a set of [`Groups`].
    pub(crate) fn learn(
        &mut self,
        (asked, copy): (&runtime::Request, Option<Groups>),
        holder: Option<&Request>,
        completion: &Completion,
        groups: &[WorkerGroup],
    ) -> usize {
        use runtime::Request as R;
        let now = monotonic_nanos(Instant::now());

        // A block given up before its commit was responded to keeps the rank it was given up with.
        let given_up = match asked {
            R::Commit { key, .. } if copy.is_none() => {
                let id = Cached::id(key);
                if let Some(count) = self.committing.get_mut(&id) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.committing.remove(&id);
                    }
                }
                self.given_up.remove(&id)
            }
            _ => None,
        };

        // The keys a completion lists as evicted left the regions its request took blocks from,
        // a crossing's the regions of the runs it states.
        let (taken, evicted) = match (asked, completion, copy) {
            (_, Completion::Allocated { runs, evicted }, None)
            | (_, Completion::Replicated { runs, evicted }, None)
            | (
                _,
                Completion::Copy {
                    to: runs, evicted, ..
                },
                None,
            ) => (runs.iter().map(|run| run.0).collect(), evicted.as_slice()),
            (R::Resize { region, .. }, Completion::Resized { evicted, .. }, None) => {
                (vec![*region], &evicted[..])
            }
            _ => (Vec::new(), &[][..]),
        };
        let mut taken: Vec<usize> = taken
            .into_iter()
            .filter_map(|number| self.region_index(number))
            .collect();
        taken.sort_unstable();
        taken.dedup();
        let mut count = taken.len() * evicted.len();
        for (region, key) in taken
            .into_iter()
            .flat_map(|region| evicted.iter().map(move |key| (region, key)))
        {
            self.drop_copy(key, region, groups);
        }
        // A prefetch took its blocks from its class's host region, by the session's index.
        if let (R::Prefetch { class, units, .. }, Completion::Prefetched { evicted, .. }, None) =
            (asked, completion, copy)
            && let Some((host, _)) = self.host_block(*class, *units)
        {
            count += evicted.len();
            for key in evicted {
                self.drop_copy(key, host, groups);
            }
        }

        if *asked == R::List && copy.is_none() {
            self.lists_responded += 1;
        }
        let attached = |owner| {
            holder
                .and_then(|row| row.attachment(owner))
                .map(|(group, _)| group)
        };
        match (asked, completion, copy) {
            (R::List, Completion::Listing { keys }, None) => {
                self.list_refused_evictable = None;
                self.listed(keys, groups);
            }
            (
                R::List,
                Completion::Refused {
                    cause: Cause::Request,
                },
                None,
            ) => {
                self.list_refused_evictable = Some(self.fixed_evictable_units(groups));
            }
            (
                R::Commit {
                    class,
                    at,
                    key,
                    tokens,
                    after,
                    ..
                },
                Completion::Committed,
                None,
            ) => {
                // Held by its request while the entry is at or after the table's `first`; one
                // its request gave up already enters the order as it was given up.
                let held = holder.and_then(|row| row.blocks.get(usize::from(*class)));
                let held = held.is_some_and(|blocks| blocks.first <= *at);
                let used = if held { now } else { given_up.unwrap_or(now) };
                let fresh = (*class, *tokens);
                let pins = u32::from(held);
                self.hold(key, fresh, (stamped_groups(after), pins, used), groups);
            }
            (R::Load { class, keys, .. }, Completion::Loaded, Some(stamped)) => {
                let pins = u32::from(holder.is_some());
                for key in keys {
                    self.hold(key, (*class, 0), (stamped, pins, now), groups);
                }
            }
            (
                R::Pin {
                    owner, class, keys, ..
                },
                Completion::Pinned { blocks, host },
                None,
            ) => {
                // A returned admission's pins left with its owner's `Detach`.
                let Some(group) = attached(*owner) else {
                    return count;
                };
                // The response states one block per leading key it pinned.
                let (held, rest) = keys.split_at(blocks.len().min(keys.len()));
                for key in held {
                    self.hold(key, (*class, 0), (group.bit(), 1, now), groups);
                }
                // The keys after the pinned ones are not valid in the group; the first `host` of
                // them have a host copy, and the next one none.
                let host = usize::try_from(*host).unwrap_or(usize::MAX).min(rest.len());
                for (at, key) in rest.iter().enumerate() {
                    self.invalidate(key, group.bit(), groups);
                    let tiers = if at < host { HOST } else { 0 };
                    if at <= host {
                        self.change_row(key, Some((*class, 0)), groups, |row| {
                            row.tiers = row.tiers & !HOST | tiers
                        });
                    }
                }
            }
            (
                R::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                },
                Completion::Stored { .. },
                Some(_),
            ) => {
                // The keys of the copy are on the host, and the region takes copies again.
                for key in keys {
                    self.change_row(key, None, groups, |row| row.tiers |= HOST);
                }
                let region = keys.first().and_then(|key| self.host_region_of(key));
                if let Some(stores) = region.and_then(|region| self.stores.get_mut(region)) {
                    *stores = stores.saturating_add(1);
                }
            }
            // A `Store` to the host that stored nothing for some of its keys: the host region had
            // no room for them, their copy failed or was given up, or the buffer pool found no
            // valid device copy of them to store, or found them stored already. Each waits for
            // what could change that response before it is offered again (SD §4.4).
            (
                R::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                },
                Completion::Full { .. },
                None,
            ) => self.refuse(keys, true, groups),
            (
                R::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                },
                Completion::Copy { keys: covered, .. },
                None,
            ) => {
                let left: Vec<Key> = keys
                    .iter()
                    .filter(|key| !covered.contains(key))
                    .copied()
                    .collect();
                self.refuse(&left, false, groups);
            }
            (
                R::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                },
                Completion::Stored { .. } | Completion::Done,
                _,
            ) => self.refuse(keys, false, groups),
            (
                R::Store {
                    tier: Medium::Remote,
                    ..
                },
                Completion::Stored { keys },
                None,
            ) => {
                for key in keys {
                    self.change_row(key, None, groups, |row| row.tiers |= REMOTE);
                }
            }
            (R::Prefetch { class, keys, .. }, Completion::Prefetched { found, .. }, None) => {
                for key in keys
                    .iter()
                    .take(usize::try_from(*found).unwrap_or(usize::MAX))
                {
                    let fresh = Some((*class, 0));
                    self.change_row(key, fresh, groups, |row| row.tiers |= HOST);
                }
            }
            (R::Evict { keys: asked }, Completion::Evicted { keys }, None) => {
                count += keys.len();
                for key in keys {
                    self.invalidate(key, Groups::MAX, groups);
                }
                // Any unpinned key the buffer pool did not evict is either already absent from
                // the device or pinned outside this scheduler; drop it from our device view so
                // preemption does not livelock re-submitting the same `Evict`.
                for key in asked {
                    if !keys.contains(key)
                        && self
                            .cache
                            .get(&Cached::id(key))
                            .is_some_and(|row| row.pins == 0)
                    {
                        self.invalidate(key, Groups::MAX, groups);
                    }
                }
            }
            // A key `cache` believed held that the buffer pool does not hold, or a host copy
            // another layout wrote that this one cannot read, is a miss from now on.
            (R::Clone { owner, key, .. }, Completion::Refused { cause: Cause::Key }, None) => {
                if let Some(group) = attached(*owner) {
                    self.invalidate(key, group.bit(), groups);
                }
            }
            (
                R::Restore { key, .. },
                Completion::Refused {
                    cause: Cause::Key | Cause::Class,
                },
                None,
            ) => {
                self.change_row(key, None, groups, |row| row.tiers &= !HOST);
            }
            (
                R::Load { keys, .. },
                Completion::Refused {
                    cause: Cause::Class,
                },
                None,
            ) => {
                if let Some(key) = keys.first() {
                    self.change_row(key, None, groups, |row| row.tiers &= !HOST);
                }
            }
            _ => {}
        }
        // A commit responded without a copy leaves no page to publish.
        if let (R::Commit { key, .. }, None) = (asked, copy) {
            self.events.settled(key);
        }
        count
    }

    /// Records that a `Store` to the host stored nothing for `keys`: with `full` it was responded to
    /// `Full`, and the block waits for its host region's `available` word to rise above what it
    /// shows now as well as for a `Store` into the region that stores a block, when `offload`
    /// offers it again.
    fn refuse(&mut self, keys: &[Key], full: bool, groups: &[WorkerGroup]) {
        for key in keys {
            let Some(region) = self.host_region_of(key) else {
                continue;
            };
            let stores = self.stores.get(region).copied().unwrap_or(0);
            let word = full.then(|| self.word(region, 0));
            self.change_row(key, None, groups, |row| row.refused = Some((stores, word)));
            self.unstored.insert(Cached::id(key));
            if let Some(min_stores) = self.unstored_min_stores.get_mut(region) {
                *min_stores = (*min_stores).min(stores);
            }
            if let (Some(w), Some(min_avail)) = (word, self.unstored_min_avail.get_mut(region)) {
                *min_avail = (*min_avail).min(w);
            }
            if let Some(slot) = self.retry_blocked_at.get_mut(region) {
                *slot = Some((stores, word));
            }
        }
    }

    /// Whether `row`'s last `Store` to the host stored nothing for it and nothing has happened
    /// since that could change the response (SD §4.4 "The write policy"): no `Store` into its host
    /// region stored a block, and after a `Full` the region's `available` word has not risen
    /// above what it showed then. Such a block is not offered to the host.
    fn store_refused(&self, row: &Cached) -> bool {
        let Some((stores, word)) = row.refused else {
            return false;
        };
        let Some(region) = self.host_region(row.class) else {
            return false;
        };
        let stored = self.stores.get(region).copied().unwrap_or(0);
        stored == stores && word.is_none_or(|word| self.word(region, 0) <= word)
    }

    /// The host region (by index) of `class`, which its `Store`s to the host fill.
    fn host_region(&self, class: u8) -> Option<usize> {
        let (region, _) = self.classes.get(usize::from(class))?.host?;
        Some(usize::from(region))
    }

    /// The host region of the class of the cached block of `key`.
    fn host_region_of(&self, key: &Key) -> Option<usize> {
        let row = self
            .cache
            .get(&Cached::id(key))
            .filter(|row| row.key == *key)?;
        self.host_region(row.class)
    }

    /// `key`'s block is on the device in the groups `held.0` (bits), held by `held.1` more
    /// requests and last used at `held.2` (nanoseconds, its rank in the eviction order); `fresh`
    /// is its class and tokens should it be new to `cache`.
    fn hold(
        &mut self,
        key: &Key,
        fresh: (u8, u16),
        (holders, pins, used): (Groups, u32, u64),
        groups: &[WorkerGroup],
    ) {
        self.change_row(key, Some(fresh), groups, |row| {
            row.tiers |= DEVICE;
            row.groups |= holders;
            row.pins = row.pins.saturating_add(pins);
            row.last_used = used;
        });
    }

    /// A `Listing` states every cached key, those the schedulers would evict first first: a row
    /// it lists becomes what it states, keeping its holders and last use; a key new to `cache`
    /// was never used here, and takes its place in the listing as its last use, which puts it
    /// before every block used here and keeps the listing's order among such keys, so that a
    /// scheduler that starts beside a warm cache (an epoch's target of the same layout) evicts
    /// first what the serving schedulers would evict first; a row it does not list leaves
    /// `cache`.
    fn listed(&mut self, keys: &[(Key, u8, u16, u8, Groups, Groups)], groups: &[WorkerGroup]) {
        self.listing = true;
        let listed: HashSet<u64> = keys.iter().map(|(key, ..)| Cached::id(key)).collect();
        let gone: Vec<Key> = self
            .cache
            .values()
            .map(|row| row.key)
            .filter(|key| !listed.contains(&Cached::id(key)))
            .collect();
        for key in &gone {
            self.change_row(key, None, groups, |row| row.tiers = 0);
        }
        for (place, &(key, class, tokens, tiers, holders, _)) in (0u64..).zip(keys) {
            self.change_row(&key, Some((class, tokens)), groups, |row| {
                if row.tiers == 0 {
                    row.last_used = place;
                }
                *row = Cached {
                    class,
                    tokens,
                    tiers,
                    groups: holders,
                    ..*row
                };
            });
        }
        self.listing = false;
        for (region, planned) in self.planned.iter_mut().enumerate() {
            if !planned.is_empty() {
                planned.clear();
                self.planned_set[region].clear();
                self.planned_units[region] = 0;
                self.planned_version[region] = self.planned_version[region].wrapping_add(1);
            }
            self.planned_dirty[region] = false;
            self.head_dirty[region] = true;
        }
        self.needs_replan.fill(true);
    }

    /// The copy of `key` in `region` (by index) left it: a host copy leaves the host tier, a
    /// device copy the groups whose blocks of the key's class lie there.
    fn drop_copy(&mut self, key: &Key, region: usize, groups: &[WorkerGroup]) {
        let Some(class) = self.cache.get(&Cached::id(key)).map(|row| row.class) else {
            return;
        };
        if self.on_tier(region, Medium::Host) {
            self.change_row(key, None, groups, |row| row.tiers &= !HOST);
            return;
        }
        let there = |group: &&WorkerGroup| {
            group
                .regions(class)
                .iter()
                .any(|&r| usize::from(r) == region)
        };
        let holders = groups
            .iter()
            .filter(there)
            .fold(0, |bits, group| bits | group.id().bit());
        self.invalidate(key, holders, groups);
    }

    /// `key`'s device copy is not valid in the groups `holders` (bits); it leaves the device once
    /// no group holds it.
    fn invalidate(&mut self, key: &Key, holders: Groups, groups: &[WorkerGroup]) {
        self.change_row(key, None, groups, |row| {
            row.groups &= !holders;
            if row.groups == 0 {
                row.tiers &= !DEVICE;
            }
        });
    }

    /// `request` (`None` for a request that left) gave up the read-only blocks of `keys`, in
    /// position order, by a `Release` or a `Detach` the scheduler submits: one fewer request
    /// holds each, but a key among its `Request::unpinned`, whose block `cache` never counted it
    /// a holder of (responded to with `Duplicate`, or an encoder output it computed and did not commit),
    /// which leaves that record instead. A block no request holds joins its orders as just used,
    /// the deepest key first in line, so that the prefix before it stays cached longest (vLLM's
    /// `free` frees a request's tail first). A block whose `Commit` the buffer pool has not
    /// responded is not in `cache` yet: its rank waits in `given_up` for its `Committed`, so that
    /// it joins the order where it would have had it been responded to first.
    pub(crate) fn unpin(
        &mut self,
        request: Option<&mut Request>,
        keys: &[Key],
        groups: &[WorkerGroup],
    ) {
        let mut keys = keys.to_vec();
        if let Some(request) = request {
            keys.retain(
                |key| match request.unpinned.iter().position(|held| held == key) {
                    Some(at) => {
                        request.unpinned.swap_remove(at);
                        false
                    }
                    None => true,
                },
            );
        }

        let now = monotonic_nanos(Instant::now());
        for (offset, key) in (0u64..).zip(keys.iter().rev()) {
            let used = now.saturating_add(offset);
            let number = Cached::id(key);
            if !self.cache.get(&number).is_some_and(|row| row.key == *key) {
                if self.committing.contains_key(&number) {
                    self.given_up.insert(number, used);
                }
                continue;
            }
            self.change_row(key, None, groups, |row| {
                row.pins = row.pins.saturating_sub(1);
                row.last_used = used;
            });
        }
    }

    /// Applies `change` to the row of `key`, or to a new row of `fresh`'s class and tokens; a
    /// row left on no tier leaves `cache`. The orders follow the row. A
    /// key unknown without `fresh`, or a second key under a known key's number (SD §4.5), is
    /// left alone.
    fn change_row(
        &mut self,
        key: &Key,
        fresh: Option<(u8, u16)>,
        groups: &[WorkerGroup],
        change: impl FnOnce(&mut Cached),
    ) {
        let id = Cached::id(key);
        let before = self.cache.get(&id).copied();
        let mut row = match (before, fresh) {
            (Some(row), _) if row.key == *key => row,
            (None, Some((class, tokens))) => {
                let last_used = monotonic_nanos(Instant::now());
                Cached {
                    key: *key,
                    class,
                    tokens,
                    tiers: 0,
                    groups: 0,
                    pins: 0,
                    last_used,
                    refused: None,
                }
            }
            _ => return,
        };
        change(&mut row);
        let after = (row.tiers != 0).then_some(row);

        let before_regions: Vec<(usize, u32)> = before
            .map(|row| self.placed(&row, groups))
            .unwrap_or_default();
        let after_regions: Vec<(usize, u32)> = after
            .map(|row| self.placed(&row, groups))
            .unwrap_or_default();
        for &(region, units) in &before_regions {
            if let (Some(unpinned), Some(unpinned_units)) = (
                self.unpinned.get_mut(region),
                self.unpinned_units.get_mut(region),
            ) && unpinned.remove(&id)
            {
                *unpinned_units = unpinned_units.saturating_sub(units);
                if !after_regions.iter().any(|&(r, _)| r == region) {
                    if self.planned_set.get(region).is_some_and(|set| set.contains(&id)) {
                        self.planned_dirty[region] = true;
                    }
                    if self
                        .installed_set
                        .get(region)
                        .is_some_and(|set| set.contains(&id))
                        || self
                            .responded_set
                            .get(region)
                            .is_some_and(|set| set.contains(&id))
                    {
                        self.head_dirty[region] = true;
                    }
                }
            }
        }
        let last_used_changed = before.map(|row| row.last_used) != after.map(|row| row.last_used);
        for &(region, units) in &after_regions {
            if let (Some(unpinned), Some(unpinned_units)) = (
                self.unpinned.get_mut(region),
                self.unpinned_units.get_mut(region),
            ) && unpinned.insert(id)
            {
                *unpinned_units = unpinned_units.saturating_add(units);
                let newly_unpinned = !before_regions.iter().any(|&(r, _)| r == region);
                if newly_unpinned
                    && (self
                        .installed_set
                        .get(region)
                        .is_some_and(|set| set.contains(&id))
                        || self
                            .responded_set
                            .get(region)
                            .is_some_and(|set| set.contains(&id)))
                {
                    self.head_dirty[region] = true;
                }
                if (newly_unpinned || last_used_changed)
                    && (self.listing || unpinned.len() <= SHORTAGE_BLOCKS)
                    && let Some(replan) = self.needs_replan.get_mut(region)
                {
                    *replan = true;
                }
            }
        }
        match after {
            Some(row) => {
                self.cache.insert(id, row);
                if row.tiers & HOST != 0 || row.tiers & DEVICE == 0 {
                    self.unstored.remove(&id);
                } else if row.pins == 0
                    && before.is_some_and(|prev| prev.pins > 0)
                    && self.unstored.contains(&id)
                {
                    self.unstored_has_unblocked = true;
                }
            }
            None => {
                self.cache.remove(&id);
                self.unstored.remove(&id);
                for region in 0..self.head_dirty.len() {
                    if self.installed_set[region].contains(&id)
                        || self.responded_set[region].contains(&id)
                    {
                        self.head_dirty[region] = true;
                    }
                }
            }
        };
        self.events.changed(key, after.map_or(0, |row| row.tiers));

        // A page that became one the host KV cache may take is offered once, in the order pages
        // did. A page whose host copy left the host tier while its device copy stayed was
        // offered already: the host tier evicted it as its least recently used page, and storing
        // it again would evict the next one, itself a device page offered again in turn, for as
        // long as the device holds more of the class's pages than its host region (a demotion
        // offers the page to the host tier again when it leaves the device, `Kv::undemoted`).
        let offloadable = |row: Option<Cached>| {
            row.is_some_and(|row| {
                row.pins == 0
                    && row.tiers & DEVICE != 0
                    && row.tiers & HOST == 0
                    && self.is_page(row.class)
            })
        };
        let evicted = before.is_some_and(|row| row.tiers & HOST != 0)
            && after.is_some_and(|row| row.tiers & HOST == 0);
        if !self.listing
            && !evicted
            && offloadable(after)
            && !offloadable(before)
            && self.offering.insert(id)
        {
            self.offers.push_back(id);
        }
    }

    /// The regions (by index) whose order holds `row`, each with the units the block takes
    /// there: the device regions of its class in the groups that hold its device copy while no
    /// request holds it, and its class's host region while it has a host copy. A pin holds the
    /// device block a request reads (BP §4); the host copy is no request's, and the buffer pool's
    /// `evictable` word of the host region counts it whether or not its device block is pinned.
    fn placed(&self, row: &Cached, groups: &[WorkerGroup]) -> Vec<(usize, u32)> {
        let devices = groups.iter().filter(|group| row.ordered_in(group.id()));
        let class = self.classes.get(usize::from(row.class));
        let host = class
            .and_then(|class| class.host)
            .filter(|_| row.tiers & HOST != 0);
        let mut regions: Vec<u8> = devices
            .flat_map(|group| group.regions(row.class))
            .copied()
            .chain(host.map(|(host, _)| host))
            .collect();
        regions.sort_unstable();
        regions.dedup();
        regions
            .into_iter()
            .map(|region| {
                (
                    usize::from(region),
                    self.class_units(row.class, usize::from(region)),
                )
            })
            .collect()
    }

    /// Whether blocks of `class` are KV pages: of a class with a block size that lies in the KV
    /// region, a recurrent state's checkpoints among them.
    fn is_page(&self, class: u8) -> bool {
        self.classes
            .get(usize::from(class))
            .is_some_and(|stated| stated.units > 0)
    }
}

/// What a decision reads of the cache (SD §4.4, §4.5).
impl Kv {
    /// The tiers on which `cache` expects each of an admission's lookup keys of one class, read
    /// by an owner on `group`: [`DEVICE`] when `group` holds its device copy, [`HOST`] and
    /// [`REMOTE`] as `cache` holds them, 0 for a key it does not know. The rule of the hit (SD
    /// §4.4) turns them into what the admission pins, loads, clones and prefetches.
    pub(crate) fn expected_hit(&self, keys: &[Key], group: GroupId) -> Vec<u8> {
        let tiers = |key: &Key| {
            let row = self
                .cache
                .get(&Cached::id(key))
                .filter(|row| row.key == *key)?;
            let device = DEVICE * u8::from(row.groups & group.bit() != 0);
            Some(row.tiers & (device | HOST | REMOTE))
        };
        keys.iter().map(|key| tiers(key).unwrap_or(0)).collect()
    }

    /// How many of `keys` name blocks in the eviction order of `group`'s regions: on the device
    /// in `group`, held by no request of this scheduler. `available` counts their units as
    /// evictable (the buffer pool's word those of the installed head, `beyond_head` the rest),
    /// and a `Pin` of them for an owner on `group` takes those units from every allocation, the
    /// pinning request's own included, from the moment the buffer pool takes it until its
    /// `Pinned` is read and the request holds them in `cache` too (SD §3.5, §4.5).
    pub(crate) fn unheld(&self, keys: &[Key], group: GroupId) -> u32 {
        let unheld = keys.iter().filter(|key| {
            self.cache
                .get(&Cached::id(key))
                .is_some_and(|row| row.key == **key && row.ordered_in(group))
        });
        u32::try_from(unheld.count()).unwrap_or(u32::MAX)
    }

    /// Per region of its class in `group` (by index), the units of the block of `key` that
    /// `available` counts as evictable, and that a `Pin` of it for an owner on `group` takes from
    /// every allocation (SD §3.5 `fits`, §4.5): none while a request of this scheduler holds it or
    /// its device copy is not valid in `group`. A block of a class with a block size counts its
    /// units wherever it lies in the order: the buffer pool's word counts the installed head,
    /// `beyond_head` the rest. A block of a sized class states its own size, which `order` does
    /// not carry, so it counts `size`, its size as the pinning request computes it, only where the
    /// head this queue pair installed names it, which the buffer pool's word counts, and nothing
    /// beyond the head.
    pub(crate) fn evictable(&self, key: &Key, group: &WorkerGroup, size: u32) -> Vec<(usize, u32)> {
        let id = Cached::id(key);
        let Some(row) = self
            .cache
            .get(&id)
            .filter(|row| row.key == *key && row.ordered_in(group.id()))
        else {
            return Vec::new();
        };
        let regions = group.regions(row.class).iter().map(|&r| usize::from(r));
        regions
            .filter_map(|region| match self.class_units(row.class, region) {
                0 => {
                    let installed = self.installed.get(region);
                    let head = installed.is_some_and(|head| head.contains(&id));
                    head.then_some((region, size))
                }
                units => Some((region, units)),
            })
            .collect()
    }

    /// The cached block of `id` (a schedule's `BlockId`) when it is on the device with no request
    /// of this scheduler holding it, a victim a schedule may name (SD §3.6, the architecture documentation
    /// §5.3), and its blocks lie in `region` (an index) on the side of `groups`: its key and
    /// class.
    pub(crate) fn victim(
        &self,
        id: u64,
        region: usize,
        groups: &[WorkerGroup],
    ) -> Option<(Key, u8)> {
        let row = self
            .cache
            .get(&id)
            .filter(|row| row.pins == 0 && row.tiers & DEVICE != 0)?;
        let lies = self
            .classes_in(region, groups)
            .any(|held| held == row.class);
        lies.then_some((row.key, row.class))
    }

    /// The cached blocks of `region` (an index) no request of this scheduler holds, as a shortage
    /// there states them to `Schedule::preempt`: at most `SHORTAGE_BLOCKS` candidates, each
    /// carrying its last read timestamp and token count. Eviction ordering is left entirely to the
    /// schedule.
    pub(crate) fn blocks(&self, region: usize, _need: u32) -> Vec<Block> {
        let unpinned = self.unpinned.get(region).into_iter().flatten();
        unpinned
            .filter_map(|&id| self.cache.get(&id).map(|row| (id, row)))
            .take(SHORTAGE_BLOCKS)
            .map(|(id, row)| {
                let used_at = Moment::from_nanos(base_nanos(row.last_used));
                Block::new(BlockId(id), 0, used_at, u32::from(row.tokens))
            })
            .collect()
    }

    /// The pages a step offers to the host KV cache: those that became device pages no request
    /// holds and no host copy backs, in the order they did, at most [`OFFERS_PER_STEP`]; the rest
    /// wait for the next steps. A page that a request holds again, that has a host copy or left
    /// the cache before its turn is dropped; `offload` narrows the rest to the pages not being
    /// stored and not refused since.
    pub(crate) fn unhosted(&mut self) -> Vec<u64> {
        let mut pages = Vec::new();
        while pages.len() < OFFERS_PER_STEP {
            let Some(id) = self.offers.pop_front() else {
                break;
            };
            self.offering.remove(&id);
            let offloadable = self.cache.get(&id).is_some_and(|row| {
                row.pins == 0 && row.tiers & DEVICE != 0 && row.tiers & HOST == 0
            });
            if offloadable {
                pages.push(id);
            }
        }
        pages
    }

    /// The class of the cached block of `key`, when `cache` knows it.
    pub(crate) fn class_of(&self, key: &Key) -> Option<u8> {
        self.cache.get(&Cached::id(key)).map(|row| row.class)
    }

    /// A group that holds `row`'s device copy (`Cached::groups`), the first of `groups` that
    /// does: the group a `Store` of the block to the host names, whose workers copy it (SD §3.4,
    /// §4.4). `None` for a block with no device copy.
    fn holder(row: &Cached, groups: &[WorkerGroup]) -> Option<GroupId> {
        if row.tiers & DEVICE == 0 {
            return None;
        }
        groups
            .iter()
            .map(WorkerGroup::id)
            .find(|group| row.groups & group.bit() != 0)
    }
}

/// One region whose Storage Server `Victims` list is maintained from `Schedule::preempt`.
pub(crate) struct VictimRegion {
    /// Buffer-pool protocol number of the region.
    pub number: u8,
    /// Local index in `Kv::regions`.
    pub region: usize,
    /// Units the installed victim head must cover (`u32::MAX` when installing the whole set).
    pub reserve: u32,
    /// Maximum keys that fit in one `Victims` record.
    pub fits: usize,
    /// When `true`, the schedule-ordered ids replace `planned[region]`; when `false`, they extend
    /// `planned[region]` with additional unpinned candidates.
    pub replace: bool,
    /// Bounded candidate chunks (each at most [`SHORTAGE_BLOCKS`] blocks) for `Schedule::preempt`
    /// to order; empty when the existing schedule-ordered batch still covers `reserve` (or no
    /// unpinned blocks exist).
    pub batches: Vec<(u32, Vec<Block>)>,
}

/// What a step asks of the buffer pool for the cache (SD §3.1, §3.4, §4.4, §4.5).
impl Kv {
    /// Identifies the regions that need `Schedule::preempt` victim ordering and whether a `List`
    /// is due for evictable units outside this scheduler's view.
    ///
    /// Previously schedule-ordered batches (`planned`) are retained across steps as long as they
    /// still cover `reserve` and no new candidates require replanning, and every `Schedule::preempt`
    /// call is bounded to at most [`SHORTAGE_BLOCKS`] blocks so Wasm fuel stays strictly bounded.
    pub(crate) fn victim_regions(
        &mut self,
        (taking, pending): (&[u32], u32),
        (shrinking, running): (bool, usize),
        config: &SchedulerConfig,
        groups: &[WorkerGroup],
    ) -> (Vec<VictimRegion>, bool) {
        let record_fits = self.record.saturating_sub(VICTIMS_RECORD) / size_of::<Key>();
        let mut regions = Vec::with_capacity(self.used.len());
        for (number, region) in self.used.clone() {
            let taken = taking.get(region).copied().unwrap_or(0);
            let whole = shrinking || self.excess(region) > 0 || self.stale(region);
            // Steady-state incremental heads stay bounded by `MAX_VICTIM_HEAD` so per-step
            // `Schedule::preempt` chunks and `Victims` records stay small. When `whole` holds
            // (`stale` view where `beyond = 0`, shrinking, or excess past bound), the buffer
            // pool's `available` word is the sole source of evictable capacity and must cover
            // every unpinned block that fits in one ring record; capping at `MAX_VICTIM_HEAD`
            // would truncate a stale 1M-context pool to 4,096 blocks (262K tokens) and deadlock
            // longer prompts in `Waiting`.
            let fits = if whole {
                record_fits
            } else {
                record_fits.min(MAX_VICTIM_HEAD)
            };
            let reserve = (!whole)
                .then(|| self.reserve(region, running, config, groups).max(taken))
                .unwrap_or(u32::MAX);

            let empty = self
                .unpinned
                .get(region)
                .is_none_or(std::collections::BTreeSet::is_empty);
            let (replace, batches) = if empty {
                if let Some(planned) = self.planned.get_mut(region)
                    && !planned.is_empty()
                {
                    planned.clear();
                    self.planned_set[region].clear();
                    self.planned_units[region] = 0;
                    self.planned_version[region] = self.planned_version[region].wrapping_add(1);
                }
                if let Some(dirty) = self.planned_dirty.get_mut(region) {
                    *dirty = false;
                }
                if let Some(replan) = self.needs_replan.get_mut(region) {
                    *replan = false;
                }
                (true, Vec::new())
            } else {
                // Prune `planned` only when an entry present in `planned_set` actually left
                // `unpinned`, keeping steady-state steps O(1) even with hundreds of thousands of
                // cached prefix blocks.
                if self.planned_dirty.get(region).copied().unwrap_or(false) {
                    let old_len = self.planned.get(region).map_or(0, Vec::len);
                    if let (Some(planned), Some(planned_set), Some(unpinned)) = (
                        self.planned.get_mut(region),
                        self.planned_set.get_mut(region),
                        self.unpinned.get(region),
                    ) {
                        planned.retain(|id| {
                            if unpinned.contains(id) {
                                true
                            } else {
                                planned_set.remove(id);
                                false
                            }
                        });
                    }
                    let units = self
                        .planned
                        .get(region)
                        .into_iter()
                        .flatten()
                        .map(|id| {
                            self.cache
                                .get(id)
                                .map_or(0, |row| self.class_units(row.class, region))
                                .max(1)
                        })
                        .fold(0, u32::saturating_add);
                    if let Some(slot) = self.planned_units.get_mut(region) {
                        *slot = units;
                    }
                    if let Some(dirty) = self.planned_dirty.get_mut(region) {
                        *dirty = false;
                    }
                    if self.planned.get(region).map_or(0, Vec::len) != old_len
                        && let Some(ver) = self.planned_version.get_mut(region)
                    {
                        *ver = ver.wrapping_add(1);
                    }
                }
                let planned_units = self.planned_units.get(region).copied().unwrap_or(0);
                let planned_len = self.planned.get(region).map_or(0, Vec::len);
                let unpinned_len = self.unpinned.get(region).map_or(0, |s| s.len());
                let unpinned_units = self.unpinned_units.get(region).copied().unwrap_or(0);
                let target = if whole { unpinned_units } else { reserve };
                let replan = self.needs_replan.get(region).copied().unwrap_or(false);
                let depleted = planned_units < target && planned_len < unpinned_len.min(fits);
                if replan || depleted {
                    if let Some(flag) = self.needs_replan.get_mut(region) {
                        *flag = false;
                    }
                    let unit_per_block = self
                        .classes_in(region, groups)
                        .map(|class| self.class_units(class, region))
                        .filter(|&units| units > 0)
                        .min()
                        .unwrap_or(1);
                    let want_blocks = if whole {
                        unpinned_len.min(fits)
                    } else {
                        (reserve.div_ceil(unit_per_block) as usize)
                            .max(SHORTAGE_BLOCKS)
                            .min(unpinned_len)
                            .min(fits)
                    };
                    let planned_set = self.planned_set.get(region);
                    let take_count = if replan {
                        want_blocks
                    } else {
                        want_blocks.saturating_sub(planned_len)
                    };
                    let need_units = if whole { unpinned_units } else { reserve.max(1) };
                    let mut chunks = Vec::new();
                    let mut iter = self
                        .unpinned
                        .get(region)
                        .into_iter()
                        .flatten()
                        .filter(|id| replan || !planned_set.is_some_and(|set| set.contains(id)))
                        .filter_map(|&id| self.cache.get(&id).map(|row| (id, row)))
                        .take(take_count)
                        .map(|(id, row)| {
                            let used_at = Moment::from_nanos(base_nanos(row.last_used));
                            Block::new(BlockId(id), 0, used_at, u32::from(row.tokens))
                        });
                    loop {
                        let chunk: Vec<Block> = iter.by_ref().take(SHORTAGE_BLOCKS).collect();
                        if chunk.is_empty() {
                            break;
                        }
                        chunks.push((need_units, chunk));
                    }
                    (replan, chunks)
                } else {
                    (false, Vec::new())
                }
            };

            regions.push(VictimRegion {
                number,
                region,
                reserve,
                fits,
                replace,
                batches,
            });
        }

        // Fixed-size classes can check the pool's `evictable` word against known unpinned units.
        let total_evictable = self.fixed_evictable_units(groups);
        if self
            .list_refused_evictable
            .is_some_and(|limit| total_evictable < limit)
        {
            self.list_refused_evictable = None;
        }
        let unknown = self.used.iter().any(|&(_, region)| {
            let largest = self
                .classes_in(region, groups)
                .map(|class| self.class_units(class, region))
                .max()
                .unwrap_or(0);
            let known = self
                .unpinned_units
                .get(region)
                .copied()
                .unwrap_or(0)
                .saturating_add(pending.saturating_mul(largest));
            self.classes_in(region, groups)
                .all(|class| self.classes[usize::from(class)].units > 0)
                && self.word(region, 2) > known
        });
        let asked = self.lists_asked > self.lists_responded;
        let refused = self.list_refused_evictable.is_some();
        (regions, unknown && !asked && !refused)
    }

    /// Total `evictable` units currently reported by the buffer pool across fixed-size regions.
    fn fixed_evictable_units(&self, groups: &[WorkerGroup]) -> u64 {
        self.used
            .iter()
            .filter(|&&(_, region)| {
                self.classes_in(region, groups)
                    .all(|class| self.classes[usize::from(class)].units > 0)
            })
            .map(|&(_, region)| u64::from(self.word(region, 2)))
            .fold(0, u64::saturating_add)
    }

    /// Applies an optional fresh `Schedule::preempt` block ordering to `region` and returns a
    /// `Victims` request when the installed head changed.
    pub(crate) fn apply_victims(
        &mut self,
        region: usize,
        number: u8,
        reserve: u32,
        fits: usize,
        replace: bool,
        ordered: Option<&[u64]>,
    ) -> Option<runtime::Request> {
        if let Some(ids) = ordered {
            let mut changed = false;
            let mut start_idx = 0usize;
            if let (Some(planned), Some(planned_set), Some(unpinned)) = (
                self.planned.get_mut(region),
                self.planned_set.get_mut(region),
                self.unpinned.get(region),
            ) {
                if replace && !planned.is_empty() {
                    planned.clear();
                    planned_set.clear();
                    self.planned_units[region] = 0;
                    changed = true;
                }
                start_idx = planned.len();
                for &id in ids {
                    if unpinned.contains(&id) && planned_set.insert(id) {
                        planned.push(id);
                        changed = true;
                    }
                }
            }
            let added_units: u32 = self
                .planned
                .get(region)
                .map_or(&[][..], |planned| &planned[start_idx..])
                .iter()
                .map(|id| {
                    self.cache
                        .get(id)
                        .map_or(0, |row| self.class_units(row.class, region))
                        .max(1)
                })
                .fold(0, u32::saturating_add);
            if added_units > 0
                && let Some(slot) = self.planned_units.get_mut(region)
            {
                *slot = slot.saturating_add(added_units);
            }
            if changed && let Some(ver) = self.planned_version.get_mut(region) {
                *ver = ver.wrapping_add(1);
            }
        }

        let current_meta = (
            self.planned_version.get(region).copied().unwrap_or(0),
            reserve,
            fits,
        );
        if ordered.is_none()
            && self.installed_meta.get(region).copied() == Some(current_meta)
        {
            return None;
        }
        if let Some(meta) = self.installed_meta.get_mut(region) {
            *meta = current_meta;
        }

        let (mut head, mut covered) = (Vec::new(), 0u32);
        for &id in self.planned.get(region).into_iter().flatten() {
            if covered >= reserve || head.len() == fits {
                break;
            }
            let units = self
                .cache
                .get(&id)
                .map_or(0, |row| self.class_units(row.class, region));
            covered = covered.saturating_add(units.max(1));
            head.push(id);
        }

        if self.installed.get(region) != Some(&head) {
            let keys = head
                .iter()
                .filter_map(|id| Some(self.cache.get(id)?.key))
                .collect();
            if let Some(set) = self.installed_set.get_mut(region) {
                set.clear();
                set.extend(head.iter().copied());
            }
            if let Some(dirty) = self.head_dirty.get_mut(region) {
                *dirty = true;
            }
            if let Some(installed) = self.installed.get_mut(region) {
                *installed = head;
            }
            Some(runtime::Request::Victims {
                region: number,
                keys,
            })
        } else {
            None
        }
    }

    /// The units one step's allocations can take from `region` (by index), SD §4.5: per class
    /// taken from it, the blocks of `max_num_batched_tokens` tokens of the class's own block size
    /// and [`LOW_WATERMARK`] blocks per running request. A cache group's class (class `c` is
    /// cache group `c`) holds the block size its groups state for it; a sized class, whose blocks
    /// hold no tokens, is counted in blocks of the deployment's block size
    /// (`SchedulerConfig::block_tokens`).
    fn reserve(
        &self,
        region: usize,
        running: usize,
        config: &SchedulerConfig,
        groups: &[WorkerGroup],
    ) -> u32 {
        let tokens = u32::try_from(config.max_num_batched_tokens).unwrap_or(u32::MAX);
        let deployment = config.block_tokens;
        let running = u32::try_from(running).unwrap_or(u32::MAX);

        let reserve = self.classes_in(region, groups).map(|class| {
            let block = groups
                .iter()
                .find_map(|group| group.capacity.cache_groups.get(usize::from(class)))
                .map_or(deployment, |&(_, block)| block);
            let blocks = tokens
                .div_ceil(block.max(1))
                .saturating_add(LOW_WATERMARK.saturating_mul(running));
            blocks.saturating_mul(self.class_units(class, region).max(1))
        });
        reserve.fold(0, u32::saturating_add)
    }

    /// The step's offload to the host KV cache (SD §3.4): one `Store` to the host per group whose
    /// memory holds the device copies of `pages` ([`Kv::unhosted`]), with their keys in that
    /// order. An id that is
    /// not in `cache`, not on the device, already on the host or in `storing` (keys a `Store` to
    /// the host the scheduler has not seen responded names: a block is offered to the host once,
    /// SD §4.4), whose last `Store` stored nothing while nothing that could change that has
    /// happened since ([`Kv::store_refused`]), or of a class without a host region is skipped.
    ///
    /// A block whose last `Store` to the host stored nothing is offered again, after `pages` and
    /// least recently used first, once something
    /// that could change that response has happened, while no request holds it and it has a device
    /// copy and no host copy (SD §4.4 "The write policy").
    fn retry_region_blocked(&self, region: usize) -> bool {
        let Some((stores, word)) = self.retry_blocked_at.get(region).copied().flatten() else {
            return false;
        };
        let stored = self.stores.get(region).copied().unwrap_or(0);
        stored == stores && word.is_none_or(|w| self.word(region, 0) <= w)
    }

    fn unstored_needs_scan(&self) -> bool {
        if self.unstored.is_empty() {
            return false;
        }
        if self.unstored_has_unblocked {
            return true;
        }
        for region in 0..self.stores.len() {
            if self.stores[region] > self.unstored_min_stores[region]
                || self.word(region, 0) > self.unstored_min_avail[region]
            {
                return true;
            }
        }
        false
    }

    /// Returns whether any previously refused host-offload entry in `retry_queue` or `unstored`
    /// may now be eligible to retry, avoiding O(|unstored|) rescans on every step while the host
    /// tier is full.
    pub(crate) fn has_offload_retries(&self) -> bool {
        if !self.retry_queue.is_empty() {
            let any_unblocked =
                (0..self.retry_blocked_at.len()).any(|r| !self.retry_region_blocked(r));
            if any_unblocked {
                return true;
            }
        }
        self.unstored_needs_scan()
    }

    pub(crate) fn offload(
        &mut self,
        pages: &[u64],
        storing: &HashSet<Key>,
        groups: &[WorkerGroup],
    ) -> Vec<runtime::Request> {
        let retry_budget = OFFERS_PER_STEP.saturating_sub(pages.len());
        let mut again: Vec<u64> = Vec::new();

        if retry_budget > 0 {
            // Refill the bounded LRU `retry_queue` from `unstored` only when `retry_queue` is
            // empty and host capacity or store count has advanced.
            if self.retry_queue.is_empty() && self.unstored_needs_scan() {
                let mut held_back = HashSet::new();
                let mut has_unblocked = false;
                let mut min_stores = vec![u64::MAX; self.stores.len()];
                let mut min_avail = vec![u32::MAX; self.stores.len()];
                let mut ready: Vec<(u64, u64)> = Vec::new();
                for id in std::mem::take(&mut self.unstored) {
                    let Some(row) = self.cache.get(&id) else {
                        continue;
                    };
                    if row.tiers & HOST != 0 || row.tiers & DEVICE == 0 {
                        continue;
                    }
                    if self.store_refused(row) {
                        if let (Some((stores, word)), Some(region)) =
                            (row.refused, self.host_region(row.class))
                        {
                            min_stores[region] = min_stores[region].min(stores);
                            if let Some(w) = word {
                                min_avail[region] = min_avail[region].min(w);
                            }
                        }
                        held_back.insert(id);
                    } else if row.pins > 0 || storing.contains(&row.key) {
                        has_unblocked = true;
                        held_back.insert(id);
                    } else {
                        ready.push((row.last_used, id));
                    }
                }
                self.unstored = held_back;
                self.unstored_has_unblocked = has_unblocked;
                self.unstored_min_stores = min_stores;
                self.unstored_min_avail = min_avail;
                ready.sort_unstable();
                self.retry_queue.extend(ready.into_iter().map(|(_, id)| id));
                self.retry_blocked_at.fill(None);
            }

            // Pop at most `retry_budget` ready retries per step so a full host tier cannot stall
            // the scheduler with a single multi-megabyte `Store` batch.
            while again.len() < retry_budget {
                let Some(id) = self.retry_queue.pop_front() else {
                    break;
                };
                let Some(row) = self.cache.get(&id) else {
                    continue;
                };
                if row.tiers & HOST != 0 || row.tiers & DEVICE == 0 {
                    continue;
                }
                let Some(region) = self.host_region(row.class) else {
                    continue;
                };
                if self.retry_region_blocked(region) {
                    self.retry_queue.push_front(id);
                    break;
                }
                if self.store_refused(row) {
                    if let Some((stores, word)) = row.refused {
                        self.unstored_min_stores[region] =
                            self.unstored_min_stores[region].min(stores);
                        if let Some(w) = word {
                            self.unstored_min_avail[region] =
                                self.unstored_min_avail[region].min(w);
                        }
                    }
                    self.unstored.insert(id);
                } else if row.pins > 0 || storing.contains(&row.key) {
                    self.unstored_has_unblocked = true;
                    self.unstored.insert(id);
                } else {
                    again.push(id);
                }
            }
        }
        if pages.is_empty() && again.is_empty() {
            return Vec::new();
        }

        let mut offered = HashSet::new();
        let mut stores: Vec<(GroupId, Vec<Key>)> = Vec::new();
        let named = pages.iter().copied();
        for id in named.chain(again) {
            let Some(row) = self.cache.get(&id) else {
                continue;
            };
            let hosted = self
                .classes
                .get(usize::from(row.class))
                .is_some_and(|class| class.host.is_some());
            if row.tiers & HOST != 0
                || !hosted
                || storing.contains(&row.key)
                || self.store_refused(row)
                || !offered.insert(id)
            {
                continue;
            }
            let Some(group) = Self::holder(row, groups) else {
                continue;
            };

            match stores.iter_mut().find(|(store, _)| *store == group) {
                Some((_, keys)) => keys.push(row.key),
                None => stores.push((group, vec![row.key])),
            }
        }

        stores
            .into_iter()
            .map(|(group, keys)| runtime::Request::Store {
                group,
                keys,
                tier: Medium::Host,
            })
            .collect()
    }

    /// Of `keys`, the cached blocks with a device copy and no host copy, each with its key: what
    /// a demotion offers to the host tier first (`Message::Demote`), of the blocks the buffer
    /// pool states a shrink evicts (`Request::Tail`).
    pub(crate) fn undemoted(&self, keys: &[Key]) -> Vec<(BlockId, Key)> {
        keys.iter()
            .filter_map(|key| {
                let id = Cached::id(key);
                let row = self.cache.get(&id).filter(|row| row.key == *key)?;
                (row.tiers & DEVICE != 0 && row.tiers & HOST == 0).then_some((BlockId(id), *key))
            })
            .collect()
    }

    /// Whether this scheduler currently tracks any cached blocks.
    pub(crate) fn has_cached(&self) -> bool {
        !self.cache.is_empty()
    }

    /// Of `keys`, those not pinned by any active request of this scheduler (`pins == 0` or absent
    /// from local cache tracking). `BufferPool::evict` safely skips any block still pinned
    /// (`block_refs > 1`) and evicts only device copies while leaving host copies intact.
    pub(crate) fn unpinned_tail_keys(&self, keys: &[Key]) -> Vec<Key> {
        keys.iter()
            .copied()
            .filter(|key| {
                let id = Cached::id(key);
                self.cache
                    .get(&id)
                    .is_none_or(|row| row.key != *key || row.pins == 0)
            })
            .collect()
    }

    /// Packs `keys` into `Request::Evict` messages bounded by the queue record capacity.
    pub(crate) fn evict_requests(&self, keys: &[Key]) -> Vec<runtime::Request> {
        if keys.is_empty() {
            return Vec::new();
        }
        let fits = self.record.saturating_sub(EVICT_RECORD) / size_of::<Key>();
        keys.chunks(fits.max(1))
            .map(|chunk| runtime::Request::Evict {
                keys: chunk.to_vec(),
            })
            .collect()
    }

    /// `Flush` (SD §2.4): `Evict`s that name every key of `cache`, as many per record as a record
    /// holds; the buffer pool evicts those that no request pins, and `cache` keeps the keys its
    /// `Evicted` does not list.
    pub(crate) fn flush(&self) -> Vec<runtime::Request> {
        let keys: Vec<Key> = self.cache.values().map(|row| row.key).collect();
        self.evict_requests(&keys)
    }
}

/// The groups that stamped a request, as a set of [`Groups`]: those whose device block tables
/// held its entry.
pub(crate) fn stamped_groups(after: &runtime::Stamps) -> Groups {
    after.iter().fold(0, |bits, &(group, _)| bits | group.bit())
}

/// `request` as the scheduler applies its response `completion`: a `Load` or a `Store` responded
/// `Copy` narrowed to the keys the copy covers, which are the leading keys of a `Load` that have
/// a host copy and the keys of a `Store` whose device copy is valid in its group (BP §11), and
/// for which the response to its `Finish` speaks; a `Load` responded to with `Loaded` itself narrowed to no
/// key, since no leading key had a host copy the owner could not pin instead, so nothing was
/// copied and no entry was given (BP §11); any other request as it was written. The executor is
/// passed the request as it was written, which its completion responds (SD §2.1
/// `Executor::map`).
pub(crate) fn covered(request: &runtime::Request, completion: &Completion) -> runtime::Request {
    let mut narrowed = request.clone();
    match (&mut narrowed, completion) {
        (
            runtime::Request::Load { keys, .. } | runtime::Request::Store { keys, .. },
            Completion::Copy { keys: copied, .. },
        ) => keys.retain(|key| copied.contains(key)),
        (runtime::Request::Load { keys, .. }, Completion::Loaded) => keys.clear(),
        _ => {}
    }
    narrowed
}

#[cfg(test)]
mod tests {
    //! The cache as completions change it, over the session of `scheduler::tests::bench`:
    //! group A's blocks of class `KV` lie in the region numbered 4 (index 0), group B's in
    //! region 5 (index 1). Most cases drive a [`Kv`] built alone; the last ones drive it
    //! through a scheduler on a real queue pair, where the scheduler's responses to copies take
    //! part.

    use std::num::NonZeroU32;
    use std::sync::atomic::Ordering;

    use crate::batch::cache::ContextPolicy;
    use proto::config::{KvCacheConfig, SchedulerConfig};
    use storage::Key;
    use storage::runtime::{self, Cause, Completion, Medium, OwnerId};

    use super::super::super::tests::{A, B, Bench, KV, OWNER_A, PRODUCT, attached, bench, key};
    use super::super::super::{Request, WorkerGroup};
    use super::super::fixture::kv;
    use super::{Cached, DEVICE, HOST, Kv, REMOTE};

    /// The KV decisions of the bench's session alone, with request 1 attached to group A under
    /// `OWNER_A` as the holder of what they are told.
    struct Alone {
        kv: Kv,
        groups: Vec<WorkerGroup>,
        config: SchedulerConfig,
        holder: Request,
    }

    fn alone() -> Alone {
        let (kv, groups) = kv(4096);
        Alone {
            kv,
            groups,
            config: SchedulerConfig::default(),
            holder: attached(&[(A, OWNER_A, 3)]),
        }
    }

    impl Alone {
        /// The completion `completion` of `asked`, which acts for the holder while `held`.
        fn learn(&mut self, asked: &runtime::Request, completion: &Completion, held: bool) {
            let holder = held.then_some(&self.holder);
            let groups = &self.groups;
            self.kv.learn((asked, None), holder, completion, groups);
        }

        /// `commit`, submitted and stamped by group A's workers, responded to with `Committed`.
        fn commit(&mut self, commit: runtime::Request, held: bool) {
            self.kv.submitted(&commit);
            let mut stamped = commit;
            if let runtime::Request::Commit { after, .. } = &mut stamped {
                after.push((A, 1));
            }
            self.learn(&stamped, &Completion::Committed, held);
        }

        /// A `Listing` of 64-token blocks of class `KV` whose device copies lie in group A, each
        /// with its tiers.
        fn list(&mut self, keys: &[(Key, u8)]) {
            let keys = keys
                .iter()
                .map(|&(key, tiers)| (key, KV, 64, tiers, 1, 0))
                .collect();
            self.kv.submitted(&runtime::Request::List);
            self.learn(
                &runtime::Request::List,
                &Completion::Listing { keys },
                false,
            );
        }

        /// The holder gave up `keys`.
        fn unpin(&mut self, keys: &[Key]) {
            let groups = &self.groups;
            let holder = Some(&mut self.holder);
            self.kv.unpin(holder, keys, groups);
        }

        /// The `Victims` a step installs under an LRU schedule (`used_at` ascending, mirroring
        /// `arrival::preempt`), and whether it asks for a `List`.
        fn victims(&mut self) -> (Vec<runtime::Request>, bool) {
            self.victims_with(0, |blocks| {
                blocks.sort_by_key(|block| block.used_at());
                blocks.iter().map(|block| block.id().0).collect()
            })
        }

        /// Runs `victim_regions` + `apply_victims` using a caller-supplied schedule ordering.
        fn victims_with(
            &mut self,
            pending: u32,
            mut order: impl FnMut(&mut [evoserve::schedule::Block]) -> Vec<u64>,
        ) -> (Vec<runtime::Request>, bool) {
            let taking = vec![0; self.kv.region_count()];
            let (config, groups) = (&self.config, &self.groups);
            let (regions, list) = self
                .kv
                .victim_regions((&taking, pending), (false, 0), config, groups);
            let mut installing = Vec::new();
            for mut entry in regions {
                let planned = (!entry.batches.is_empty()).then(|| {
                    let mut ids = Vec::new();
                    for (_, blocks) in &mut entry.batches {
                        ids.extend(order(blocks));
                    }
                    ids
                });
                if let Some(req) = self.kv.apply_victims(
                    entry.region,
                    entry.number,
                    entry.reserve,
                    entry.fits,
                    entry.replace,
                    planned.as_deref(),
                ) {
                    installing.push(req);
                }
            }
            (installing, list)
        }
    }

    fn victims(keys: &[Key]) -> runtime::Request {
        runtime::Request::Victims {
            region: 4,
            keys: keys.to_vec(),
        }
    }

    fn commit(at: u32, key: Key) -> runtime::Request {
        runtime::Request::Commit {
            owner: OWNER_A,
            class: KV,
            at,
            key,
            tokens: 64,
            after: Vec::new(),
        }
    }

    fn pin(keys: &[Key]) -> runtime::Request {
        runtime::Request::Pin {
            owner: OWNER_A,
            class: KV,
            at: 0,
            keys: keys.to_vec(),
        }
    }

    fn pinned(blocks: u32, host: u32) -> Completion {
        Completion::Pinned {
            blocks: (0..blocks).map(|block| vec![(4, block + 1, 1)]).collect(),
            host,
        }
    }

    fn lookup(count: u8) -> Vec<Key> {
        (1..=count).map(key).collect()
    }

    #[test]
    fn a_committed_block_joins_the_order_when_its_last_holder_gives_it_up() {
        let mut alone = alone();

        // The request still holds the block it committed: cached, held, in no order.
        alone.commit(commit(0, key(1)), true);
        assert_eq!(alone.victims(), (Vec::new(), false));

        // Given up, it joins the order, whose head is installed once.
        alone.unpin(&[key(1)]);
        assert_eq!(alone.victims(), (vec![victims(&[key(1)])], false));
        assert_eq!(alone.victims(), (Vec::new(), false));

        // A block committed for a request that left before the response is in the order at once,
        // behind the block given up before it: a commit outlives its owner's `Detach` (BP §9,
        // R6), and the write policy may store the block.
        alone.commit(commit(1, key(2)), false);
        assert_eq!(alone.victims(), (vec![victims(&[key(1), key(2)])], false));
    }

    /// A block its request gave up before its `Commit` was responded to enters the eviction order
    /// as it was given up, ahead of a block given up after it but committed first.
    #[test]
    fn a_block_given_up_before_its_commit_is_responded_to_keeps_the_rank_it_was_given_up_with() {
        let mut alone = alone();
        alone.kv.submitted(&commit(0, key(1)));
        alone.unpin(&[key(1)]);
        alone.commit(commit(1, key(2)), true);
        alone.unpin(&[key(2)]);

        let mut responded = commit(0, key(1));
        if let runtime::Request::Commit { after, .. } = &mut responded {
            after.push((A, 1));
        }
        alone.learn(&responded, &Completion::Committed, false);
        assert_eq!(alone.victims(), (vec![victims(&[key(1), key(2)])], false));
    }

    /// A request that gives up the blocks it holds puts them in the eviction order the deepest
    /// first (SD §4.4).
    #[test]
    fn a_release_of_many_blocks_joins_the_eviction_order_deepest_first() {
        let mut alone = alone();
        for (at, byte) in [(0, 1), (1, 2), (2, 3)] {
            alone.commit(commit(at, key(byte)), true);
        }
        assert_eq!(alone.victims(), (Vec::new(), false));

        alone.unpin(&[key(1), key(2), key(3)]);
        let head = victims(&[key(3), key(2), key(1)]);
        assert_eq!(alone.victims(), (vec![head], false));
    }

    /// Blocks an admission pins leave the eviction order (SD §4.4, §4.5), and a block pinned by
    /// one more request stays out of it.
    #[test]
    fn pinned_blocks_leave_the_eviction_order() {
        let mut alone = alone();
        alone.list(&[(key(1), DEVICE), (key(2), DEVICE), (key(3), DEVICE)]);
        let head = victims(&[key(1), key(2), key(3)]);
        assert_eq!(alone.victims(), (vec![head], false));

        alone.learn(&pin(&[key(3), key(1)]), &pinned(2, 0), true);
        alone.learn(&pin(&[key(3)]), &pinned(1, 0), true);
        assert_eq!(alone.victims(), (vec![victims(&[key(2)])], false));
    }

    /// Blocks a scheduler never used enter its eviction order as its startup `Listing` orders
    /// them (the blocks the serving schedulers would evict first first), not by their keys: a
    /// scheduler that starts beside a warm cache installs a head that names them in the
    /// listing's order.
    #[test]
    fn listed_blocks_enter_the_eviction_order_as_the_listing_orders_them() {
        let mut alone = alone();
        // One step of 128 tokens takes two blocks of 64 tokens: the head covers two units.
        alone.config.max_num_batched_tokens = 128;
        alone.list(&[(key(3), DEVICE), (key(1), DEVICE), (key(2), DEVICE)]);
        assert_eq!(alone.victims(), (vec![victims(&[key(3), key(1)])], false));
    }

    /// The installed victim order comes solely from the schedule rather than a native LRU order:
    /// a schedule that prefers evicting the most recently used blocks installs them in that order.
    #[test]
    fn installed_victims_follow_the_schedules_order_without_native_lru() {
        let mut alone = alone();
        alone.config.max_num_batched_tokens = 128;
        alone.list(&[(key(1), DEVICE), (key(2), DEVICE), (key(3), DEVICE)]);

        let (installed, list) = alone.victims_with(0, |blocks| {
            blocks.sort_by_key(|block| std::cmp::Reverse(block.used_at()));
            blocks.iter().map(|block| block.id().0).collect()
        });
        assert_eq!((installed, list), (vec![victims(&[key(3), key(2)])], false));
    }

    #[test]
    fn the_order_is_least_recently_used_first_and_available_counts_what_lies_beyond_its_head() {
        let mut alone = alone();
        // One step of 128 tokens takes two blocks of 64 tokens: the head covers two units.
        alone.config.max_num_batched_tokens = 128;
        alone.list(&[(key(1), DEVICE), (key(2), DEVICE), (key(3), DEVICE)]);
        assert_eq!(alone.victims(), (vec![victims(&[key(1), key(2)])], false));

        // The buffer pool's word counts the head; the KV decisions add the block beyond it.
        alone.kv.set_words(0, [5, 0, 0]);
        alone.kv.read_capacity(&[]);
        assert_eq!(alone.kv.available(0), 6);

        // A block pinned and given up again is the most recently used.
        alone.learn(&pin(&[key(1)]), &pinned(1, 0), true);
        alone.unpin(&[key(1)]);
        assert_eq!(alone.victims(), (vec![victims(&[key(2), key(3)])], false));
        alone.kv.read_capacity(&[]);
        assert_eq!(alone.kv.available(0), 6);

        // What the requests not yet responded to take is not available.
        alone.kv.read_capacity(&[(0, 4)]);
        assert_eq!(alone.kv.available(0), 2);
    }

    /// The head of an order covers one step's tokens in blocks of the class's own size: a step
    /// of 128 tokens takes 8 blocks of a cache group of 16-token blocks, whatever block size the
    /// deployment states for its widest cache group (SD §4.5).
    #[test]
    fn the_head_covers_a_steps_tokens_in_blocks_of_the_classs_own_size() {
        let mut alone = alone();
        alone.config.max_num_batched_tokens = 128;
        let capacity = &mut alone.groups[0].capacity;
        capacity.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(64),
            ..KvCacheConfig::default()
        });
        capacity.cache_groups = vec![(ContextPolicy::append(), 16)];

        let listed: Vec<(Key, u8)> = lookup(10).into_iter().map(|key| (key, DEVICE)).collect();
        alone.list(&listed);
        assert_eq!(alone.victims(), (vec![victims(&lookup(8))], false));
    }

    #[test]
    fn pins_evictions_and_refusals_correct_what_cache_expects() {
        let mut alone = alone();
        let both = DEVICE | HOST;
        alone.list(&[
            (key(1), DEVICE),
            (key(2), both),
            (key(3), DEVICE),
            (key(4), DEVICE),
            (key(5), DEVICE),
        ]);
        let keys = lookup(6);
        assert_eq!(
            alone.kv.expected_hit(&keys, A),
            [DEVICE, both, DEVICE, DEVICE, DEVICE, 0]
        );
        assert_eq!(alone.kv.expected_hit(&keys, B), [0, HOST, 0, 0, 0, 0]);

        // One key of three pinned: the other two are not valid in the group, and the first of
        // them has a host copy, the second none.
        alone.learn(&pin(&keys[..3]), &pinned(1, 1), true);
        assert_eq!(
            alone.kv.expected_hit(&keys, A),
            [DEVICE, HOST, 0, DEVICE, DEVICE, 0]
        );

        // A key an allocation evicted, and a clone's source the buffer pool does not hold.
        let allocate = runtime::Request::Allocate {
            owner: OWNER_A,
            class: KV,
            at: 1,
            count: 1,
            units: 0,
        };
        let allocated = Completion::Allocated {
            runs: vec![(4, 2, 1)],
            evicted: vec![key(4)],
        };
        alone.learn(&allocate, &allocated, true);
        let clone = runtime::Request::Clone {
            owner: OWNER_A,
            class: KV,
            at: 2,
            key: key(5),
        };
        alone.learn(&clone, &Completion::Refused { cause: Cause::Key }, true);
        assert_eq!(alone.kv.expected_hit(&keys, A), [DEVICE, HOST, 0, 0, 0, 0]);
        let groups = &alone.groups;
        assert!(
            alone.kv.victim(Cached::id(&key(1)), 0, groups).is_none(),
            "it is held"
        );
        assert!(
            alone.kv.victim(Cached::id(&key(2)), 0, groups).is_none(),
            "on the host alone"
        );

        // Keys left on no tier are gone.
        for byte in [3, 4, 5] {
            assert!(
                alone.kv.class_of(&key(byte)).is_none(),
                "key {byte} is gone"
            );
        }
    }

    /// Evictable units the eviction order cannot account for, beyond what the responses not read
    /// yet may have made shared, ask for one `List`, and no more while it is without a response.
    #[test]
    fn evictable_units_the_order_cannot_account_for_ask_for_one_list() {
        let mut alone = alone();
        alone.list(&[(key(1), DEVICE)]);

        // Three unpinned units in the region, of which the scheduler knows one.
        alone.kv.set_words(0, [0, 0, 3]);
        let pending = alone.victims_with(2, |blocks| {
            blocks.sort_by_key(|block| block.used_at());
            blocks.iter().map(|block| block.id().0).collect()
        });
        assert_eq!(
            pending,
            (vec![victims(&[key(1)])], false),
            "two may be pending"
        );

        assert_eq!(alone.victims(), (Vec::new(), true));
        alone.kv.submitted(&runtime::Request::List);
        assert_eq!(alone.victims(), (Vec::new(), false), "one is asked");
    }

    /// A `List` refused for exceeding the completion ring must not be re-submitted in a tight
    /// loop while evictable units stay at or above the refused level; it retries once evictable
    /// units drop.
    #[test]
    fn a_refused_list_does_not_spin_until_evictable_units_drop() {
        let mut alone = alone();
        alone.list(&[(key(1), DEVICE)]);
        let _ = alone.victims();

        // Three unpinned units in the region, only one known: asks for a `List`.
        alone.kv.set_words(0, [0, 0, 3]);
        assert_eq!(alone.victims(), (Vec::new(), true));
        alone.kv.submitted(&runtime::Request::List);

        // Buffer pool refuses the `List` as oversized for the completion ring.
        alone.learn(
            &runtime::Request::List,
            &Completion::Refused {
                cause: Cause::Request,
            },
            false,
        );
        assert_eq!(
            alone.victims(),
            (Vec::new(), false),
            "must not livelock re-asking List at same evictable count"
        );

        // Once evictable units drop below the refused level (still above known), `List` retries.
        alone.kv.set_words(0, [0, 0, 2]);
        assert_eq!(alone.victims(), (Vec::new(), true));
    }

    /// A pin holds a key's device block; its host copy stays in the host region's order, which
    /// the buffer pool's `evictable` word of that region counts: no `List` is asked for it.
    #[test]
    fn a_pinned_blocks_host_copy_stays_in_the_host_regions_order() {
        let mut alone = alone();
        // The region numbered 6 (index 2) stands for the host region of class `KV`, its blocks
        // one unit.
        alone.kv.classes_mut()[usize::from(KV)].host = Some((2, 1));
        alone.kv.classes_mut()[usize::from(PRODUCT)].units = 1;
        alone.list(&[(key(1), DEVICE | HOST)]);
        let host_victims = runtime::Request::Victims {
            region: 6,
            keys: vec![key(1)],
        };
        assert_eq!(
            alone.victims(),
            (vec![victims(&[key(1)]), host_victims], false)
        );

        // A request pins the device block; the host copy is still evictable there, and the
        // device region's order loses the block: every evictable unit is accounted for.
        alone.kv.set_words(2, [0, 0, 1]);
        alone.learn(&pin(&[key(1)]), &pinned(1, 0), true);
        assert_eq!(alone.victims(), (vec![victims(&[])], false));
    }

    #[test]
    fn a_listing_states_the_whole_cache() {
        let mut alone = alone();
        alone.list(&[(key(1), DEVICE), (key(2), DEVICE | HOST)]);
        alone.list(&[(key(2), DEVICE), (key(3), HOST)]);
        assert_eq!(alone.kv.expected_hit(&lookup(3), A), [0, DEVICE, HOST]);

        // The first listing's block that the second does not name is gone.
        assert!(alone.kv.class_of(&key(1)).is_none());
        assert_eq!(alone.kv.class_of(&key(3)), Some(KV));
    }

    /// A block whose host copy the host tier evicted while its device copy stayed is not offered
    /// to the host again: storing it would evict the next least recently used host copy, itself
    /// a device block offered again in turn, for as long as the device holds more of the class's
    /// blocks than its host region (SD §4.4 "The write policy").
    #[test]
    fn a_block_the_host_tier_evicted_is_not_offered_again_while_on_the_device() {
        let mut alone = alone();
        // The region numbered 6 (index 2) is the host region of class `KV`, its blocks one unit.
        alone.kv.regions_mut()[2].1.tier = Medium::Host;
        alone.kv.classes_mut()[usize::from(KV)].host = Some((2, 1));
        alone.list(&[(key(1), DEVICE | HOST), (key(2), DEVICE)]);
        assert!(alone.kv.unhosted().is_empty(), "a listing offers nothing");

        // Key 2's store took the host unit of key 1's copy.
        let store = runtime::Request::Store {
            group: A,
            keys: vec![key(2)],
            tier: Medium::Host,
        };
        let copy = Completion::Copy {
            group: A,
            keys: vec![key(2)],
            from: vec![(4, 2, 1)],
            to: vec![(6, 1, 1)],
            evicted: vec![key(1)],
            encodings: None,
            parts: Vec::new(),
        };
        alone.learn(&store, &copy, false);

        assert_eq!(alone.kv.expected_hit(&lookup(1), A), [DEVICE]);
        assert!(alone.kv.unhosted().is_empty());
    }

    /// The remote store's response names the keys it stored, and a prefetch brings the leading
    /// keys the source found to the host.
    #[test]
    fn a_remote_store_and_a_prefetch_place_the_keys_they_name() {
        let mut alone = alone();
        alone.list(&[(key(1), DEVICE)]);
        let remote = runtime::Request::Store {
            group: A,
            keys: vec![key(1)],
            tier: Medium::Remote,
        };
        let stored = Completion::Stored { keys: vec![key(1)] };
        alone.learn(&remote, &stored, false);
        let prefetch = runtime::Request::Prefetch {
            group: A,
            class: KV,
            units: 0,
            keys: vec![key(4), key(5), key(6)],
            deadline: 0,
        };
        let prefetched = Completion::Prefetched {
            found: 2,
            evicted: Vec::new(),
        };
        alone.learn(&prefetch, &prefetched, false);
        assert_eq!(
            alone.kv.expected_hit(&lookup(6), A),
            [DEVICE | REMOTE, 0, 0, HOST, HOST, 0]
        );
    }

    /// The request `Bench::attach` adds.
    const ID: proto::request::RequestId = proto::request::RequestId(1);

    type Output = (
        runtime::RequestId,
        Option<OwnerId>,
        runtime::Request,
        Completion,
    );

    /// Writes `request`, which takes no stamp, responds to it with `completion`, and returns what the
    /// scheduler applies.
    fn exchange(
        bench: &mut Bench,
        request: runtime::Request,
        completion: &Completion,
    ) -> Vec<Output> {
        bench.scheduler.submit(request);
        bench.scheduler.post().unwrap();
        let taken = bench.take();
        assert_eq!(taken.len(), 1, "one request was written");
        bench.complete(taken[0].0, completion);
        bench.responses()
    }

    /// A copy's request is applied as the keys its copy covers, and the response to its `Finish`,
    /// stamped by the copy's group, places them for the scheduler's owner; the scheduler reads
    /// the capacity words the buffer pool writes for the KV decisions.
    #[test]
    fn a_copy_names_the_keys_it_covers_and_the_response_to_its_finish_places_them() {
        let mut bench = bench(4096);
        bench.attach(&[(A, OWNER_A, 3)]);

        // A load of three keys whose copy covers two: the request applied names those two.
        let load = |count| runtime::Request::Load {
            owner: OWNER_A,
            class: KV,
            at: 0,
            keys: lookup(count),
        };
        let copy = Completion::Copy {
            group: A,
            keys: lookup(2),
            from: vec![(9, 0, 1), (9, 1, 1)],
            to: vec![(4, 2, 1), (4, 3, 1)],
            evicted: Vec::new(),
            encodings: None,
            parts: Vec::new(),
        };
        let responses = exchange(&mut bench, load(3), &copy);
        assert_eq!(responses[0].2, load(2));

        let mut finish = runtime::Request::Finish {
            copy: responses[0].0,
            ok: true,
            after: Vec::new(),
        };
        if let runtime::Request::Finish { after, .. } = &mut finish {
            after.push((A, 1));
        }
        bench.scheduler.stamped(vec![finish]);
        bench.scheduler.post().unwrap();
        let taken = bench.take();
        assert_eq!(taken.len(), 1, "the stamped request was written");
        bench.complete(taken[0].0, &Completion::Loaded);
        let responses = bench.responses();
        assert_eq!(responses[0].2, load(2));
        let kv = &bench.scheduler.kv;
        assert_eq!(kv.expected_hit(&lookup(3), A), [DEVICE, DEVICE, 0]);
        let groups = &bench.scheduler.groups;
        assert!(
            kv.victim(Cached::id(&key(1)), 0, groups).is_none(),
            "loaded for the request"
        );
        bench.scheduler.unpin(ID, &lookup(2));
        let kv = &bench.scheduler.kv;
        let groups = &bench.scheduler.groups;
        assert!(kv.victim(Cached::id(&key(1)), 0, groups).is_some());

        // The buffer pool's `available` word of region 4 is register 2; the two blocks given up
        // lie beyond the head the scheduler installed.
        bench.pool.register(2).store(7, Ordering::Release);
        bench.scheduler.read_capacity();
        assert_eq!(bench.scheduler.kv.available(0), 9);
    }
}
