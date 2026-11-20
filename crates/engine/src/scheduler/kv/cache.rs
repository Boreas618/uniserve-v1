//! What a scheduler knows of the cache (`specs/scheduler-design.md` §4.5), the decision half of
//! vLLM's block pool (`vllm/v1/core/block_pool.py`): the [`Cached`] row of every cached block it
//! knows of, in `Kv::cache` by [`Cached::id`] (vLLM's `BlockHashToBlockMap`), and per region the
//! eviction order of the blocks no request of the scheduler holds, least recently used first, in
//! `Kv::order` (the free block queue's order: `touch` takes a block out, `free_blocks` puts it
//! back last).
//!
//! Every completion read from the queue pair is applied here ([`Kv::learn`]), one dropped for a
//! forgotten owner too, since what it states of the buffer pool's cache holds all the same; a
//! request gives up the blocks it holds by [`Kv::unpin`]. Before a step's requests are written,
//! [`Kv::victims`] states the head of each order to install by `Victims`, ahead of the step's
//! allocations, and asks for a `List` when the buffer pool counts evictable units the scheduler
//! cannot account for.

use std::collections::HashSet;
use std::time::Instant;

use proto::config::SchedulerConfig;
use storage::Key;
use storage::runtime::{self, Cause, Completion, GroupId, Groups, Tier};
use uniserve::schedule::{Block, BlockId};
use uniserve::time::Instant as Moment;

use super::super::{Request, WorkerGroup, monotonic_nanos};
use super::{DEVICE, HOST, Kv, REMOTE};

/// The low watermark: blocks of each class a running request holds beyond its next call (SD §4.4).
pub(crate) const LOW_WATERMARK: u32 = 1;

/// The bytes of a `Victims` record besides its keys (`storage::runtime`).
const VICTIMS_RECORD: usize = 14;

/// The bytes of an `Evict` record besides its keys (`storage::runtime`): the request's number,
/// its variant and the length of its key list.
const EVICT_RECORD: usize = 13;

/// The fewest blocks a shortage states when its region's order holds as many: the least recently
/// read, so that the schedule's message stays small however large the cache.
pub(crate) const SHORTAGE_BLOCKS: usize = 1024;

/// The most blocks one step offers to the host KV cache: a long context's blocks leave over the
/// steps after it.
pub(crate) const OFFERS_PER_STEP: usize = 1024;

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
    /// Applies what the completion `completion` of `asked` states of the cache, and returns how
    /// many blocks it lists as evicted. `holder` is the request of the owner `asked` acts for,
    /// `None` once that owner is forgotten. The response to a `Finish` speaks for the copy's
    /// request as the scheduler kept it, narrowed to the keys the copy covers ([`covered`]): the
    /// caller passes that request as `asked`, with `copy` the groups that stamped the `Finish`
    /// (the copy's group), as a set of [`Groups`].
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
            (R::List, Completion::Listing { keys }, None) => self.listed(keys, groups),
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
                let held = holder.and_then(|row| row.block_table(usize::from(*class)));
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
                    tier: Tier::Host,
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
            (
                R::Store {
                    keys,
                    tier: Tier::Host,
                    ..
                },
                Completion::Full { .. },
                None,
            ) => self.refuse(keys, true, groups),
            (
                R::Store {
                    keys,
                    tier: Tier::Host,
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
                    tier: Tier::Host,
                    ..
                },
                Completion::Stored { .. } | Completion::Done,
                _,
            ) => self.refuse(keys, false, groups),
            (
                R::Store {
                    tier: Tier::Remote, ..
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
            (R::Evict { .. }, Completion::Evicted { keys }, None) => {
                count += keys.len();
                for key in keys {
                    self.invalidate(key, Groups::MAX, groups);
                }
            }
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

    /// Records that a `Store` to the host stored nothing for `keys`.
    fn refuse(&mut self, keys: &[Key], full: bool, groups: &[WorkerGroup]) {
        for key in keys {
            let Some(region) = self.host_region_of(key) else {
                continue;
            };
            let stores = self.stores.get(region).copied().unwrap_or(0);
            let word = full.then(|| self.word(region, 0));
            self.change_row(key, None, groups, |row| row.refused = Some((stores, word)));
            self.unstored.insert(Cached::id(key));
        }
    }

    /// Whether `row`'s last `Store` to the host stored nothing for it and nothing has happened
    /// since that could change the response (SD §4.4 "The write policy").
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

    /// `key`'s block is on the device in `holders`, held by `pins` more requests and last used
    /// at `used`.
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

    /// Applies a `Listing` completion to `cache`.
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
    }

    /// The copy of `key` in `region` (by index) left it.
    fn drop_copy(&mut self, key: &Key, region: usize, groups: &[WorkerGroup]) {
        let Some(class) = self.cache.get(&Cached::id(key)).map(|row| row.class) else {
            return;
        };
        if self.on_tier(region, Tier::Host) {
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

    /// `key`'s device copy is not valid in the groups `holders` (bits).
    fn invalidate(&mut self, key: &Key, holders: Groups, groups: &[WorkerGroup]) {
        self.change_row(key, None, groups, |row| {
            row.groups &= !holders;
            if row.groups == 0 {
                row.tiers &= !DEVICE;
            }
        });
    }

    /// `request` (`None` for a request that left) gave up the read-only blocks of `keys`, in
    /// position order, by a `Release` or a `Detach` the scheduler submits.
    pub(crate) fn unpin(
        &mut self,
        request: Option<&mut Request>,
        keys: &[Key],
        groups: &[WorkerGroup],
    ) {
        let mut keys = keys.to_vec();
        if let Some(request) = request {
            keys.retain(|key| !request.take_unpinned(key));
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
    /// row left on no tier leaves `cache`. The orders follow the row.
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

        for (row, enter) in before
            .map(|row| (row, false))
            .into_iter()
            .chain(after.map(|row| (row, true)))
        {
            for (region, units) in self.placed(&row, groups) {
                let (Some(order), Some(ordered)) =
                    (self.order.get_mut(region), self.ordered.get_mut(region))
                else {
                    continue;
                };
                if enter && order.insert((row.last_used, id)) {
                    *ordered = ordered.saturating_add(units);
                } else if !enter && order.remove(&(row.last_used, id)) {
                    *ordered = ordered.saturating_sub(units);
                }
            }
        }
        match after {
            Some(row) => self.cache.insert(id, row),
            None => self.cache.remove(&id),
        };
        self.events.changed(key, after.map_or(0, |row| row.tiers));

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

    /// The regions (by index) whose order holds `row`, each with the units the block takes there.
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

    /// Whether blocks of `class` are KV pages (a class with a fixed block size).
    fn is_page(&self, class: u8) -> bool {
        self.classes
            .get(usize::from(class))
            .is_some_and(|stated| stated.units > 0)
    }
}

/// What a decision reads of the cache (SD §4.4, §4.5).
impl Kv {
    /// The tiers on which `cache` expects each of an admission's lookup keys of one class, read
    /// by an owner on `group`.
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

    /// How many of `keys` name blocks in the eviction order of `group`'s regions.
    pub(crate) fn unheld(&self, keys: &[Key], group: GroupId) -> u32 {
        let unheld = keys.iter().filter(|key| {
            self.cache
                .get(&Cached::id(key))
                .is_some_and(|row| row.key == **key && row.ordered_in(group))
        });
        u32::try_from(unheld.count()).unwrap_or(u32::MAX)
    }

    /// Per region of its class in `group` (by index), the units of the block of `key` that
    /// `available` counts as evictable.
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

    /// The cached block of `id` when it is on the device with no request holding it, in `region`.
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

    /// The cached blocks of `region` no request holds, as a shortage states them to the schedule.
    pub(crate) fn blocks(&self, region: usize, need: u32) -> Vec<Block> {
        let bound = SHORTAGE_BLOCKS.max(need as usize);
        let order = self.order.get(region).into_iter().flatten();
        order
            .filter_map(|&(_, id)| self.cache.get(&id).map(|row| (id, row)))
            .take(bound)
            .map(|(id, row)| {
                let used_at = Moment::from_nanos(row.last_used);
                Block::new(BlockId(id), 0, used_at, u32::from(row.tokens))
            })
            .collect()
    }

    /// The pages a step offers to the host KV cache (at most [`OFFERS_PER_STEP`]).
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

    /// First group in `groups` that holds `row`'s device copy.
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

/// What a step asks of the buffer pool for the cache (SD §3.1, §3.4, §4.4, §4.5).
impl Kv {
    /// The `Victims` each region of the queue pair needs before the step's requests are written,
    /// and whether a `List` is due.
    pub(crate) fn victims(
        &mut self,
        (taking, pending): (&[u32], u32),
        (shrinking, running): (bool, usize),
        config: &SchedulerConfig,
        groups: &[WorkerGroup],
    ) -> (Vec<runtime::Request>, bool) {
        let fits = self.record.saturating_sub(VICTIMS_RECORD) / size_of::<Key>();
        let mut installing = Vec::new();
        for (number, region) in self.used.clone() {
            let taken = taking.get(region).copied().unwrap_or(0);
            let whole = shrinking || self.excess(region) > 0 || self.stale(region);
            let reserve =
                (!whole).then(|| self.reserve(region, running, config, groups).max(taken));
            let reserve = reserve.unwrap_or(u32::MAX);
            let (mut head, mut covered) = (Vec::new(), 0u32);
            for &(_, id) in self.order.get(region).into_iter().flatten() {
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
                installing.push(runtime::Request::Victims {
                    region: number,
                    keys,
                });
                if let Some(installed) = self.installed.get_mut(region) {
                    *installed = head;
                }
            }
        }

        let unknown = self.used.iter().any(|&(_, region)| {
            let largest = self
                .classes_in(region, groups)
                .map(|class| self.class_units(class, region))
                .max()
                .unwrap_or(0);
            let known = self
                .ordered
                .get(region)
                .copied()
                .unwrap_or(0)
                .saturating_add(pending.saturating_mul(largest));
            self.classes_in(region, groups)
                .all(|class| self.classes[usize::from(class)].units > 0)
                && self.word(region, 2) > known
        });
        let asked = self.lists_asked > self.lists_responded;
        (installing, unknown && !asked)
    }

    /// The units one step's allocations can take from `region` (by index), SD §4.5.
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
                .find_map(|group| group.cache_groups().get(usize::from(class)))
                .map_or(deployment, |&(_, block)| block);
            let blocks = tokens
                .div_ceil(block.max(1))
                .saturating_add(LOW_WATERMARK.saturating_mul(running));
            blocks.saturating_mul(self.class_units(class, region).max(1))
        });
        reserve.fold(0, u32::saturating_add)
    }

    /// The step's offload to the host KV cache (SD §3.4).
    pub(crate) fn offload(
        &mut self,
        pages: &[u64],
        storing: &HashSet<Key>,
        groups: &[WorkerGroup],
    ) -> Vec<runtime::Request> {
        let mut again: Vec<(u64, u64)> = Vec::new();
        let mut held_back = HashSet::new();
        for id in std::mem::take(&mut self.unstored) {
            let Some(row) = self.cache.get(&id) else {
                continue;
            };
            if row.tiers & HOST != 0 || row.tiers & DEVICE == 0 {
                continue;
            }
            if row.pins > 0 || storing.contains(&row.key) || self.store_refused(row) {
                held_back.insert(id);
            } else {
                again.push((row.last_used, id));
            }
        }
        self.unstored = held_back;
        again.sort_unstable();

        let mut offered = HashSet::new();
        let mut stores: Vec<(GroupId, Vec<Key>)> = Vec::new();
        let named = pages.iter().copied();
        for id in named.chain(again.into_iter().map(|(_, id)| id)) {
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
                tier: Tier::Host,
            })
            .collect()
    }

    /// Of `keys`, the cached blocks with a device copy and no host copy (`Message::Demote`).
    pub(crate) fn undemoted(&self, keys: &[Key]) -> Vec<(BlockId, Key)> {
        keys.iter()
            .filter_map(|key| {
                let id = Cached::id(key);
                let row = self.cache.get(&id).filter(|row| row.key == *key)?;
                (row.tiers & DEVICE != 0 && row.tiers & HOST == 0).then_some((BlockId(id), *key))
            })
            .collect()
    }

    /// `Flush` (SD §2.4): `Evict`s that name every key of `cache`.
    pub(crate) fn flush(&self) -> Vec<runtime::Request> {
        let fits = self.record.saturating_sub(EVICT_RECORD) / size_of::<Key>();
        let keys: Vec<Key> = self.cache.values().map(|row| row.key).collect();
        keys.chunks(fits.max(1))
            .map(|keys| runtime::Request::Evict {
                keys: keys.to_vec(),
            })
            .collect()
    }
}

/// The groups that stamped a request, as a set of [`Groups`].
pub(crate) fn stamped_groups(after: &runtime::Stamps) -> Groups {
    after.iter().fold(0, |bits, &(group, _)| bits | group.bit())
}

/// `request` narrowed to the keys its `Copy`/`Loaded` response actually covers (BP §11).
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
