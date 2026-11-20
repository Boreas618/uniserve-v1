//! What the buffer pool states about itself: the capacity words of a
//! region, what each block is observed as ([`BlockState`], the first row
//! that applies), what waits, and whether its tables are consistent.
//!
//! The capacity words are made of counts the regions keep: the free units,
//! the units of shared blocks nothing but their entry holds (evictable, and
//! available to the queue pairs whose order names their keys), and the
//! units of retired blocks. A block records what its units count as
//! ([`Capacity`]), which follows from whether an entry holds it, how many
//! references make it private, and how many it has.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use storage::protocol::{
    BlockCount, BlockState, BufferPoolListing, CopyListing, GroupListing, Key, Waiting,
};
use storage::runtime::{GroupId, OwnerId, Tier};

use super::{Block, BufferPool, Capacity, ClientId, Copy, Deferred, Held, QueueId, Target};

/// Per block, by its address: the key an entry caches it under.
type CachedBy = HashMap<*const Block, Key>;

/// Per block, by its address: the references that make it private.
type Owning = HashMap<*const Block, u32>;

/// What a block's units count as, with `references` references held: a
/// shared block only its entry holds is evictable, and a block no entry
/// holds and no reference makes private is retired.
fn counted(block: &Block, references: usize) -> Capacity {
    match block.cached.get() {
        Some(key) if references == 1 => Capacity::Evictable(key),
        Some(_) => Capacity::Nothing,
        None if references > 0 && block.owned.get() == 0 => Capacity::Retired,
        None => Capacity::Nothing,
    }
}

impl BufferPool {
    /// The epoch of a session, while it is open.
    pub fn epoch(&self, client: ClientId) -> Option<u64> {
        self.sessions.get(&client).copied()
    }

    /// The name of a region, by a number the pool gave it: a region keeps its place among the
    /// pool's regions for the pool's life, so every number a run or a completion states names
    /// one.
    pub fn region_name(&self, region: u8) -> &str {
        &self.regions[usize::from(region)].name
    }

    /// The host and the part index of the host part numbered `memory`; `None` for a memory.
    pub(super) fn host_part(&self, memory: u8) -> Option<(&str, u32)> {
        match self.memories.get(usize::from(memory))? {
            (host, Some(part)) => Some((host, *part)),
            (_, None) => None,
        }
    }

    /// Evicts the copies an epoch made whose update was rolled back, as far
    /// as nothing else holds them: no epoch can use them.
    pub(super) fn sweep(&mut self) {
        let rolled =
            |maker: &Option<u64>| maker.is_some_and(|epoch| !self.trial.contains_key(&epoch));
        let mut copies = Vec::new();
        for (key, entry) in &self.cache {
            copies.extend(
                entry
                    .copies()
                    .filter(|(_, maker)| rolled(maker))
                    .map(|(block, _)| (*key, block.region())),
            );
        }
        for (key, region) in copies {
            self.evict_in(&key, region);
        }
    }

    /// Whether a crossing of the owner waits for its stamps or for a copy
    /// to end, or runs: any of its crossings, or with `entry` the one of its
    /// position of a class into a group.
    pub(super) fn replicating(
        &self,
        client: ClientId,
        owner: OwnerId,
        entry: Option<(u8, u32, GroupId)>,
    ) -> bool {
        let named = |class: u8, at: u32, group: GroupId| {
            entry.is_none_or(|entry| entry == (class, at, group))
        };
        let deferred = self
            .groups
            .iter()
            .filter(|((of, _), _)| *of == client)
            .flat_map(|(_, group)| &group.deferred);
        let waits = deferred.into_iter().any(|(_, work)| {
            matches!(work, Deferred::Replicate { owner: other, class, at, to, .. }
                if *other == owner && named(*class, *at, *to))
        });
        let runs = self.copies_of(client).any(|copy| {
            matches!(copy.to, Target::Memory { owner: other, class, at, group, .. }
                if other == owner && named(class, at, group))
        });
        waits || runs
    }

    /// What the pool holds on each of its tiers, for the deployment's KV program's directory
    /// (`scheduling::kv::Directory`): per tier, the device's then the host's, the keys of the
    /// committed copies on it, those its schedulers would evict first first (their installed
    /// orders, a key at its earliest place in any of them) and the others after them by key, and
    /// the units of the tier's open regions that hold blocks of a class: the device regions the
    /// groups take blocks from, which leaves out their slot rows, and every host region. A copy
    /// an epoch on trial made is no epoch's to share yet and is left out.
    pub fn holdings(&self) -> Vec<(Tier, Vec<Key>, u64)> {
        let blocks: HashSet<u8> = self
            .groups
            .values()
            .flat_map(|group| group.regions.iter().flatten().copied())
            .collect();
        [Tier::Device, Tier::Host]
            .into_iter()
            .map(|tier| {
                let regions = self.regions.iter().enumerate().filter(|(number, region)| {
                    let holds = tier == Tier::Host || blocks.contains(&(*number as u8));
                    region.tier == tier && !region.is_closed() && holds
                });
                let capacity = regions
                    .clone()
                    .map(|(_, region)| u64::from(region.units()))
                    .sum();
                let regions = regions.map(|(_, region)| region);

                let mut place: HashMap<Key, usize> = HashMap::new();
                for region in regions {
                    region.record_eviction_order(&mut place);
                }
                let mut keys: Vec<Key> = self
                    .cache
                    .iter()
                    .filter(|(_, entry)| match tier {
                        Tier::Device => entry.device.iter().any(|(_, maker)| maker.is_none()),
                        Tier::Host => entry
                            .host
                            .as_ref()
                            .is_some_and(|(_, maker, _)| maker.is_none()),
                        Tier::Remote => false,
                    })
                    .map(|(key, _)| *key)
                    .collect();
                keys.sort_unstable_by_key(|key| {
                    (place.get(key).copied().unwrap_or(usize::MAX), *key)
                });
                (tier, keys, capacity)
            })
            .collect()
    }

    /// Notes that the holders of a block changed: it is counted again once
    /// the handler running now is done ([`Self::settle_counts`]).
    pub(super) fn touch(&self, block: &Rc<Block>) {
        self.touched.borrow_mut().push(Rc::downgrade(block));
    }

    /// Counts again every block whose holders changed since the last time:
    /// the work of the requests that changed them, never a scan.
    pub(super) fn settle_counts(&mut self) {
        let touched = std::mem::take(self.touched.get_mut());
        for noted in touched {
            // A block gone meanwhile left its counts with its last reference.
            if let Some(block) = noted.upgrade() {
                // The reference upgraded here is no holder's.
                let now = counted(&block, Rc::strong_count(&block) - 1);
                self.count(&block, now);
            }
        }
    }

    /// The last reference to a block goes: its units count as nothing.
    pub(super) fn uncount(&mut self, block: &Block) {
        self.count(block, Capacity::Nothing);
    }

    /// Moves a block's units from what they were counted as to `now`, in
    /// every region it has a run of.
    fn count(&mut self, block: &Block, now: Capacity) {
        let was = block.counted.get();
        if was == now {
            return;
        }
        block.counted.set(now);
        for run in block.runs.borrow().iter() {
            let region = &mut self.regions[usize::from(run.region())];
            for (state, adds) in [(was, false), (now, true)] {
                match state {
                    Capacity::Nothing => {}
                    Capacity::Evictable(key) => region.count_evictable(&key, run.count(), adds),
                    Capacity::Retired => region.count_retiring(run.count(), adds),
                }
            }
        }
    }

    /// Whether a copy of the session `client` makes the block it writes
    /// private: it writes for a target that exists, in place of no content
    /// others read.
    pub(super) fn live(&self, client: ClientId, copy: &Copy) -> bool {
        self.target_exists(client, &copy.to) && !written_in_place(copy)
    }

    /// By a scan of every holder: the key each cached block is cached
    /// under, and the references that make each block private.
    fn holders(&self) -> (CachedBy, Owning) {
        let mut cached = HashMap::new();
        for (key, entry) in &self.cache {
            for (block, _) in entry.copies() {
                cached.insert(Rc::as_ptr(block), *key);
            }
        }
        let mut owned: Owning = HashMap::new();
        let mut own = |block: &Rc<Block>| *owned.entry(Rc::as_ptr(block)).or_default() += 1;
        for owner in self.owners.values() {
            own(&owner.slot);
            for held in owner.tables.iter().flat_map(BTreeMap::values) {
                if let Held::Private(block) = held {
                    own(block);
                }
            }
        }
        for (_, work) in self.groups.values().flat_map(|group| &group.deferred) {
            if let Deferred::Commit { block, .. } = work {
                own(block);
            }
        }
        for ((queue, _), copies) in &self.copies {
            for copy in copies.iter().filter(|copy| self.live(queue.0, copy)) {
                own(&copy.write);
            }
        }
        (cached, owned)
    }

    /// Counts every block from its holders, and every region afresh: of a
    /// pool made from an image, which leaves the counts out.
    pub(super) fn recount(&mut self) {
        for region in &mut self.regions {
            region.recount();
        }
        let (cached, owned) = self.holders();
        let blocks: Vec<Rc<Block>> = self
            .blocks()
            .into_iter()
            .map(|(block, _, _)| Rc::clone(block))
            .collect();
        for block in blocks {
            let at = Rc::as_ptr(&block);
            block.cached.set(cached.get(&at).copied());
            block.owned.set(owned.get(&at).copied().unwrap_or(0));
            block.counted.set(Capacity::Nothing);
            // The reference cloned here is no holder's.
            let now = counted(&block, Rc::strong_count(&block) - 1);
            self.count(&block, now);
        }
        self.touched.get_mut().clear();
    }
    /// Whether what a copy writes for still exists.
    fn target_exists(&self, client: ClientId, target: &Target) -> bool {
        match target {
            Target::Owner { owner, .. }
            | Target::Slot { owner }
            | Target::Import { owner, .. }
            | Target::Memory { owner, .. } => self.owners.contains_key(&(client, *owner)),
            Target::Entry { .. } => true,
        }
    }

    /// Every block that something holds, with what it is observed as and
    /// the references its holders have: the first row that applies of
    /// shared (an entry of the cache), private (an owner's slot or private
    /// entry, a waiting commit, a copy writing it for a target that exists)
    /// and retired (only deferred releases, ended copies and reads).
    pub(super) fn blocks(&self) -> Vec<(&Rc<Block>, BlockState, usize)> {
        let mut found: HashMap<*const Block, (&Rc<Block>, BlockState, usize)> = HashMap::new();
        let mut hold = |block, observed: BlockState| {
            let entry = found
                .entry(Rc::as_ptr(block))
                .or_insert((block, observed, 0));
            entry.1 = entry.1.min(observed);
            entry.2 += 1;
        };

        for entry in self.cache.values() {
            for (block, _) in entry.copies() {
                hold(block, BlockState::Shared);
            }
        }
        for owner in self.owners.values() {
            hold(&owner.slot, BlockState::Private);
            for held in owner.tables.iter().flat_map(BTreeMap::values) {
                match held {
                    Held::Private(block) => hold(block, BlockState::Private),
                    // A pin: the block is shared by its entry of the cache.
                    Held::Shared(block) => hold(block, BlockState::Retired),
                }
            }
        }
        for (_, work) in self.groups.values().flat_map(|group| &group.deferred) {
            match work {
                Deferred::Release { blocks } => blocks
                    .iter()
                    .for_each(|block| hold(block, BlockState::Retired)),
                Deferred::Commit { block, .. } => hold(block, BlockState::Private),
                // A crossing reads its block, as a release holds it.
                Deferred::Replicate { block, .. } => hold(block, BlockState::Retired),
                Deferred::Lend { .. } | Deferred::Finish { .. } => {}
            }
        }
        // A move's hold reads a cached block, as a pin does; a borrow reads a lent one.
        for block in self.holds.values().chain(self.borrows.values()).flatten() {
            hold(block, BlockState::Retired);
        }
        for ((queue, _), copies) in &self.copies {
            for copy in copies {
                copy.reads
                    .iter()
                    .for_each(|block| hold(block, BlockState::Retired));
                let written = self.target_exists(queue.0, &copy.to) && !written_in_place(copy);
                hold(
                    &copy.write,
                    if written {
                        BlockState::Private
                    } else {
                        BlockState::Retired
                    },
                );
            }
        }
        found.into_values().collect()
    }
}

/// Whether a copy writes a block that its holders keep reading: one more
/// memory of a block, or the remote store.
fn written_in_place(copy: &Copy) -> bool {
    copy.fill || matches!(copy.to, Target::Entry { remote: true, .. })
}

impl BufferPool {
    /// The number of blocks in each observed state, per region and class.
    pub fn counts(&self) -> BTreeMap<(u8, Option<u8>, BlockState), u32> {
        let mut counts = BTreeMap::new();
        for (block, observed, _) in self.blocks() {
            *counts
                .entry((block.region(), block.class, observed))
                .or_default() += 1;
        }
        counts
    }

    /// What the pool of `deployment` exports to an operator: per region and
    /// class the blocks in each observed state, every group of an open
    /// session with the stamps of what waits on it, and every request whose
    /// copies are in flight. A transfer that waits for a copy to end waits
    /// at stamp 0.
    pub fn listing(&self, deployment: &str) -> BufferPoolListing {
        let blocks = self
            .counts()
            .into_iter()
            .map(|((region, class, state), blocks)| {
                let region = self.region_name(region).to_owned();
                BlockCount {
                    region,
                    class,
                    state,
                    blocks,
                }
            });
        let waiting = |work: &Deferred| match work {
            Deferred::Release { .. } => Waiting::Release,
            Deferred::Commit { .. } => Waiting::Commit,
            Deferred::Lend { .. } => Waiting::Lend,
            Deferred::Finish { .. } => Waiting::Finish,
            Deferred::Replicate { .. } => Waiting::Replicate,
        };
        let mut groups: Vec<GroupListing> = self
            .groups
            .iter()
            .map(|((client, group), found)| GroupListing {
                // A group lives while its session is open: `close` removes it.
                epoch: self.sessions[client],
                group: group.0,
                completed: found.completed,
                waiting: found
                    .deferred
                    .iter()
                    .map(|(stamp, work)| (*stamp, waiting(work)))
                    .collect(),
            })
            .collect();
        groups.sort_by_key(|group| (group.epoch, group.group));
        let mut copies: Vec<CopyListing> = self
            .copies
            .iter()
            .map(|((queue, request), copies)| CopyListing {
                epoch: self.epoch(queue.0),
                scheduler: queue.1,
                request: request.0,
                copies: copies.len() as u32,
                deadline: copies.first().and_then(|copy| copy.deadline?.at()),
            })
            .collect();
        copies.sort_by_key(|copy| (copy.epoch, copy.scheduler, copy.request));
        BufferPoolListing {
            deployment: deployment.to_owned(),
            blocks: blocks.collect(),
            groups,
            copies,
        }
    }

    /// The capacity words of a region for a queue pair: `available`, the
    /// units an allocation of the queue pair can take (free units and those
    /// of unpinned blocks in the order it installed); `retiring`, the units
    /// of retired blocks; `evictable`, the units of every shared block
    /// without a pin, in any order or none.
    pub fn capacity(&self, queue: QueueId, region: u8) -> (u32, u32, u32) {
        let found = &self.regions[usize::from(region)];
        (found.available(queue), found.retiring, found.evictable)
    }

    #[cfg(test)]
    pub(super) fn free_units(&self, region: u8) -> u32 {
        self.regions[usize::from(region)].free_units()
    }

    /// The capacity words of every region and the set of evictable blocks, by a scan of every
    /// holder (`blocks`, as [`Self::blocks`] finds them): per region its free, evictable and
    /// retiring units.
    fn scanned_words(
        &self,
        blocks: &[(&Rc<Block>, BlockState, usize)],
    ) -> (Vec<(u32, u32, u32)>, HashSet<*const Block>) {
        let mut words: Vec<_> = self
            .regions
            .iter()
            .map(|region| (region.free_scanned(), 0, 0))
            .collect();
        let mut evictable: HashSet<*const Block> = HashSet::new();
        for (block, observed, _) in blocks {
            let only_entry = *observed == BlockState::Shared && Rc::strong_count(block) == 1;
            if only_entry {
                evictable.insert(Rc::as_ptr(block));
            }
            for run in block.runs.borrow().iter() {
                let counts = &mut words[usize::from(run.region())];
                if only_entry {
                    counts.1 += run.count();
                } else if *observed == BlockState::Retired {
                    counts.2 += run.count();
                }
            }
        }
        (words, evictable)
    }

    /// Checks the counts the capacity words are made of against a scan of
    /// `blocks` (as [`Self::blocks`] finds them): what each block records
    /// against its holders, and each region's counts against its blocks and
    /// orders. Returns the first difference.
    fn check_counts(&self, blocks: &[(&Rc<Block>, BlockState, usize)]) -> Result<(), String> {
        if !self.touched.borrow().is_empty() {
            return Err("a handler left blocks it touched uncounted".into());
        }
        let (cached, owned) = self.holders();
        for &(block, _, references) in blocks {
            let at = Rc::as_ptr(block);
            let recorded = (block.cached.get(), block.owned.get());
            let held = (
                cached.get(&at).copied(),
                owned.get(&at).copied().unwrap_or(0),
            );
            // A block is named only in the inconsistency it is found in.
            let first = || block.stated().first().copied();
            if recorded != held {
                return Err(format!(
                    "block {:?} records {recorded:?} of cache and owners, its holders {held:?}",
                    first()
                ));
            }
            if block.counted.get() != counted(block, references) {
                return Err(format!(
                    "block {:?} counts as {:?}, its holders make it {:?}",
                    first(),
                    block.counted.get(),
                    counted(block, references)
                ));
            }
        }
        let (scanned, evictable_blocks) = self.scanned_words(blocks);
        for (id, (region, words)) in self.regions.iter().zip(scanned).enumerate() {
            let (free, evictable, retiring) = words;
            let counts = (region.free_units(), region.evictable, region.retiring);
            if counts != (free, evictable, retiring) {
                return Err(format!(
                    "region {id} counts {counts:?} free, evictable and retiring units, a scan \
                     {:?}",
                    (free, evictable, retiring)
                ));
            }
            region.check_orders(id, |key| {
                self.cache
                    .get(key)
                    .and_then(|entry| entry.copy_in(id as u8))
                    .filter(|block| evictable_blocks.contains(&Rc::as_ptr(block)))
                    .map_or(0, |block| block.units())
            })?;
        }
        Ok(())
    }

    /// Checks that the tables are consistent: every unit of every region is
    /// in exactly one of its free list, the runs outside it, and one block;
    /// every block is held as often as its references say; a private block
    /// is in one place; a pin is of a cached block; an entry of an owner's
    /// table is valid in the owner's group; no two regions hold the same
    /// bytes; the counts the capacity words are made of are those a scan
    /// finds. Returns the first inconsistency.
    ///
    /// With `--buffer-pool-check` it runs after every input, on the path of
    /// the responses a scheduler's steps wait for, so its work is kept linear
    /// in the blocks, entries and runs: the holders are found once, and so
    /// are the runs of each region and the cached blocks the checks below
    /// look up.
    pub fn check(&self) -> Result<(), String> {
        let blocks = self.blocks();

        // The runs the blocks hold, by region (`Run::region` indexes
        // `regions`), for the checks of the regions' units and of their bytes.
        let mut held: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.regions.len()];
        for (block, _, _) in &blocks {
            for run in block.runs.borrow().iter() {
                if let Some(runs) = held.get_mut(usize::from(run.region())) {
                    runs.push((run.first(), run.count()));
                }
            }
        }

        // P3 and P1: the units of each region, each in exactly one place.
        for (id, (region, held)) in self.regions.iter().zip(&held).enumerate() {
            let mut runs: Vec<(u32, u32)> = region
                .free_runs()
                .chain(region.outside_runs())
                .chain(held.iter().copied())
                .collect();
            runs.sort_unstable();

            let (mut next, limit) = region.span();
            for (first, count) in runs {
                if first != next {
                    return Err(format!(
                        "region {id}: unit {next} is in no run and unit {first} follows"
                    ));
                }
                next = first + count;
            }
            if next != limit {
                return Err(format!("region {id}: units end at {next}, not at {limit}"));
            }
            let free: u32 = region.free_runs().map(|(_, count)| count).sum();
            let outside: u32 = region.outside_runs().map(|(_, count)| count).sum();
            if region.units() + outside != limit - region.span().0 || free > region.units() {
                return Err(format!(
                    "region {id}: {} units, {free} free, {outside} outside",
                    region.units()
                ));
            }
        }

        // R2: a block has no holder the tables do not show.
        for (block, _, references) in &blocks {
            if Rc::strong_count(block) != *references {
                let (count, first) = (Rc::strong_count(block), block.stated().first().copied());
                return Err(format!(
                    "block {first:?} has {count} references, its holders {references}"
                ));
            }
        }

        // P1: a private block is in one place.
        let mut private: HashMap<*const Block, usize> = HashMap::new();
        let owned = self.owners.values().flat_map(|owner| {
            let entries = owner.tables.iter().flat_map(BTreeMap::values);
            let private = entries
                .filter(|held| matches!(held, Held::Private(_)))
                .map(Held::block);
            private.chain(std::iter::once(&owner.slot))
        });
        let written = self
            .copies
            .values()
            .flatten()
            .filter(|copy| !written_in_place(copy) && !matches!(copy.to, Target::Slot { .. }));
        for block in owned.chain(written.map(|copy| &copy.write)) {
            *private.entry(Rc::as_ptr(block)).or_default() += 1;
        }
        // The blocks an entry of the cache holds, found once: every pin and
        // private block below is looked up in it, so the check stays linear
        // in the blocks and entries (it runs after every input with
        // `--buffer-pool-check`, on the path of the responses a step waits for).
        let shared: HashSet<*const Block> = blocks
            .iter()
            .filter(|(_, observed, _)| *observed == BlockState::Shared)
            .map(|(block, _, _)| Rc::as_ptr(block))
            .collect();
        let cached = |block: &Rc<Block>| shared.contains(&Rc::as_ptr(block));
        for (block, _, _) in &blocks {
            let places = private.get(&Rc::as_ptr(block)).copied().unwrap_or(0);
            if places > 1 || places == 1 && cached(block) {
                return Err(format!(
                    "block {:?} is private in {places} places, cached {}",
                    block.stated().first().copied(),
                    cached(block)
                ));
            }
        }

        // A move holds only host copies of the cache.
        for (holder, held) in &self.holds {
            if let Some(block) = held.iter().find(|block| !cached(block)) {
                return Err(format!(
                    "holder {holder} holds block {:?}, which is not cached",
                    block.stated().first().copied()
                ));
            }
        }

        // P2: a pin is of a cached block; a table's entry is valid in the
        // memory its group reads the class in where its regions of the class
        // lie in one. A block allocated over regions of several memories is
        // valid where a `Replicate` named the run its writer wrote (A9).
        for ((client, owner), found) in &self.owners {
            let memory = self.memory(*client, found.group);
            let group = self.groups.get(&(*client, found.group));
            for (class, table) in found.tables.iter().enumerate() {
                let regions = group.and_then(|group| group.regions.get(class));
                let spread = self.spread(regions.map_or(&[][..], Vec::as_slice), memory);
                for held in table.values() {
                    let block = held.block();
                    if matches!(held, Held::Shared(_)) && !cached(block) {
                        return Err(format!(
                            "owner {} pins block {:?}, which is not cached",
                            owner.0,
                            block.stated().first().copied()
                        ));
                    }
                    if spread.count() == 1 && !block.valid.get().meets(spread) {
                        return Err(format!(
                            "owner {} holds block {:?}, which is not valid in its group",
                            owner.0,
                            block.stated().first().copied()
                        ));
                    }
                }
            }
        }

        // P1: a copy fills only memory in which its block is not valid.
        for copy in self.copies.values().flatten() {
            if copy.fill && copy.write.class.is_some() && copy.write.valid.get().meets(copy.memory)
            {
                return Err(format!(
                    "a copy fills valid memory of block {:?}",
                    copy.write.stated().first().copied()
                ));
            }
        }

        // R10: within a memory space, the bytes of the regions' units and of the quota are apart.
        for (space, quota) in self.quota.iter().enumerate() {
            let mut ranges: Vec<(u64, u64)> = quota
                .iter()
                .map(|(offset, bytes)| (*offset, *bytes))
                .collect();
            for (region, held) in self
                .regions
                .iter()
                .zip(&held)
                .filter(|(region, _)| usize::from(region.space) == space)
            {
                let inside = region.free_runs().chain(held.iter().copied());
                ranges.extend(inside.map(|(first, count)| {
                    (
                        u64::from(first) * region.unit_bytes,
                        u64::from(count) * region.unit_bytes,
                    )
                }));
            }
            ranges.sort_unstable();
            for pair in ranges.windows(2) {
                if pair[0].0 + pair[0].1 > pair[1].0 {
                    return Err(format!(
                        "memory space {space}: bytes at {} are in two places",
                        pair[1].0
                    ));
                }
            }
        }
        self.check_counts(&blocks)
    }
}
