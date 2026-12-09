//! The allocator host: the queue pair's allocator (`hlse::allocator::Allocator`, registered
//! at the key `allocator`) instantiated on the scheduler's thread, answering the buffer pool's
//! questions.
//!
//! The pool asks the queue pair's allocator where each page of a step goes
//! (`Completion::Upcall`), and the scheduler answers with `Request::Reply`: `allocate(demands)`'s
//! offsets, or `migrate(demands)`'s moves when the pool asks it to make room. Places the pool
//! learns are free (`Completion::Freed`) go to `deallocate`. The allocator holds no memory: the
//! pool checks every answer against its own ledger, so a wrong answer costs a refusal or memory
//! and never a page (`hlse::allocator`). The pool starts each move it accepts as it takes the
//! answer (`Completion::Move`) and refuses the others without a word to the queue pair, so a
//! destination whose move had not started when the pool asks its next question goes to
//! `deallocate` too: the allocator would otherwise hold those bytes for as long as it serves, and
//! a cache that runs full keeps shrinking under it.
//!
//! The pool refuses to move a page whose block another queue pair's tables name, and states such
//! pages fixed (`Completion::Fixed`) before any question that follows. The host keeps the fixed
//! places of the queue pair's arenas and tells the allocator (`fix`), so that it neither chooses a
//! move the pool refuses nor counts as room what such a move would free; a fixed place the pool
//! frees is fixed no longer. Every new instance (a fall-back, a statement that changes the places
//! held) is told every fixed place before it answers, since it learns nothing of an instance
//! before it. Learning fixity from refused moves instead would let every first move of a fixed
//! page be refused, and count its room until then.
//!
//! The allocator is the deployment's when its module registers one, and the built-in packages'
//! (`slab`) otherwise. The host serves an allocator's base objects (`allocator::arenas`,
//! `allocator::held`) from what it learned of the queue pair's arenas: the arenas of the session
//! layout, every place an answer gave, every move's destination, minus what the pool freed; the
//! pool states every place its arenas hold with the first question to a new instance, which
//! replaces what the host learned. A fault of the deployment's allocator (a trap, exhausted fuel,
//! an answer the interface does not allow) makes the built-in one answer from then on, and the
//! pool is told a new instance answers (`Request::Instance`). A fault of the built-in one, when
//! the deployment registers no allocator or after it fell back, has nothing below it: a fresh
//! instance of the same module would be asked the same question within the same fuel, so the
//! fault is the call's answer.
//!
//! An instance learns the pages an arena holds once, the first time it names the arena. The pool
//! also states them when the queue pair takes the lease of an arena two epochs share (a
//! promotion, the previous epoch's at a rollback): another queue pair's allocator placed and freed
//! pages there meanwhile, which an instance that answered before never learned, so a statement
//! that changes what the host knew after the instance answered makes a new instance of the same
//! module answer, which learns them.
//!
//! A shared arena may be full of the other epoch's pages when an instance first names it, so
//! `allocator::held` delivers them a batch at a time (`hlse::allocator::FETCH_MAX_PAGES`),
//! and the batch that first delivers pages to a call replenishes the call's budget
//! (`registry::replenish_budget`): the fuel bounds an instance's work per batch of pages it learns,
//! as it bounds a call's work per question, whatever the arena holds. A batch a call reads again
//! replenishes nothing, so every call still ends within a budget per page the arena holds.
//!
//! The fuel a call is given scales with the work the host asks of it in the same way: one
//! schedule's fuel for every [`FETCH_SIZE`] items the call names, and one at least. An item of
//! `allocate` is a demand, of `deallocate` a page; `migrate` may move any page held, so its items
//! are its unplaced demands and every page held in the queue pair's arenas. A step that admits
//! prompts of many thousands of tokens names thousands of demands, and requests that end together
//! give back thousands of pages, so a fixed budget per call would fault the allocator under a
//! load it serves; the budget per item keeps every call bounded.
//!
//! An arena is work for a call as well (`hlse::allocator::GRANULARITY`): an instance may
//! index an arena's bytes the first time it names it, and rebuild that index the first time it
//! names it after its bytes changed, which a target's arena does every few hundred milliseconds
//! as its device's quota gives it room. Such a call counts one item for each granule of the arena
//! (of the larger of its bytes before and after the change), and a `migrate`, which may rank
//! every place of every arena, counts every arena's granules each time. A call names an arena by
//! a demand or a page there; the instance brings its index of each arena a call names up to the
//! arena's bytes within that call, so only those arenas count as indexed afterwards. The
//! `migrate(&[])` the pool asks at the end of every step names none, and the call that next
//! places in an arena that grew is still given fuel for its granules. A call then has fuel for
//! the work its arenas ask of it as well as its items, whatever the arena's size, and one that
//! names arenas the instance indexed at their bytes is given fuel for its items alone.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use hlse::allocator::{
    Arena, Demand, FETCH_MAX_PAGES, Fit, GRANULARITY, Location, Medium, Move, Page, Room, Vacancy,
};
use hlse::objects::Scheduler;
use hlse::request::{Request as View, RequestId as ViewId};
use proto::request::RequestId;
use registry::{Access, Module, Registry};
use service::lock;
use storage::runtime::{self, OwnerId};

use super::package::Records;
use super::types::Fault;

/// The interface the allocator is registered under, and the key the host calls.
const INTERFACE: &str = "Allocator";
const KEY: &str = "allocator";

/// The fetch size of a call's fuel (JDBC's `fetchSize`, the `n` of SQL's `FETCH FORWARD n`): the
/// items (demands, pages, or an arena's granules) a call is given one schedule's fuel for
/// (`scheduler_config.schedule_fuel`). At the 10,000,000 instructions of the default, a call's
/// share is about 19,500 an item, four times the most the built-in `slab` spends on one through
/// the built-in packages' module over an 87.5 GB arena of Qwen3.6-35B-A3B's pages (about 5,000 a
/// demand of an admission, 3,300 a demand of a decode step, 1,700 a page given back), and a
/// migration over that arena takes about 10,000,000 with 109,000 pages held, under one budget
/// per this many of them.
const FETCH_SIZE: u64 = 512;

/// Minimum freed-page batch size at which a built-in `slab` allocator resets to an uncalled
/// instance when the majority of held pages are gone (`remaining_held * 2 < pages.len()`),
/// trading a ~0.2 ms re-instantiation for avoiding hundreds of milliseconds of fuel-metered
/// WebAssembly `deallocate`.
const BULK_DEALLOC_RESET_PAGES: usize = 2048;

/// The memory an allocator's instance may grow to: its indexes over every arena's pages.
const MEMORY: usize = 256 << 20;

/// What the host knows of the queue pair's arenas: their sizes, and every place held there.
#[derive(Debug, Default)]
struct Places {
    /// The arenas with the bytes the pool's ledger gives each.
    arenas: Vec<Arena>,
    /// The bytes each bounded arena places pages within, below what its ledger gives it while
    /// pages past them are still held (`Message::Bound`).
    bounds: BTreeMap<u32, u64>,
    /// Hard upper byte ceiling physically mapped by this engine's ranks for each segmented device
    /// KV arena: placements and compaction moves never address bytes past this ceiling even while
    /// a shared region in `BufferPool` still holds another epoch's tail pages.
    mapped: BTreeMap<u32, u64>,
    /// Every place held, by arena and offset, with its bytes.
    held: BTreeMap<(u32, u64), u64>,
    /// Total bytes held per arena, kept in lockstep with `held` so [`Allocator::usage`] is O(1).
    held_bytes: BTreeMap<u32, u64>,
    /// Per-arena `(offset.saturating_add(bytes), offset)` index kept in lockstep with `held` so
    /// [`LedgerAllocator::reach`], [`LedgerAllocator::has_past_unowned`], and
    /// [`LedgerAllocator::past_unowned_in`] avoid scanning pages below a bound.
    ends: BTreeMap<u32, BTreeSet<(u64, u64)>>,
    /// Per-`(arena, bytes)` sorted `(offset.saturating_add(bytes), offset)` index kept in lockstep
    /// with `held` so [`LedgerAllocator::tail_pages_past_bound_capped`] inspects only the exact
    /// requested page sizes past a bound and stops as soon as each size's window cap is reached.
    ends_by_size: BTreeMap<(u32, u64), BTreeSet<(u64, u64)>>,
    /// Per-arena refcount of distinct held page byte sizes, kept in lockstep with `held` so
    /// [`LedgerAllocator::reach`]'s max page size is O(1).
    page_sizes: BTreeMap<u32, BTreeMap<u64, usize>>,
    /// The owner of each place an answer of this host gave, by arena and offset; a place the
    /// pool stated (another queue pair's, or one placed before an instance took over) has none.
    owners: BTreeMap<(u32, u64), OwnerId>,
    /// Per-`(arena, owner)` sorted `(offset.saturating_add(bytes), offset)` index kept in lockstep
    /// with `held` and `owners` so running-owner reach and past-bound queries inspect only the
    /// active running owners (`O(|running| log K)`) instead of scanning tens of thousands of
    /// unowned cached pages past a bound.
    owner_ends: BTreeMap<(u32, OwnerId), BTreeSet<(u64, u64)>>,
    /// The call being served's reach in each arena's held places: the byte after the first byte
    /// of the last page a batch delivered it. A batch from there on delivers pages the call has
    /// not read, and replenishes its budget; one from before it delivers none it has not read.
    fetched: BTreeMap<u32, u64>,
}

/// The base objects an allocator reads, served from [`Places`].
#[derive(Clone, Debug, Default)]
struct Host(Arc<Mutex<Places>>);

impl Places {
    /// The bytes arena `arena` places pages within: its ledger's, or its bound / rank-mapped
    /// ceiling when lower.
    fn quota(&self, arena: &Arena) -> u64 {
        let mut cap = arena.bytes;
        if let Some(&bound) = self.bounds.get(&arena.index) {
            cap = cap.min(bound);
        }
        if let Some(&mapped) = self.mapped.get(&arena.index) {
            cap = cap.min(mapped);
        }
        cap
    }

    /// Inserts or replaces a held place and updates its arena's running byte total, end indices,
    /// page-size multiset, and owner end index in lockstep.
    fn insert_held(&mut self, arena: u32, offset: u64, bytes: u64) {
        let prev = self.held.insert((arena, offset), bytes);
        if let Some(prev_bytes) = prev {
            if prev_bytes == bytes {
                return;
            }
            let prev_end = offset.saturating_add(prev_bytes);
            if let Some(ends) = self.ends.get_mut(&arena) {
                ends.remove(&(prev_end, offset));
            }
            if let Some(size_ends) = self.ends_by_size.get_mut(&(arena, prev_bytes)) {
                size_ends.remove(&(prev_end, offset));
                if size_ends.is_empty() {
                    self.ends_by_size.remove(&(arena, prev_bytes));
                }
            }
            if let Some(sizes) = self.page_sizes.get_mut(&arena)
                && let Some(count) = sizes.get_mut(&prev_bytes)
            {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    sizes.remove(&prev_bytes);
                }
            }
            if let Some(&owner) = self.owners.get(&(arena, offset))
                && let Some(oends) = self.owner_ends.get_mut(&(arena, owner))
            {
                oends.remove(&(prev_end, offset));
            }
        }
        let end = offset.saturating_add(bytes);
        self.ends.entry(arena).or_default().insert((end, offset));
        self.ends_by_size
            .entry((arena, bytes))
            .or_default()
            .insert((end, offset));
        *self
            .page_sizes
            .entry(arena)
            .or_default()
            .entry(bytes)
            .or_default() += 1;
        if let Some(&owner) = self.owners.get(&(arena, offset)) {
            self.owner_ends
                .entry((arena, owner))
                .or_default()
                .insert((end, offset));
        }
        let total = self.held_bytes.entry(arena).or_default();
        *total = total
            .saturating_sub(prev.unwrap_or(0))
            .saturating_add(bytes);
    }

    /// Associates a held place with `owner` and updates `owner_ends` in lockstep.
    fn set_owner(&mut self, arena: u32, offset: u64, owner: OwnerId) {
        let prev = self.owners.insert((arena, offset), owner);
        if prev == Some(owner) {
            return;
        }
        let Some(&bytes) = self.held.get(&(arena, offset)) else {
            return;
        };
        let end = offset.saturating_add(bytes);
        if let Some(prev_owner) = prev
            && let Some(oends) = self.owner_ends.get_mut(&(arena, prev_owner))
        {
            oends.remove(&(end, offset));
            if oends.is_empty() {
                self.owner_ends.remove(&(arena, prev_owner));
            }
        }
        self.owner_ends
            .entry((arena, owner))
            .or_default()
            .insert((end, offset));
    }

    /// Removes a held place and subtracts its bytes from its arena's running total, end indices,
    /// page-size multiset, and owner index in lockstep.
    fn remove_held(&mut self, arena: u32, offset: u64) {
        let prev_owner = self.owners.remove(&(arena, offset));
        if let Some(prev) = self.held.remove(&(arena, offset)) {
            let prev_end = offset.saturating_add(prev);
            if let Some(ends) = self.ends.get_mut(&arena) {
                ends.remove(&(prev_end, offset));
                if ends.is_empty() {
                    self.ends.remove(&arena);
                }
            }
            if let Some(size_ends) = self.ends_by_size.get_mut(&(arena, prev)) {
                size_ends.remove(&(prev_end, offset));
                if size_ends.is_empty() {
                    self.ends_by_size.remove(&(arena, prev));
                }
            }
            if let Some(sizes) = self.page_sizes.get_mut(&arena) {
                if let Some(count) = sizes.get_mut(&prev) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        sizes.remove(&prev);
                    }
                }
                if sizes.is_empty() {
                    self.page_sizes.remove(&arena);
                }
            }
            if let Some(owner) = prev_owner
                && let Some(oends) = self.owner_ends.get_mut(&(arena, owner))
            {
                oends.remove(&(prev_end, offset));
                if oends.is_empty() {
                    self.owner_ends.remove(&(arena, owner));
                }
            }
            if let Some(total) = self.held_bytes.get_mut(&arena) {
                *total = total.saturating_sub(prev);
            }
        }
    }

    /// Replaces the entire held-places map from a pool snapshot, retains only surviving owners,
    /// and recomputes per-arena totals, end indices, page-size multisets, and owner end indices.
    fn replace_held(&mut self, stated: BTreeMap<(u32, u64), u64>) {
        self.owners.retain(|place, _| stated.contains_key(place));
        self.held_bytes.clear();
        self.ends.clear();
        self.ends_by_size.clear();
        self.page_sizes.clear();
        self.owner_ends.clear();
        for (&(arena, offset), &bytes) in &stated {
            let total = self.held_bytes.entry(arena).or_default();
            *total = total.saturating_add(bytes);
            let end = offset.saturating_add(bytes);
            self.ends.entry(arena).or_default().insert((end, offset));
            self.ends_by_size
                .entry((arena, bytes))
                .or_default()
                .insert((end, offset));
            *self
                .page_sizes
                .entry(arena)
                .or_default()
                .entry(bytes)
                .or_default() += 1;
            if let Some(&owner) = self.owners.get(&(arena, offset)) {
                self.owner_ends
                    .entry((arena, owner))
                    .or_default()
                    .insert((end, offset));
            }
        }
        self.held = stated;
    }
}

/// Combines the allocator's arena host and the scheduler's request records into the single
/// `Scheduler` Host API served to allocator packages.
struct AllocatorScheduler {
    host: Host,
    records: Records,
}

impl Scheduler for AllocatorScheduler {
    fn options(&self) -> Vec<u8> {
        self.records.options()
    }

    fn group_hit(&self, group: u32, request: u64) -> u32 {
        self.records.group_hit(group, request)
    }

    fn request_field(&self, request: u64, field: u32) -> u64 {
        self.records.request_field(request, field)
    }

    fn request_output(&self, request: u64, name: &str) -> Vec<f32> {
        self.records.request_output(request, name)
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        self.records.request_extra(request, name)
    }

    /// The arenas with the bytes the allocator places within: a bounded arena's bound.
    fn arenas(&self) -> Vec<Arena> {
        let places = lock(&self.host.0);
        places
            .arenas
            .iter()
            .map(|arena| Arena {
                bytes: places.quota(arena),
                ..arena.clone()
            })
            .collect()
    }

    fn held(&self, arena: u32, from: u64) -> Vec<Page> {
        let mut places = lock(&self.host.0);
        let pages: Vec<Page> = places
            .held
            .range((arena, from)..=(arena, u64::MAX))
            .take(FETCH_MAX_PAGES)
            .map(|(&(arena, offset), &bytes)| Page {
                arena,
                offset,
                bytes,
            })
            .collect();

        // Pages the call reads for the first time are input it processes: its budget bounds its
        // work per batch of them, as many batches as the arena holds and no more.
        if let Some(last) = pages.last() {
            let reach = places.fetched.entry(arena).or_default();
            if from >= *reach {
                *reach = last.offset.saturating_add(1);
                registry::replenish_budget();
            }
        }

        pages
    }
}

/// One ledger's allocator instance and the base objects it reads.
struct LedgerAllocator {
    registry: Registry,
    builtins: Module,
    module: Option<Module>,
    host: Host,
    records: Records,
    fuel: u64,
    /// The context of each context class, by class number: a demand names its context by class
    /// and the allocator reads it by its index in the model's declaration.
    contexts: Vec<Option<usize>>,
    /// Whether the serving instance was called since it was made: it may have learned the pages
    /// of the arenas it named, which a later statement of the pool's may change.
    called: bool,
    /// The bytes, as stated to it, at which the serving instance was last given fuel to index
    /// each arena a call named by a demand or a page: a call that names an arena at other bytes,
    /// or one not here, is given fuel for the arena's granules again. Empty for an instance not
    /// yet called.
    indexed: BTreeMap<u32, u64>,
    /// The destinations of the moves the serving instance named that the pool has not started,
    /// by arena and offset, with their bytes. The instance holds each from the answer that names
    /// it; the pool starts the moves it accepts (`Completion::Move`, [`Allocator::moving`]) as it
    /// takes the answer, before it asks its next question, and refuses the rest without a word to
    /// the queue pair. A destination still here when the next question comes is one the pool never
    /// held, which the instance is told is free ([`Self::forget_unstarted`]).
    unstarted: BTreeMap<(u32, u64), u64>,
    /// The bytes of each page the last `allocate` placed nowhere: what a shortage that follows
    /// it lacked, by page size (a context class's pages).
    unplaced: Vec<u64>,
    /// Unplaced page counts per `(arena, bytes, align)` from the last `allocate` answer.
    unplaced_places: BTreeMap<(u32, u64, u64), u64>,
    /// Whether the last `room` answered a size short of room now that the allocator's own moves
    /// make ([`hlse::allocator::Fit`]): the next empty periodic `migrate` asks for them.
    compacting: bool,
    /// The places of this ledger's arenas the pool refuses to move (`Completion::Fixed`), by
    /// arena and offset, with their bytes: from the `Fixed` that fixes one until the `Fixed` that
    /// releases it or the `Freed` that frees it. The serving instance has been told each.
    fixed: BTreeMap<(u32, u64), u64>,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
}

/// The queue pair's allocator host, holding one [`LedgerAllocator`] per pool ledger (one shared
/// instance in single-arena mode; separate shared `kv_ro` and epoch-private `kv_rw` instances in
/// dual-arena mode so `held` snapshots, fixity, and unstarted moves never bleed across ledgers).
pub(super) struct Allocator {
    instances: Vec<LedgerAllocator>,
    arena_to_instance: BTreeMap<u32, usize>,
}

impl Allocator {
    /// Single-ledger allocator over `arenas`.
    ///
    /// # Errors
    ///
    /// [`Fault::Package`] when neither module registers an allocator, or one does not load.
    #[cfg(test)]
    pub(super) fn new(
        modules: (Module, Option<Module>),
        records: Records,
        fuel: u64,
        arenas: Vec<Arena>,
        contexts: Vec<Option<usize>>,
    ) -> Result<Self, Fault> {
        Self::new_partitioned(
            modules,
            records,
            fuel,
            vec![arenas],
            contexts,
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
    }

    /// Multi-ledger allocator over `partitions`: each non-empty partition gets its own isolated
    /// [`LedgerAllocator`] matching the buffer pool's ledger split.
    ///
    /// # Errors
    ///
    /// [`Fault::Package`] when neither module registers an allocator, or one does not load.
    pub(super) fn new_partitioned(
        (builtins, module): (Module, Option<Module>),
        records: Records,
        fuel: u64,
        partitions: Vec<Vec<Arena>>,
        contexts: Vec<Option<usize>>,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Self, Fault> {
        let partitions = if partitions.is_empty() {
            vec![Vec::new()]
        } else {
            partitions
        };
        let mut instances = Vec::with_capacity(partitions.len());
        let mut arena_to_instance = BTreeMap::new();
        for (idx, arenas) in partitions.into_iter().enumerate() {
            for arena in &arenas {
                arena_to_instance.insert(arena.index, idx);
            }
            instances.push(LedgerAllocator::new(
                (builtins.clone(), module.clone()),
                records.clone(),
                fuel,
                arenas,
                contexts.clone(),
                Arc::clone(&store),
                Arc::clone(&egress),
            )?);
        }
        Ok(Self {
            instances,
            arena_to_instance,
        })
    }

    fn instance_of(&self, arena: u32) -> usize {
        self.arena_to_instance.get(&arena).copied().unwrap_or(0)
    }

    fn target_for_upcall(
        &self,
        arena: Option<u32>,
        demands: &[runtime::Demand],
        held: &Option<Vec<runtime::Page>>,
    ) -> Result<usize, Fault> {
        if self.instances.len() == 1 {
            return Ok(0);
        }
        let target_arena = arena
            .or_else(|| demands.first().map(|d| d.arena))
            .or_else(|| {
                held.as_ref()
                    .and_then(|pages| pages.first().map(|p| p.arena))
            });
        match target_arena.and_then(|a| self.arena_to_instance.get(&a).copied()) {
            Some(idx) => Ok(idx),
            None => Err(Fault::Illegal(format!(
                "allocator upcall named unknown arena {target_arena:?} across {} ledgers",
                self.instances.len()
            ))),
        }
    }

    pub(super) fn resized(&mut self, arena: u32, bytes: u64) {
        let idx = self.instance_of(arena);
        self.instances[idx].resized(arena, bytes);
    }

    pub(super) fn reach(&self, arena: u32) -> (u64, u64) {
        self.instances[self.instance_of(arena)].reach(arena)
    }

    #[cfg(test)]
    pub(super) fn running_owner_reach(&self, arena: u32, owned: impl Fn(&OwnerId) -> bool) -> u64 {
        self.instances[self.instance_of(arena)].running_owner_reach(arena, owned)
    }

    pub(super) fn running_owner_reach_in<'a>(
        &self,
        arena: u32,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> u64 {
        self.instances[self.instance_of(arena)].running_owner_reach_in(arena, owners)
    }

    pub(super) fn bound(&mut self, arena: u32, bytes: Option<u64>) {
        let idx = self.instance_of(arena);
        self.instances[idx].bound(arena, bytes);
    }

    /// Sets this engine's physical rank-mapped ceiling for `arena` so the allocator neither places
    /// new pages nor proposes compaction moves past what the ranks actually map.
    pub(super) fn set_mapped_limit(&mut self, arena: u32, bytes: u64) {
        let idx = self.instance_of(arena);
        self.instances[idx].set_mapped_limit(arena, bytes);
    }

    pub(super) fn usage(&self, arena: u32) -> (u64, u64) {
        self.instances[self.instance_of(arena)].usage(arena)
    }

    pub(super) fn bytes(&self, arena: u32) -> u64 {
        self.instances[self.instance_of(arena)].bytes(arena)
    }

    #[cfg(test)]
    pub(super) fn past(&self, arena: u32, end: u64) -> (usize, BTreeSet<OwnerId>) {
        self.instances[self.instance_of(arena)].past(arena, end)
    }

    pub(super) fn any_owner_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> bool {
        self.instances[self.instance_of(arena)].any_owner_past(arena, end, owners)
    }

    pub(super) fn owners_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> Vec<OwnerId> {
        self.instances[self.instance_of(arena)].owners_past(arena, end, owners)
    }

    pub(super) fn has_past_unowned(
        &self,
        arena: u32,
        end: u64,
        owned: impl Fn(&OwnerId) -> bool,
    ) -> bool {
        self.instances[self.instance_of(arena)].has_past_unowned(arena, end, owned)
    }

    pub(super) fn past_unowned_in<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> usize {
        self.instances[self.instance_of(arena)].past_unowned_in(arena, end, owners)
    }

    pub(super) fn uses_builtin(&self) -> bool {
        self.instances.iter().all(LedgerAllocator::uses_builtin)
    }

    #[cfg(test)]
    pub(super) fn tail_pages_past_bound(&self, arena: u32, bound: u64) -> BTreeMap<u64, u64> {
        self.instances[self.instance_of(arena)].tail_pages_past_bound(arena, bound)
    }

    pub(super) fn tail_pages_past_bound_capped(
        &self,
        arena: u32,
        bound: u64,
        caps: &BTreeMap<u64, u64>,
    ) -> BTreeMap<u64, u64> {
        self.instances[self.instance_of(arena)].tail_pages_past_bound_capped(arena, bound, caps)
    }

    pub(super) fn migrates_nothing(&self, arena: Option<u32>) -> bool {
        match arena {
            Some(a) => self.instances[self.instance_of(a)].migrates_nothing(),
            None => self.instances.iter().all(LedgerAllocator::migrates_nothing),
        }
    }

    pub(super) fn answer(
        &mut self,
        (question, migrate): (u64, bool),
        arena: Option<u32>,
        demands: &[runtime::Demand],
        held: Option<Vec<runtime::Page>>,
        requests: impl Fn(OwnerId) -> Option<RequestId>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let idx = self.target_for_upcall(arena, demands, &held)?;
        self.instances[idx].answer((question, migrate), demands, held, requests)
    }

    /// Defers a dual-arena immutable-region publish upcall during an active in-place generation
    /// trial by applying any `held` snapshot / unstarted-move cleanup and replying with `None`
    /// offsets so `BufferPool` keeps the blocks unpinned in `MutableArena` (`unpublished`) and
    /// emits zero `kv_rw -> kv_ro` moves until `generation::commit`.
    pub(super) fn defer_publish(
        &mut self,
        question: u64,
        arena: Option<u32>,
        demands: &[runtime::Demand],
        held: Option<Vec<runtime::Page>>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let idx = self.target_for_upcall(arena, demands, &held)?;
        self.instances[idx].defer_publish(question, demands.len(), held)
    }

    pub(super) fn unplaced_all(&self) -> Vec<u64> {
        self.instances
            .iter()
            .flat_map(|instance| instance.unplaced().iter().copied())
            .collect()
    }

    pub(super) fn unplaced_places_for_upcall(
        &self,
        arena: Option<u32>,
        demands: &[runtime::Demand],
    ) -> Option<&BTreeMap<(u32, u64, u64), u64>> {
        let idx = self.target_for_upcall(arena, demands, &None).ok()?;
        Some(self.instances[idx].unplaced_places())
    }

    pub(super) fn freed(
        &mut self,
        pages: &[runtime::Page],
    ) -> Result<Vec<runtime::Request>, Fault> {
        if self.instances.len() == 1 {
            return self.instances[0].freed(pages);
        }
        let mut grouped: Vec<Vec<runtime::Page>> = vec![Vec::new(); self.instances.len()];
        for &page in pages {
            grouped[self.instance_of(page.arena)].push(page);
        }
        let mut answers = Vec::new();
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            for req in self.instances[idx].freed(&group)? {
                if !answers.contains(&req) {
                    answers.push(req);
                }
            }
        }
        Ok(answers)
    }

    pub(super) fn fixed(
        &mut self,
        pages: &[runtime::Page],
        fixed: bool,
    ) -> Result<Vec<runtime::Request>, Fault> {
        if self.instances.len() == 1 {
            return self.instances[0].fixed(pages, fixed);
        }
        let mut grouped: Vec<Vec<runtime::Page>> = vec![Vec::new(); self.instances.len()];
        for &page in pages {
            grouped[self.instance_of(page.arena)].push(page);
        }
        let mut answers = Vec::new();
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            for req in self.instances[idx].fixed(&group, fixed)? {
                if !answers.contains(&req) {
                    answers.push(req);
                }
            }
        }
        Ok(answers)
    }

    pub(super) fn room(
        &mut self,
        sizes: &[Room],
    ) -> Result<(Option<Vec<Fit>>, Vec<runtime::Request>), Fault> {
        if self.instances.len() == 1 {
            return self.instances[0].room(sizes);
        }
        let mut grouped: Vec<Vec<(usize, Room)>> = vec![Vec::new(); self.instances.len()];
        for (pos, &size) in sizes.iter().enumerate() {
            grouped[self.instance_of(size.arena)].push((pos, size));
        }
        let mut out: Vec<Option<Fit>> = vec![None; sizes.len()];
        let mut all_some = true;
        let mut answers = Vec::new();
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let group_sizes: Vec<Room> = group.iter().map(|&(_, s)| s).collect();
            let (fits, reqs) = self.instances[idx].room(&group_sizes)?;
            for req in reqs {
                if !answers.contains(&req) {
                    answers.push(req);
                }
            }
            match fits {
                Some(fits) => {
                    for ((pos, _), fit) in group.into_iter().zip(fits) {
                        out[pos] = Some(fit);
                    }
                }
                None => all_some = false,
            }
        }
        let fits = all_some
            .then(|| out.into_iter().collect::<Option<Vec<Fit>>>())
            .flatten();
        Ok((fits, answers))
    }

    pub(super) fn vacancy(&mut self, sizes: &[(u32, u64, u64)]) -> Option<Vec<Vacancy>> {
        if sizes.is_empty() {
            return None;
        }
        if self.instances.len() == 1 {
            return self.instances[0].vacancy(sizes);
        }
        let mut grouped = vec![Vec::new(); self.instances.len()];
        for (pos, &size) in sizes.iter().enumerate() {
            grouped[self.instance_of(size.0)].push((pos, size));
        }
        let mut out: Vec<Option<Vacancy>> = vec![None; sizes.len()];
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let group_sizes: Vec<(u32, u64, u64)> = group.iter().map(|&(_, s)| s).collect();
            let vacancies = self.instances[idx].vacancy(&group_sizes)?;
            for ((pos, _), vac) in group.into_iter().zip(vacancies) {
                out[pos] = Some(vac);
            }
        }
        out.into_iter().collect()
    }

    /// A move's destination is held from the pool's `Move` on; its source until it is freed.
    /// Cross-ledger publish moves (`kv_rw -> kv_ro`) carry the source owner from the source
    /// ledger's host into the destination ledger's host.
    pub(super) fn moving(&mut self, page: &runtime::Page, to: &runtime::Location) {
        let runtime::Location::Page(dest) = to else {
            return;
        };
        let src_idx = self.instance_of(page.arena);
        let dst_idx = self.instance_of(dest.arena);
        let src_place = (page.arena, page.offset);
        let dst_place = (dest.arena, dest.offset);
        let owner = lock(&self.instances[src_idx].host.0)
            .owners
            .get(&src_place)
            .copied();
        let dst = &mut self.instances[dst_idx];
        dst.unstarted.remove(&dst_place);
        let mut places = lock(&dst.host.0);
        places.insert_held(dest.arena, dest.offset, page.bytes);
        if let Some(owner) = owner {
            places.set_owner(dest.arena, dest.offset, owner);
        }
    }

    pub(super) fn set_fuel(&mut self, fuel: u64) {
        for instance in &mut self.instances {
            instance.set_fuel(fuel);
        }
    }

    /// Resets any called built-in `slab` ledger instance back to uncalled (`called = false`) while
    /// preserving the host's authoritative `places.held` and `self.fixed` tables.
    ///
    /// Used when an idle shrinking drain begins receiving bulk `Completion::Freed` bursts so
    /// subsequent freed waves update host state in O(1) per page without entering WebAssembly
    /// `deallocate`. If the engine ever resumes serving (e.g. rollback), the built-in instance
    /// lazily adopts the exact surviving `places.held` and `self.fixed` on its next real call.
    pub(super) fn reset_builtin_if_called(&mut self) -> Result<(), Fault> {
        for instance in &mut self.instances {
            instance.reset_builtin_if_called()?;
        }
        Ok(())
    }
}

impl LedgerAllocator {
    /// The allocator of `module` over `builtins` (the built-in packages' `slab` when the module
    /// registers none), whose calls run within `fuel`, over `arenas`, the queue pair's arenas.
    /// Demands name contexts by class: `contexts` gives each class's context. Its demands'
    /// requests read their fields from `records`, which the scheduler serves before each call.
    ///
    /// # Errors
    ///
    /// [`Fault::Package`] when neither module registers an allocator, or one does not load.
    pub(super) fn new(
        (builtins, module): (Module, Option<Module>),
        records: Records,
        fuel: u64,
        arenas: Vec<Arena>,
        contexts: Vec<Option<usize>>,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Self, Fault> {
        let host = Host(Arc::new(Mutex::new(Places {
            arenas,
            bounds: BTreeMap::new(),
            mapped: BTreeMap::new(),
            held: BTreeMap::new(),
            held_bytes: BTreeMap::new(),
            ends: BTreeMap::new(),
            ends_by_size: BTreeMap::new(),
            page_sizes: BTreeMap::new(),
            owners: BTreeMap::new(),
            owner_ends: BTreeMap::new(),
            fetched: BTreeMap::new(),
        })));
        let registry = instance(
            (&builtins, module.as_ref()),
            &host,
            &records,
            fuel,
            &store,
            &egress,
        )?;
        Ok(Self {
            registry,
            builtins,
            module,
            host,
            records,
            fuel,
            contexts,
            called: false,
            indexed: BTreeMap::new(),
            unstarted: BTreeMap::new(),
            unplaced: Vec::new(),
            unplaced_places: BTreeMap::new(),
            compacting: false,
            fixed: BTreeMap::new(),
            store,
            egress,
        })
    }

    /// The bytes of arena `arena` changed to `bytes` (a `Resized`).
    pub(super) fn resized(&mut self, arena: u32, bytes: u64) {
        let mut places = lock(&self.host.0);
        if let Some(known) = places.arenas.iter_mut().find(|known| known.index == arena) {
            known.bytes = bytes;
        }
    }

    /// The end of the last place held in `arena`, and the largest place held there: what a
    /// shrink of the arena must keep, and the bytes one more page of it takes.
    pub(super) fn reach(&self, arena: u32) -> (u64, u64) {
        let places = lock(&self.host.0);
        let end = places
            .ends
            .get(&arena)
            .and_then(|ends| ends.last())
            .map_or(0, |&(end, _)| end);
        let page = places
            .page_sizes
            .get(&arena)
            .and_then(|sizes| sizes.last_key_value())
            .map_or(0, |(&bytes, _)| bytes);
        (end, page)
    }

    /// Highest byte offset (`offset + bytes`) reached by any currently held place in `arena`
    /// owned by a running owner satisfying `owned` (0 when none match).
    #[cfg(test)]
    pub(super) fn running_owner_reach(&self, arena: u32, owned: impl Fn(&OwnerId) -> bool) -> u64 {
        let places = lock(&self.host.0);
        places
            .ends
            .get(&arena)
            .and_then(|ends| {
                ends.iter()
                    .rev()
                    .find(|&&(_, offset)| places.owners.get(&(arena, offset)).is_some_and(&owned))
                    .map(|&(end, _)| end)
            })
            .unwrap_or(0)
    }

    /// Highest byte offset (`offset + bytes`) reached by any currently held place in `arena`
    /// owned by an owner in `owners` (0 when none match), in `O(|owners| log K)`.
    pub(super) fn running_owner_reach_in<'a>(
        &self,
        arena: u32,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> u64 {
        let places = lock(&self.host.0);
        let mut max_end = 0u64;
        for &owner in owners {
            if let Some(oends) = places.owner_ends.get(&(arena, owner))
                && let Some(&(end, _)) = oends.last()
                && end > max_end
            {
                max_end = end;
            }
        }
        max_end
    }

    /// Bounds arena `arena` to `bytes` (`Some`), or ends its bound (`None`): while bounded, the
    /// allocator is stated the lower of its bytes and the bound, places no page past it, and the
    /// scheduler admits within it ([`Self::usage`]).
    pub(super) fn bound(&mut self, arena: u32, bytes: Option<u64>) {
        let mut places = lock(&self.host.0);
        match bytes {
            Some(bytes) => places.bounds.insert(arena, bytes),
            None => places.bounds.remove(&arena),
        };
    }

    pub(super) fn set_mapped_limit(&mut self, arena: u32, bytes: u64) {
        lock(&self.host.0).mapped.insert(arena, bytes);
    }

    /// The bytes held in `arena` and the bytes it places pages within: its ledger's, or its
    /// bound's when lower ([`Self::bound`]).
    pub(super) fn usage(&self, arena: u32) -> (u64, u64) {
        let places = lock(&self.host.0);
        let held = places.held_bytes.get(&arena).copied().unwrap_or(0);
        let bytes = places
            .arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| places.quota(known));
        (held, bytes)
    }

    /// The bytes the pool's ledger gives arena `arena`, whatever its bound.
    pub(super) fn bytes(&self, arena: u32) -> u64 {
        let places = lock(&self.host.0);
        places
            .arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| known.bytes)
    }

    /// The places held in `arena` that reach past byte `end`, and the owners this host placed
    /// any of them for: what keeps a shrink to `end` from being taken.
    #[cfg(test)]
    pub(super) fn past(&self, arena: u32, end: u64) -> (usize, BTreeSet<OwnerId>) {
        if end == u64::MAX {
            return (0, BTreeSet::new());
        }
        let places = lock(&self.host.0);
        let mut count = 0;
        let mut owners = BTreeSet::new();
        if let Some(ends) = places.ends.get(&arena) {
            for &(_, offset) in ends.range((end + 1, 0)..) {
                count += 1;
                if let Some(owner) = places.owners.get(&(arena, offset)) {
                    owners.insert(*owner);
                }
            }
        }
        (count, owners)
    }

    /// Whether any owner in `owners` holds at least one place in `arena` reaching past byte `end`,
    /// checked in `O(|owners| log K)` via `owner_ends` without scanning unowned tail pages.
    pub(super) fn any_owner_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> bool {
        if end == u64::MAX {
            return false;
        }
        let places = lock(&self.host.0);
        owners.into_iter().any(|&owner| {
            places
                .owner_ends
                .get(&(arena, owner))
                .and_then(|oends| oends.last())
                .is_some_and(|&(max_end, _)| max_end > end)
        })
    }

    /// The subset of `owners` that currently hold at least one place in `arena` reaching past byte
    /// `end`, computed in `O(|owners| log K)` via `owner_ends`.
    pub(super) fn owners_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> Vec<OwnerId> {
        if end == u64::MAX {
            return Vec::new();
        }
        let places = lock(&self.host.0);
        let mut past = Vec::new();
        for &owner in owners {
            if places
                .owner_ends
                .get(&(arena, owner))
                .and_then(|oends| oends.last())
                .is_some_and(|&(max_end, _)| max_end > end)
            {
                past.push(owner);
            }
        }
        past
    }

    /// Whether at least one place held in `arena` reaching past byte `end` belongs to no owner
    /// `owned` names, short-circuiting on the first matching place.
    pub(super) fn has_past_unowned(
        &self,
        arena: u32,
        end: u64,
        owned: impl Fn(&OwnerId) -> bool,
    ) -> bool {
        if end == u64::MAX {
            return false;
        }
        let places = lock(&self.host.0);
        places.ends.get(&arena).is_some_and(|ends| {
            ends.range((end + 1, 0)..)
                .any(|&(_, offset)| !places.owners.get(&(arena, offset)).is_some_and(&owned))
        })
    }

    /// How many places held in `arena` that reach past byte `end` were placed for none of the
    /// distinct active `owners`: subtracts the active owners' past-bound places (via `owner_ends`)
    /// from the total tail count without per-page `owners` lookups.
    pub(super) fn past_unowned_in<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> usize {
        if end == u64::MAX {
            return 0;
        }
        let places = lock(&self.host.0);
        let total_past = places
            .ends
            .get(&arena)
            .map_or(0, |ends| ends.range((end + 1, 0)..).count());
        if total_past == 0 {
            return 0;
        }
        let mut owned_past = 0usize;
        for &owner in owners {
            if let Some(oends) = places.owner_ends.get(&(arena, owner)) {
                owned_past = owned_past.saturating_add(oends.range((end + 1, 0)..).count());
            }
        }
        total_past.saturating_sub(owned_past)
    }

    /// Whether the built-in `slab` allocator currently serves `"Allocator"` (no deployment
    /// allocator registered, or the deployment allocator faulted and fell back).
    ///
    pub(super) fn uses_builtin(&self) -> bool {
        !self.registry.resolves_in_deployment(INTERFACE, KEY)
    }

    /// Whether any bounded arena holds at least one unfixed, rank-mapped page extending strictly
    /// past its bound, which periodic `migrate(&[])` can evacuate below the bound. Pages past this
    /// engine's rank-mapped ceiling cannot be moved by this engine and are cleared only via
    /// eviction or predecessor release.
    fn has_tail_past_bound(&self) -> bool {
        let places = lock(&self.host.0);
        if places.bounds.is_empty() {
            return false;
        }
        places.bounds.iter().any(|(&arena, &bound)| {
            let mapped = places.mapped.get(&arena).copied().unwrap_or(u64::MAX);
            if bound >= mapped {
                return false;
            }
            places.ends.get(&arena).is_some_and(|ends| {
                ends.range((bound + 1, 0)..=(mapped, u64::MAX))
                    .any(|&(_, offset)| !self.fixed.contains_key(&(arena, offset)))
            })
        })
    }

    /// Counts unfixed, rank-mapped live pages extending strictly past `bound` in `arena`, grouped
    /// by page byte length, so the page reserve can evict only the exact LRU shortfall below
    /// `bound` needed to evacuate them.
    #[cfg(test)]
    pub(super) fn tail_pages_past_bound(&self, arena: u32, bound: u64) -> BTreeMap<u64, u64> {
        let places = lock(&self.host.0);
        let mapped = places.mapped.get(&arena).copied().unwrap_or(u64::MAX);
        let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
        if bound >= mapped {
            return counts;
        }
        for (&(a, bytes), size_ends) in places.ends_by_size.range((arena, 0)..=(arena, u64::MAX)) {
            if a != arena {
                continue;
            }
            let mut count = 0u64;
            for &(_, offset) in size_ends.range((bound + 1, 0)..=(mapped, u64::MAX)) {
                if !self.fixed.contains_key(&(arena, offset)) {
                    count += 1;
                }
            }
            if count > 0 {
                counts.insert(bytes, count);
            }
        }
        counts
    }

    /// Counts unfixed, rank-mapped live pages extending strictly past `bound` in `arena` for each
    /// requested `(page_bytes, cap)` in `caps`, breaking out of each size's tail index as soon as
    /// `cap` unfixed pages are found (`O(sum(caps))` instead of scanning tens of thousands of
    /// tail pages on every decode step).
    pub(super) fn tail_pages_past_bound_capped(
        &self,
        arena: u32,
        bound: u64,
        caps: &BTreeMap<u64, u64>,
    ) -> BTreeMap<u64, u64> {
        let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
        if caps.is_empty() {
            return counts;
        }
        let places = lock(&self.host.0);
        let mapped = places.mapped.get(&arena).copied().unwrap_or(u64::MAX);
        if bound >= mapped {
            return counts;
        }
        for (&bytes, &cap) in caps {
            if cap == 0 {
                continue;
            }
            let Some(size_ends) = places.ends_by_size.get(&(arena, bytes)) else {
                continue;
            };
            let mut count = 0u64;
            for &(_, offset) in size_ends.range((bound + 1, 0)..=(mapped, u64::MAX)) {
                if !self.fixed.contains_key(&(arena, offset)) {
                    count += 1;
                    if count >= cap {
                        break;
                    }
                }
            }
            if count > 0 {
                counts.insert(bytes, count);
            }
        }
        counts
    }

    /// Whether an empty periodic `migrate(&[])` moves nothing: the built-in `slab` allocator
    /// moves pages on its own only for the sizes its last `room` answered short of the room its
    /// moves make, or to evacuate movable pages past an active arena bound, so otherwise the
    /// scheduler answers it without snapshotting request state or entering WebAssembly.
    pub(super) fn migrates_nothing(&self) -> bool {
        self.uses_builtin() && !self.compacting && !self.has_tail_past_bound()
    }

    /// Applies the common upcall preamble: forgets destinations of unstarted moves from the prior
    /// answer and reconciles any pool-stated `held` snapshot (re-instantiating the serving
    /// allocator when the ledger changed under an already-called instance).
    fn apply_upcall_preamble(
        &mut self,
        held: Option<Vec<runtime::Page>>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        // The pool took the previous answer before it asked this question: a move it named that
        // the pool did not start was refused, and its destination is free again.
        let answers = self.forget_unstarted()?;
        if let Some(held) = held {
            let stated: BTreeMap<(u32, u64), u64> = held
                .iter()
                .map(|page| ((page.arena, page.offset), page.bytes))
                .collect();
            // A place no longer held is fixed no longer: its `Freed` went to the queue pair that
            // held the lease when the pool freed it.
            self.fixed
                .retain(|place, bytes| stated.get(place) == Some(bytes));
            let changed = {
                let mut places = lock(&self.host.0);
                let changed = places.held != stated;
                places.replace_held(stated);
                changed
            };
            // The places changed under an instance that may have learned them: the queue pair
            // took the lease back from another queue pair whose allocator placed and freed there.
            // A statement that changes nothing (the one that follows `Instance`) leaves it.
            // Fixed places are synced lazily on the next real WebAssembly call via
            // `sync_fixed_if_uncalled` so skipped empty migrates and deferred publishes never
            // instantiate arena mirrors eagerly.
            if changed && self.called {
                self.reset_uncalled()?;
            }
        }
        Ok(answers)
    }

    /// Replaces the serving registry with a fresh uncalled instance of the active module,
    /// clearing per-instance indexing and unstarted-move tracking while keeping `places.held`
    /// and `self.fixed` intact on the host.
    fn reset_uncalled(&mut self) -> Result<(), Fault> {
        self.registry = instance(
            (&self.builtins, self.module.as_ref()),
            &self.host,
            &self.records,
            self.fuel,
            &self.store,
            &self.egress,
        )?;
        self.called = false;
        self.indexed.clear();
        self.unstarted.clear();
        Ok(())
    }

    /// Resets this instance to uncalled when it runs the stateless built-in `slab` allocator and
    /// has already been invoked; custom deployment allocators are untouched.
    pub(super) fn reset_builtin_if_called(&mut self) -> Result<(), Fault> {
        if self.called && self.uses_builtin() {
            self.reset_uncalled()?;
        }
        Ok(())
    }

    /// Delivers all host-recorded fixed places to an uncalled instance right before its first
    /// real WebAssembly call (`allocate`, `migrate`, or `room`).
    fn sync_fixed_if_uncalled(&mut self) -> Result<Vec<runtime::Request>, Fault> {
        if !self.called && !self.fixed.is_empty() {
            return self.tell_fixed();
        }
        Ok(Vec::new())
    }

    /// Defers a dual-arena immutable-region publish upcall with all-`None` offsets after applying
    /// the upcall preamble.
    pub(super) fn defer_publish(
        &mut self,
        question: u64,
        demand_count: usize,
        held: Option<Vec<runtime::Page>>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let mut answers = self.apply_upcall_preamble(held)?;
        self.unplaced.clear();
        self.unplaced_places.clear();
        answers.insert(
            0,
            runtime::Request::Reply {
                question,
                offsets: vec![None; demand_count],
                moves: Vec::new(),
            },
        );
        Ok(answers)
    }

    /// The answer to the pool's question `question` over `demands` (`Completion::Upcall`), each
    /// demand's owner resolved to its request by `requests`: `migrate`'s moves when `migrate`,
    /// `allocate`'s offsets otherwise. `held`, stated to a new instance, replaces every place the
    /// host knows; when it changes them after the serving instance was called, a new instance of
    /// the same module answers, which learns them. A fault of the deployment's allocator is
    /// answered by the built-in one, and returns `Instance` after the answer, which tells the
    /// pool a new instance answers.
    ///
    /// # Errors
    ///
    /// The built-in allocator's own fault, which nothing answers in its place; a module that no
    /// longer instantiates.
    pub(super) fn answer(
        &mut self,
        (question, migrate): (u64, bool),
        demands: &[runtime::Demand],
        held: Option<Vec<runtime::Page>>,
        requests: impl Fn(OwnerId) -> Option<RequestId>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let mut answers = self.apply_upcall_preamble(held)?;
        // An empty periodic `migrate(&[])` the built-in `slab` allocator moves nothing on is
        // answered directly after applying any `held` snapshot above without entering
        // WebAssembly.
        if migrate && demands.is_empty() && self.migrates_nothing() {
            answers.insert(
                0,
                runtime::Request::Reply {
                    question,
                    offsets: Vec::new(),
                    moves: Vec::new(),
                },
            );
            return Ok(answers);
        }
        for req in self.sync_fixed_if_uncalled()? {
            if !answers.contains(&req) {
                answers.push(req);
            }
        }
        let asked: Vec<Demand> = demands
            .iter()
            .map(|demand| self.demand(demand, &requests))
            .collect();

        let method = if migrate { "migrate" } else { "allocate" };
        let items = asked.len();
        // The allocator takes the sizes short at its last `room` into this call's moves.
        if migrate && asked.is_empty() {
            self.compacting = false;
        }

        // Whether the built-in allocator serves the call, read before it: a fault ends the
        // deployment's registration, and the built-in one has nothing below it to answer in its
        // place.
        let builtin = self.uses_builtin();
        let answer = match self.ask(&asked, migrate) {
            Ok(answer) => answer,
            Err(fault) if !builtin => {
                tracing::warn!(%fault, method, items, "the deployment's allocator faulted: the built-in one answers");
                self.fall_back()?;
                answers.push(runtime::Request::Instance);
                self.ask(&asked, migrate).inspect_err(|fault| {
                    tracing::warn!(%fault, method, items, "the built-in allocator faulted");
                })?
            }
            Err(fault) => {
                tracing::warn!(%fault, method, items, "the built-in allocator faulted");
                return Err(fault);
            }
        };

        let (offsets, moves) = match answer {
            Asked::Offsets(offsets) => {
                // Refilled in place: an answer that places everything leaves it empty without
                // allocating.
                self.unplaced.clear();
                self.unplaced_places.clear();
                for (demand, offset) in demands.iter().zip(&offsets) {
                    if offset.is_none() {
                        self.unplaced.push(demand.bytes);
                        let key = (demand.arena, demand.bytes, demand.align.max(1));
                        let entry = self.unplaced_places.entry(key).or_default();
                        *entry = entry.saturating_add(1);
                    }
                }
                let mut places = lock(&self.host.0);
                for (demand, offset) in demands.iter().zip(&offsets) {
                    if let Some(offset) = offset {
                        places.insert_held(demand.arena, *offset, demand.bytes);
                        places.set_owner(demand.arena, *offset, demand.owner);
                    }
                }
                (offsets, Vec::new())
            }
            Asked::Moves(moves) => {
                // Each destination in an arena is held by the instance from now on, and by the
                // pool only once it starts the move. Filter out any move whose source or
                // destination exceeds this engine's mapped VMM ceiling while keeping its
                // destination in `unstarted` so `forget_unstarted` returns it to the WASM
                // allocator on the next call.
                let mapped_limits = lock(&self.host.0).mapped.clone();
                let mut kept = Vec::with_capacity(moves.len());
                for (page, to) in moves {
                    if let runtime::Location::Page(dst) = &to {
                        self.unstarted.insert((dst.arena, dst.offset), page.bytes);
                    }
                    let src_ok = mapped_limits
                        .get(&page.arena)
                        .is_none_or(|&lim| page.offset.saturating_add(page.bytes) <= lim);
                    let dst_ok = match &to {
                        runtime::Location::Page(dst) => mapped_limits
                            .get(&dst.arena)
                            .is_none_or(|&lim| dst.offset.saturating_add(page.bytes) <= lim),
                        _ => true,
                    };
                    if src_ok && dst_ok {
                        kept.push((page, to));
                    }
                }
                (Vec::new(), kept)
            }
        };
        answers.insert(
            0,
            runtime::Request::Reply {
                question,
                offsets,
                moves,
            },
        );
        Ok(answers)
    }

    /// The bytes of each page the last `allocate` answer placed nowhere.
    pub(super) fn unplaced(&self) -> &[u64] {
        &self.unplaced
    }

    /// Unplaced page counts per `(arena, bytes, align)` from the last `allocate` answer.
    pub(super) fn unplaced_places(&self) -> &BTreeMap<(u32, u64, u64), u64> {
        &self.unplaced_places
    }

    /// Pages the pool learned are free: the host holds them no more, and the allocator is told.
    ///
    /// # Errors
    ///
    /// The built-in allocator's fault.
    pub(super) fn freed(
        &mut self,
        pages: &[runtime::Page],
    ) -> Result<Vec<runtime::Request>, Fault> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        let remaining_held = {
            let mut places = lock(&self.host.0);
            for page in pages {
                let place = (page.arena, page.offset);
                places.remove_held(page.arena, page.offset);
                // A fixed place freed is fixed no longer; the instance's `deallocate` ends it
                // there too.
                self.fixed.remove(&place);
            }
            places.held.len()
        };
        // An uncalled instance has never initialized any arena mirror; when its first real
        // `allocate` / `migrate` / `room` call arrives, it adopts the current `places.held`
        // snapshot directly, so forwarding `deallocate` beforehand only forces a pointless
        // full-arena mirror build + teardown.
        if !self.called {
            return Ok(Vec::new());
        }
        // The built-in `slab` allocator holds no durable state beyond `places.held` and
        // `self.fixed`: when a shrink empties the ledger or frees well over twice what remains,
        // resetting the instance avoids hundreds of milliseconds of fuel-metered WebAssembly
        // `deallocate`.
        if self.uses_builtin()
            && (remaining_held == 0
                || (pages.len() >= BULK_DEALLOC_RESET_PAGES
                    && remaining_held.saturating_mul(2) < pages.len()))
        {
            self.reset_uncalled()?;
            return Ok(Vec::new());
        }
        let pages: Vec<Page> = pages.iter().map(page_of).collect();
        self.deallocate(pages)
    }

    /// Places the pool fixed (`fixed`) or released (`Completion::Fixed`): the host records them,
    /// and the serving instance is told before the question that follows. A fault of the
    /// deployment's allocator makes the built-in one answer from now on, which is told every
    /// place fixed ([`Self::fall_back`]), and returns `Instance`.
    ///
    /// # Errors
    ///
    /// The built-in allocator's fault.
    pub(super) fn fixed(
        &mut self,
        pages: &[runtime::Page],
        fixed: bool,
    ) -> Result<Vec<runtime::Request>, Fault> {
        for page in pages {
            let place = (page.arena, page.offset);
            if fixed {
                self.fixed.insert(place, page.bytes);
            } else {
                self.fixed.remove(&place);
            }
        }
        if pages.is_empty() || !self.called {
            return Ok(Vec::new());
        }
        let pages: Vec<Page> = pages.iter().map(page_of).collect();
        self.fix(pages, fixed)
    }

    /// Tells a new serving instance every place fixed by the pool: it learned nothing of the
    /// instance before it.
    ///
    /// # Errors
    ///
    /// The built-in allocator's fault.
    fn tell_fixed(&mut self) -> Result<Vec<runtime::Request>, Fault> {
        if self.fixed.is_empty() {
            return Ok(Vec::new());
        }
        let pages: Vec<Page> = self
            .fixed
            .iter()
            .map(|(&(arena, offset), &bytes)| Page {
                arena,
                offset,
                bytes,
            })
            .collect();
        self.fix(pages, true)
    }

    /// Tells the serving instance that `pages` are fixed, or movable again; a fault of the
    /// deployment's allocator makes the built-in one answer from now on, which is told every
    /// place fixed, and returns `Instance`.
    fn fix(&mut self, pages: Vec<Page>, fixed: bool) -> Result<Vec<runtime::Request>, Fault> {
        let items = pages.len();
        let named: BTreeSet<u32> = pages.iter().map(|page| page.arena).collect();
        let builtin = self.uses_builtin();
        let told = self.call::<_, ()>(
            hlse::abi::allocator::FIX,
            &(pages, fixed),
            items,
            (&named, false),
        );
        match told {
            Ok(()) => Ok(Vec::new()),
            Err(fault) if !builtin => {
                tracing::warn!(%fault, method = "fix", items, "the deployment's allocator faulted: the built-in one answers");
                self.fall_back()?;
                Ok(vec![runtime::Request::Instance])
            }
            Err(fault) => {
                tracing::warn!(%fault, method = "fix", items, "the built-in allocator faulted");
                Err(fault)
            }
        }
    }

    /// The destinations of the moves the pool did not start ([`Self::unstarted`]): the pool
    /// refused them, so no page lies there and the pool never states them free, and the instance
    /// that named them is told they are, or it would hold their bytes for as long as it serves.
    /// The host never held them ([`Self::moving`] holds a destination once its move starts).
    ///
    /// # Errors
    ///
    /// The built-in allocator's fault.
    fn forget_unstarted(&mut self) -> Result<Vec<runtime::Request>, Fault> {
        if self.unstarted.is_empty() {
            return Ok(Vec::new());
        }
        let pages: Vec<Page> = std::mem::take(&mut self.unstarted)
            .into_iter()
            .map(|((arena, offset), bytes)| Page {
                arena,
                offset,
                bytes,
            })
            .collect();
        tracing::debug!(
            pages = pages.len(),
            "the pool started none of these moves: their destinations are free again"
        );
        self.deallocate(pages)
    }

    /// Tells the serving instance that `pages` are gone; a fault of the deployment's allocator
    /// makes the built-in one answer from now on, which reads the places held from the host, and
    /// returns `Instance`.
    fn deallocate(&mut self, pages: Vec<Page>) -> Result<Vec<runtime::Request>, Fault> {
        let items = pages.len();
        let named: BTreeSet<u32> = pages.iter().map(|page| page.arena).collect();
        let builtin = self.uses_builtin();
        let deallocated = self.call::<_, ()>(
            hlse::abi::allocator::DEALLOCATE,
            &(pages,),
            items,
            (&named, false),
        );
        match deallocated {
            Ok(()) => Ok(Vec::new()),
            Err(fault) if !builtin => {
                tracing::warn!(%fault, method = "deallocate", items, "the deployment's allocator faulted: the built-in one answers");
                self.fall_back()?;
                Ok(vec![runtime::Request::Instance])
            }
            Err(fault) => {
                tracing::warn!(%fault, method = "deallocate", items, "the built-in allocator faulted");
                Err(fault)
            }
        }
    }

    /// The serving instance's room for each of `sizes` ([`hlse::allocator::Allocator::room`]):
    /// how many pages of it `allocate` would place now without a move, and once the allocator's
    /// own moves ended ([`Fit`]), each at most its `enough`. A size short now of what the moves
    /// make has the next empty periodic `migrate` enter the allocator ([`Self::migrates_nothing`]).
    /// `None` when the instance does not count room (a reply of another length), which leaves
    /// the caller to count free bytes; a fault of the deployment's allocator makes the built-in
    /// one answer from now on, and returns `Instance` for the pool.
    ///
    /// # Errors
    ///
    /// The built-in allocator's fault.
    pub(super) fn room(
        &mut self,
        sizes: &[Room],
    ) -> Result<(Option<Vec<Fit>>, Vec<runtime::Request>), Fault> {
        let mut answers = self.sync_fixed_if_uncalled()?;
        let items = sizes.len();
        let named: BTreeSet<u32> = sizes.iter().map(|size| size.arena).collect();
        let builtin = self.uses_builtin();
        let counted = self.call::<_, Vec<Fit>>(
            hlse::abi::allocator::ROOM,
            &(sizes.to_vec(),),
            items,
            (&named, false),
        );
        let counted = match counted {
            Ok(counted) => counted,
            Err(fault) if !builtin => {
                tracing::warn!(%fault, method = "room", items, "the deployment's allocator faulted: the built-in one answers");
                self.fall_back()?;
                if !answers.contains(&runtime::Request::Instance) {
                    answers.push(runtime::Request::Instance);
                }
                Vec::new()
            }
            Err(fault) => {
                tracing::warn!(%fault, method = "room", items, "the built-in allocator faulted");
                return Err(fault);
            }
        };
        let counted = (counted.len() == sizes.len()).then_some(counted);
        self.compacting = counted.as_ref().is_some_and(|fits| {
            fits.iter()
                .zip(sizes)
                .any(|(fit, size)| fit.now < size.enough && fit.after_moves > fit.now)
        });

        Ok((counted, answers))
    }

    /// The serving instance's free memory for each of `sizes` (`(arena, bytes, alignment)`
    /// each, [`hlse::allocator::Allocator::vacancy`]): the free cells of each size's arena and
    /// the vacant slots of the size, which a shortage's record states. Read-only and for that
    /// record alone: no placement, reserve, relief or eviction reads it.
    ///
    /// Only the built-in allocator is asked; `None` while a deployment's allocator serves, when
    /// `sizes` is empty (no call is made in either case), when the built-in instance answers
    /// another length, or when its call fails, which only logs: the built-in instance has
    /// nothing below it to fall back to, and stays serving as it was. A deployment's instance
    /// is never asked because a call that traps, runs out of fuel or passes its deadline ends
    /// that instance (`registry::Registry::invoke`) and expires its lease, so the next call
    /// would find the built-in allocator placing in its place: a diagnostic call must not be
    /// able to change what places pages.
    ///
    /// The call leaves every host state a later call reads as it found it. It is invoked
    /// outside the mount point's lease ([`Self::call`] takes one), because a leased call that
    /// ends without an answer expires its mount point, and the built-in allocator's has nothing
    /// beneath it: the allocator would resolve nowhere from the next call on. It neither marks
    /// the instance called nor resets the held places' reach (`Places::fetched`): the method
    /// takes the instance by shared reference, reads none of the held places and names no
    /// arena (`hlse::allocator::Allocator::vacancy`), so the instance learns nothing a later
    /// change of the places would need a new instance for, and it is given no fuel to index an
    /// arena, which the call that first names one at its bytes is given ([`Self::arena_items`]).
    pub(super) fn vacancy(&mut self, sizes: &[(u32, u64, u64)]) -> Option<Vec<Vacancy>> {
        if sizes.is_empty() || !self.uses_builtin() {
            return None;
        }

        let answered = self.invoke_unleased::<_, Vec<Vacancy>>(
            hlse::abi::allocator::VACANCY,
            &(sizes.to_vec(),),
            sizes.len(),
        );
        match answered {
            Ok(vacancy) => (vacancy.len() == sizes.len()).then_some(vacancy),
            Err(fault) => {
                tracing::debug!(%fault, method = "vacancy", "the built-in allocator states no vacancy");
                None
            }
        }
    }

    /// The fuel of each call from here on.
    fn set_fuel(&mut self, fuel: u64) {
        if self.fuel != fuel {
            self.fuel = fuel;
            self.registry.set_fuel(fuel);
        }
    }

    /// `demand` as the allocator reads it.
    fn demand(
        &self,
        demand: &runtime::Demand,
        requests: &impl Fn(OwnerId) -> Option<RequestId>,
    ) -> Demand {
        let request = requests(demand.owner).map_or(0, |id| id.0);
        let context = self
            .contexts
            .get(demand.context as usize)
            .copied()
            .flatten()
            .unwrap_or(demand.context as usize);
        Demand {
            request: View::new(ViewId(request), None),
            context,
            arena: demand.arena,
            bytes: demand.bytes,
            align: demand.align,
            position: demand.position,
            optional: demand.optional,
            copy_of: demand.copy_of.map(|location| match location {
                runtime::Location::Page(page) => Location::Page(page_of(&page)),
                runtime::Location::Tier(tier) => Location::Tier(tier.to_string()),
            }),
        }
    }

    /// `allocate` or `migrate` of the serving instance, its answer held to what the interface
    /// allows: an offset per demand; a move of a held page to a place in an arena or a tier the
    /// deployment registered.
    fn ask(&mut self, demands: &[Demand], migrate: bool) -> Result<Asked, Fault> {
        let named: BTreeSet<u32> = demands.iter().map(|demand| demand.arena).collect();
        if migrate {
            // A migration may move any page held, and rank every place of every arena, so every
            // page held and every arena's granules are work it is asked.
            let items = demands.len() + lock(&self.host.0).held.len();
            let moves: Vec<Move> = self.call(
                hlse::abi::allocator::MIGRATE,
                &(demands.to_vec(),),
                items,
                (&named, true),
            )?;
            let moves = moves
                .into_iter()
                .map(|moved| self.move_of(moved))
                .collect::<Result<Vec<_>, Fault>>()?;
            return Ok(Asked::Moves(moves));
        }
        let offsets: Vec<Option<u64>> = self.call(
            hlse::abi::allocator::ALLOCATE,
            &(demands.to_vec(),),
            demands.len(),
            (&named, false),
        )?;
        if offsets.len() != demands.len() {
            return Err(Fault::Illegal(format!(
                "the allocator placed {} pages of {} demanded",
                offsets.len(),
                demands.len()
            )));
        }
        Ok(Asked::Offsets(offsets))
    }

    /// A move as the pool takes it: its destination a place in an arena.
    fn move_of(&self, moved: Move) -> Result<(runtime::Page, runtime::Location), Fault> {
        let to = match moved.to {
            Location::Page(page) => runtime::Location::Page(wire_page(&page)),
            Location::Tier(name) => {
                return Err(Fault::Illegal(format!(
                    "the allocator moves a page to tier `{name}`, which the deployment does not register"
                )));
            }
        };
        Ok((wire_page(&moved.page), to))
    }

    /// Method `method` of the serving instance on `arguments`, which name `items` items of work
    /// and, by their demands or pages, the arenas `named` (with `every`, a migration, which may
    /// rank the places of every arena), under a share of its mount point and one fuel for every
    /// [`FETCH_SIZE`] of its items and the granules of the arenas it may index
    /// ([`Self::arena_items`]); its failure, or a reply that does not decode, is the instance's
    /// fault.
    fn call<A: serde::Serialize, R: serde::de::DeserializeOwned>(
        &mut self,
        method: u32,
        arguments: &A,
        items: usize,
        (named, every): (&BTreeSet<u32>, bool),
    ) -> Result<R, Fault> {
        let input =
            hlse::abi::encode(arguments).map_err(|error| Fault::Illegal(error.to_string()))?;

        // Every call reads the held places from the start of its own reach.
        lock(&self.host.0).fetched.clear();
        self.called = true;
        let items = (items as u64).saturating_add(self.arena_items(named, every));
        let budgets = items.div_ceil(FETCH_SIZE).max(1);
        self.registry.set_fuel(self.fuel.saturating_mul(budgets));
        let output = self.registry.lease(INTERFACE, KEY, method, &input);
        self.registry.set_fuel(self.fuel);

        let output = output.map_err(Fault::Package)?;
        hlse::abi::decode(&output).map_err(|error| Fault::Illegal(error.to_string()))
    }

    /// Method `method` of the serving instance on `arguments`, which name `items` items of work
    /// and no arena, within one fuel for every [`FETCH_SIZE`] of them, invoked outside the mount
    /// point's lease: a call that ends without an answer leaves the mount point serving, and
    /// leaves `called` and the held places' reach as they were. Only for a read-only method of
    /// the built-in instance ([`Self::vacancy`]), whose failure nothing acts on.
    fn invoke_unleased<A: serde::Serialize, R: serde::de::DeserializeOwned>(
        &mut self,
        method: u32,
        arguments: &A,
        items: usize,
    ) -> Result<R, Fault> {
        let input =
            hlse::abi::encode(arguments).map_err(|error| Fault::Illegal(error.to_string()))?;

        let budgets = (items as u64).div_ceil(FETCH_SIZE).max(1);
        self.registry.set_fuel(self.fuel.saturating_mul(budgets));
        let output = self.registry.invoke(INTERFACE, KEY, method, &input);
        self.registry.set_fuel(self.fuel);

        let output = output.map_err(Fault::Package)?;
        hlse::abi::decode(&output).map_err(|error| Fault::Illegal(error.to_string()))
    }

    /// The items of work the arenas a call names ask of it: one for every [`GRANULARITY`] bytes
    /// of each arena the instance may index in it. Those are the arenas of `named` the instance
    /// was not yet given fuel to index at the bytes the host states now, each counted at the
    /// larger of those bytes and the bytes it was last indexed at (a shrink walks the granules
    /// it gives up); and with `every` (a migration, which may rank every place of every arena)
    /// every arena, each time.
    ///
    /// Only the arenas of `named` are recorded at their bytes now: the instance brings its index
    /// of an arena a call names up to its bytes within that call (`hlse::allocator`), and
    /// fuel given once for that work is not given again. A migration's count of the arenas it
    /// does not name is fuel for its ranking alone: the pool asks `migrate(&[])` at the end of
    /// every step, which names no arena and indexes none, so recording the arenas it counts
    /// would leave the call that next places in an arena that grew without fuel for the index
    /// it rebuilds there.
    fn arena_items(&mut self, named: &BTreeSet<u32>, every: bool) -> u64 {
        let places = lock(&self.host.0);
        let mut items: u64 = 0;
        for arena in &places.arenas {
            let bytes = places.quota(arena);
            let (indexed, counted) = if named.contains(&arena.index) {
                let indexed = self.indexed.insert(arena.index, bytes);
                (indexed, every || indexed != Some(bytes))
            } else {
                (self.indexed.get(&arena.index).copied(), every)
            };
            if counted {
                let reach = bytes.max(indexed.unwrap_or(0));
                items = items.saturating_add(reach.div_ceil(GRANULARITY));
            }
        }

        items
    }

    /// The built-in allocator answers from now on: a fresh instance of the built-in packages'
    /// module alone, which reads the places held from the host and is told every place fixed.
    ///
    /// # Errors
    ///
    /// A module that no longer instantiates; the built-in allocator's fault, which nothing
    /// answers in its place.
    fn fall_back(&mut self) -> Result<(), Fault> {
        self.registry = instance(
            (&self.builtins, None),
            &self.host,
            &self.records,
            self.fuel,
            &self.store,
            &self.egress,
        )?;
        self.module = None;
        self.called = false;
        self.indexed.clear();
        self.unstarted.clear();
        // The built-in instance has nothing below it, so its fault is the error, never another
        // `Instance`.
        self.tell_fixed()?;
        Ok(())
    }
}

/// What an allocator answered.
enum Asked {
    Offsets(Vec<Option<u64>>),
    Moves(Vec<(runtime::Page, runtime::Location)>),
}

/// A registry of `builtins` and `module` whose allocator reads `host`'s arenas and places and
/// `records`' request fields.
fn instance(
    (builtins, module): (&Module, Option<&Module>),
    host: &Host,
    records: &Records,
    fuel: u64,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<Registry, Fault> {
    let budget = registry::Budget {
        fuel,
        memory: MEMORY,
        deadline_ms: registry::Budget::SCHEDULE.deadline_ms,
    };
    let mut objects = store.objects(Arc::clone(egress));
    objects.register_service::<dyn Scheduler>(
        Box::new(AllocatorScheduler {
            host: host.clone(),
            records: records.clone(),
        }),
        Access::Read,
    );
    let clock = records.clone();
    objects.set_clock(move || clock.now());
    let registry =
        Registry::with_builtins(builtins, module, objects, budget).map_err(Fault::Package)?;
    if !registry.resolves(INTERFACE, KEY) {
        return Err(Fault::Package(registry::Error::Unresolved {
            interface: INTERFACE.to_owned(),
            key: KEY.to_owned(),
        }));
    }
    Ok(registry)
}

/// The arenas of the session layout `layout`, as `opened` sized them: each region an arena of
/// its units of its part bytes (the bytes of one rank's part, in which every offset is stated),
/// named by the number the buffer pool gave it, which every page it states names. `opened`
/// states the regions in the layout's order, each with that number, which is not the region's
/// position in the layout once the host holds another session's regions. Each arena states its
/// page sizes `(bytes, align)`: every page of a class whose blocks some group places in the
/// region, or whose host copies lie there.
pub(super) fn arenas(layout: &runtime::Open, opened: &runtime::Opened) -> Vec<Arena> {
    opened
        .regions
        .iter()
        .zip(&layout.regions)
        .enumerate()
        .filter_map(|(position, (&(number, units), region))| {
            let medium = match region.tier {
                runtime::Medium::Device => Medium::Device,
                runtime::Medium::Host => Medium::Host,
                runtime::Medium::Remote => return None,
            };
            Some(Arena {
                index: u32::from(number),
                medium,
                bytes: u64::from(units).saturating_mul(region.part_bytes),
                pages: arena_pages(layout, position),
            })
        })
        .collect()
}

/// The page sizes `(bytes, align)` of the classes `layout` places in the region at `position`,
/// each once, with alignment normalized to at least 1.
fn arena_pages(layout: &runtime::Open, position: usize) -> Vec<(u64, u64)> {
    let placed = layout.groups.iter().flat_map(|group| {
        group
            .regions
            .iter()
            .enumerate()
            .filter(|(_, regions)| {
                regions
                    .iter()
                    .any(|&region| usize::from(region) == position)
            })
            .map(|(class, _)| class)
    });
    let copied = layout
        .classes
        .iter()
        .enumerate()
        .filter(|(_, class)| {
            class
                .host
                .is_some_and(|(region, _)| usize::from(region) == position)
        })
        .map(|(class, _)| class);

    let pages: BTreeSet<(u64, u64)> = placed
        .chain(copied)
        .filter_map(|class| layout.classes.get(class))
        .flat_map(|class| class.pages.iter().copied())
        .map(|(bytes, align)| (bytes, align.max(1)))
        .collect();
    pages.into_iter().collect()
}

fn page_of(page: &runtime::Page) -> Page {
    Page {
        arena: page.arena,
        offset: page.offset,
        bytes: page.bytes,
    }
}

fn wire_page(page: &Page) -> runtime::Page {
    runtime::Page {
        arena: page.arena,
        offset: page.offset,
        bytes: page.bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    /// The host of the built-in allocator alone over one device arena of `bytes`, whose calls run
    /// within a schedule's default fuel, as a scheduler's are.
    fn built_in(bytes: u64) -> Allocator {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes,
            pages: Vec::new(),
        };

        Allocator::new(
            (builtins.clone(), None),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            vec![arena],
            Vec::new(),
        )
        .expect("the built-in allocator instantiates")
    }

    /// A required page of `bytes` of context class 0 in arena 0, at its own alignment.
    fn demand(bytes: u64) -> runtime::Demand {
        runtime::Demand {
            owner: OwnerId(1),
            context: 0,
            position: 64,
            arena: 0,
            bytes,
            align: bytes,
            optional: false,
            copy_of: None,
        }
    }

    fn page(offset: u64, bytes: u64) -> runtime::Page {
        runtime::Page {
            arena: 0,
            offset,
            bytes,
        }
    }

    /// The offsets `answers` give, which hold one answer and nothing else: no `Instance`, which
    /// a fault of the serving allocator would add.
    fn offsets(answers: Vec<runtime::Request>) -> Vec<Option<u64>> {
        match answers.as_slice() {
            [runtime::Request::Reply { offsets, moves, .. }] if moves.is_empty() => offsets.clone(),
            other => panic!("one answer of offsets, and no new instance: {other:?}"),
        }
    }

    /// A promoted epoch's queue pair takes the lease of an arena the serving epoch filled: the
    /// first question to its allocator states every page held there, which the instance learns
    /// before it answers. Over a 3 GiB arena of 128 KiB pages (a Qwen3-30B-A3B rank's of 64-token
    /// blocks) held but for its last slab, those 24,560 pages cost the built-in allocator about
    /// three times a schedule's fuel to learn; each batch the host delivers bounds the call's
    /// work by its own budget, so the instance answers within its fuel, and in the one free slab.
    #[test]
    fn a_new_instance_over_a_nearly_full_shared_arena_answers_its_first_question_within_its_fuel() {
        const ARENA: u64 = 3 << 30;
        const PAGE: u64 = 128 << 10;
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(ARENA);
        let held: Vec<runtime::Page> = (0..(ARENA - SLAB) / PAGE)
            .map(|index| page(index * PAGE, PAGE))
            .collect();

        let answers = allocator
            .answer((1, false), None, &[demand(PAGE)], Some(held), |_| None)
            .expect("the built-in allocator answers");

        let placed = offsets(answers);
        assert!(
            matches!(placed[..], [Some(offset)] if offset >= ARENA - SLAB && offset + PAGE <= ARENA),
            "the page lies in the free slab: {placed:?}"
        );
    }

    /// An instance that answered learns no page another queue pair's allocator placed or freed
    /// while that queue pair held the lease; when the lease comes back, the pool states every page
    /// held, and the instance that answers places nothing over them and uses the bytes freed.
    #[test]
    fn a_lease_taken_back_is_answered_over_the_places_held_now() {
        const PAGE: u64 = 2 * MIB;

        let mut allocator = built_in(4 * PAGE);
        let first = allocator
            .answer((1, false), None, &[demand(PAGE)], Some(Vec::new()), |_| {
                None
            })
            .expect("the built-in allocator answers");
        assert_eq!(offsets(first), [Some(0)]);

        // While another queue pair held the lease, the page at 0 was freed and its allocator
        // placed pages in the first three slabs; the last is free.
        let held = vec![page(0, PAGE), page(PAGE, PAGE), page(2 * PAGE, PAGE)];
        let taken_back = allocator
            .answer((2, false), None, &[demand(PAGE)], Some(held), |_| None)
            .expect("the built-in allocator answers");

        assert_eq!(offsets(taken_back), [Some(3 * PAGE)]);
    }

    /// The pages of one request of Qwen3.6-35B-A3B on one GPU over `blocks` blocks of 64
    /// positions, as demands of `owner`: per request, 30 gated delta layers' state matrices (32
    /// value heads of 128 × 128 F32) and convolution windows (the last 3 inputs, BF16); per block,
    /// 10 attention layers' keys and values (2 heads of 256, BF16). Each page is read at the
    /// largest power of two dividing its bytes, at most 2 MiB.
    fn qwen36_request(owner: u64, blocks: u64) -> Vec<runtime::Demand> {
        const MATRIX: u64 = 32 * 128 * 128 * 4;
        const WINDOW: u64 = 3 * (2 * 16 * 128 + 32 * 128) * 2;
        const KV: u64 = 2 * 64 * 2 * 256 * 2;

        let page = |bytes: u64| runtime::Demand {
            owner: OwnerId(owner),
            context: 0,
            position: 64,
            arena: 0,
            bytes,
            align: bytes.isolate_lowest_one().min(2 * MIB),
            optional: false,
            copy_of: None,
        };
        let states = (0..30)
            .map(|_| page(MATRIX))
            .chain((0..30).map(|_| page(WINDOW)));

        states.chain((0..blocks * 10).map(|_| page(KV))).collect()
    }

    /// The load of 96 streams of prompts of about 4,800 tokens and 1,024 output tokens on one
    /// GPU's 87.5 GB arena (41,732 slabs) of Qwen3.6-35B-A3B: a step admits four requests of 92
    /// blocks (3,920 demands), and the requests that end together give back their pages (18 of
    /// them, 17,640 pages). The built-in allocator spends about 3,300 to 5,000
    /// instructions a demand and 1,700 a page given back, so either call runs past one
    /// schedule's fuel; each is given fuel for the items it names, and the built-in allocator
    /// answers both, placing every page, without a fault.
    #[test]
    fn a_load_of_long_prompts_is_placed_and_given_back_within_the_fuel_its_calls_name() {
        const ARENA: u64 = 41_732 * 2 * MIB;

        let mut allocator = built_in(ARENA);
        let mut placed: Vec<runtime::Page> = Vec::new();
        for (step, owners) in [0..4u64, 4..8, 8..12, 12..16, 16..20]
            .into_iter()
            .enumerate()
        {
            let demands: Vec<runtime::Demand> = owners
                .map(|owner| qwen36_request(owner, 92))
                .collect::<Vec<_>>()
                .concat();
            let held = (step == 0).then(Vec::new);
            let answers = allocator
                .answer((step as u64 + 1, false), None, &demands, held, |_| None)
                .expect("the built-in allocator answers");

            let offsets = offsets(answers);
            assert!(offsets.iter().all(Option::is_some), "every page is placed");
            placed.extend(demands.iter().zip(&offsets).map(|(demand, offset)| {
                page(
                    offset.expect("placed"),
                    demand.bytes.div_ceil(demand.align) * demand.align,
                )
            }));
        }

        // 18 of the 20 requests end together.
        let ended = 18 * (60 + 92 * 10);
        let answers = allocator
            .freed(&placed[..ended])
            .expect("the built-in allocator is told");

        assert!(answers.is_empty(), "no new instance answers: {answers:?}");
    }

    /// A target's arena on one GPU of a TP4 deployment of Qwen3.6-35B-A3B grows after the epoch
    /// switch as the device's quota gives it room: a grant of 512 slabs (256 segments of 4 MiB)
    /// every few hundred milliseconds, from 1,538 slabs to 64,000 (134 GB), while requests
    /// decode. After each grant a step ends, at which the pool asks `migrate(&[])` for the moves
    /// the allocator wants on its own, and then a call places one request's 60 recurrent-state
    /// pages. The first call that places in the arena after a grant that takes it past a power of
    /// two of slabs rebuilds the built-in allocator's index of each page size over the whole
    /// arena, some millions of instructions at 32,768 slabs and more at 65,536, whatever the
    /// call's items; the `migrate(&[])` before it names no arena and indexes none, so the call
    /// that places is still given fuel for the arena's granules, and the built-in allocator
    /// answers every call. So does the allocator of a relaunched engine, whose first call indexes
    /// the whole grown arena.
    #[test]
    fn an_arena_that_grows_to_its_full_size_is_placed_in_after_every_grant() {
        const START: u64 = 1_538;
        const GRANT: u64 = 512;
        const FULL: u64 = 64_000;
        const SLAB: u64 = 2 * MIB;

        // Two running requests of two blocks: a page of each size the requests hold.
        let mut allocator = built_in(START * SLAB);
        let first = allocator
            .answer(
                (1, false),
                None,
                &qwen36_request(1, 2),
                Some(Vec::new()),
                |_| None,
            )
            .expect("the built-in allocator answers");
        assert!(offsets(first).iter().all(Option::is_some));

        let mut slabs = START;
        let mut question = 1;
        while slabs < FULL {
            slabs = (slabs + GRANT).min(FULL);
            allocator.resized(0, slabs * SLAB);

            // The step that ends after the grant: the pool asks for the moves the allocator
            // wants on its own, and the built-in allocator wants none.
            question += 1;
            let answers = allocator
                .answer((question, true), None, &[], None, |_| None)
                .expect("the built-in allocator answers");
            assert!(
                matches!(answers.as_slice(), [runtime::Request::Reply { moves, .. }] if moves.is_empty()),
                "no move, and no new instance, after the grant to {slabs} slabs: {answers:?}"
            );

            question += 1;
            let states = &qwen36_request(question, 0);
            let answers = allocator
                .answer((question, false), None, states, None, |_| None)
                .expect("the built-in allocator answers");
            let fell_back = answers
                .iter()
                .any(|answer| matches!(answer, runtime::Request::Instance));
            assert!(
                !fell_back,
                "the allocator faulted on the call after the grant to {slabs} slabs"
            );
            assert!(offsets(answers).iter().all(Option::is_some));
        }

        // A relaunched engine's allocator names the grown arena for the first time.
        let mut relaunched = built_in(FULL * SLAB);
        let answers = relaunched
            .answer(
                (1, false),
                None,
                &qwen36_request(1, 2),
                Some(Vec::new()),
                |_| None,
            )
            .expect("the relaunched engine's allocator answers");
        assert!(offsets(answers).iter().all(Option::is_some));
    }

    /// The pages of one request's recurrent state of Qwen3.8 Flash-Next on one rank of its
    /// tensor split of 4, as demands of `owner`: 36 gated delta layers' convolution windows (the
    /// last 3 inputs of 2,560 channels, BF16) and state matrices (12 value heads of 128 × 128
    /// F32), the PLE layer's window (9 inputs of 10,240, BF16), and the 12 attention layers'
    /// rings (4 index keys of 128, BF16; their 4 × 4 I32 coordinates, 256 bytes); and of
    /// `blocks` blocks of 64 positions of its 12 attention layers' pages, each a page of one key
    /// head and one value head of 256 in E4M3 and 16 index keys of 128 in BF16 (36,864 bytes).
    /// Each page is read at the largest power of two dividing its bytes, at most 2 MiB.
    fn flash_next_request(owner: u64, states: u64, blocks: u64) -> Vec<runtime::Demand> {
        let page = |bytes: u64| runtime::Demand {
            owner: OwnerId(owner),
            context: 0,
            position: 64,
            arena: 0,
            bytes,
            align: bytes.isolate_lowest_one().min(2 * MIB),
            optional: false,
            copy_of: None,
        };
        let state = (0..36)
            .flat_map(|_| [page(FLASH_NEXT_WINDOW), page(FLASH_NEXT_MATRIX)])
            .chain([page(FLASH_NEXT_PLE)])
            .chain((0..12).flat_map(|_| [page(4 * 128 * 2), page(256)]));
        let state: Vec<runtime::Demand> = state.collect();

        (0..states)
            .flat_map(|_| state.clone())
            .chain((0..blocks * 12).map(|_| page(FLASH_NEXT_KV)))
            .collect()
    }

    const FLASH_NEXT_WINDOW: u64 = 3 * 2_560 * 2;
    const FLASH_NEXT_MATRIX: u64 = 12 * 128 * 128 * 4;
    const FLASH_NEXT_PLE: u64 = 9 * 10_240 * 2;
    const FLASH_NEXT_KV: u64 = 64 * 256 + 64 * 256 + 16 * 128 * 2;

    /// One GPU's 78.7 GB arena (37,520 slabs) of Qwen3.8 Flash-Next at TP4 with an E4M3 cache,
    /// held but for 26 slabs that lie apart, as a full arena is while the cache gives single
    /// slabs back between runs: no window of three free slabs, the span of a run of state
    /// matrices (768 KiB, 8 to three slabs) and of PLE windows. A step then asks for 20
    /// recurrent states (1,940 demands), and one for 45 states and 7 blocks of attention pages
    /// (4,449 demands), counts within what a step of 64 running requests names (each request up
    /// to 4 states of 97 pages and 12 pages a block). Every page of a three-slab size finds no
    /// room, which the built-in allocator learns by one walk of its free slabs for the call, not
    /// one for each such page, so both calls are answered within the fuel their demands are
    /// given: the pages of one-slab sizes in the free slabs, the others unplaced for the pool to
    /// make room for.
    #[test]
    fn pages_of_a_size_that_finds_no_room_in_a_full_arena_are_answered_within_their_fuel() {
        const SLABS: u64 = 37_520;
        const SLAB: u64 = 2 * MIB;
        const FREE: u64 = 26;

        // Runs of eight state matrices over three slabs, with one free slab after every
        // 481st run, and the last slab of the arena.
        let mut held = Vec::new();
        let (mut slab, mut runs, mut free) = (0, 0, 0);
        while slab + 3 <= SLABS {
            if free < FREE && runs > 0 && runs % 481 == 0 {
                slab += 1;
                free += 1;
            }
            held.extend(
                (0..8).map(|k| page(slab * SLAB + k * FLASH_NEXT_MATRIX, FLASH_NEXT_MATRIX)),
            );
            slab += 3;
            runs += 1;
        }
        assert_eq!(
            (free, SLABS - slab),
            (FREE - 1, 1),
            "26 slabs lie apart, the last at the end"
        );

        // The first question states the pages held and places a block of attention pages,
        // which indexes the arena: the later calls are given fuel for their demands alone.
        let mut allocator = built_in(SLABS * SLAB);
        let answers = allocator
            .answer(
                (1, false),
                None,
                &flash_next_request(1, 0, 1),
                Some(held),
                |_| None,
            )
            .expect("the built-in allocator answers");
        assert!(offsets(answers).iter().all(Option::is_some));

        for (question, demands) in [
            (2, flash_next_request(2, 20, 0)),
            (3, flash_next_request(3, 45, 7)),
        ] {
            let answers = allocator
                .answer((question, false), None, &demands, None, |_| None)
                .expect("the built-in allocator answers");

            let offsets = offsets(answers);
            assert_eq!(offsets.len(), demands.len(), "{} demands", demands.len());
            for (demand, offset) in demands.iter().zip(&offsets) {
                let three_slabs =
                    demand.bytes == FLASH_NEXT_MATRIX || demand.bytes == FLASH_NEXT_PLE;
                assert!(
                    offset.is_none() == three_slabs,
                    "a page of {} bytes is placed exactly when its run fits a free slab: {offset:?}",
                    demand.bytes
                );
            }
        }
    }

    /// A shortage over one GPU's arena of four slabs, each holding one page of 1 MiB beside a
    /// vacant slot: a page of 2 MiB finds no free slab, and the pool asks the built-in allocator
    /// for the moves that make one, which name a destination in a vacant slot. Returns the
    /// allocator and the one move it named.
    fn shortage_with_one_move() -> (Allocator, (runtime::Page, runtime::Location)) {
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(4 * SLAB);
        let held: Vec<runtime::Page> = (0..4).map(|slab| page(slab * SLAB, MIB)).collect();
        let first = allocator
            .answer((1, false), None, &[demand(SLAB)], Some(held), |_| None)
            .expect("the built-in allocator answers");
        assert_eq!(
            offsets(first),
            [None],
            "no slab is free for a page of 2 MiB"
        );

        let answers = allocator
            .answer((2, true), None, &[demand(SLAB)], None, |_| None)
            .expect("the built-in allocator answers");
        let moves = match answers.as_slice() {
            [runtime::Request::Reply { offsets, moves, .. }] if offsets.is_empty() => moves.clone(),
            other => panic!("one answer of moves, and no new instance: {other:?}"),
        };
        assert_eq!(moves.len(), 1, "one page leaves its slab: {moves:?}");

        (allocator, moves[0])
    }

    /// The pool refuses the move a shortage's migration names (its source is no live page, or
    /// its block may not move), and so never holds the destination nor states it free. When the
    /// pool asks its next question, the four vacant slots of 1 MiB are all free in its ledger,
    /// and the allocator places a page in each of them.
    #[test]
    fn a_move_the_pool_did_not_start_leaves_its_destination_free() {
        let (mut allocator, _) = shortage_with_one_move();

        let pages: Vec<runtime::Demand> = (0..4).map(|_| demand(MIB)).collect();
        let answers = allocator
            .answer((3, false), None, &pages, None, |_| None)
            .expect("the built-in allocator answers");

        let placed = offsets(answers);
        assert!(
            placed.iter().all(Option::is_some),
            "every vacant slot takes a page: {placed:?}"
        );
    }

    /// The pool starts the move a shortage's migration names: its destination holds the page from
    /// then on, and the slab its source leaves takes no page while the move is in flight, so of
    /// the four vacant slots of 1 MiB two remain, and the next question's last two pages find no
    /// room.
    #[test]
    fn a_move_the_pool_started_keeps_its_destination_held() {
        let (mut allocator, (page, to)) = shortage_with_one_move();
        allocator.moving(&page, &to);

        let pages: Vec<runtime::Demand> = (0..4).map(|_| demand(MIB)).collect();
        let answers = allocator
            .answer((3, false), None, &pages, None, |_| None)
            .expect("the built-in allocator answers");

        let placed = offsets(answers);
        assert_eq!(
            placed.iter().filter(|offset| offset.is_some()).count(),
            2,
            "neither the started move's destination nor its emptying slab takes a page: {placed:?}"
        );
        let runtime::Location::Page(to) = to else {
            panic!("the move goes to a place: {to:?}");
        };
        assert!(
            !placed.contains(&Some(to.offset)),
            "no page lands on the destination: {placed:?}"
        );
    }

    /// The moves `answers` give, which hold one answer and nothing else.
    fn moves(answers: Vec<runtime::Request>) -> Vec<(runtime::Page, runtime::Location)> {
        match answers.as_slice() {
            [runtime::Request::Reply { offsets, moves, .. }] if offsets.is_empty() => moves.clone(),
            other => panic!("one answer of moves, and no new instance: {other:?}"),
        }
    }

    /// One GPU's arena of four slabs, each holding a page of 1 MiB at its start beside a vacant
    /// slot, which a page of 2 MiB finds no free slab among: the pool states the pages held with
    /// the first question, and the allocator places the 2 MiB page nowhere. Returns the host and
    /// the four pages.
    fn four_half_slabs() -> (Allocator, Vec<runtime::Page>) {
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(4 * SLAB);
        let held: Vec<runtime::Page> = (0..4).map(|slab| page(slab * SLAB, MIB)).collect();
        let first = allocator
            .answer(
                (1, false),
                None,
                &[demand(SLAB)],
                Some(held.clone()),
                |_| None,
            )
            .expect("the built-in allocator answers");
        assert_eq!(offsets(first), [None]);

        (allocator, held)
    }

    /// The pool fixes every page of the four slabs: the migration it then asks to make room for
    /// the 2 MiB page moves none of them, where it would move one unfixed. After the pool states
    /// places that changed (another queue pair placed a second page in the first slab while it
    /// held the lease), a new instance answers, which is told the same pages fixed, and moves
    /// none of them either. Released, the page of the second slab moves again.
    #[test]
    fn fixed_places_reach_the_allocator_and_every_instance_after_it() {
        const SLAB: u64 = 2 * MIB;

        let (mut allocator, held) = four_half_slabs();
        let told = allocator.fixed(&held, true).expect("the allocator is told");
        assert!(told.is_empty(), "no new instance: {told:?}");

        let asked = allocator
            .answer((2, true), None, &[demand(SLAB)], None, |_| None)
            .expect("the built-in allocator answers");
        assert_eq!(moves(asked), [], "no fixed page moves");

        let mut stated = held.clone();
        stated.push(page(MIB, MIB));
        let asked = allocator
            .answer((3, true), None, &[demand(SLAB)], Some(stated), |_| None)
            .expect("the new instance answers");
        assert_eq!(moves(asked), [], "the new instance moves no fixed page");

        allocator
            .fixed(&held[1..2], false)
            .expect("the allocator is told");
        let asked = allocator
            .answer((4, true), None, &[demand(SLAB)], None, |_| None)
            .expect("the built-in allocator answers");
        let moved: Vec<runtime::Page> = moves(asked).into_iter().map(|(page, _)| page).collect();
        assert_eq!(moved, held[1..2], "the released page moves");
    }

    /// A fixed page the pool frees is fixed no longer: when the pool later states a page of the
    /// same bytes at the same place (another queue pair placed it while it held the lease), the
    /// new instance that answers may move it, while the pages still fixed stay where they are.
    #[test]
    fn a_fixed_place_freed_holds_a_movable_page_when_placed_again() {
        const SLAB: u64 = 2 * MIB;

        let (mut allocator, held) = four_half_slabs();
        allocator.fixed(&held, true).expect("the allocator is told");
        let told = allocator.freed(&held[1..2]).expect("the allocator is told");
        assert!(told.is_empty(), "no new instance: {told:?}");

        // The statement differs from what the host knew, so a new instance answers.
        let asked = allocator
            .answer((2, true), None, &[demand(SLAB)], Some(held.clone()), |_| {
                None
            })
            .expect("the new instance answers");
        let moved: Vec<runtime::Page> = moves(asked).into_iter().map(|(page, _)| page).collect();
        assert_eq!(moved, held[1..2], "only the page placed again moves");
    }

    /// An empty periodic `migrate(&[])` on the built-in `slab` allocator returns no moves without
    /// entering WebAssembly while still applying any `held` snapshot from the pool so subsequent
    /// allocations never overlap pages another queue pair placed.
    #[test]
    fn built_in_empty_migrate_skips_wasm_and_preserves_held_snapshots() {
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(4 * SLAB);
        assert!(allocator.uses_builtin());

        // Empty migrate before any call skips Wasmtime (`called` remains false) and returns [].
        let answers = allocator
            .answer((1, true), None, &[], None, |_| None)
            .expect("empty migrate answers");
        assert_eq!(
            answers,
            vec![runtime::Request::Reply {
                question: 1,
                offsets: Vec::new(),
                moves: Vec::new(),
            }]
        );
        assert!(!allocator.instances[0].called);

        // Place a page via Wasmtime (`called` becomes true), then receive a new `held` snapshot
        // on an empty migrate (e.g. shared arena lease handover): the instance resets and the
        // next allocation avoids the newly stated page.
        let first = allocator
            .answer((2, false), None, &[demand(64 * 1024)], None, |_| None)
            .expect("first allocation");
        assert_eq!(offsets(first), vec![Some(0)]);
        assert!(allocator.instances[0].called);

        let stated = vec![page(0, 64 * 1024), page(64 * 1024, 64 * 1024)];
        let answers = allocator
            .answer((3, true), None, &[], Some(stated), |_| None)
            .expect("empty migrate with held snapshot");
        assert_eq!(
            answers,
            vec![runtime::Request::Reply {
                question: 3,
                offsets: Vec::new(),
                moves: Vec::new(),
            }]
        );
        assert!(!allocator.instances[0].called);

        let next = allocator
            .answer((4, false), None, &[demand(64 * 1024)], None, |_| None)
            .expect("allocation after lease handover");
        assert_eq!(offsets(next), vec![Some(128 * 1024)]);
    }

    /// The host of a deployment's allocator over one device arena of `bytes`, written in
    /// WebAssembly text against the module boundary: its `room` counts one page now and one after
    /// moves for a question of one size, and every other method traps, which ends the instance.
    fn trapping_deployment(bytes: u64) -> Allocator {
        let room = hlse::abi::pack(48, 4);
        let text = format!(
            r#"(module
                (@custom "{section}" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "{INTERFACE}")
                (data (i32.const 16) "{KEY}")
                ;; `Ok` of one `Fit {{ now: 1, after_moves: 1 }}`.
                (data (i32.const 48) "\00\01\01\01")
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param $dispatch i32) (param $entry i32) (param $method i32)
                    (param $input i32) (param $len i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {room_method}))
                        (then (return (i64.const {room}))))
                    unreachable)
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register (i32.const 0) (i32.const {interface_len})
                        (i32.const 16) (i32.const {key_len}) (i32.const 1) (i32.const 0)))
                    i32.const 0))"#,
            section = hlse::abi::IDENTITY_SECTION,
            identity = hlse::abi::IDENTITY,
            room_method = hlse::abi::allocator::ROOM,
            interface_len = INTERFACE.len(),
            key_len = KEY.len(),
        );
        let module = Module::new(&wat::parse_str(text).expect("the module parses"))
            .expect("the module compiles");
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes,
            pages: Vec::new(),
        };

        Allocator::new(
            (builtins.clone(), Some(module)),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            vec![arena],
            Vec::new(),
        )
        .expect("the deployment's allocator instantiates")
    }

    /// A shortage's vacancy is asked of the built-in allocator alone. A deployment's allocator
    /// is never asked, so one whose `vacancy` would trap (and so end its instance) keeps serving:
    /// it answers the next `room` itself, with no new instance for the pool. The built-in
    /// allocator states the vacancy of a size in an arena it placed in.
    #[test]
    fn vacancy_is_asked_of_the_built_in_allocator_alone() {
        const PAGE: u64 = 2 * MIB;
        let sizes = [(0, PAGE, PAGE)];
        let question = Room {
            arena: 0,
            bytes: PAGE,
            align: PAGE,
            enough: 1,
        };

        let mut deployed = trapping_deployment(4 * PAGE);
        assert!(!deployed.uses_builtin());
        assert_eq!(deployed.vacancy(&sizes), None);
        let (fits, answers) = deployed
            .room(std::slice::from_ref(&question))
            .expect("the deployment's allocator answers");
        assert_eq!(
            fits,
            Some(vec![Fit {
                now: 1,
                after_moves: 1
            }])
        );
        assert!(answers.is_empty(), "no new instance answers: {answers:?}");
        assert!(
            !deployed.uses_builtin(),
            "the deployment's allocator still serves"
        );

        let mut built_in = built_in(4 * PAGE);
        let placed = built_in
            .answer((1, false), None, &[demand(PAGE)], None, |_| None)
            .expect("the built-in allocator answers");
        assert_eq!(offsets(placed), [Some(0)]);
        let vacancy = built_in
            .vacancy(&sizes)
            .expect("the built-in allocator states its vacancy");
        assert_eq!(vacancy.len(), 1);
        assert!(
            vacancy[0].cells > 0,
            "three of the arena's four pages are free: {vacancy:?}"
        );
    }

    /// Taking over a shared arena through the built-in WASM allocator preserves vacant slots of
    /// pages whose bytes are not divisible by their alignment (Qwen3.6's 16,097,280-byte gated
    /// delta state page aligned to 512 KiB, 4 slots of 16,252,928 bytes per 62 MiB cell).
    #[test]
    fn takeover_preserves_vacant_slots_of_aligned_wide_pages() {
        const KV: u64 = 655_360;
        const KV_ALIGN: u64 = 128 << 10;
        const STATE: u64 = 16_097_280;
        const STATE_ALIGN: u64 = 512 << 10;
        const SLOT: u64 = 16_252_928;
        const CELL: u64 = 31 * 2 * MIB;

        let layout = runtime::Open {
            oldest: 16,
            newest: Some(17),
            epoch: 1,
            trial: false,
            regions: vec![runtime::Region {
                name: "device-0".to_owned(),
                tier: runtime::Medium::Device,
                space: "device".to_owned(),
                unit_bytes: 2 * MIB,
                part_bytes: 2 * MIB,
                reserved: 0,
                units: 31,
                limit: 31,
                segments: Vec::new(),
                memory: "gpu-0".to_owned(),
            }],
            classes: vec![
                runtime::Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(runtime::Context::Appended { positions: 64 }),
                    pages: vec![(KV, KV_ALIGN)],
                },
                runtime::Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(runtime::Context::Overwritten),
                    pages: vec![(STATE, STATE_ALIGN)],
                },
            ],
            trajectory: 2,
            groups: vec![runtime::Group {
                id: runtime::GroupId(0),
                memory: "gpu-0".to_owned(),
                slots: 1,
                regions: vec![vec![0], vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![runtime::GroupId(0)]],
        };
        let opened = runtime::Opened {
            session: 1,
            regions: vec![(0, 31)],
            segments: vec![Vec::new()],
            limits: vec![31],
            registers: Vec::new(),
            version: Some(17),
            transports: Vec::new(),
        };
        let declared = arenas(&layout, &opened);
        assert_eq!(declared.len(), 1);
        assert_eq!(declared[0].bytes, CELL);
        assert_eq!(
            declared[0].pages,
            vec![(KV, KV_ALIGN), (STATE, STATE_ALIGN)]
        );

        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let mut allocator = Allocator::new(
            (builtins.clone(), None),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            declared,
            Vec::new(),
        )
        .expect("the built-in allocator instantiates");

        // Predecessor held two wide pages at slots 0 and 1 (aligned to 512 KiB).
        let held = vec![page(0, STATE), page(SLOT, STATE)];
        let wide_demand = runtime::Demand {
            owner: OwnerId(1),
            context: 1,
            position: 64,
            arena: 0,
            bytes: STATE,
            align: STATE_ALIGN,
            optional: false,
            copy_of: None,
        };

        let answers = allocator
            .answer((1, false), None, &[wide_demand], Some(held), |_| None)
            .expect("the built-in allocator answers");
        assert_eq!(offsets(answers), vec![Some(2 * SLOT)]);

        let vacancy = allocator
            .vacancy(&[(0, STATE, STATE_ALIGN)])
            .expect("the built-in allocator states its vacancy");
        assert_eq!(
            vacancy,
            vec![Vacancy {
                cells: 0,
                closing: 0,
                span: 1,
                slots: 1,
            }]
        );

        let (fits, _) = allocator
            .room(&[Room {
                arena: 0,
                bytes: STATE,
                align: STATE_ALIGN,
                enough: 4,
            }])
            .expect("the built-in allocator answers room");
        assert_eq!(
            fits,
            Some(vec![Fit {
                now: 1,
                after_moves: 1,
            }])
        );

        let fourth = allocator
            .answer((2, false), None, &[wide_demand], None, |_| None)
            .expect("the built-in allocator places the fourth slot");
        assert_eq!(offsets(fourth), vec![Some(3 * SLOT)]);
    }

    /// Dual-arena `Allocator::new_partitioned` isolates shared (`ro`) and mutable (`rw`) ledger
    /// instances: a `held` snapshot arriving on `ro` resets only the `ro` instance without wiping
    /// `rw`'s live allocations, and cross-ledger `moving` carries owner attribution from `rw` into
    /// `ro`.
    #[test]
    fn partitioned_allocator_isolates_ledgers_and_tracks_cross_ledger_publish_owners() {
        const PAGE: u64 = 2 * MIB;
        const RO: u32 = 1;
        const RW: u32 = 2;

        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let ro_arena = Arena {
            index: RO,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: vec![(PAGE, PAGE)],
        };
        let rw_arena = Arena {
            index: RW,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: vec![(PAGE, PAGE)],
        };
        let mut allocator = Allocator::new_partitioned(
            (builtins.clone(), None),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            vec![vec![ro_arena], vec![rw_arena]],
            Vec::new(),
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
        .expect("partitioned allocator instantiates");

        let mut rw_demand = demand(PAGE);
        rw_demand.arena = RW;
        rw_demand.owner = OwnerId(42);
        let placed = allocator
            .answer((1, false), Some(RW), &[rw_demand], Some(Vec::new()), |_| {
                None
            })
            .expect("rw allocation answers");
        assert_eq!(offsets(placed), vec![Some(0)]);
        assert_eq!(allocator.usage(RW), (PAGE, 4 * PAGE));
        assert_eq!(allocator.usage(RO), (0, 4 * PAGE));

        // Receiving a `held` snapshot on `RO` (shared lease handover) must NOT wipe `RW` held state.
        let ro_held = vec![runtime::Page {
            arena: RO,
            offset: 0,
            bytes: PAGE,
        }];
        let _ = allocator
            .answer((2, true), Some(RO), &[], Some(ro_held), |_| None)
            .expect("ro migrate answers");
        assert_eq!(allocator.usage(RW), (PAGE, 4 * PAGE));
        assert_eq!(allocator.usage(RO), (PAGE, 4 * PAGE));

        // Cross-ledger publish move from `RW@0` to `RO@PAGE` preserves `OwnerId(42)` in `RO`.
        let src = runtime::Page {
            arena: RW,
            offset: 0,
            bytes: PAGE,
        };
        let dst = runtime::Page {
            arena: RO,
            offset: PAGE,
            bytes: PAGE,
        };
        allocator.moving(&src, &runtime::Location::Page(dst));
        assert_eq!(allocator.usage(RO), (2 * PAGE, 4 * PAGE));
        assert_eq!(
            allocator.running_owner_reach(RO, |owner| *owner == OwnerId(42)),
            2 * PAGE
        );

        // Next `RW` allocation must not collide with `RW@0`.
        let second_rw = allocator
            .answer((3, false), Some(RW), &[rw_demand], None, |_| None)
            .expect("second rw allocation answers");
        assert_eq!(offsets(second_rw), vec![Some(PAGE)]);
    }

    /// Regression test for `#746` Stage 5: when a shared KV arena's `BufferPool` extent exceeds
    /// this engine's rank-mapped ceiling (`set_mapped_limit`), `usage` and `allocate` stay within
    /// `mapped_limit`, `has_tail_past_bound` / `tail_pages_past_bound` ignore unmapped tail pages,
    /// and any `migrate` answer referencing a source past `mapped_limit` is stripped before reaching
    /// workers while returning its unstarted destination cleanly to the WASM allocator.
    #[test]
    fn mapped_limit_clamps_quota_and_filters_unmapped_moves() {
        const PAGE: u64 = 2 * MIB;
        const RO: u32 = 1;

        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let ro_arena = Arena {
            index: RO,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: vec![(PAGE, PAGE)],
        };
        let mut allocator = Allocator::new(
            (builtins.clone(), None),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            vec![ro_arena],
            Vec::new(),
        )
        .expect("allocator instantiates");

        // Ranks mapped only 2 pages (`[0..2*PAGE)`), while `BufferPool` still holds 4 pages
        // (`[0..4*PAGE)`) with a predecessor's page at offset `3 * PAGE`.
        allocator.set_mapped_limit(RO, 2 * PAGE);
        allocator.bound(RO, Some(2 * PAGE));
        assert_eq!(allocator.usage(RO), (0, 2 * PAGE));
        assert_eq!(allocator.bytes(RO), 4 * PAGE);

        let held = vec![runtime::Page {
            arena: RO,
            offset: 3 * PAGE,
            bytes: PAGE,
        }];

        // A demand that can fit inside `[0..2*PAGE)` places strictly below `2 * PAGE`.
        let mut ro_demand = demand(PAGE);
        ro_demand.arena = RO;
        let first = allocator
            .answer((1, false), Some(RO), &[ro_demand], Some(held), |_| None)
            .expect("allocate within mapped_limit succeeds");
        assert_eq!(offsets(first), vec![Some(0)]);

        // Unmapped tail page at `3 * PAGE` is excluded from `tail_pages_past_bound` and
        // `has_tail_past_bound`, so periodic `migrate(&[])` does not spin trying to evacuate it.
        assert!(allocator.tail_pages_past_bound(RO, 2 * PAGE).is_empty());

        // Even if `bound` is lowered below `mapped_limit` (`PAGE`) with a movable mapped page at
        // `PAGE` alongside the unmapped tail page at `3 * PAGE`, `migrate` keeps ONLY the mapped
        // move (`PAGE -> 0` or similar within `[0..2*PAGE)`) and never emits any move touching
        // `>= 2 * PAGE`.
        let second = allocator
            .answer((2, false), Some(RO), &[ro_demand], None, |_| None)
            .expect("second allocate fills mapped_limit");
        assert_eq!(offsets(second), vec![Some(PAGE)]);

        // Third allocation cannot spill past `mapped_limit` (`2 * PAGE`), returning `None`.
        let third = allocator
            .answer((3, false), Some(RO), &[ro_demand], None, |_| None)
            .expect("third allocate respects mapped_limit");
        assert_eq!(offsets(third), vec![None]);

        // Free slot 0 and lower bound to `PAGE`: `tail_pages_past_bound` sees ONLY the mapped
        // page at `PAGE` (count = 1), NOT the unmapped page at `3 * PAGE`.
        let _ = allocator
            .freed(&[runtime::Page {
                arena: RO,
                offset: 0,
                bytes: PAGE,
            }])
            .expect("freed succeeds");
        allocator.bound(RO, Some(PAGE));
        assert_eq!(
            allocator.tail_pages_past_bound(RO, PAGE),
            BTreeMap::from([(PAGE, 1)])
        );

        let migrated = allocator
            .answer((4, true), Some(RO), &[], None, |_| None)
            .expect("migrate succeeds");
        let proposed = moves(migrated);
        assert!(
            proposed.iter().all(|(src, to)| {
                let src_ok = src.offset.saturating_add(src.bytes) <= 2 * PAGE;
                let dst_ok = match to {
                    runtime::Location::Page(dst) => {
                        dst.offset.saturating_add(src.bytes) <= 2 * PAGE
                    }
                    _ => true,
                };
                src_ok && dst_ok
            }),
            "every emitted move must stay within mapped_limit (2*PAGE), got {proposed:?}"
        );
    }

    #[test]
    fn indexed_reach_past_and_tail_queries_track_mixed_sizes_and_moves() {
        const SMALL: u64 = 2 * MIB;
        const LARGE: u64 = 4 * MIB;
        const ARENA: u32 = 0;

        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let arena = Arena {
            index: ARENA,
            medium: Medium::Device,
            bytes: 32 * MIB,
            pages: vec![(SMALL, SMALL), (LARGE, LARGE)],
        };
        let mut allocator = Allocator::new(
            (builtins.clone(), None),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            vec![arena],
            Vec::new(),
        )
        .expect("allocator instantiates");

        // Seed 3 pages: small at 0..2M, large at 4M..8M, small at 10M..12M.
        let p0 = runtime::Page {
            arena: ARENA,
            offset: 0,
            bytes: SMALL,
        };
        let p1 = runtime::Page {
            arena: ARENA,
            offset: 4 * MIB,
            bytes: LARGE,
        };
        let p2 = runtime::Page {
            arena: ARENA,
            offset: 10 * MIB,
            bytes: SMALL,
        };
        let _ = allocator
            .answer((1, false), Some(ARENA), &[], Some(vec![p0, p1, p2]), |_| {
                None
            })
            .expect("seed held pages");

        assert_eq!(allocator.reach(ARENA), (12 * MIB, LARGE));
        assert_eq!(
            allocator.past(ARENA, 6 * MIB),
            (2, BTreeSet::new()),
            "p1 overlaps 6M (4M..8M) and p2 starts at 10M"
        );
        assert_eq!(
            allocator.tail_pages_past_bound(ARENA, 6 * MIB),
            BTreeMap::from([(SMALL, 1), (LARGE, 1)])
        );

        // Move p1 (`4M..8M`) to `16M..20M`: highest reach becomes `20M`, largest page stays `LARGE`.
        allocator.moving(
            &p1,
            &runtime::Location::Page(runtime::Page {
                arena: ARENA,
                offset: 16 * MIB,
                bytes: LARGE,
            }),
        );
        assert_eq!(allocator.reach(ARENA), (20 * MIB, LARGE));

        // Free original `p1` (`4M..8M`) and moved `p1` (`16M..20M`): largest page drops to `SMALL`,
        // reach drops back to `12M`.
        let p1_moved = runtime::Page {
            arena: ARENA,
            offset: 16 * MIB,
            bytes: LARGE,
        };
        let _ = allocator.freed(&[p1, p1_moved]).expect("free large pages");
        assert_eq!(allocator.reach(ARENA), (12 * MIB, SMALL));
        assert_eq!(
            allocator.tail_pages_past_bound(ARENA, 6 * MIB),
            BTreeMap::from([(SMALL, 1)])
        );

        // Free remaining pages: reach and max page both drop to 0.
        let _ = allocator.freed(&[p0, p2]).expect("free remaining pages");
        assert_eq!(allocator.reach(ARENA), (0, 0));
        assert!(allocator.tail_pages_past_bound(ARENA, 0).is_empty());
    }

    #[test]
    fn owner_ends_and_capped_tail_index_stay_exact_across_alloc_move_free_and_snapshot() {
        const SMALL: u64 = 2 * MIB;
        const LARGE: u64 = 4 * MIB;
        const RW: u32 = 0;
        const RO: u32 = 1;

        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let arenas = vec![
            Arena {
                index: RW,
                medium: Medium::Device,
                bytes: 32 * MIB,
                pages: vec![(SMALL, SMALL), (LARGE, LARGE)],
            },
            Arena {
                index: RO,
                medium: Medium::Device,
                bytes: 64 * MIB,
                pages: vec![(SMALL, SMALL), (LARGE, LARGE)],
            },
        ];
        let mut allocator = Allocator::new(
            (builtins.clone(), None),
            Records::default(),
            proto::config::DEFAULT_SCHEDULE_FUEL.get(),
            arenas,
            Vec::new(),
        )
        .expect("allocator instantiates");

        let running_owner = OwnerId(10);
        let finished_owner = OwnerId(20);
        let idle_owner = OwnerId(30);

        // Allocate 1 SMALL page for `running_owner` in RW and 5 SMALL pages + 1 LARGE page in RO
        // (4 SMALL for `finished_owner`, 1 SMALL for `running_owner`, 1 LARGE for `finished_owner`).
        let demands = vec![
            runtime::Demand {
                owner: running_owner,
                context: 0,
                position: 0,
                arena: RW,
                bytes: SMALL,
                align: SMALL,
                optional: false,
                copy_of: None,
            },
            runtime::Demand {
                owner: finished_owner,
                context: 0,
                position: 0,
                arena: RO,
                bytes: SMALL,
                align: SMALL,
                optional: false,
                copy_of: None,
            },
            runtime::Demand {
                owner: finished_owner,
                context: 0,
                position: 1,
                arena: RO,
                bytes: SMALL,
                align: SMALL,
                optional: false,
                copy_of: None,
            },
            runtime::Demand {
                owner: finished_owner,
                context: 0,
                position: 2,
                arena: RO,
                bytes: SMALL,
                align: SMALL,
                optional: false,
                copy_of: None,
            },
            runtime::Demand {
                owner: running_owner,
                context: 0,
                position: 3,
                arena: RO,
                bytes: SMALL,
                align: SMALL,
                optional: false,
                copy_of: None,
            },
            runtime::Demand {
                owner: finished_owner,
                context: 1,
                position: 0,
                arena: RO,
                bytes: LARGE,
                align: LARGE,
                optional: false,
                copy_of: None,
            },
        ];
        let replies = allocator
            .answer((1, false), Some(RO), &demands, None, |_| None)
            .expect("allocate initial pages");
        let offsets = replies
            .iter()
            .find_map(|r| match r {
                runtime::Request::Reply { offsets, .. } => Some(offsets.clone()),
                _ => None,
            })
            .expect("reply offsets");
        let ro_pages: Vec<runtime::Page> = demands
            .iter()
            .zip(&offsets)
            .filter(|(d, _)| d.arena == RO)
            .map(|(d, o)| runtime::Page {
                arena: d.arena,
                offset: o.expect("placed"),
                bytes: d.bytes,
            })
            .collect();
        let rw_page = runtime::Page {
            arena: RW,
            offset: offsets[0].expect("rw placed"),
            bytes: SMALL,
        };
        let running_ro_page = ro_pages[3];

        // Exact parity between O(|running|) `owner_ends` queries and full-scan reference queries.
        let running = [running_owner, idle_owner];
        let running_set: BTreeSet<OwnerId> = running.iter().copied().collect();
        let bound = SMALL;
        assert_eq!(
            allocator.running_owner_reach_in(RO, &running),
            allocator.running_owner_reach(RO, |o| running_set.contains(o))
        );
        let (_, past_owners) = allocator.past(RO, bound);
        let expected_any = past_owners.iter().any(|o| running_set.contains(o));
        assert_eq!(allocator.any_owner_past(RO, bound, &running), expected_any);
        let expected_running_past: BTreeSet<OwnerId> = past_owners
            .iter()
            .copied()
            .filter(|o| running_set.contains(o))
            .collect();
        let actual_running_past: BTreeSet<OwnerId> = allocator
            .owners_past(RO, bound, &running)
            .into_iter()
            .collect();
        assert_eq!(actual_running_past, expected_running_past);
        assert!(allocator.has_past_unowned(RO, bound, |o| running_set.contains(o)));
        let full_tail = allocator.tail_pages_past_bound(RO, bound);
        let small_tail = full_tail.get(&SMALL).copied().unwrap_or(0);
        assert!(small_tail >= 3, "expected >= 3 SMALL tail pages past bound");

        // Capped tail query breaks at `cap = 2` for SMALL, returns 0 for an absent size (8 MiB),
        // and skips fixed pages.
        let _ = allocator
            .fixed(&[running_ro_page], true)
            .expect("fix one SMALL page");
        let caps = BTreeMap::from([(SMALL, 2), (LARGE, 4), (8 * MIB, 4)]);
        let capped = allocator.tail_pages_past_bound_capped(RO, bound, &caps);
        let uncapped = allocator.tail_pages_past_bound(RO, bound);
        assert_eq!(
            capped.get(&SMALL).copied(),
            Some(uncapped.get(&SMALL).copied().unwrap_or(0).min(2))
        );
        assert_eq!(
            capped.get(&LARGE).copied(),
            uncapped.get(&LARGE).copied().map(|n| n.min(4))
        );
        assert!(!capped.contains_key(&(8 * MIB)));

        // Cross-arena publish move (`RW -> RO` at high offset `40 MiB`) carries `running_owner`
        // into RO's `owner_ends`.
        let published_dst = runtime::Page {
            arena: RO,
            offset: 40 * MIB,
            bytes: SMALL,
        };
        allocator.moving(&rw_page, &runtime::Location::Page(published_dst));
        assert_eq!(
            allocator.running_owner_reach_in(RO, &running),
            40 * MIB + SMALL
        );
        assert!(allocator.any_owner_past(RO, 40 * MIB, &running));
        assert_eq!(allocator.past_unowned_in(RO, 40 * MIB, &running), 0);

        // Freeing the moved page drops `running_owner` back out of `40 MiB`.
        let _ = allocator.freed(&[published_dst]).expect("free moved page");
        assert!(!allocator.any_owner_past(RO, 40 * MIB, &running));

        // Snapshot replacement dropping `running_ro_page` prunes `owner_ends` in lockstep.
        let kept_only: Vec<runtime::Page> = ro_pages
            .iter()
            .copied()
            .filter(|p| p.offset != running_ro_page.offset)
            .collect();
        let _ = allocator
            .answer((2, false), Some(RO), &[], Some(kept_only), |_| None)
            .expect("snapshot replace");
        assert_eq!(allocator.running_owner_reach_in(RO, &running), 0);
        assert!(!allocator.any_owner_past(RO, 0, &running));
    }

    /// An uncalled allocator skips WebAssembly on `fixed()` and `freed()` while updating host
    /// tables and lazily syncing surviving fixed pages on its first real call; a called built-in
    /// allocator resets cleanly to uncalled when a bulk `freed()` empties the ledger (or clears
    /// well over twice what remains), preserving exact placement and fixity on subsequent calls.
    #[test]
    fn uncalled_freed_and_fixed_skip_wasm_and_bulk_free_resets_builtin_cleanly() {
        const SLAB: u64 = 2 * MIB;

        // Part 1: uncalled instance receiving `fixed` + `freed` never enters WebAssembly, yet
        // respects the surviving fixed pages on its first real `migrate`.
        let mut allocator = built_in(4 * SLAB);
        let stated = vec![
            page(0, MIB),
            page(SLAB, MIB),
            page(2 * SLAB, MIB),
            page(3 * SLAB, MIB),
        ];
        // Empty migrate applies `stated` snapshot without entering WebAssembly (`called == false`).
        let _ = allocator
            .answer((1, true), None, &[], Some(stated.clone()), |_| None)
            .expect("snapshot on empty migrate");
        assert!(!allocator.instances[0].called);

        // `fixed` and `freed` while uncalled must not instantiate arena mirrors.
        let fixed_ans = allocator
            .fixed(&stated, true)
            .expect("fixed while uncalled");
        assert!(fixed_ans.is_empty());
        assert!(!allocator.instances[0].called);

        let freed_ans = allocator
            .freed(&stated[1..2])
            .expect("freed while uncalled");
        assert!(freed_ans.is_empty());
        assert!(!allocator.instances[0].called);

        // First real `migrate` syncs surviving fixed pages (`0, 2, 3`) and moves none of them.
        let asked = allocator
            .answer((2, true), None, &[demand(SLAB)], None, |_| None)
            .expect("migrate after uncalled fixed/freed");
        assert!(allocator.instances[0].called);
        assert_eq!(moves(asked), [], "surviving fixed pages must not move");

        // Part 2: emptying the ledger via `freed()` resets the called built-in instance back to
        // uncalled (`called == false`), and subsequent allocation re-adopts cleanly.
        let remaining = vec![stated[0], stated[2], stated[3]];
        let emptied = allocator.freed(&remaining).expect("freed emptying ledger");
        assert!(emptied.is_empty());
        assert!(
            !allocator.instances[0].called,
            "emptying built-in ledger must reset called instance cleanly"
        );
        assert_eq!(allocator.usage(0).0, 0);

        let fresh = allocator
            .answer((3, false), None, &[demand(SLAB)], None, |_| None)
            .expect("allocate after reset");
        assert_eq!(offsets(fresh), vec![Some(0)]);
        assert!(allocator.instances[0].called);

        // Explicit drain reset also drops `called` while keeping host `held` exact so a rollback
        // allocation never overlaps existing held pages.
        allocator
            .reset_builtin_if_called()
            .expect("drain reset builtin");
        assert!(!allocator.instances[0].called);
        let second = allocator
            .answer((4, false), None, &[demand(SLAB)], None, |_| None)
            .expect("allocate after rollback from drain reset");
        assert_eq!(offsets(second), vec![Some(SLAB)]);
    }
}
