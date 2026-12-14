//! The allocator host: the queue pair's storage allocator (`hlse::allocator::Allocator`), mounted on
//! the scheduler's thread to answer the buffer pool's placement and migration upcalls.
//!
//! By default, the built-in slab allocator (`hlse::allocator::slab::Slabs`) runs directly as native Rust
//! inside each ledger (`Backend::Native`) and serves as the single authoritative ledger for held
//! bytes, reach, tail pages, vacancy, and room — with zero WebAssembly boundary crossings, zero
//! fuel-metered bulk-free resets, and zero duplicate host `BTreeMap` mirrors.
//!
//! When a deployment package explicitly registers a custom `"Allocator"` at key `"allocator"`, the
//! host runs that WebAssembly module (`Backend::Custom`) over a minimal host view (`WasmPlaces`)
//! serving `hlse::allocator::{arenas, held}`. Any fault of a custom deployment allocator (trap,
//! exhausted fuel, or illegal answer) seamlessly falls back to native `Slabs` hydrated from the
//! exact live `held` and `fixed` places and emits `runtime::Request::Instance`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use crossbeam_channel::Sender;
use hlse::allocator::slab::{Slabs, normalize_fenced, overlaps_fenced};
use hlse::allocator::{Arena, Demand, Fit, Location, Medium, Move, Page, Room, Vacancy};
use hlse::objects::Scheduler;
use hlse::request::Request as View;
use proto::request::RequestId;
use registry::{Access, Module, Registry};
use service::lock;
use storage::runtime::{self, OwnerId};

use super::package::Records;
use super::types::Fault;

/// The interface and mount key a custom deployment allocator registers under.
const INTERFACE: &str = "Allocator";
const KEY: &str = "allocator";

/// Sparse attribution index tracking only pages owned by active running owners (`OwnerId`),
/// leaving unowned cached blocks completely out of host-side maps.
///
/// A publish's copy into another arena (a dual arena's read-only half) is a cached block's page
/// from its placement on, never its publisher's: the pool keeps it while any request holds the
/// block or the copy runs, and evicts it once only the cache holds it, as for every other cached
/// block. Attributing it to the publisher would count a block the publisher no longer holds (one
/// that left its sliding window, say) as that request's page for as long as the request runs,
/// and a shrink of the arena would wait for the request instead of evicting the block.
#[derive(Debug, Default)]
struct OwnerLedger {
    /// Active `(arena, offset) -> (owner, end)` for O(1) owner lookup and removal on `freed`.
    page_owner: HashMap<(u32, u64), (OwnerId, u64)>,
    /// Active `(arena, owner) -> sorted {(end, offset)}` for O(|running|) reach and past queries.
    by_owner: HashMap<(u32, OwnerId), BTreeSet<(u64, u64)>>,
}

impl OwnerLedger {
    fn insert(&mut self, arena: u32, offset: u64, bytes: u64, owner: OwnerId) {
        let end = offset.saturating_add(bytes);
        if let Some((prev_owner, prev_end)) = self.page_owner.insert((arena, offset), (owner, end))
        {
            if prev_owner == owner && prev_end == end {
                return;
            }
            if let Some(oends) = self.by_owner.get_mut(&(arena, prev_owner)) {
                oends.remove(&(prev_end, offset));
                if oends.is_empty() {
                    self.by_owner.remove(&(arena, prev_owner));
                }
            }
        }
        self.by_owner
            .entry((arena, owner))
            .or_default()
            .insert((end, offset));
    }

    fn remove(&mut self, arena: u32, offset: u64) {
        if let Some((owner, end)) = self.page_owner.remove(&(arena, offset))
            && let Some(oends) = self.by_owner.get_mut(&(arena, owner))
        {
            oends.remove(&(end, offset));
            if oends.is_empty() {
                self.by_owner.remove(&(arena, owner));
            }
        }
    }

    /// Forgets every page attributed to `owner`, which detached: the pool freed its pages or
    /// published them as cached blocks, which no owner holds.
    fn forget(&mut self, owner: OwnerId) {
        let page_owner = &mut self.page_owner;
        self.by_owner.retain(|&(arena, held), pages| {
            if held != owner {
                return true;
            }
            for &(_, offset) in pages.iter() {
                if page_owner
                    .get(&(arena, offset))
                    .is_some_and(|&(attributed, _)| attributed == owner)
                {
                    page_owner.remove(&(arena, offset));
                }
            }
            false
        });
    }

    fn owner_of(&self, arena: u32, offset: u64) -> Option<OwnerId> {
        self.page_owner
            .get(&(arena, offset))
            .map(|&(owner, _)| owner)
    }

    /// Prunes any attributed page not present with matching byte length in `stated`.
    fn retain_stated(&mut self, stated: &BTreeMap<(u32, u64), u64>) {
        let mut dropped = Vec::new();
        self.page_owner
            .retain(|&(arena, offset), &mut (owner, end)| {
                let keep = stated.get(&(arena, offset)) == Some(&end.saturating_sub(offset));
                if !keep {
                    dropped.push((arena, owner, end, offset));
                }
                keep
            });
        for (arena, owner, end, offset) in dropped {
            if let Some(oends) = self.by_owner.get_mut(&(arena, owner)) {
                oends.remove(&(end, offset));
                if oends.is_empty() {
                    self.by_owner.remove(&(arena, owner));
                }
            }
        }
    }

    fn running_reach_in<'a>(
        &self,
        arena: u32,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> u64 {
        let mut max_end = 0u64;
        for &owner in owners {
            if let Some(oends) = self.by_owner.get(&(arena, owner))
                && let Some(&(end, _)) = oends.last()
                && end > max_end
            {
                max_end = end;
            }
        }
        max_end
    }

    fn any_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> bool {
        if end == u64::MAX {
            return false;
        }
        owners.into_iter().any(|&owner| {
            self.by_owner
                .get(&(arena, owner))
                .and_then(|oends| oends.last())
                .is_some_and(|&(max_end, _)| max_end > end)
        })
    }

    fn owners_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> Vec<OwnerId> {
        if end == u64::MAX {
            return Vec::new();
        }
        let mut past = Vec::new();
        for &owner in owners {
            if self
                .by_owner
                .get(&(arena, owner))
                .and_then(|oends| oends.last())
                .is_some_and(|&(max_end, _)| max_end > end)
            {
                past.push(owner);
            }
        }
        past
    }

    fn count_owned_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> usize {
        if end == u64::MAX {
            return 0;
        }
        let mut owned_past = 0usize;
        for &owner in owners {
            if let Some(oends) = self.by_owner.get(&(arena, owner)) {
                owned_past = owned_past.saturating_add(oends.range((end + 1, 0)..).count());
            }
        }
        owned_past
    }
}

/// Minimal host view served exclusively to custom third-party WebAssembly allocators via
/// `hlse::allocator::{arenas, held}`. Built-in `Slabs` never allocates this structure.
///
/// Capacity authority (`arenas`, `bounds`, `mapped`) lives solely in [`LedgerAllocator`];
/// `WasmPlaces::arenas` holds only the pre-computed effective quota bytes synchronized from
/// [`LedgerAllocator::effective_quota`].
#[derive(Debug, Default)]
struct WasmPlaces {
    arenas: Vec<Arena>,
    held: BTreeMap<(u32, u64), u64>,
    fetched: BTreeMap<u32, u64>,
}

#[derive(Clone, Debug, Default)]
struct WasmHost(Arc<Mutex<WasmPlaces>>);

/// Combines `WasmHost` and request `Records` into the `Scheduler` host service exposed to a custom
/// WebAssembly deployment allocator.
struct AllocatorScheduler {
    host: WasmHost,
    records: Records,
}

/// Single-call ABI payload budget (16 KiB) for custom WebAssembly `allocator::held` pagination.
const HELD_RESPONSE_BUDGET_BYTES: usize = 16 * 1024;
/// Uncompressed wire size of one [`Page`] (`arena: u32`, `offset: u64`, `bytes: u64`).
const PAGE_WIRE_BYTES: usize = std::mem::size_of::<u32>() + 2 * std::mem::size_of::<u64>();
/// Maximum pages returned per `allocator::held` host call, derived from the ABI frame budget and
/// wire size of [`Page`].
const HELD_STREAM_BATCH_PAGES: usize = HELD_RESPONSE_BUDGET_BYTES / PAGE_WIRE_BYTES;
/// Work items (demands + newly indexed arena granules) covered by one unit of the custom Wasm
/// allocator's configured `schedule_fuel` slice.
const CUSTOM_ALLOCATOR_FUEL_ITEMS_PER_SLICE: u64 = 512;

/// Appends each request in `reqs` to `answers` only if not already present, preserving first-seen
/// order across partitioned ledger responses.
fn extend_unique_requests(answers: &mut Vec<runtime::Request>, reqs: Vec<runtime::Request>) {
    for req in reqs {
        if !answers.contains(&req) {
            answers.push(req);
        }
    }
}

/// Converts a sequence of `((arena, offset), bytes)` entries into [`Page`] records.
fn pages_from_entries(entries: impl IntoIterator<Item = ((u32, u64), u64)>) -> Vec<Page> {
    entries
        .into_iter()
        .map(|((arena, offset), bytes)| Page {
            arena,
            offset,
            bytes,
        })
        .collect()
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

    fn arenas(&self) -> Vec<Arena> {
        lock(&self.host.0).arenas.clone()
    }

    fn held(&self, arena: u32, from: u64) -> Vec<Page> {
        let mut places = lock(&self.host.0);
        let pages: Vec<Page> = places
            .held
            .range((arena, from)..=(arena, u64::MAX))
            .take(HELD_STREAM_BATCH_PAGES)
            .map(|(&(arena, offset), &bytes)| Page {
                arena,
                offset,
                bytes,
            })
            .collect();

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

/// Custom third-party WebAssembly deployment allocator instance.
struct CustomWasm {
    registry: Registry,
    module: Module,
    host: WasmHost,
    records: Records,
    fuel: u64,
    called: bool,
    indexed: BTreeMap<u32, u64>,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
}

impl CustomWasm {
    fn reset_uncalled(&mut self) -> Result<(), Fault> {
        self.registry = custom_instance(
            &self.module,
            &self.host,
            &self.records,
            self.fuel,
            &self.store,
            &self.egress,
        )?;
        self.called = false;
        self.indexed.clear();
        Ok(())
    }

    fn set_fuel(&mut self, fuel: u64) {
        if self.fuel != fuel {
            self.fuel = fuel;
            self.registry.set_fuel(fuel);
        }
    }

    fn arena_items(&mut self, named: &BTreeSet<u32>, every: bool) -> u64 {
        let places = lock(&self.host.0);
        let mut items: u64 = 0;
        for arena in &places.arenas {
            let bytes = arena.bytes;
            let (indexed, counted) = if named.contains(&arena.index) {
                let indexed = self.indexed.insert(arena.index, bytes);
                (indexed, every || indexed != Some(bytes))
            } else {
                (self.indexed.get(&arena.index).copied(), every)
            };
            if counted {
                let reach = bytes.max(indexed.unwrap_or(0));
                let granule = arena.granularity.max(1);
                items = items.saturating_add(reach.div_ceil(granule));
            }
        }
        items
    }

    fn call<A: serde::Serialize, R: serde::de::DeserializeOwned>(
        &mut self,
        method: u32,
        arguments: &A,
        items: usize,
        (named, every): (&BTreeSet<u32>, bool),
    ) -> Result<R, Fault> {
        let input =
            hlse::abi::encode(arguments).map_err(|error| Fault::Illegal(error.to_string()))?;
        lock(&self.host.0).fetched.clear();
        self.called = true;
        let total = (items as u64).saturating_add(self.arena_items(named, every));
        let budgets = total.div_ceil(CUSTOM_ALLOCATOR_FUEL_ITEMS_PER_SLICE).max(1);
        self.registry.set_fuel(self.fuel.saturating_mul(budgets));
        let output = self.registry.lease(INTERFACE, KEY, method, &input);
        self.registry.set_fuel(self.fuel);
        let output = output.map_err(Fault::Package)?;
        hlse::abi::decode(&output).map_err(|error| Fault::Illegal(error.to_string()))
    }
}

/// Active implementation backing one [`LedgerAllocator`].
enum Backend {
    Native(Slabs),
    Custom(Box<CustomWasm>),
}

/// Active page-relocation state for one arena after phase 1 of `DualPoolInput::Relocate`.
///
/// Tracks every move of a page from a relocating slot above `new_bytes` to its alias hole below
/// `new_bytes`: proposed all at once (unbatched) on the next `migrate` upcall, re-proposed if
/// the buffer pool refuses or drops any move, and signalling `drained` as soon as the allocator
/// holds no page ending past `new_bytes`.
struct PendingRelocation {
    new_bytes: u64,
    windows: Vec<(u64, u64, u64)>,
    queued: Vec<(runtime::Page, runtime::Page)>,
    in_flight_by_dst: BTreeMap<u64, (runtime::Page, runtime::Page)>,
    in_flight_by_src: BTreeMap<u64, u64>,
    drained: Option<Sender<()>>,
}

/// One ledger's allocator instance and its arena quota/fixity/owner bookkeeping.
struct LedgerAllocator {
    backend: Backend,
    arenas: Vec<Arena>,
    bounds: BTreeMap<u32, u64>,
    /// Active byte-range hole fences `[start, end)` per arena (normalized, non-overlapping).
    fences: BTreeMap<u32, Vec<(u64, u64)>>,
    /// Active page relocations per arena awaiting repoint completion past `new_bytes`.
    relocations: BTreeMap<u32, PendingRelocation>,
    /// Post-relocation allocation ceiling held until phase 3 `Resize` shrinks the pool arena.
    relocation_limits: BTreeMap<u32, u64>,
    mapped: BTreeMap<u32, u64>,
    owners: OwnerLedger,
    checkpoint_interval: u32,
    copy_budget: u64,
    /// Maps each context class index to its index in the model declaration.
    contexts: Vec<Option<usize>>,
    /// Destinations of moves proposed by the last `migrate` answer that the pool has not yet
    /// confirmed via `Completion::Move`; forgotten on the next upcall so refused destinations are
    /// never leaked.
    unstarted: BTreeMap<(u32, u64), u64>,
    /// Byte lengths of unplaced demands from the last `allocate` answer.
    unplaced: Vec<u64>,
    /// Unplaced demand counts grouped by `(arena, bytes, align)` from the last `allocate` answer.
    unplaced_places: BTreeMap<(u32, u64, u64), u64>,
    /// Whether the last `room` answer reported a class that benefits from background compaction.
    compacting: bool,
    /// Places marked non-movable by the pool (`Completion::Fixed`).
    fixed: BTreeMap<(u32, u64), u64>,
}

/// The queue pair's allocator host, holding one [`LedgerAllocator`] per pool ledger (one shared
/// instance in single-arena mode; separate shared `kv_ro` and epoch-private `kv_rw` instances in
/// dual-arena mode so `held` snapshots, fixity, and unstarted moves never bleed across ledgers).
pub(super) struct Allocator {
    instances: Vec<LedgerAllocator>,
    arena_to_instance: BTreeMap<u32, usize>,
}

impl Allocator {
    /// Single-ledger allocator over `arenas` for tests.
    #[cfg(test)]
    pub(super) fn new(
        module: Option<Module>,
        records: Records,
        (fuel, checkpoint_interval, copy_budget): (u64, u32, u64),
        arenas: Vec<Arena>,
        contexts: Vec<Option<usize>>,
    ) -> Result<Self, Fault> {
        Self::new_partitioned(
            module,
            records,
            (fuel, checkpoint_interval, copy_budget),
            vec![arenas],
            contexts,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
            ),
        )
    }

    /// Multi-ledger allocator over `partitions`: each non-empty partition gets its own isolated
    /// [`LedgerAllocator`] matching the buffer pool's ledger split.
    ///
    /// # Errors
    ///
    /// [`Fault::Package`] when a provided custom deployment module fails to load.
    pub(super) fn new_partitioned(
        module: Option<Module>,
        records: Records,
        budget: (u64, u32, u64),
        partitions: Vec<Vec<Arena>>,
        contexts: Vec<Option<usize>>,
        (store, egress): (Arc<crate::stats::Store>, Arc<dyn registry::Egress>),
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
                module.clone(),
                records.clone(),
                budget,
                arenas,
                contexts.clone(),
                (Arc::clone(&store), Arc::clone(&egress)),
            )?);
        }
        Ok(Self {
            instances,
            arena_to_instance,
        })
    }

    fn lookup_instance(&self, arena: u32) -> Option<usize> {
        self.arena_to_instance.get(&arena).copied()
    }

    fn require_instance(&self, arena: u32) -> Result<usize, Fault> {
        self.lookup_instance(arena).ok_or_else(|| {
            Fault::Illegal(format!(
                "allocator operation named unregistered arena {arena} across {} ledgers",
                self.instances.len()
            ))
        })
    }

    fn target_for_upcall(
        &self,
        arena: Option<u32>,
        demands: &[runtime::Demand],
        held: &Option<Vec<runtime::Page>>,
    ) -> Result<usize, Fault> {
        let target_arena = arena
            .or_else(|| demands.first().map(|d| d.arena))
            .or_else(|| {
                held.as_ref()
                    .and_then(|pages| pages.first().map(|p| p.arena))
            });
        match target_arena {
            Some(a) => self.require_instance(a),
            None if self.instances.len() == 1 => Ok(0),
            None => Err(Fault::Illegal(format!(
                "allocator upcall named no arena across {} ledgers",
                self.instances.len()
            ))),
        }
    }

    pub(super) fn resized(&mut self, arena: u32, bytes: u64) -> Result<(), Fault> {
        let idx = self.require_instance(arena)?;
        self.instances[idx].resized(arena, bytes);
        Ok(())
    }

    pub(super) fn reach(&self, arena: u32) -> (u64, u64) {
        self.lookup_instance(arena)
            .map_or((0, 0), |idx| self.instances[idx].reach(arena))
    }

    pub(super) fn running_owner_reach_in<'a>(
        &self,
        arena: u32,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> u64 {
        self.lookup_instance(arena).map_or(0, |idx| {
            self.instances[idx].running_owner_reach_in(arena, owners)
        })
    }

    pub(super) fn bound(&mut self, arena: u32, bytes: Option<u64>) {
        if let Some(idx) = self.lookup_instance(arena) {
            self.instances[idx].bound(arena, bytes);
        } else {
            tracing::warn!(arena, ?bytes, "ignored bound for unregistered arena");
        }
    }

    pub(super) fn set_fences(&mut self, arena: u32, ranges: Vec<(u64, u64)>) {
        if let Some(idx) = self.lookup_instance(arena) {
            self.instances[idx].set_fences(arena, ranges);
        } else {
            tracing::warn!(arena, "ignored set_fences for unregistered arena");
        }
    }

    pub(super) fn relocate(
        &mut self,
        arena: u32,
        new_bytes: u64,
        windows: Vec<(u64, u64, u64)>,
        drained: Sender<()>,
    ) -> Result<bool, Fault> {
        let Some(idx) = self.lookup_instance(arena) else {
            tracing::warn!(arena, "ignored relocate for unregistered arena");
            return Ok(false);
        };
        self.instances[idx].relocate(arena, new_bytes, windows, drained)
    }

    pub(super) fn is_alias_move(&self, page: &runtime::Page, to: &runtime::Location) -> bool {
        let runtime::Location::Page(dst) = to else {
            return false;
        };
        if dst.arena != page.arena {
            return false;
        }
        self.lookup_instance(page.arena)
            .is_some_and(|idx| self.instances[idx].is_alias_move(page, dst))
    }

    pub(super) fn is_fixed(&self, arena: u32, offset: u64) -> bool {
        self.lookup_instance(arena)
            .is_some_and(|idx| self.instances[idx].fixed.contains_key(&(arena, offset)))
    }

    pub(super) fn has_queued_relocations(&self, arena: u32) -> bool {
        self.lookup_instance(arena)
            .is_some_and(|idx| self.instances[idx].has_queued_relocations(arena))
    }

    pub(super) fn set_mapped_limit(&mut self, arena: u32, bytes: u64) {
        if let Some(idx) = self.lookup_instance(arena) {
            self.instances[idx].set_mapped_limit(arena, bytes);
        } else {
            tracing::warn!(arena, bytes, "ignored mapped limit for unregistered arena");
        }
    }

    pub(super) fn mapped_limit(&self, arena: u32) -> Option<u64> {
        let idx = self.lookup_instance(arena)?;
        self.instances[idx].mapped_limit(arena)
    }

    pub(super) fn usage(&self, arena: u32) -> (u64, u64) {
        self.lookup_instance(arena)
            .map_or((0, 0), |idx| self.instances[idx].usage(arena))
    }

    /// Physical slab-occupied `(occupied_bytes, effective_quota_bytes)` for `arena`, counting
    /// carved small-class slab cells that cannot back larger classes until their runs empty.
    pub(super) fn occupied_usage(&self, arena: u32) -> (u64, u64) {
        self.lookup_instance(arena)
            .map_or((0, 0), |idx| self.instances[idx].occupied_usage(arena))
    }

    pub(super) fn bytes(&self, arena: u32) -> u64 {
        self.lookup_instance(arena)
            .map_or(0, |idx| self.instances[idx].bytes(arena))
    }

    /// Return the starts of pages that would be cut off by the byte
    /// bound, including a page straddling the segment boundary.
    pub(super) fn tail_offsets(&self, arena: u32, end: u64) -> Vec<u64> {
        let Some(idx) = self.lookup_instance(arena) else {
            return Vec::new();
        };
        let mut offsets: Vec<_> = match &self.instances[idx].backend {
            Backend::Native(slabs) => slabs
                .pages_past(arena, end)
                .into_iter()
                .map(|page| page.offset)
                .collect(),
            Backend::Custom(wasm) => lock(&wasm.host.0)
                .held
                .range((arena, 0)..=(arena, u64::MAX))
                .filter_map(|(&(_, offset), &bytes)| {
                    (offset.saturating_add(bytes) > end).then_some(offset)
                })
                .collect(),
        };
        offsets.sort_unstable_by(|a, b| b.cmp(a));
        offsets
    }

    /// Forgets the attribution of every page to `owner` once it detached: a page the pool keeps
    /// after the detach is a cached block's, which no owner holds, so a release plan reading the
    /// region's tail names no holder for it.
    pub(super) fn forget_owner(&mut self, owner: OwnerId) {
        for instance in &mut self.instances {
            instance.owners.forget(owner);
        }
    }

    /// The pages of arena `arena` the allocator attributes to `owner`.
    pub(super) fn owned_pages(&self, arena: u32, owner: OwnerId) -> usize {
        self.lookup_instance(arena).map_or(0, |idx| {
            self.instances[idx]
                .owners
                .by_owner
                .get(&(arena, owner))
                .map_or(0, BTreeSet::len)
        })
    }

    /// Every page held in arena `arena` that ends past byte `end`, as `(offset, bytes, owner)`:
    /// the owner the allocator attributes the page to, or `None` for a page no owner holds (a
    /// cached block's). A release plan reads it to name the holders of each tail segment.
    pub(super) fn held_past(&self, arena: u32, end: u64) -> Vec<(u64, u64, Option<OwnerId>)> {
        self.lookup_instance(arena)
            .map_or_else(Vec::new, |idx| self.instances[idx].held_past(arena, end))
    }

    /// Whether `arena` currently holds any unowned (cached-block) page overlapping any byte
    /// interval in `ranges`.
    pub(super) fn has_unowned_in_ranges(&self, arena: u32, ranges: &[(u64, u64)]) -> bool {
        let Some(first) = ranges.iter().map(|&(start, _)| start).min() else {
            return false;
        };
        self.held_past(arena, first)
            .into_iter()
            .any(|(offset, bytes, owner)| {
                owner.is_none() && hlse::allocator::slab::overlaps_fenced(offset, bytes, ranges)
            })
    }

    /// Whether `owner` currently holds any page in `arena` overlapping any byte interval in
    /// `ranges`.
    pub(super) fn owner_has_page_in_ranges(
        &self,
        arena: u32,
        owner: OwnerId,
        ranges: &[(u64, u64)],
    ) -> bool {
        let Some(first) = ranges.iter().map(|&(start, _)| start).min() else {
            return false;
        };
        self.held_past(arena, first)
            .into_iter()
            .any(|(offset, bytes, page_owner)| {
                page_owner == Some(owner)
                    && hlse::allocator::slab::overlaps_fenced(offset, bytes, ranges)
            })
    }

    pub(super) fn any_owner_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> bool {
        self.lookup_instance(arena)
            .is_some_and(|idx| self.instances[idx].any_owner_past(arena, end, owners))
    }

    pub(super) fn owners_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> Vec<OwnerId> {
        self.lookup_instance(arena).map_or_else(Vec::new, |idx| {
            self.instances[idx].owners_past(arena, end, owners)
        })
    }

    pub(super) fn has_past_unowned(
        &self,
        arena: u32,
        end: u64,
        owned: impl Fn(&OwnerId) -> bool,
    ) -> bool {
        self.lookup_instance(arena)
            .is_some_and(|idx| self.instances[idx].has_past_unowned(arena, end, owned))
    }

    pub(super) fn past_unowned_in<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> usize {
        self.lookup_instance(arena).map_or(0, |idx| {
            self.instances[idx].past_unowned_in(arena, end, owners)
        })
    }

    pub(super) fn uses_builtin(&self) -> bool {
        self.instances.iter().all(LedgerAllocator::uses_builtin)
    }

    #[cfg(test)]
    pub(super) fn tail_pages_past_bound(&self, arena: u32, bound: u64) -> BTreeMap<u64, u64> {
        self.lookup_instance(arena)
            .map_or_else(BTreeMap::new, |idx| {
                self.instances[idx].tail_pages_past_bound(arena, bound)
            })
    }

    pub(super) fn tail_pages_past_bound_capped(
        &self,
        arena: u32,
        bound: u64,
        caps: &BTreeMap<u64, u64>,
    ) -> BTreeMap<u64, u64> {
        self.lookup_instance(arena)
            .map_or_else(BTreeMap::new, |idx| {
                self.instances[idx].tail_pages_past_bound_capped(arena, bound, caps)
            })
    }

    /// The held pages of `arena` past `bound` as `(all, fixed, outside)`: every page, the pages
    /// the pool fixed (another queue pair's tables name them), and (with the built-in allocator)
    /// the pages held outside its runs. The last two no move relocates.
    pub(super) fn census_past(&self, arena: u32, bound: u64) -> (u64, u64, u64) {
        self.lookup_instance(arena).map_or((0, 0, 0), |idx| {
            self.instances[idx].census_past(arena, bound)
        })
    }

    pub(super) fn migrates_nothing(&self, arena: Option<u32>) -> bool {
        match arena {
            Some(a) => self
                .lookup_instance(a)
                .is_none_or(|idx| self.instances[idx].migrates_nothing()),
            None => self.instances.iter().all(LedgerAllocator::migrates_nothing),
        }
    }

    /// The ledger instance index that will answer an upcall naming `(arena, demands, held)`.
    pub(super) fn upcall_instance(
        &self,
        arena: Option<u32>,
        demands: &[runtime::Demand],
        held: &Option<Vec<runtime::Page>>,
    ) -> Option<usize> {
        self.target_for_upcall(arena, demands, held).ok()
    }

    /// Whether `arena` belongs to ledger instance `instance`.
    pub(super) fn arena_in_instance(&self, arena: u32, instance: usize) -> bool {
        self.lookup_instance(arena) == Some(instance)
    }

    /// Whether any move answered into `arena` has not yet been confirmed by `Completion::Move`.
    pub(super) fn has_unstarted(&self, arena: u32) -> bool {
        self.lookup_instance(arena).is_some_and(|idx| {
            self.instances[idx]
                .unstarted
                .keys()
                .any(|&(a, _)| a == arena)
        })
    }

    pub(super) fn answer(
        &mut self,
        (question, migrate): (u64, bool),
        arena: Option<u32>,
        demands: &[runtime::Demand],
        held: Option<Vec<runtime::Page>>,
        requests: impl Fn(OwnerId) -> Option<RequestId>,
        pending: impl Fn(RequestId) -> u32,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let idx = self.target_for_upcall(arena, demands, &held)?;
        self.instances[idx].answer((question, migrate), demands, held, requests, pending)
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

    fn dispatch_pages_per_ledger(
        &mut self,
        pages: &[runtime::Page],
        mut apply: impl FnMut(
            &mut LedgerAllocator,
            &[runtime::Page],
        ) -> Result<Vec<runtime::Request>, Fault>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let mut grouped: Vec<Vec<runtime::Page>> = vec![Vec::new(); self.instances.len()];
        for &page in pages {
            let idx = self.require_instance(page.arena)?;
            grouped[idx].push(page);
        }
        let mut answers = Vec::new();
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            extend_unique_requests(&mut answers, apply(&mut self.instances[idx], &group)?);
        }
        Ok(answers)
    }

    pub(super) fn freed(
        &mut self,
        pages: &[runtime::Page],
    ) -> Result<Vec<runtime::Request>, Fault> {
        self.dispatch_pages_per_ledger(pages, LedgerAllocator::freed)
    }

    pub(super) fn fixed(
        &mut self,
        pages: &[runtime::Page],
        fixed: bool,
    ) -> Result<Vec<runtime::Request>, Fault> {
        self.dispatch_pages_per_ledger(pages, |instance, group| instance.fixed(group, fixed))
    }

    pub(super) fn room(
        &mut self,
        sizes: &[Room],
    ) -> Result<(Option<Vec<Fit>>, Vec<runtime::Request>), Fault> {
        let mut grouped: Vec<Vec<(usize, Room)>> = vec![Vec::new(); self.instances.len()];
        for (pos, &size) in sizes.iter().enumerate() {
            let idx = self.require_instance(size.arena)?;
            grouped[idx].push((pos, size));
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
            extend_unique_requests(&mut answers, reqs);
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

    /// Read-only slot-level room query for native `Slabs` instances without mutating compaction
    /// state; returns `None` when any queried arena is backed by a custom WebAssembly allocator.
    pub(super) fn room_readonly(&self, sizes: &[Room]) -> Option<Vec<Fit>> {
        if sizes.is_empty() {
            return Some(Vec::new());
        }
        let mut grouped: Vec<Vec<(usize, Room)>> = vec![Vec::new(); self.instances.len()];
        for (pos, &size) in sizes.iter().enumerate() {
            let idx = self.lookup_instance(size.arena)?;
            grouped[idx].push((pos, size));
        }
        let mut out: Vec<Option<Fit>> = vec![None; sizes.len()];
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let group_sizes: Vec<Room> = group.iter().map(|&(_, s)| s).collect();
            let fits = self.instances[idx].room_readonly(&group_sizes)?;
            for ((pos, _), fit) in group.into_iter().zip(fits) {
                out[pos] = Some(fit);
            }
        }
        out.into_iter().collect()
    }

    pub(super) fn vacancy(&mut self, sizes: &[(u32, u64, u64)]) -> Option<Vec<Vacancy>> {
        if sizes.is_empty() {
            return None;
        }
        let mut grouped = vec![Vec::new(); self.instances.len()];
        for (pos, &size) in sizes.iter().enumerate() {
            let idx = self.lookup_instance(size.0)?;
            grouped[idx].push((pos, size));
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

    /// Minimum byte capacity `arena` needs to place every `(bytes, align, count)` entry
    /// simultaneously under the native slab allocator's exact cell/run geometry (falling back to
    /// the raw byte sum for custom allocators or unregistered arenas).
    pub(in crate::scheduler) fn minimum_bytes(&self, arena: u32, pages: &[(u64, u64, u64)]) -> u64 {
        let Some(idx) = self.lookup_instance(arena) else {
            return pages.iter().fold(0u64, |acc, &(bytes, _, count)| {
                acc.saturating_add(bytes.saturating_mul(count))
            });
        };
        self.instances[idx].minimum_bytes(arena, pages)
    }

    /// Whether the arenas `reach` names (`(arena, bytes)`), each holding no page and of those
    /// bytes, place together every page of `pages` ([`Allocator::holds`]), asked of the
    /// allocator instance of each arena for the pages of its arenas. An arena of `pages` that
    /// `reach` does not name holds nothing.
    ///
    /// # Errors
    ///
    /// A fault of a deployment's allocator, or an unregistered arena.
    pub(super) fn holds(&mut self, reach: &[(u32, u64)], pages: &[Room]) -> Result<bool, Fault> {
        let mut grouped: Vec<Vec<Room>> = vec![Vec::new(); self.instances.len()];
        for &page in pages {
            let idx = self.require_instance(page.arena)?;
            grouped[idx].push(page);
        }
        for (idx, group) in grouped.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            if !self.instances[idx].holds(reach, &group)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Confirms a started move: marks its destination started (removing it from `unstarted`),
    /// adopts it into the destination ledger if needed, and carries source owner attribution
    /// within the arena. A move into another arena is a publish's copy, whose destination is a
    /// cached block's page that no owner is attributed ([`OwnerLedger`]).
    pub(super) fn moving(
        &mut self,
        page: &runtime::Page,
        to: &runtime::Location,
    ) -> Result<(), Fault> {
        let runtime::Location::Page(dest) = to else {
            return Ok(());
        };
        let src_idx = self.require_instance(page.arena)?;
        let dst_idx = self.require_instance(dest.arena)?;
        let owner = self.instances[src_idx]
            .owners
            .owner_of(page.arena, page.offset);
        let dst = &mut self.instances[dst_idx];
        dst.unstarted.remove(&(dest.arena, dest.offset));
        match &mut dst.backend {
            Backend::Native(slabs) => {
                slabs.adopt_page(Page {
                    arena: dest.arena,
                    offset: dest.offset,
                    bytes: page.bytes,
                });
            }
            Backend::Custom(wasm) => {
                lock(&wasm.host.0)
                    .held
                    .insert((dest.arena, dest.offset), page.bytes);
            }
        }
        if let Some(owner) = owner
            && dest.arena == page.arena
        {
            dst.owners
                .insert(dest.arena, dest.offset, page.bytes, owner);
        }
        Ok(())
    }

    pub(super) fn set_fuel(&mut self, fuel: u64) {
        for instance in &mut self.instances {
            instance.set_fuel(fuel);
        }
    }

    pub(super) fn set_copy_budget(&mut self, copy_budget: u64) {
        for instance in &mut self.instances {
            instance.set_copy_budget(copy_budget);
        }
    }

    pub(super) fn set_checkpoint_interval(&mut self, interval: u32) {
        for instance in &mut self.instances {
            instance.set_checkpoint_interval(interval);
        }
    }

    /// Saves the allocator's opaque [`hlse::Checkpointable`] soft state from the primary ledger
    /// (native `Slabs` or custom Wasm `Allocator` via unified [`registry::PolicyKind::Allocator`]).
    pub(super) fn save_state(&mut self) -> Vec<u8> {
        for instance in &mut self.instances {
            let saved = match &mut instance.backend {
                Backend::Native(slabs) => hlse::Checkpointable::save(slabs),
                Backend::Custom(wasm) => match wasm
                    .registry
                    .save_policy(registry::PolicyKind::Allocator, KEY)
                {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        tracing::warn!(%error, "saving custom allocator soft state failed");
                        Vec::new()
                    }
                },
            };
            if !saved.is_empty() {
                return saved;
            }
        }
        Vec::new()
    }

    /// Restores opaque [`hlse::Checkpointable`] soft state into every ledger instance of this
    /// allocator. Empty state bytes are a no-op.
    pub(super) fn restore_state(&mut self, state: &[u8]) {
        if state.is_empty() {
            return;
        }
        for instance in &mut self.instances {
            match &mut instance.backend {
                Backend::Native(slabs) => hlse::Checkpointable::restore(slabs, state.to_vec()),
                Backend::Custom(wasm) => {
                    if let Err(error) = wasm.registry.restore_policy(
                        registry::PolicyKind::Allocator,
                        KEY,
                        state.to_vec(),
                    ) {
                        tracing::warn!(%error, "restoring custom allocator soft state failed");
                    }
                }
            }
        }
    }
}

impl LedgerAllocator {
    fn new(
        module: Option<Module>,
        records: Records,
        (fuel, checkpoint_interval, copy_budget): (u64, u32, u64),
        arenas: Vec<Arena>,
        contexts: Vec<Option<usize>>,
        (store, egress): (Arc<crate::stats::Store>, Arc<dyn registry::Egress>),
    ) -> Result<Self, Fault> {
        let backend = if let Some(deployment) = module {
            let host = WasmHost(Arc::new(Mutex::new(WasmPlaces {
                arenas: arenas.clone(),
                held: BTreeMap::new(),
                fetched: BTreeMap::new(),
            })));
            let registry = custom_instance(&deployment, &host, &records, fuel, &store, &egress)?;
            if registry.resolves(INTERFACE, KEY) {
                Backend::Custom(Box::new(CustomWasm {
                    registry,
                    module: deployment,
                    host,
                    records,
                    fuel,
                    called: false,
                    indexed: BTreeMap::new(),
                    store,
                    egress,
                }))
            } else {
                Backend::Native(Slabs::new_native(
                    checkpoint_interval,
                    copy_budget,
                    arenas.clone(),
                ))
            }
        } else {
            Backend::Native(Slabs::new_native(
                checkpoint_interval,
                copy_budget,
                arenas.clone(),
            ))
        };
        Ok(Self {
            backend,
            arenas,
            bounds: BTreeMap::new(),
            fences: BTreeMap::new(),
            relocations: BTreeMap::new(),
            relocation_limits: BTreeMap::new(),
            mapped: BTreeMap::new(),
            owners: OwnerLedger::default(),
            checkpoint_interval,
            copy_budget,
            contexts,
            unstarted: BTreeMap::new(),
            unplaced: Vec::new(),
            unplaced_places: BTreeMap::new(),
            compacting: false,
            fixed: BTreeMap::new(),
        })
    }

    fn effective_quota(&self, arena: u32) -> u64 {
        let mut cap = self
            .arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| known.bytes);
        if let Some(&bound) = self.bounds.get(&arena) {
            cap = cap.min(bound);
        }
        if let Some(&limit) = self.relocation_limits.get(&arena) {
            cap = cap.min(limit);
        }
        if let Some(&mapped) = self.mapped.get(&arena) {
            cap = cap.min(mapped);
        }
        cap
    }

    fn sync_arena_quota(&mut self, arena: u32) {
        let quota = self.effective_quota(arena);
        match &mut self.backend {
            Backend::Native(slabs) => slabs.set_arena_quota(arena, quota),
            Backend::Custom(wasm) => {
                let mut places = lock(&wasm.host.0);
                if let Some(known) = places.arenas.iter_mut().find(|known| known.index == arena) {
                    known.bytes = quota;
                }
            }
        }
    }

    fn resized(&mut self, arena: u32, bytes: u64) {
        if let Some(known) = self.arenas.iter_mut().find(|known| known.index == arena) {
            known.bytes = bytes;
        }
        if !self.relocations.contains_key(&arena) {
            self.relocation_limits.remove(&arena);
        }
        self.sync_arena_quota(arena);
    }

    fn bound(&mut self, arena: u32, bytes: Option<u64>) {
        match bytes {
            Some(bytes) => {
                self.bounds.insert(arena, bytes);
            }
            None => {
                self.bounds.remove(&arena);
            }
        }
        self.sync_arena_quota(arena);
    }

    fn set_fences(&mut self, arena: u32, ranges: Vec<(u64, u64)>) {
        let normalized = normalize_fenced(&ranges);
        if normalized.is_empty() {
            self.fences.remove(&arena);
        } else {
            self.fences.insert(arena, normalized.clone());
        }
        if let Some(known) = self.arenas.iter_mut().find(|known| known.index == arena) {
            known.fenced = normalized.clone();
        }
        match &mut self.backend {
            Backend::Native(slabs) => slabs.set_arena_fenced(arena, normalized),
            Backend::Custom(wasm) => {
                let mut places = lock(&wasm.host.0);
                if let Some(known) = places.arenas.iter_mut().find(|known| known.index == arena) {
                    known.fenced = normalized;
                }
            }
        }
    }

    fn count_pages_past(&self, arena: u32, bound: u64) -> usize {
        match &self.backend {
            Backend::Native(slabs) => slabs.count_pages_past(arena, bound),
            Backend::Custom(wasm) => lock(&wasm.host.0)
                .held
                .range((arena, 0)..=(arena, u64::MAX))
                .filter(|&(&(_, offset), &bytes)| offset.saturating_add(bytes) > bound)
                .count(),
        }
    }

    fn holds_page(&self, page: runtime::Page) -> bool {
        match &self.backend {
            Backend::Native(slabs) => slabs.holds_page(page),
            Backend::Custom(wasm) => {
                lock(&wasm.host.0).held.get(&(page.arena, page.offset)) == Some(&page.bytes)
            }
        }
    }

    fn relocate(
        &mut self,
        arena: u32,
        new_bytes: u64,
        windows: Vec<(u64, u64, u64)>,
        drained: Sender<()>,
    ) -> Result<bool, Fault> {
        self.set_fences(arena, Vec::new());
        self.relocation_limits.insert(arena, new_bytes);
        self.sync_arena_quota(arena);
        let queued: Vec<(runtime::Page, runtime::Page)> = match &mut self.backend {
            Backend::Native(slabs) => slabs
                .relocate_native(arena, new_bytes, &windows)
                .into_iter()
                .filter_map(|mv| match mv.to {
                    Location::Page(dst) => Some((mv.page, dst)),
                    Location::Tier(_) => None,
                })
                .collect(),
            Backend::Custom(wasm) => {
                let mut pairs = Vec::new();
                {
                    let mut places = lock(&wasm.host.0);
                    let candidates: Vec<(u64, u64)> = places
                        .held
                        .range((arena, 0)..=(arena, u64::MAX))
                        .map(|(&(_, offset), &bytes)| (offset, bytes))
                        .collect();
                    for (offset, bytes) in candidates {
                        if self.fixed.contains_key(&(arena, offset)) {
                            continue;
                        }
                        let end = offset.saturating_add(bytes);
                        if let Some(&(_, _, shift)) = windows
                            .iter()
                            .find(|&&(s, e, sh)| offset >= s && end <= e && offset >= sh)
                        {
                            let src = runtime::Page {
                                arena,
                                offset,
                                bytes,
                            };
                            let dst = runtime::Page {
                                arena,
                                offset: offset - shift,
                                bytes,
                            };
                            places.held.insert((arena, dst.offset), bytes);
                            pairs.push((src, dst));
                        }
                    }
                }
                if !pairs.is_empty() && wasm.called {
                    wasm.reset_uncalled()?;
                }
                pairs
            }
        };

        if self.count_pages_past(arena, new_bytes) == 0 {
            let _ = drained.send(());
            return Ok(false);
        }

        let has_moves = !queued.is_empty();
        self.relocations.insert(
            arena,
            PendingRelocation {
                new_bytes,
                windows,
                queued,
                in_flight_by_dst: BTreeMap::new(),
                in_flight_by_src: BTreeMap::new(),
                drained: Some(drained),
            },
        );
        Ok(has_moves)
    }

    fn is_alias_move(&self, page: &runtime::Page, dst: &runtime::Page) -> bool {
        let Some(reloc) = self.relocations.get(&page.arena) else {
            return false;
        };
        let end = page.offset.saturating_add(page.bytes);
        reloc.windows.iter().any(|&(s, e, shift)| {
            page.offset >= s && end <= e && dst.offset.saturating_add(shift) == page.offset
        })
    }

    fn has_queued_relocations(&self, arena: u32) -> bool {
        self.relocations
            .get(&arena)
            .is_some_and(|reloc| !reloc.queued.is_empty())
    }

    fn requeue_relocation_move(&mut self, src: runtime::Page, dst: runtime::Page) -> bool {
        if !self.holds_page(src) {
            return false;
        }
        match &mut self.backend {
            Backend::Native(slabs) => slabs.requeue_relocation_native(src, dst),
            Backend::Custom(wasm) => {
                lock(&wasm.host.0)
                    .held
                    .insert((dst.arena, dst.offset), dst.bytes);
                true
            }
        }
    }

    fn check_relocations_drained(&mut self) {
        if self.relocations.is_empty() {
            return;
        }
        let finished: Vec<u32> = self
            .relocations
            .iter()
            .filter_map(|(&arena, reloc)| {
                (self.count_pages_past(arena, reloc.new_bytes) == 0).then_some(arena)
            })
            .collect();
        for arena in finished {
            if let Some(mut reloc) = self.relocations.remove(&arena)
                && let Some(drained) = reloc.drained.take()
            {
                let _ = drained.send(());
            }
        }
    }

    fn set_mapped_limit(&mut self, arena: u32, bytes: u64) {
        self.mapped.insert(arena, bytes);
        self.sync_arena_quota(arena);
    }

    fn mapped_limit(&self, arena: u32) -> Option<u64> {
        self.mapped.get(&arena).copied()
    }

    fn reach(&self, arena: u32) -> (u64, u64) {
        match &self.backend {
            Backend::Native(slabs) => slabs.reach(arena),
            Backend::Custom(wasm) => {
                let places = lock(&wasm.host.0);
                let mut max_end = 0u64;
                let mut max_page = 0u64;
                for (&(_, offset), &bytes) in places.held.range((arena, 0)..=(arena, u64::MAX)) {
                    max_end = max_end.max(offset.saturating_add(bytes));
                    max_page = max_page.max(bytes);
                }
                (max_end, max_page)
            }
        }
    }

    fn running_owner_reach_in<'a>(
        &self,
        arena: u32,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> u64 {
        self.owners.running_reach_in(arena, owners)
    }

    fn usage(&self, arena: u32) -> (u64, u64) {
        let held = match &self.backend {
            Backend::Native(slabs) => slabs.held_bytes(arena),
            Backend::Custom(wasm) => lock(&wasm.host.0)
                .held
                .range((arena, 0)..=(arena, u64::MAX))
                .map(|(_, &bytes)| bytes)
                .fold(0u64, u64::saturating_add),
        };
        (held, self.effective_quota(arena))
    }

    fn occupied_usage(&self, arena: u32) -> (u64, u64) {
        let occupied = match &self.backend {
            Backend::Native(slabs) => slabs.occupied_bytes(arena),
            Backend::Custom(_) => return self.usage(arena),
        };
        (occupied, self.effective_quota(arena))
    }

    fn bytes(&self, arena: u32) -> u64 {
        self.arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| known.bytes)
    }

    fn held_past(&self, arena: u32, end: u64) -> Vec<(u64, u64, Option<OwnerId>)> {
        match &self.backend {
            Backend::Native(slabs) => slabs
                .pages_past(arena, end)
                .into_iter()
                .map(|page| {
                    (
                        page.offset,
                        page.bytes,
                        self.owners.owner_of(arena, page.offset),
                    )
                })
                .collect(),
            Backend::Custom(wasm) => lock(&wasm.host.0)
                .held
                .range((arena, 0)..=(arena, u64::MAX))
                .filter(|&(&(_, offset), &bytes)| offset.saturating_add(bytes) > end)
                .map(|(&(_, offset), &bytes)| (offset, bytes, self.owners.owner_of(arena, offset)))
                .collect(),
        }
    }

    fn any_owner_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> bool {
        self.owners.any_past(arena, end, owners)
    }

    fn owners_past<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> Vec<OwnerId> {
        self.owners.owners_past(arena, end, owners)
    }

    fn has_past_unowned(&self, arena: u32, end: u64, owned: impl Fn(&OwnerId) -> bool) -> bool {
        if end == u64::MAX {
            return false;
        }
        match &self.backend {
            Backend::Native(slabs) => slabs.any_page_past(arena, end, |page| {
                !self
                    .owners
                    .owner_of(arena, page.offset)
                    .is_some_and(|owner| owned(&owner))
            }),
            Backend::Custom(wasm) => {
                let places = lock(&wasm.host.0);
                places
                    .held
                    .range((arena, 0)..=(arena, u64::MAX))
                    .any(|(&(_, offset), &bytes)| {
                        offset.saturating_add(bytes) > end
                            && !self
                                .owners
                                .owner_of(arena, offset)
                                .is_some_and(|owner| owned(&owner))
                    })
            }
        }
    }

    fn past_unowned_in<'a>(
        &self,
        arena: u32,
        end: u64,
        owners: impl IntoIterator<Item = &'a OwnerId>,
    ) -> usize {
        if end == u64::MAX {
            return 0;
        }
        let total_past = match &self.backend {
            Backend::Native(slabs) => slabs.count_pages_past(arena, end),
            Backend::Custom(wasm) => lock(&wasm.host.0)
                .held
                .range((arena, 0)..=(arena, u64::MAX))
                .filter(|&(&(_, offset), &bytes)| offset.saturating_add(bytes) > end)
                .count(),
        };
        if total_past == 0 {
            return 0;
        }
        total_past.saturating_sub(self.owners.count_owned_past(arena, end, owners))
    }

    fn uses_builtin(&self) -> bool {
        matches!(self.backend, Backend::Native(_))
    }

    fn has_tail_past_bound(&self) -> bool {
        if self.bounds.is_empty() {
            return false;
        }
        self.bounds.iter().any(|(&arena, &bound)| {
            let mapped = self.mapped.get(&arena).copied().unwrap_or(u64::MAX);
            if bound >= mapped {
                return false;
            }
            match &self.backend {
                Backend::Native(slabs) => slabs.has_unfixed_tail(arena, bound, mapped),
                Backend::Custom(wasm) => lock(&wasm.host.0)
                    .held
                    .range((arena, 0)..=(arena, u64::MAX))
                    .any(|(&(_, offset), &bytes)| {
                        let end = offset.saturating_add(bytes);
                        end > bound && end <= mapped && !self.fixed.contains_key(&(arena, offset))
                    }),
            }
        })
    }

    #[cfg(test)]
    fn tail_pages_past_bound(&self, arena: u32, bound: u64) -> BTreeMap<u64, u64> {
        let mapped = self.mapped.get(&arena).copied().unwrap_or(u64::MAX);
        match &self.backend {
            Backend::Native(slabs) => slabs.tail_pages_past(arena, bound, mapped, None),
            Backend::Custom(wasm) => {
                let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
                if bound >= mapped {
                    return counts;
                }
                for (&(_, offset), &bytes) in lock(&wasm.host.0)
                    .held
                    .range((arena, 0)..=(arena, u64::MAX))
                {
                    let end = offset.saturating_add(bytes);
                    if end > bound && end <= mapped && !self.fixed.contains_key(&(arena, offset)) {
                        *counts.entry(bytes).or_default() += 1;
                    }
                }
                counts
            }
        }
    }

    fn tail_pages_past_bound_capped(
        &self,
        arena: u32,
        bound: u64,
        caps: &BTreeMap<u64, u64>,
    ) -> BTreeMap<u64, u64> {
        let mapped = self.mapped.get(&arena).copied().unwrap_or(u64::MAX);
        match &self.backend {
            Backend::Native(slabs) => slabs.tail_pages_past(arena, bound, mapped, Some(caps)),
            Backend::Custom(wasm) => {
                let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
                if caps.is_empty() || bound >= mapped {
                    return counts;
                }
                for (&(_, offset), &bytes) in lock(&wasm.host.0)
                    .held
                    .range((arena, 0)..=(arena, u64::MAX))
                {
                    let Some(&cap) = caps.get(&bytes) else {
                        continue;
                    };
                    if cap == 0 {
                        continue;
                    }
                    let end = offset.saturating_add(bytes);
                    if end > bound && end <= mapped && !self.fixed.contains_key(&(arena, offset)) {
                        let entry = counts.entry(bytes).or_default();
                        if *entry < cap {
                            *entry += 1;
                        }
                    }
                }
                counts
            }
        }
    }

    fn migrates_nothing(&self) -> bool {
        self.uses_builtin()
            && !self.compacting
            && !self.has_tail_past_bound()
            && self
                .relocations
                .values()
                .all(|reloc| reloc.queued.is_empty())
    }

    fn census_past(&self, arena: u32, bound: u64) -> (u64, u64, u64) {
        match &self.backend {
            Backend::Native(slabs) => slabs.census_past(arena, bound),
            Backend::Custom(wasm) => {
                let past = |offset: u64, bytes: u64| offset.saturating_add(bytes) > bound;
                let all = lock(&wasm.host.0)
                    .held
                    .range((arena, 0)..=(arena, u64::MAX))
                    .filter(|&(&(_, offset), &bytes)| past(offset, bytes))
                    .count();
                let fixed = self
                    .fixed
                    .range((arena, 0)..=(arena, u64::MAX))
                    .filter(|&(&(_, offset), &bytes)| past(offset, bytes))
                    .count();
                let count = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
                (count(all), count(fixed), 0)
            }
        }
    }

    fn fixed_pages(&self) -> Vec<Page> {
        pages_from_entries(self.fixed.iter().map(|(&place, &bytes)| (place, bytes)))
    }

    fn apply_upcall_preamble(
        &mut self,
        held: Option<Vec<runtime::Page>>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let answers = self.forget_unstarted()?;
        if let Some(held) = held {
            let stated: BTreeMap<(u32, u64), u64> = held
                .iter()
                .map(|page| ((page.arena, page.offset), page.bytes))
                .collect();
            self.fixed
                .retain(|place, bytes| stated.get(place) == Some(bytes));
            self.owners.retain_stated(&stated);

            match &mut self.backend {
                Backend::Native(slabs) => {
                    let mut by_arena: BTreeMap<u32, Vec<Page>> = BTreeMap::new();
                    for page in &held {
                        by_arena.entry(page.arena).or_default().push(*page);
                    }
                    for arena in &self.arenas {
                        let pages = by_arena.remove(&arena.index).unwrap_or_default();
                        slabs.adopt_held(arena.index, pages);
                    }
                    for (arena, pages) in by_arena {
                        slabs.adopt_held(arena, pages);
                    }
                    if !self.fixed.is_empty() {
                        let fixed_pages = pages_from_entries(
                            self.fixed.iter().map(|(&place, &bytes)| (place, bytes)),
                        );
                        slabs.fix_native(&fixed_pages, true);
                    }
                }
                Backend::Custom(wasm) => {
                    let changed = {
                        let mut places = lock(&wasm.host.0);
                        let changed = places.held != stated;
                        places.held = stated;
                        changed
                    };
                    if changed && wasm.called {
                        wasm.reset_uncalled()?;
                    }
                }
            }
            self.check_relocations_drained();
        }
        Ok(answers)
    }

    fn sync_fixed_if_uncalled(&mut self) -> Result<Vec<runtime::Request>, Fault> {
        if let Backend::Custom(wasm) = &self.backend
            && !wasm.called
            && !self.fixed.is_empty()
        {
            return self.tell_fixed();
        }
        Ok(Vec::new())
    }

    fn answer(
        &mut self,
        (question, migrate): (u64, bool),
        demands: &[runtime::Demand],
        held: Option<Vec<runtime::Page>>,
        requests: impl Fn(OwnerId) -> Option<RequestId>,
        pending: impl Fn(RequestId) -> u32,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let mut answers = self.apply_upcall_preamble(held)?;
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
        extend_unique_requests(&mut answers, self.sync_fixed_if_uncalled()?);
        let asked: Vec<Demand> = demands
            .iter()
            .map(|demand| self.demand(demand, &requests))
            .collect();
        if migrate && asked.is_empty() {
            self.compacting = false;
        }

        let mut relocation_moves: Vec<(runtime::Page, runtime::Location)> = Vec::new();
        if migrate {
            for reloc in self.relocations.values_mut() {
                for (src, dst) in std::mem::take(&mut reloc.queued) {
                    reloc.in_flight_by_dst.insert(dst.offset, (src, dst));
                    reloc.in_flight_by_src.insert(src.offset, dst.offset);
                    relocation_moves.push((src, runtime::Location::Page(dst)));
                }
            }
        }

        let answer = if migrate && !relocation_moves.is_empty() && asked.is_empty() {
            Asked::Moves(relocation_moves)
        } else {
            let mut answer = match &mut self.backend {
                Backend::Native(slabs) => {
                    if migrate {
                        let moves = slabs
                            .migrate_native(&asked, self.copy_budget, &self.mapped)
                            .into_iter()
                            .map(|moved| self.move_of(moved))
                            .collect::<Result<Vec<_>, Fault>>()?;
                        Asked::Moves(moves)
                    } else {
                        let offsets =
                            slabs.allocate_native(&asked, |req_id| pending(RequestId(req_id.0)));
                        Asked::Offsets(offsets)
                    }
                }
                Backend::Custom(_) => {
                    let method = if migrate { "migrate" } else { "allocate" };
                    let items = asked.len();
                    match self.ask_custom(&asked, migrate) {
                        Ok(answer) => answer,
                        Err(fault) => {
                            tracing::error!(%fault, method, items, "the deployment's custom allocator faulted");
                            return Err(fault);
                        }
                    }
                }
            };
            if !relocation_moves.is_empty()
                && let Asked::Moves(moves) = &mut answer
            {
                relocation_moves.extend(std::mem::take(moves));
                *moves = relocation_moves;
            }
            answer
        };

        let (offsets, moves) = match answer {
            Asked::Offsets(offsets) => {
                self.unplaced.clear();
                self.unplaced_places.clear();
                for (demand, offset) in demands.iter().zip(&offsets) {
                    if let Some(offset) = offset {
                        // A publish's copy into another arena is a cached block's page, not its
                        // publisher's ([`OwnerLedger`]).
                        let publishes = matches!(
                            demand.copy_of,
                            Some(runtime::Location::Page(source)) if source.arena != demand.arena
                        );
                        if !publishes {
                            self.owners
                                .insert(demand.arena, *offset, demand.bytes, demand.owner);
                        }
                        if let Backend::Custom(wasm) = &self.backend {
                            lock(&wasm.host.0)
                                .held
                                .insert((demand.arena, *offset), demand.bytes);
                        }
                    } else {
                        self.unplaced.push(demand.bytes);
                        let key = (demand.arena, demand.bytes, demand.align.max(1));
                        let entry = self.unplaced_places.entry(key).or_default();
                        *entry = entry.saturating_add(1);
                    }
                }
                (offsets, Vec::new())
            }
            Asked::Moves(moves) => {
                let mut kept = Vec::with_capacity(moves.len());
                for (page, to) in moves {
                    if let runtime::Location::Page(dst) = &to {
                        self.unstarted.insert((dst.arena, dst.offset), page.bytes);
                    }
                    let src_ok = self
                        .mapped
                        .get(&page.arena)
                        .is_none_or(|&lim| page.offset.saturating_add(page.bytes) <= lim);
                    let dst_ok = match &to {
                        runtime::Location::Page(dst) => self
                            .mapped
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

    fn unplaced(&self) -> &[u64] {
        &self.unplaced
    }

    fn unplaced_places(&self) -> &BTreeMap<(u32, u64, u64), u64> {
        &self.unplaced_places
    }

    fn freed(&mut self, pages: &[runtime::Page]) -> Result<Vec<runtime::Request>, Fault> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        for page in pages {
            self.owners.remove(page.arena, page.offset);
            self.fixed.remove(&(page.arena, page.offset));
        }
        let result = match &mut self.backend {
            Backend::Native(slabs) => {
                slabs.deallocate_native(pages);
                Ok(Vec::new())
            }
            Backend::Custom(wasm) => {
                {
                    let mut places = lock(&wasm.host.0);
                    for page in pages {
                        places.held.remove(&(page.arena, page.offset));
                    }
                }
                if !wasm.called {
                    Ok(Vec::new())
                } else {
                    self.deallocate_custom(pages.to_vec())
                }
            }
        }?;

        if !self.relocations.is_empty() {
            let mut drop_pre_adopted: Vec<runtime::Page> = Vec::new();
            let mut retry_pairs: Vec<(runtime::Page, runtime::Page)> = Vec::new();
            for page in pages {
                let Some(reloc) = self.relocations.get_mut(&page.arena) else {
                    continue;
                };
                if let Some(pos) = reloc
                    .queued
                    .iter()
                    .position(|(src, _)| src.offset == page.offset)
                {
                    let (_, dst) = reloc.queued.swap_remove(pos);
                    drop_pre_adopted.push(dst);
                } else if let Some(dst_offset) = reloc.in_flight_by_src.remove(&page.offset) {
                    reloc.in_flight_by_dst.remove(&dst_offset);
                } else if let Some((src, dst)) = reloc.in_flight_by_dst.remove(&page.offset) {
                    reloc.in_flight_by_src.remove(&src.offset);
                    retry_pairs.push((src, dst));
                }
            }
            if !drop_pre_adopted.is_empty() {
                match &mut self.backend {
                    Backend::Native(slabs) => slabs.deallocate_native(&drop_pre_adopted),
                    Backend::Custom(wasm) => {
                        let mut places = lock(&wasm.host.0);
                        for dst in &drop_pre_adopted {
                            places.held.remove(&(dst.arena, dst.offset));
                        }
                    }
                }
            }
            for (src, dst) in retry_pairs {
                if self.requeue_relocation_move(src, dst)
                    && let Some(reloc) = self.relocations.get_mut(&src.arena)
                {
                    reloc.queued.push((src, dst));
                }
            }
            self.check_relocations_drained();
        }

        Ok(result)
    }

    fn fixed(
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
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        match &mut self.backend {
            Backend::Native(slabs) => {
                slabs.fix_native(pages, fixed);
                Ok(Vec::new())
            }
            Backend::Custom(wasm) => {
                if !wasm.called {
                    return Ok(Vec::new());
                }
                self.fix_custom(pages.to_vec(), fixed)
            }
        }
    }

    fn tell_fixed(&mut self) -> Result<Vec<runtime::Request>, Fault> {
        if self.fixed.is_empty() {
            return Ok(Vec::new());
        }
        let pages = self.fixed_pages();
        match &mut self.backend {
            Backend::Native(slabs) => {
                slabs.fix_native(&pages, true);
                Ok(Vec::new())
            }
            Backend::Custom(_) => self.fix_custom(pages, true),
        }
    }

    fn fix_custom(
        &mut self,
        pages: Vec<Page>,
        fixed: bool,
    ) -> Result<Vec<runtime::Request>, Fault> {
        let items = pages.len();
        let named: BTreeSet<u32> = pages.iter().map(|page| page.arena).collect();
        let told = match &mut self.backend {
            Backend::Custom(wasm) => wasm.call::<_, ()>(
                hlse::abi::allocator::FIX,
                &(pages, fixed),
                items,
                (&named, false),
            ),
            Backend::Native(_) => return Ok(Vec::new()),
        };
        match told {
            Ok(()) => Ok(Vec::new()),
            Err(fault) => {
                tracing::error!(%fault, method = "fix", items, "the deployment's custom allocator faulted");
                Err(fault)
            }
        }
    }

    fn forget_unstarted(&mut self) -> Result<Vec<runtime::Request>, Fault> {
        if self.unstarted.is_empty() {
            return Ok(Vec::new());
        }
        let pages = pages_from_entries(std::mem::take(&mut self.unstarted));
        tracing::debug!(
            pages = pages.len(),
            "the pool started none of these moves: their destinations are free again"
        );
        let result = match &mut self.backend {
            Backend::Native(slabs) => {
                slabs.deallocate_native(&pages);
                Ok(Vec::new())
            }
            Backend::Custom(_) => self.deallocate_custom(pages.clone()),
        }?;
        if !self.relocations.is_empty() {
            let mut retry_pairs = Vec::new();
            for page in &pages {
                if let Some(reloc) = self.relocations.get_mut(&page.arena)
                    && let Some((src, dst)) = reloc.in_flight_by_dst.remove(&page.offset)
                {
                    reloc.in_flight_by_src.remove(&src.offset);
                    retry_pairs.push((src, dst));
                }
            }
            for (src, dst) in retry_pairs {
                if self.requeue_relocation_move(src, dst)
                    && let Some(reloc) = self.relocations.get_mut(&src.arena)
                {
                    reloc.queued.push((src, dst));
                }
            }
            self.check_relocations_drained();
        }
        Ok(result)
    }

    fn deallocate_custom(&mut self, pages: Vec<Page>) -> Result<Vec<runtime::Request>, Fault> {
        let items = pages.len();
        let named: BTreeSet<u32> = pages.iter().map(|page| page.arena).collect();
        let deallocated = match &mut self.backend {
            Backend::Custom(wasm) => wasm.call::<_, ()>(
                hlse::abi::allocator::DEALLOCATE,
                &(pages,),
                items,
                (&named, false),
            ),
            Backend::Native(_) => return Ok(Vec::new()),
        };
        match deallocated {
            Ok(()) => Ok(Vec::new()),
            Err(fault) => {
                tracing::error!(%fault, method = "deallocate", items, "the deployment's custom allocator faulted");
                Err(fault)
            }
        }
    }

    fn room_readonly(&self, sizes: &[Room]) -> Option<Vec<Fit>> {
        match &self.backend {
            Backend::Native(slabs) => {
                let fits = slabs.room_readonly_native(sizes);
                (fits.len() == sizes.len()).then_some(fits)
            }
            Backend::Custom(_) => None,
        }
    }

    fn room(&mut self, sizes: &[Room]) -> Result<(Option<Vec<Fit>>, Vec<runtime::Request>), Fault> {
        let answers = self.sync_fixed_if_uncalled()?;
        let counted = match &mut self.backend {
            Backend::Native(slabs) => slabs.room_native(sizes),
            Backend::Custom(wasm) => {
                let items = sizes.len();
                let named: BTreeSet<u32> = sizes.iter().map(|size| size.arena).collect();
                match wasm.call::<_, Vec<Fit>>(
                    hlse::abi::allocator::ROOM,
                    &(sizes.to_vec(),),
                    items,
                    (&named, false),
                ) {
                    Ok(counted) => counted,
                    Err(fault) => {
                        tracing::error!(%fault, method = "room", items, "the deployment's custom allocator faulted");
                        return Err(fault);
                    }
                }
            }
        };
        if counted.len() != sizes.len() {
            return Err(Fault::Illegal(format!(
                "the allocator answered {} room fits for {} queried sizes",
                counted.len(),
                sizes.len()
            )));
        }
        self.compacting = counted
            .iter()
            .zip(sizes)
            .any(|(fit, size)| fit.now < size.enough && fit.after_moves > fit.now);
        Ok((Some(counted), answers))
    }

    /// [`Allocator::holds`] of this instance's arenas, each described as it is laid out at the
    /// bytes `reach` states for it.
    fn holds(&mut self, reach: &[(u32, u64)], pages: &[Room]) -> Result<bool, Fault> {
        let arenas: Vec<Arena> = reach
            .iter()
            .filter_map(|&(index, bytes)| {
                let known = self.arenas.iter().find(|known| known.index == index)?;
                Some(Arena {
                    bytes,
                    fenced: Vec::new(),
                    ..known.clone()
                })
            })
            .collect();
        match &mut self.backend {
            Backend::Native(slabs) => {
                Ok(hlse::allocator::Allocator::holds(&*slabs, &arenas, pages))
            }
            Backend::Custom(wasm) => {
                let items = pages.len();
                let named: BTreeSet<u32> = pages.iter().map(|page| page.arena).collect();
                wasm.call::<_, bool>(
                    hlse::abi::allocator::HOLDS,
                    &(arenas, pages.to_vec()),
                    items,
                    (&named, false),
                )
                .inspect_err(|fault| {
                    tracing::error!(%fault, method = "holds", items, "the deployment's custom allocator faulted");
                })
            }
        }
    }

    fn vacancy(&mut self, sizes: &[(u32, u64, u64)]) -> Option<Vec<Vacancy>> {
        if sizes.is_empty() {
            return None;
        }
        match &self.backend {
            Backend::Native(slabs) => {
                let vacancy = slabs.vacancy_native(sizes);
                (vacancy.len() == sizes.len()).then_some(vacancy)
            }
            Backend::Custom(_) => None,
        }
    }

    /// Minimum byte capacity `arena` needs to place every `(bytes, align, count)` entry
    /// simultaneously under the native slab allocator's exact cell/run geometry (falling back to
    /// the raw byte sum for custom allocators or unregistered arenas).
    fn minimum_bytes(&self, arena: u32, pages: &[(u64, u64, u64)]) -> u64 {
        let raw = pages.iter().fold(0u64, |acc, &(bytes, _, count)| {
            acc.saturating_add(bytes.saturating_mul(count))
        });
        if raw == 0 {
            return 0;
        }
        let Backend::Native(slabs) = &self.backend else {
            return raw;
        };
        let Some(known) = self.arenas.iter().find(|known| known.index == arena) else {
            return raw;
        };
        let rooms: Vec<Room> = pages
            .iter()
            .filter(|&&(_, _, count)| count > 0)
            .map(|&(bytes, align, enough)| Room {
                arena,
                bytes,
                align: align.max(1),
                enough,
            })
            .collect();
        slabs.minimum_bytes(known, &rooms).unwrap_or(raw).max(raw)
    }

    fn set_fuel(&mut self, fuel: u64) {
        if let Backend::Custom(wasm) = &mut self.backend {
            wasm.set_fuel(fuel);
        }
    }

    fn set_copy_budget(&mut self, copy_budget: u64) {
        self.copy_budget = copy_budget;
        if let Backend::Native(slabs) = &mut self.backend {
            slabs.set_copy_budget(copy_budget);
        }
    }

    fn set_checkpoint_interval(&mut self, interval: u32) {
        self.checkpoint_interval = interval.max(1);
        if let Backend::Native(slabs) = &mut self.backend {
            slabs.set_checkpoint_interval(interval);
        }
    }

    fn demand(
        &self,
        demand: &runtime::Demand,
        requests: &impl Fn(OwnerId) -> Option<RequestId>,
    ) -> Demand {
        let request = requests(demand.owner).unwrap_or_default();
        let context = self
            .contexts
            .get(demand.context as usize)
            .copied()
            .flatten()
            .unwrap_or(demand.context as usize);
        Demand {
            request: View::new(request, None),
            context,
            arena: demand.arena,
            bytes: demand.bytes,
            align: demand.align,
            position: demand.position,
            optional: demand.optional,
            copy_of: demand.copy_of.map(|location| match location {
                runtime::Location::Page(page) => Location::Page(page),
                runtime::Location::Tier(tier) => Location::Tier(tier.to_string()),
            }),
        }
    }

    fn ask_custom(&mut self, demands: &[Demand], migrate: bool) -> Result<Asked, Fault> {
        let named: BTreeSet<u32> = demands.iter().map(|demand| demand.arena).collect();
        let Backend::Custom(wasm) = &mut self.backend else {
            unreachable!("ask_custom only called for Custom backend");
        };
        if migrate {
            let items = demands.len() + lock(&wasm.host.0).held.len();
            let moves: Vec<Move> = wasm.call(
                hlse::abi::allocator::MIGRATE,
                &(demands.to_vec(),),
                items,
                (&named, true),
            )?;
            let moves = moves
                .into_iter()
                .map(|moved| self.move_of(moved))
                .collect::<Result<Vec<_>, Fault>>()?;
            for (page, to) in &moves {
                if let runtime::Location::Page(dst) = to
                    && let Some(fences) = self.fences.get(&dst.arena)
                    && overlaps_fenced(dst.offset, page.bytes, fences)
                {
                    return Err(Fault::Illegal(format!(
                        "the allocator moved a page to {}..{} inside a fenced range of arena {}",
                        dst.offset,
                        dst.offset.saturating_add(page.bytes),
                        dst.arena
                    )));
                }
            }
            return Ok(Asked::Moves(moves));
        }
        let offsets: Vec<Option<u64>> = wasm.call(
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
        for (demand, offset) in demands.iter().zip(&offsets) {
            if let Some(offset) = *offset
                && let Some(fences) = self.fences.get(&demand.arena)
                && overlaps_fenced(offset, demand.bytes, fences)
            {
                return Err(Fault::Illegal(format!(
                    "the allocator placed a page at {}..{} inside a fenced range of arena {}",
                    offset,
                    offset.saturating_add(demand.bytes),
                    demand.arena
                )));
            }
        }
        Ok(Asked::Offsets(offsets))
    }

    fn move_of(&self, moved: Move) -> Result<(runtime::Page, runtime::Location), Fault> {
        let to = match moved.to {
            Location::Page(page) => runtime::Location::Page(page),
            Location::Tier(name) => {
                return Err(Fault::Illegal(format!(
                    "the allocator moves a page to tier `{name}`, which the deployment does not register"
                )));
            }
        };
        Ok((moved.page, to))
    }
}

enum Asked {
    Offsets(Vec<Option<u64>>),
    Moves(Vec<(runtime::Page, runtime::Location)>),
}

fn custom_instance(
    module: &Module,
    host: &WasmHost,
    records: &Records,
    fuel: u64,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<Registry, Fault> {
    let budget = registry::Budget {
        fuel,
        ..registry::Budget::SCHEDULE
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
    Registry::new(None, Some(module), objects, budget).map_err(Fault::Package)
}

/// The arenas of the session layout `layout`, as `opened` sized them.
pub(super) fn arenas(layout: &runtime::Open, opened: &runtime::Opened) -> Vec<Arena> {
    opened
        .regions
        .iter()
        .zip(&layout.regions)
        .enumerate()
        .filter_map(|(position, (&(number, units), region))| {
            if matches!(region.tier, Medium::Remote) {
                return None;
            }
            Some(Arena {
                index: u32::from(number),
                medium: region.tier,
                bytes: u64::from(units).saturating_mul(region.part_bytes),
                pages: arena_pages(layout, position),
                granularity: region.part_bytes,
                fenced: Vec::new(),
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

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const TEST_INTERVAL: u32 = 256;
    const TEST_COPY_BUDGET: u64 = 512 * MIB;

    fn built_in(bytes: u64) -> Allocator {
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes,
            pages: Vec::new(),
            granularity: 2 * MIB,
            fenced: Vec::new(),
        };

        Allocator::new(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![arena],
            Vec::new(),
        )
        .expect("native slab allocator instantiates")
    }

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

    fn offsets(answers: Vec<runtime::Request>) -> Vec<Option<u64>> {
        match answers.as_slice() {
            [runtime::Request::Reply { offsets, moves, .. }] if moves.is_empty() => offsets.clone(),
            other => panic!("one answer of offsets, and no new instance: {other:?}"),
        }
    }

    fn moves(answers: Vec<runtime::Request>) -> Vec<(runtime::Page, runtime::Location)> {
        match answers.as_slice() {
            [runtime::Request::Reply { offsets, moves, .. }] if offsets.is_empty() => moves.clone(),
            other => panic!("one answer of moves, and no new instance: {other:?}"),
        }
    }

    #[test]
    fn a_new_instance_over_a_nearly_full_shared_arena_answers_its_first_question() {
        const ARENA: u64 = 3 << 30;
        const PAGE: u64 = 128 << 10;
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(ARENA);
        let held: Vec<runtime::Page> = (0..(ARENA - SLAB) / PAGE)
            .map(|index| page(index * PAGE, PAGE))
            .collect();

        let answers = allocator
            .answer(
                (1, false),
                None,
                &[demand(PAGE)],
                Some(held),
                |_| None,
                |_| 0,
            )
            .expect("native allocator answers");

        let placed = offsets(answers);
        assert!(
            matches!(placed[..], [Some(offset)] if offset >= ARENA - SLAB && offset + PAGE <= ARENA),
            "the page lies in the free slab: {placed:?}"
        );
    }

    #[test]
    fn a_lease_taken_back_is_answered_over_the_places_held_now() {
        const PAGE: u64 = 2 * MIB;

        let mut allocator = built_in(4 * PAGE);
        let first = allocator
            .answer(
                (1, false),
                None,
                &[demand(PAGE)],
                Some(Vec::new()),
                |_| None,
                |_| 0,
            )
            .expect("native allocator answers");
        assert_eq!(offsets(first), [Some(0)]);

        let held = vec![page(0, PAGE), page(PAGE, PAGE), page(2 * PAGE, PAGE)];
        let taken_back = allocator
            .answer(
                (2, false),
                None,
                &[demand(PAGE)],
                Some(held),
                |_| None,
                |_| 0,
            )
            .expect("native allocator answers");

        assert_eq!(offsets(taken_back), [Some(3 * PAGE)]);
    }

    fn hybrid_request(owner: u64, blocks: u64) -> Vec<runtime::Demand> {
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

    #[test]
    fn a_load_of_long_prompts_is_placed_and_freed_natively() {
        const ARENA: u64 = 41_732 * 2 * MIB;

        let mut allocator = built_in(ARENA);
        let mut placed: Vec<runtime::Page> = Vec::new();
        for (step, owners) in [0..4u64, 4..8, 8..12, 12..16, 16..20]
            .into_iter()
            .enumerate()
        {
            let demands: Vec<runtime::Demand> = owners
                .map(|owner| hybrid_request(owner, 92))
                .collect::<Vec<_>>()
                .concat();
            let held = (step == 0).then(Vec::new);
            let answers = allocator
                .answer(
                    (step as u64 + 1, false),
                    None,
                    &demands,
                    held,
                    |_| None,
                    |_| 0,
                )
                .expect("native allocator answers");

            let offsets = offsets(answers);
            assert!(offsets.iter().all(Option::is_some), "every page is placed");
            placed.extend(demands.iter().zip(&offsets).map(|(demand, offset)| {
                page(
                    offset.expect("placed"),
                    demand.bytes.div_ceil(demand.align) * demand.align,
                )
            }));
        }

        let ended = 18 * (60 + 92 * 10);
        let answers = allocator
            .freed(&placed[..ended])
            .expect("native allocator frees cleanly");

        assert!(answers.is_empty(), "no new instance answers: {answers:?}");
    }

    #[test]
    fn an_arena_that_grows_to_its_full_size_is_placed_in_after_every_grant() {
        const START: u64 = 1_538;
        const GRANT: u64 = 512;
        const FULL: u64 = 64_000;
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(START * SLAB);
        let first = allocator
            .answer(
                (1, false),
                None,
                &hybrid_request(1, 2),
                Some(Vec::new()),
                |_| None,
                |_| 0,
            )
            .expect("native allocator answers");
        assert!(offsets(first).iter().all(Option::is_some));

        let mut slabs = START;
        let mut question = 1;
        while slabs < FULL {
            slabs = (slabs + GRANT).min(FULL);
            allocator
                .resized(0, slabs * SLAB)
                .expect("resized succeeds");

            question += 1;
            let answers = allocator
                .answer((question, true), None, &[], None, |_| None, |_| 0)
                .expect("native allocator answers");
            assert!(
                matches!(answers.as_slice(), [runtime::Request::Reply { moves, .. }] if moves.is_empty()),
                "no move after grant to {slabs} slabs: {answers:?}"
            );

            question += 1;
            let states = &hybrid_request(question, 0);
            let answers = allocator
                .answer((question, false), None, states, None, |_| None, |_| 0)
                .expect("native allocator answers");
            assert!(offsets(answers).iter().all(Option::is_some));
        }
    }

    fn shortage_with_one_move() -> (Allocator, (runtime::Page, runtime::Location)) {
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(4 * SLAB);
        let held: Vec<runtime::Page> = (0..4).map(|slab| page(slab * SLAB, MIB)).collect();
        let first = allocator
            .answer(
                (1, false),
                None,
                &[demand(SLAB)],
                Some(held),
                |_| None,
                |_| 0,
            )
            .expect("native allocator answers");
        assert_eq!(offsets(first), [None]);

        let answers = allocator
            .answer((2, true), None, &[demand(SLAB)], None, |_| None, |_| 0)
            .expect("native allocator answers");
        let proposed = moves(answers);
        assert_eq!(proposed.len(), 1);
        (allocator, proposed[0])
    }

    #[test]
    fn a_move_the_pool_did_not_start_leaves_its_destination_free() {
        let (mut allocator, _) = shortage_with_one_move();

        let pages: Vec<runtime::Demand> = (0..4).map(|_| demand(MIB)).collect();
        let answers = allocator
            .answer((3, false), None, &pages, None, |_| None, |_| 0)
            .expect("native allocator answers");

        let placed = offsets(answers);
        assert!(placed.iter().all(Option::is_some));
    }

    #[test]
    fn a_move_the_pool_started_keeps_its_destination_held() {
        let (mut allocator, (page, to)) = shortage_with_one_move();
        allocator.moving(&page, &to).expect("moving succeeds");

        let pages: Vec<runtime::Demand> = (0..4).map(|_| demand(MIB)).collect();
        let answers = allocator
            .answer((3, false), None, &pages, None, |_| None, |_| 0)
            .expect("native allocator answers");

        let placed = offsets(answers);
        assert_eq!(placed.iter().filter(|offset| offset.is_some()).count(), 2);
        let runtime::Location::Page(to) = to else {
            panic!("expected page location: {to:?}");
        };
        assert!(!placed.contains(&Some(to.offset)));
    }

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
                |_| 0,
            )
            .expect("native allocator answers");
        assert_eq!(offsets(first), [None]);
        (allocator, held)
    }

    #[test]
    fn fixed_places_reach_the_allocator_and_survive_snapshot_adoption() {
        const SLAB: u64 = 2 * MIB;

        let (mut allocator, held) = four_half_slabs();
        let told = allocator.fixed(&held, true).expect("fixed succeeds");
        assert!(told.is_empty());

        let asked = allocator
            .answer((2, true), None, &[demand(SLAB)], None, |_| None, |_| 0)
            .expect("migrate succeeds");
        assert_eq!(moves(asked), [], "no fixed page moves");

        let mut stated = held.clone();
        stated.push(page(MIB, MIB));
        let asked = allocator
            .answer(
                (3, true),
                None,
                &[demand(SLAB)],
                Some(stated),
                |_| None,
                |_| 0,
            )
            .expect("migrate after snapshot succeeds");
        assert_eq!(moves(asked), [], "surviving fixed pages still do not move");

        allocator.fixed(&held[1..2], false).expect("unfix succeeds");
        let asked = allocator
            .answer((4, true), None, &[demand(SLAB)], None, |_| None, |_| 0)
            .expect("migrate after unfix succeeds");
        let moved: Vec<runtime::Page> = moves(asked).into_iter().map(|(page, _)| page).collect();
        assert_eq!(moved, held[1..2], "the released page moves");
    }

    #[test]
    fn a_fixed_place_freed_holds_a_movable_page_when_placed_again() {
        const SLAB: u64 = 2 * MIB;

        let (mut allocator, held) = four_half_slabs();
        allocator.fixed(&held, true).expect("fixed succeeds");
        let told = allocator.freed(&held[1..2]).expect("freed succeeds");
        assert!(told.is_empty());

        let asked = allocator
            .answer(
                (2, true),
                None,
                &[demand(SLAB)],
                Some(held.clone()),
                |_| None,
                |_| 0,
            )
            .expect("migrate succeeds");
        let moved: Vec<runtime::Page> = moves(asked).into_iter().map(|(page, _)| page).collect();
        assert_eq!(moved, held[1..2], "only the page placed again moves");
    }

    #[test]
    fn native_empty_migrate_preserves_held_snapshots() {
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(4 * SLAB);
        assert!(allocator.vacancy(&[(0, 64 * 1024, 64 * 1024)]).is_some());

        let answers = allocator
            .answer((1, true), None, &[], None, |_| None, |_| 0)
            .expect("empty migrate answers");
        assert_eq!(
            answers,
            vec![runtime::Request::Reply {
                question: 1,
                offsets: Vec::new(),
                moves: Vec::new(),
            }]
        );

        let first = allocator
            .answer(
                (2, false),
                None,
                &[demand(64 * 1024)],
                None,
                |_| None,
                |_| 0,
            )
            .expect("first allocation");
        assert_eq!(offsets(first), vec![Some(0)]);

        let stated = vec![page(0, 64 * 1024), page(64 * 1024, 64 * 1024)];
        let answers = allocator
            .answer((3, true), None, &[], Some(stated), |_| None, |_| 0)
            .expect("empty migrate with held snapshot");
        assert_eq!(
            answers,
            vec![runtime::Request::Reply {
                question: 3,
                offsets: Vec::new(),
                moves: Vec::new(),
            }]
        );

        let next = allocator
            .answer(
                (4, false),
                None,
                &[demand(64 * 1024)],
                None,
                |_| None,
                |_| 0,
            )
            .expect("allocation after lease handover");
        assert_eq!(offsets(next), vec![Some(128 * 1024)]);
    }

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
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes,
            pages: Vec::new(),
            granularity: 2 * MIB,
            fenced: Vec::new(),
        };

        Allocator::new(
            Some(module),
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![arena],
            Vec::new(),
        )
        .expect("custom deployment allocator instantiates")
    }

    #[test]
    fn vacancy_is_asked_of_native_allocator_and_custom_fault_propagates() {
        const PAGE: u64 = 2 * MIB;
        let sizes = [(0, PAGE, PAGE)];
        let question = Room {
            arena: 0,
            bytes: PAGE,
            align: PAGE,
            enough: 1,
        };

        let mut deployed = trapping_deployment(4 * PAGE);
        assert_eq!(deployed.vacancy(&sizes), None);
        let (fits, answers) = deployed
            .room(std::slice::from_ref(&question))
            .expect("custom deployment allocator answers room");
        assert_eq!(
            fits,
            Some(vec![Fit {
                now: 1,
                after_moves: 1
            }])
        );
        assert!(answers.is_empty());

        // Triggering `allocate` on a trapping custom deployment must propagate a visible
        // `Fault::Package` error rather than silently switching to the built-in slab allocator.
        let held = vec![page(0, PAGE)];
        let err = deployed
            .answer(
                (1, false),
                None,
                &[demand(PAGE)],
                Some(held),
                |_| None,
                |_| 0,
            )
            .expect_err("custom deployment allocator fault must propagate visibly");
        assert!(matches!(err, Fault::Package(_)), "got {err:?}");
        assert_eq!(
            deployed.vacancy(&sizes),
            None,
            "faulted custom allocator must not silently fall back to built-in slabs"
        );
        assert!(
            matches!(
                deployed.answer((2, false), None, &[demand(PAGE)], None, |_| None, |_| 0),
                Err(Fault::Package(_))
            ),
            "subsequent allocate calls must keep hitting the custom module and faulting"
        );
    }

    #[test]
    fn room_fault_propagates_visibly_without_silent_native_fallback() {
        const PAGE: u64 = 2 * MIB;
        let text = format!(
            r#"(module
                (@custom "{section}" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "{INTERFACE}")
                (data (i32.const 16) "{KEY}")
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param $dispatch i32) (param $entry i32) (param $method i32)
                    (param $input i32) (param $len i32) (result i64)
                    unreachable)
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register (i32.const 0) (i32.const {interface_len})
                        (i32.const 16) (i32.const {key_len}) (i32.const 1) (i32.const 0)))
                    i32.const 0))"#,
            section = hlse::abi::IDENTITY_SECTION,
            identity = hlse::abi::IDENTITY,
            interface_len = INTERFACE.len(),
            key_len = KEY.len(),
        );
        let module = Module::new(&wat::parse_str(text).expect("the module parses"))
            .expect("custom trapping module compiles");
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: Vec::new(),
            granularity: 2 * MIB,
            fenced: Vec::new(),
        };
        let mut deployed = Allocator::new(
            Some(module),
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![arena],
            Vec::new(),
        )
        .expect("custom deployment allocator instantiates");

        deployed.set_mapped_limit(0, 3 * PAGE);
        assert_eq!(deployed.mapped_limit(0), Some(3 * PAGE));
        assert_eq!(deployed.vacancy(&[(0, PAGE, PAGE)]), None);

        let question = Room {
            arena: 0,
            bytes: PAGE,
            align: PAGE,
            enough: 4,
        };
        let err = deployed
            .room(std::slice::from_ref(&question))
            .expect_err("room fault in custom allocator must propagate visibly");
        assert!(matches!(err, Fault::Package(_)), "got {err:?}");
        assert_eq!(
            deployed.vacancy(&[(0, PAGE, PAGE)]),
            None,
            "room fault must not silently replace custom allocator with built-in slabs"
        );
        assert!(
            matches!(
                deployed.room(std::slice::from_ref(&question)),
                Err(Fault::Package(_))
            ),
            "subsequent room calls must keep faulting instead of falling back"
        );
    }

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
        assert_eq!(declared[0].bytes, CELL);

        let mut allocator = Allocator::new(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            declared,
            Vec::new(),
        )
        .expect("native allocator instantiates");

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
            .answer(
                (1, false),
                None,
                &[wide_demand],
                Some(held),
                |_| None,
                |_| 0,
            )
            .expect("native allocator answers");
        assert_eq!(offsets(answers), vec![Some(2 * SLOT)]);

        let vacancy = allocator
            .vacancy(&[(0, STATE, STATE_ALIGN)])
            .expect("native allocator states vacancy");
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
            .expect("room answers");
        assert_eq!(
            fits,
            Some(vec![Fit {
                now: 1,
                after_moves: 1,
            }])
        );

        let fourth = allocator
            .answer((2, false), None, &[wide_demand], None, |_| None, |_| 0)
            .expect("places fourth slot");
        assert_eq!(offsets(fourth), vec![Some(3 * SLOT)]);
    }

    #[test]
    fn partitioned_allocator_isolates_ledgers_and_attributes_no_publish_copy_to_its_publisher() {
        const PAGE: u64 = 2 * MIB;
        const RO: u32 = 1;
        const RW: u32 = 2;

        let ro_arena = Arena {
            index: RO,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: vec![(PAGE, PAGE)],
            granularity: PAGE,
            fenced: Vec::new(),
        };
        let rw_arena = Arena {
            index: RW,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: vec![(PAGE, PAGE)],
            granularity: PAGE,
            fenced: Vec::new(),
        };
        let mut allocator = Allocator::new_partitioned(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![vec![ro_arena], vec![rw_arena]],
            Vec::new(),
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
            ),
        )
        .expect("partitioned allocator instantiates");

        let mut rw_demand = demand(PAGE);
        rw_demand.arena = RW;
        rw_demand.owner = OwnerId(42);
        let placed = allocator
            .answer(
                (1, false),
                Some(RW),
                &[rw_demand],
                Some(Vec::new()),
                |_| None,
                |_| 0,
            )
            .expect("rw allocation answers");
        assert_eq!(offsets(placed), vec![Some(0)]);
        assert_eq!(allocator.usage(RW), (PAGE, 4 * PAGE));
        assert_eq!(allocator.usage(RO), (0, 4 * PAGE));

        let ro_held = vec![runtime::Page {
            arena: RO,
            offset: 0,
            bytes: PAGE,
        }];
        let _ = allocator
            .answer((2, true), Some(RO), &[], Some(ro_held), |_| None, |_| 0)
            .expect("ro migrate answers");
        assert_eq!(allocator.usage(RW), (PAGE, 4 * PAGE));
        assert_eq!(allocator.usage(RO), (PAGE, 4 * PAGE));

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
        allocator
            .moving(&src, &runtime::Location::Page(dst))
            .expect("moving succeeds");
        assert_eq!(allocator.usage(RO), (2 * PAGE, 4 * PAGE));
        // The publish's copy is a cached block's page in the read-only ledger, not its
        // publisher's; the publisher's page in its own ledger stays its own until freed.
        assert_eq!(allocator.running_owner_reach_in(RO, &[OwnerId(42)]), 0);
        assert_eq!(allocator.running_owner_reach_in(RW, &[OwnerId(42)]), PAGE);

        let second_rw = allocator
            .answer((3, false), Some(RW), &[rw_demand], None, |_| None, |_| 0)
            .expect("second rw allocation answers");
        assert_eq!(offsets(second_rw), vec![Some(PAGE)]);
    }

    #[test]
    fn mapped_limit_clamps_quota_and_filters_unmapped_moves() {
        const PAGE: u64 = 2 * MIB;
        const RO: u32 = 1;

        let ro_arena = Arena {
            index: RO,
            medium: Medium::Device,
            bytes: 4 * PAGE,
            pages: vec![(PAGE, PAGE)],
            granularity: PAGE,
            fenced: Vec::new(),
        };
        let mut allocator = Allocator::new(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![ro_arena],
            Vec::new(),
        )
        .expect("allocator instantiates");

        allocator.set_mapped_limit(RO, 2 * PAGE);
        allocator.bound(RO, Some(2 * PAGE));
        assert_eq!(allocator.usage(RO), (0, 2 * PAGE));
        assert_eq!(allocator.bytes(RO), 4 * PAGE);

        let held = vec![runtime::Page {
            arena: RO,
            offset: 3 * PAGE,
            bytes: PAGE,
        }];

        let mut ro_demand = demand(PAGE);
        ro_demand.arena = RO;
        let first = allocator
            .answer(
                (1, false),
                Some(RO),
                &[ro_demand],
                Some(held),
                |_| None,
                |_| 0,
            )
            .expect("allocate within mapped_limit succeeds");
        assert_eq!(offsets(first), vec![Some(0)]);
        assert!(allocator.tail_pages_past_bound(RO, 2 * PAGE).is_empty());

        let second = allocator
            .answer((2, false), Some(RO), &[ro_demand], None, |_| None, |_| 0)
            .expect("second allocate fills mapped_limit");
        assert_eq!(offsets(second), vec![Some(PAGE)]);

        let third = allocator
            .answer((3, false), Some(RO), &[ro_demand], None, |_| None, |_| 0)
            .expect("third allocate respects mapped_limit");
        assert_eq!(offsets(third), vec![None]);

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
            .answer((4, true), Some(RO), &[], None, |_| None, |_| 0)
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
    fn native_reach_past_and_tail_queries_track_mixed_sizes_and_moves() {
        const SMALL: u64 = 2 * MIB;
        const LARGE: u64 = 4 * MIB;
        const ARENA: u32 = 0;

        let arena = Arena {
            index: ARENA,
            medium: Medium::Device,
            bytes: 32 * MIB,
            pages: vec![(SMALL, SMALL), (LARGE, LARGE)],
            granularity: 2 * MIB,
            fenced: Vec::new(),
        };
        let mut allocator = Allocator::new(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![arena],
            Vec::new(),
        )
        .expect("allocator instantiates");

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
            .answer(
                (1, false),
                Some(ARENA),
                &[],
                Some(vec![p0, p1, p2]),
                |_| None,
                |_| 0,
            )
            .expect("seed held pages");

        assert_eq!(allocator.reach(ARENA), (12 * MIB, LARGE));
        assert_eq!(allocator.past_unowned_in(ARENA, 6 * MIB, &[]), 2);
        assert!(allocator.owners_past(ARENA, 6 * MIB, &[]).is_empty());
        assert_eq!(
            allocator.tail_pages_past_bound(ARENA, 6 * MIB),
            BTreeMap::from([(SMALL, 1), (LARGE, 1)])
        );

        let p1_moved = runtime::Page {
            arena: ARENA,
            offset: 16 * MIB,
            bytes: LARGE,
        };
        allocator
            .moving(&p1, &runtime::Location::Page(p1_moved))
            .expect("moving succeeds");
        assert_eq!(allocator.reach(ARENA), (20 * MIB, LARGE));

        let _ = allocator.freed(&[p1, p1_moved]).expect("free large pages");
        assert_eq!(allocator.reach(ARENA), (12 * MIB, SMALL));
        assert_eq!(
            allocator.tail_pages_past_bound(ARENA, 6 * MIB),
            BTreeMap::from([(SMALL, 1)])
        );

        let _ = allocator.freed(&[p0, p2]).expect("free remaining pages");
        assert_eq!(allocator.reach(ARENA), (0, 0));
        assert!(allocator.tail_pages_past_bound(ARENA, 0).is_empty());
    }

    #[test]
    fn owner_ledger_and_capped_tail_stay_exact_across_alloc_move_free_and_snapshot() {
        const SMALL: u64 = 2 * MIB;
        const LARGE: u64 = 4 * MIB;
        const RW: u32 = 0;
        const RO: u32 = 1;

        let arenas = vec![
            Arena {
                index: RW,
                medium: Medium::Device,
                bytes: 32 * MIB,
                pages: vec![(SMALL, SMALL), (LARGE, LARGE)],
                granularity: 2 * MIB,
                fenced: Vec::new(),
            },
            Arena {
                index: RO,
                medium: Medium::Device,
                bytes: 64 * MIB,
                pages: vec![(SMALL, SMALL), (LARGE, LARGE)],
                granularity: 2 * MIB,
                fenced: Vec::new(),
            },
        ];
        let mut allocator = Allocator::new(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            arenas,
            Vec::new(),
        )
        .expect("allocator instantiates");

        let running_owner = OwnerId(10);
        let finished_owner = OwnerId(20);
        let idle_owner = OwnerId(30);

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
            .answer((1, false), Some(RO), &demands, None, |_| None, |_| 0)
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

        let running = [running_owner, idle_owner];
        let running_set: BTreeSet<OwnerId> = running.iter().copied().collect();
        let bound = SMALL;
        let expected_running_reach = running_ro_page.offset + running_ro_page.bytes;
        assert_eq!(
            allocator.running_owner_reach_in(RO, &running),
            expected_running_reach
        );
        let expected_running_past = expected_running_reach > bound;
        assert_eq!(
            allocator.any_owner_past(RO, bound, &running),
            expected_running_past
        );
        let expected_owners: BTreeSet<OwnerId> = expected_running_past
            .then_some(running_owner)
            .into_iter()
            .collect();
        let actual_running_past: BTreeSet<OwnerId> = allocator
            .owners_past(RO, bound, &running)
            .into_iter()
            .collect();
        assert_eq!(actual_running_past, expected_owners);
        assert!(allocator.has_past_unowned(RO, bound, |o| running_set.contains(o)));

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

        let published_dst = runtime::Page {
            arena: RO,
            offset: 40 * MIB,
            bytes: SMALL,
        };
        // A publish's copy into the read-only arena is a cached block's page, never its
        // publisher's: past every page the running owner placed there, it adds nothing to that
        // owner's reach and counts among the unowned places past a bound until it is freed.
        let reach_before = allocator.running_owner_reach_in(RO, &running);
        assert!(reach_before <= 40 * MIB, "{reach_before}");
        allocator
            .moving(&rw_page, &runtime::Location::Page(published_dst))
            .expect("moving succeeds");
        assert_eq!(allocator.running_owner_reach_in(RO, &running), reach_before);
        assert!(!allocator.any_owner_past(RO, 40 * MIB, &running));
        assert_eq!(allocator.past_unowned_in(RO, 40 * MIB, &running), 1);

        let _ = allocator.freed(&[published_dst]).expect("free moved page");
        assert_eq!(allocator.past_unowned_in(RO, 40 * MIB, &running), 0);

        let kept_only: Vec<runtime::Page> = ro_pages
            .iter()
            .copied()
            .filter(|p| p.offset != running_ro_page.offset)
            .collect();
        let _ = allocator
            .answer((2, false), Some(RO), &[], Some(kept_only), |_| None, |_| 0)
            .expect("snapshot replace");
        assert_eq!(allocator.running_owner_reach_in(RO, &running), 0);
        assert!(!allocator.any_owner_past(RO, 0, &running));
    }

    #[test]
    fn native_fixed_and_bulk_free_update_slabs_directly_preserving_placement_and_fixity() {
        const SLAB: u64 = 2 * MIB;

        let mut allocator = built_in(4 * SLAB);
        let stated = vec![
            page(0, MIB),
            page(SLAB, MIB),
            page(2 * SLAB, MIB),
            page(3 * SLAB, MIB),
        ];
        let _ = allocator
            .answer((1, true), None, &[], Some(stated.clone()), |_| None, |_| 0)
            .expect("snapshot on empty migrate");
        assert!(allocator.fixed(&stated, true).expect("fixed").is_empty());
        assert!(allocator.freed(&stated[1..2]).expect("freed").is_empty());

        let asked = allocator
            .answer((2, true), None, &[demand(SLAB)], None, |_| None, |_| 0)
            .expect("migrate after fixed/freed");
        assert_eq!(moves(asked), [], "surviving fixed pages must not move");

        let remaining = vec![stated[0], stated[2], stated[3]];
        assert!(allocator.freed(&remaining).expect("bulk free").is_empty());
        assert_eq!(allocator.usage(0).0, 0);

        let fresh = allocator
            .answer((3, false), None, &[demand(SLAB)], None, |_| None, |_| 0)
            .expect("allocate after bulk free");
        assert_eq!(offsets(fresh), vec![Some(0)]);
    }

    /// Custom Wasm `Allocator` soft state round-trips through `Allocator::{save_state, restore_state}`
    /// across independent allocator instances using unified `PolicyKind::Allocator`.
    #[test]
    fn custom_wasm_allocator_save_and_restore_state_roundtrips() {
        let default_reply = hlse::interface::output(&vec![0x11_u8, 0x22_u8]).unwrap();
        let default_len = default_reply.len();
        let default_hex: String = default_reply.iter().map(|b| format!("\\{b:02x}")).collect();
        let ok_unit = hlse::interface::output(&()).unwrap();
        let ok_unit_len = ok_unit.len();
        let ok_unit_hex: String = ok_unit.iter().map(|b| format!("\\{b:02x}")).collect();
        let wat = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "Allocator")
                (data (i32.const 32) "allocator")
                (data (i32.const 128) "{default_hex}")
                (data (i32.const 160) "{ok_unit_hex}")
                (global $len (mut i32) (i32.const 0))
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 512)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param i32) (param i32) (param $method i32)
                    (param i32) (param $in_len i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {save}))
                        (then
                            (if (i32.eqz (global.get $len))
                                (then
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 128)) (i64.const 32))
                                        (i64.extend_i32_u (i32.const {default_len})))))
                                (else
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 511)) (i64.const 32))
                                        (i64.extend_i32_u (i32.add (global.get $len) (i32.const 1)))))))))
                    (if (i32.eq (local.get $method) (i32.const {restore}))
                        (then
                            (global.set $len (local.get $in_len))
                            (return (i64.or
                                (i64.shl (i64.extend_i32_u (i32.const 160)) (i64.const 32))
                                (i64.extend_i32_u (i32.const {ok_unit_len}))))))
                    (unreachable))
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register
                        (i32.const 0) (i32.const 9)
                        (i32.const 32) (i32.const 9)
                        (i32.const 1) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            save = registry::PolicyKind::Allocator.save_method(),
            restore = registry::PolicyKind::Allocator.restore_method(),
        );
        let module = Module::new(&wat::parse_str(&wat).expect("allocator wat parses"))
            .expect("allocator wasm compiles");
        let fuel = proto::config::DEFAULT_SCHEDULE_FUEL.get();
        let mut alloc1 = Allocator::new(
            Some(module.clone()),
            Records::default(),
            (fuel, 1, 0),
            vec![],
            vec![],
        )
        .expect("alloc1 opens");
        assert_eq!(alloc1.save_state(), vec![0x11, 0x22]);

        let updated = b"allocator-epoch-state".to_vec();
        alloc1.restore_state(&updated);
        let saved = alloc1.save_state();
        assert_eq!(saved, updated);

        let mut alloc2 = Allocator::new(
            Some(module),
            Records::default(),
            (fuel, 1, 0),
            vec![],
            vec![],
        )
        .expect("alloc2 opens");
        alloc2.restore_state(&saved);
        assert_eq!(alloc2.save_state(), updated);
    }

    /// A custom WebAssembly allocator returning an offset that overlaps any active hole fence
    /// fails immediately with `Fault::Illegal` via the existing illegal-answer rule (no fallback).
    #[test]
    fn custom_wasm_allocator_violating_hole_fence_faults_as_illegal() {
        const SLAB: u64 = 2 * MIB;
        let placed_reply = hlse::interface::output(&vec![Some(2 * SLAB)]).unwrap();
        let placed_len = placed_reply.len();
        let placed_hex: String = placed_reply.iter().map(|b| format!("\\{b:02x}")).collect();
        let ok_unit = hlse::interface::output(&()).unwrap();
        let ok_unit_len = ok_unit.len();
        let ok_unit_hex: String = ok_unit.iter().map(|b| format!("\\{b:02x}")).collect();
        let wat = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "Allocator")
                (data (i32.const 32) "allocator")
                (data (i32.const 128) "{placed_hex}")
                (data (i32.const 192) "{ok_unit_hex}")
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 512)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param i32) (param i32) (param $method i32)
                    (param i32) (param i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {allocate}))
                        (then
                            (return (i64.or
                                (i64.shl (i64.extend_i32_u (i32.const 128)) (i64.const 32))
                                (i64.extend_i32_u (i32.const {placed_len}))))))
                    (return (i64.or
                        (i64.shl (i64.extend_i32_u (i32.const 192)) (i64.const 32))
                        (i64.extend_i32_u (i32.const {ok_unit_len})))))
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register
                        (i32.const 0) (i32.const 9)
                        (i32.const 32) (i32.const 9)
                        (i32.const 1) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            allocate = hlse::abi::allocator::ALLOCATE,
        );
        let module = Module::new(&wat::parse_str(&wat).expect("allocator wat parses"))
            .expect("allocator wasm compiles");
        let fuel = proto::config::DEFAULT_SCHEDULE_FUEL.get();
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes: 4 * SLAB,
            pages: vec![(SLAB, SLAB)],
            granularity: SLAB,
            fenced: Vec::new(),
        };
        let mut allocator = Allocator::new(
            Some(module),
            Records::default(),
            (fuel, 1, 0),
            vec![arena],
            vec![Some(0)],
        )
        .expect("custom allocator opens");
        allocator.set_fences(0, vec![(2 * SLAB, 3 * SLAB)]);

        let err = allocator
            .answer((1, false), Some(0), &[demand(SLAB)], None, |_| None, |_| 0)
            .expect_err("placing inside a fenced hole must fault as Illegal");
        assert!(
            matches!(err, Fault::Illegal(_)),
            "expected Fault::Illegal, got {err:?}"
        );
    }

    /// `Allocator::relocate` proposes all queued alias moves in one `migrate` upcall regardless of
    /// `copy_budget`, re-proposes unstarted moves after `forget_unstarted`, signals `drained` when
    /// all source pages past `new_bytes` are freed, and clears its relocation cap on `resized`.
    #[test]
    fn relocate_proposes_all_moves_retries_unstarted_drains_and_clears_cap_on_resize() {
        const SLAB: u64 = 2 * MIB;
        let mut allocator = built_in(6 * SLAB);
        allocator.set_copy_budget(MIB);
        allocator.set_fences(0, vec![(2 * SLAB, 3 * SLAB), (4 * SLAB, 5 * SLAB)]);

        // Fill owned slabs 0, 1, 3, and 5 (2 pages of 1 MiB each per slab = 8 pages).
        let demands: Vec<runtime::Demand> = (0..8).map(|_| demand(MIB)).collect();
        let placed = offsets(
            allocator
                .answer((1, false), Some(0), &demands, None, |_| None, |_| 0)
                .expect("allocate across owned slabs"),
        );
        assert!(placed.iter().all(Option::is_some));
        let slab5_offsets: Vec<u64> = placed
            .iter()
            .flatten()
            .copied()
            .filter(|&off| off >= 5 * SLAB)
            .collect();
        assert_eq!(slab5_offsets.len(), 2);

        let (drained_tx, drained_rx) = crossbeam_channel::bounded(1);
        let has_moves = allocator
            .relocate(
                0,
                4 * SLAB,
                vec![(5 * SLAB, 6 * SLAB, 3 * SLAB)],
                drained_tx,
            )
            .expect("relocate");
        assert!(has_moves);
        assert!(!allocator.migrates_nothing(Some(0)));
        assert!(drained_rx.try_recv().is_err());

        // First migrate upcall proposes BOTH moves in one batch even though `copy_budget == MIB`.
        let first = moves(
            allocator
                .answer((2, true), Some(0), &[], None, |_| None, |_| 0)
                .expect("first migrate"),
        );
        assert_eq!(first.len(), 2);
        for (src, to) in &first {
            let runtime::Location::Page(dst) = to else {
                panic!("expected arena destination");
            };
            assert!(allocator.is_alias_move(src, to));
            assert_eq!(dst.offset + 3 * SLAB, src.offset);
        }

        // Neither move started (`forget_unstarted` on next upcall): both are re-proposed!
        let retried = moves(
            allocator
                .answer((3, true), Some(0), &[], None, |_| None, |_| 0)
                .expect("retry migrate after unstarted"),
        );
        assert_eq!(retried.len(), 2);

        // Confirm both moves started and free their source pages: `drained` fires!
        let mut sources = Vec::new();
        for (src, to) in &retried {
            allocator.moving(src, to).expect("confirm move started");
            sources.push(*src);
        }
        assert!(drained_rx.try_recv().is_err());
        assert!(allocator.freed(&sources).expect("freed sources").is_empty());
        assert_eq!(drained_rx.try_recv(), Ok(()));

        // Phase 3 resize shrinks to `4 * SLAB` and clears the relocation cap; a subsequent grow to
        // `5 * SLAB` allows placing new pages in slab 4.
        allocator.resized(0, 4 * SLAB).expect("shrink to 4 slabs");
        allocator.resized(0, 5 * SLAB).expect("grow to 5 slabs");
        let after_grow = offsets(
            allocator
                .answer((4, false), Some(0), &[demand(MIB)], None, |_| None, |_| 0)
                .expect("allocate after grow"),
        );
        assert_eq!(after_grow, vec![Some(4 * SLAB)]);
    }

    #[test]
    fn native_reach_past_and_resize_skip_sparse_trailing_free_cells_accurately() {
        const CELL: u64 = 64 * 1024;
        const SPAN2: u64 = 2 * CELL;
        const TOTAL_CELLS: u64 = 131_072; // 8 GiB / 64 KiB (2048 bitmap words)
        const TOTAL_BYTES: u64 = TOTAL_CELLS * CELL;

        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes: TOTAL_BYTES,
            pages: vec![(CELL, CELL), (SPAN2, SPAN2)],
            granularity: CELL,
            fenced: Vec::new(),
        };
        let mut allocator = Allocator::new(
            None,
            Records::default(),
            (
                proto::config::DEFAULT_SCHEDULE_FUEL.get(),
                TEST_INTERVAL,
                TEST_COPY_BUDGET,
            ),
            vec![arena],
            Vec::new(),
        )
        .expect("native allocator");

        // Place 70 single-cell pages near the front (crossing word 0/1 boundary) and a 2-cell
        // page straddling cell 63..65 via an explicit adopted tail page later.
        let demands: Vec<_> = (0..70).map(|_| demand(CELL)).collect();
        let placed = offsets(
            allocator
                .answer((1, false), Some(0), &demands, None, |_| None, |_| 0)
                .expect("place leading pages"),
        );
        assert_eq!(placed.len(), 70);
        let lead_last = placed.last().copied().flatten().expect("last leading page");
        assert_eq!(allocator.reach(0), (lead_last + CELL, CELL));

        // Adopt the 70 leading pages plus a held 2-cell page near the far end across a
        // non-aligned word boundary.
        let tail_offset = (TOTAL_CELLS - 19) * CELL;
        let tail_page = runtime::Page {
            arena: 0,
            offset: tail_offset,
            bytes: SPAN2,
        };
        let mut held: Vec<_> = placed
            .iter()
            .flatten()
            .map(|&offset| runtime::Page {
                arena: 0,
                offset,
                bytes: CELL,
            })
            .collect();
        held.push(tail_page);
        allocator
            .answer((2, false), Some(0), &[], Some(held), |_| None, |_| 0)
            .expect("adopt leading and tail pages");
        assert_eq!(allocator.reach(0), (tail_offset + SPAN2, SPAN2));
        assert_eq!(allocator.past_unowned_in(0, lead_last + CELL, &[]), 1);
        assert_eq!(
            allocator.tail_pages_past_bound(0, tail_offset + CELL),
            BTreeMap::from([(SPAN2, 1)])
        );

        // Free the tail page: ~131K trailing free cells remain; reach(), past_unowned_in(), and
        // tail_pages_past_bound() must skip trailing empty bitmap words and remain exact.
        allocator.freed(&[tail_page]).expect("free tail page");
        assert_eq!(allocator.reach(0), (lead_last + CELL, CELL));
        assert_eq!(allocator.past_unowned_in(0, lead_last + CELL, &[]), 0);
        assert_eq!(allocator.past_unowned_in(0, 63 * CELL, &[]), 7);
        assert_eq!(
            allocator.tail_pages_past_bound(0, 63 * CELL),
            BTreeMap::from([(CELL, 7)])
        );

        // Shrink quota right through the leading run boundary (cell 64) and back up: verify
        // resize() updates open/live counts cleanly and keeps reach() exact.
        allocator.resized(0, 64 * CELL).expect("shrink to 64 cells");
        assert_eq!(allocator.reach(0), (lead_last + CELL, CELL));
        allocator
            .resized(0, TOTAL_BYTES)
            .expect("regrow to full bytes");
        assert_eq!(allocator.reach(0), (lead_last + CELL, CELL));
        assert_eq!(allocator.past_unowned_in(0, 63 * CELL, &[]), 7);
    }
}
