//! Per-rank page tables ([`PageTable<B: PageTableStorage>`]): host buffer-pool authority
//! and static-dispatched device/meta storage backends ([`TableRingStorage`], [`LinearTableStorage`],
//! [`MetaTableStorage`], [`DeviceTableStorage`], and [`HostTableStorage`]).
//!
//! The buffer pool in the Storage Server is the authority for every block a request holds and
//! where each of its pages lies. [`PageTable`] keeps the rank's host copy of what buffer-pool
//! completions and stamped requests state, and synchronizes dense GPU page tables and merged
//! per-step descriptors ([`StepDescView`]) through [`PageTableStorage`] with zero intermediate
//! `Change`/`Origin` queues and zero steady-state per-step heap allocations.
//!
//! ## Control-plane obligations
//!
//! | Method | Obligation |
//! | --- | --- |
//! | [`PageTable::map`] | An entry exists only as pages a completion gave at the requested position; writable only from `Place`, `Cloned`, or `Imported`. Load/clone destinations enter only after `Finish` responds. |
//! | [`PageTable::apply_request`] | `Release`, `Detach`, and `Lend` remove entries; `Commit` and `Replicate` make entries read-only and clear any pending reset; failed unstarted copies are dropped. |
//! | [`PageTable::pages`], [`PageTable::writable`] | Single authoritative source for kernel addresses and write checks. |
//! | [`PageTable::pending`], [`PageTable::mark_written`] | Borrowed dirty entries pending device sync until every runner succeeds; failed writes remain pending whole for retry. |
//! | [`PageTable::queued_copies`], [`PageTable::start_copy`] | Each copy starts once with the batch that takes it. |
//! | [`PageTable::start_moves`], [`PageTable::moved`] | Repoints entries and queued copies only once the move's copy was issued, keeping `carried` translations until `Freed`. |

mod storage;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::RangeInclusive;

use ::storage::runtime::{
    Completion, GroupId, Location, OwnerId, Page, Request, RequestId, Stamps,
};
use platform::{DeviceId, Event, Pending, Stream};
use tensor::Tensor;

pub use self::storage::{
    AppendedStepData, AppendedStepView, DEFAULT_QUEUE_DEPTH, DenseTableMirror, DeviceTableStorage,
    HostTableStorage, LinearTableStorage, MetaTableStorage, PageTableStorage, StepDescData,
    StepDescShape, StepDescView, TableRingStorage, WordWrite,
};
pub(crate) use self::storage::{NO_PAGE, STAGING_BYTES, StepDescLayout, TableRing};
use crate::error::{Error, Result};
use crate::storage::pool::layout::CacheLayout;

/// Borrowed view of one pending host position update in [`PageTable::pending`].
///
/// Replaces the old heap-allocated `Vec<Change>` / `Origin` intermediate queue: runners and
/// [`KvStorage`](super::KvStorage) inspect pending updates directly without cloning page
/// vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingEntry<'a> {
    /// The slot whose table changed.
    pub slot: u32,
    /// The class of the table.
    pub class: u8,
    /// The position in the slot's table of the class: an appended context's block index, or an
    /// overwritten context's state column.
    pub position: u32,
    /// The block's pages in the rank's mapped regions, in order; empty when the position holds no
    /// entry.
    pub pages: &'a [Page],
    /// Whether a batch may write this entry. Always false when `pages` is empty.
    pub writable: bool,
    /// Whether the pages were newly placed by `Place` since [`PageTable::mark_written`] and remain
    /// writable: per-page state (written flags, scales) is reset before a batch addresses them.
    pub reset: bool,
    /// Whether an import's copies filled the pages since [`PageTable::mark_written`]: per-page
    /// written flags are raised so E4M3 writes preserve imported scales.
    pub imported: bool,
}

/// One validated single-page entry written into a [`PageTable`]'s dense GPU mirror and device
/// storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableEntry {
    pub slot: u32,
    pub class: u8,
    pub position: u32,
    /// Block page in arena offsets, or `None` to clear the entry.
    pub page: Option<Page>,
    /// Whether a batch may write this entry. Ignored (cleared to `0`) when `page` is `None`.
    pub writable: bool,
}

/// The copies the rank runs for one request: a `Load`, `Clone`, `Store`, `Save`, or `Restore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCopy {
    /// The request that started the copies, which their `Finish` names.
    pub request: RequestId,
    /// Each copy, from a page to a page of as many bytes, in completion order. Empty when every
    /// copy lies in other ranks' storage.
    pub pages: Vec<(Page, Page)>,
    /// Source and destination encodings when they differ (`storage::runtime::Completion::Copy`).
    pub encodings: Option<([u8; 32], [u8; 32])>,
}

/// One move of a page the buffer pool asked for (`storage::runtime::Completion::Move`): the
/// page's bytes are copied to `to`, behind every batch that reads the page, and every entry that
/// names `page` names `to` from then on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageMove {
    /// The move's number, which its `Moved` names.
    pub id: u64,
    /// The page as the tables name it now.
    pub page: Page,
    /// Its new place, in the same arena or another.
    pub to: Page,
    /// Whether the rank copies the page: its own storage holds both places.
    pub copies: bool,
    /// Whether the rank can carry the move out: it maps both places, or neither.
    pub possible: bool,
}

/// A position of the tables: its slot, its class, and its position in the class.
type Position = (u32, u8, u32);

/// An entry of one slot's tables as a completion gives it: class, position, reached pages, and
/// whether writable.
type Entry = (u8, u32, Vec<Page>, bool);

/// The encoding a copy reads and the encoding of the class it writes.
type Encodings = ([u8; 32], [u8; 32]);

/// Authoritative host entry stored at `(slot, class, position)`.
struct HostEntry {
    pages: Vec<Page>,
    writable: bool,
    owner: OwnerId,
    /// Set by `Place`; cleared by `Commit`/`Replicate` or `mark_written`.
    reset: bool,
    /// Set by `Imported`; cleared by `mark_written`.
    imported: bool,
}

/// Host-side buffer-pool protocol authority: slot ownership, logical entries, copy/move queues,
/// and pending dirty positions.
struct HostAuthority {
    group: GroupId,
    /// Mapped region numbers -> one rank's part bytes per unit.
    regions: BTreeMap<u8, u64>,
    /// Region numbers that back a hardware read-only `ImmutableArena` (`kv_ro`) in dual-arena
    /// mode. Any page residing in or moved into one of these regions is permanently read-only
    /// (`writable = false`, `reset = false`) for every slot that references it.
    immutable_regions: BTreeSet<u8>,
    /// Per host region number, the rank's host part bit in `Completion::Copy::parts`.
    parts: HashMap<u8, Option<u32>>,
    /// Pages per block of each class (0 for unit-based classes).
    shapes: Vec<usize>,
    /// Owner -> `(slot, attached_to_group)`.
    slots: HashMap<OwnerId, (u32, bool)>,
    /// `(slot, class, position)` -> authoritative host entry (every page lies in `self.regions`).
    entries: BTreeMap<Position, HostEntry>,
    /// `(arena, offset)` -> all positions currently naming this page.
    named: HashMap<(u32, u64), BTreeSet<Position>>,
    /// Positions modified since [`Self::mark_written`], in deterministic order.
    dirty: BTreeSet<Position>,
    /// Unstarted copies, oldest first, with total moved bytes.
    queued: VecDeque<(BlockCopy, u64)>,
    /// Unstarted moves, oldest first.
    moves: VecDeque<PageMove>,
    /// Old `(arena, offset)` -> new page for moves carried out before the pool emits `Freed`.
    carried: HashMap<(u32, u64), Page>,
    /// Pending `Load`/`Clone` destinations: request -> `(owner, finish_applied, entries)`.
    destinations: HashMap<RequestId, (OwnerId, bool, Vec<Entry>)>,
}

impl Default for HostAuthority {
    fn default() -> Self {
        Self {
            group: GroupId(0),
            regions: BTreeMap::new(),
            immutable_regions: BTreeSet::new(),
            parts: HashMap::new(),
            shapes: Vec::new(),
            slots: HashMap::new(),
            entries: BTreeMap::new(),
            named: HashMap::new(),
            dirty: BTreeSet::new(),
            queued: VecDeque::new(),
            moves: VecDeque::new(),
            carried: HashMap::new(),
            destinations: HashMap::new(),
        }
    }
}

/// Per-rank page table parameterized over its storage backend [`PageTableStorage`].
///
/// - `PageTable` (default `PageTable<HostTableStorage>`) is the zero-overhead host authority owned
///   by worker threads and passed to runners.
/// - `PageTable<MetaTableStorage>`, `PageTable<TableRingStorage>`, `PageTable<LinearTableStorage>`,
///   and `PageTable<DeviceTableStorage>` pair the host metadata authority with a dense GPU mirror
///   and static-dispatched device/meta storage backend.
pub struct PageTable<B: PageTableStorage = HostTableStorage> {
    host: HostAuthority,
    mirror: B::Mirror,
    storage: B,
}

/// The position `index` places after `at`.
fn position(at: u32, index: usize) -> Result<u32> {
    u32::try_from(index)
        .ok()
        .and_then(|index| at.checked_add(index))
        .ok_or_else(|| {
            Error::Invalid(format!(
                "a completion states {index} blocks after position {at}, past the last position"
            ))
        })
}

/// Whether `page` is valid: positive bytes and non-overflowing end offset.
fn check_page(page: &Page) -> Result<()> {
    if page.bytes == 0 || page.offset.checked_add(page.bytes).is_none() {
        return Err(Error::Invalid(format!(
            "a completion states {} bytes from byte {} of arena {}, which is no page",
            page.bytes, page.offset, page.arena
        )));
    }
    Ok(())
}

/// Whether `slot` matches the completion's stated non-zero slot.
fn check_stated(slot: u32, stated: u32) -> Result<()> {
    if slot != stated || slot == 0 {
        return Err(Error::Invalid(format!(
            "a completion that states slot {stated} is mapped under slot {slot}"
        )));
    }
    Ok(())
}

/// The arena number of `page` as a region number.
fn region(page: &Page) -> Option<u8> {
    u8::try_from(page.arena).ok()
}

/// Splits host units into page-by-page sources and destinations for `keys` keys.
fn split_units(from: &[Page], to: &[Page], keys: usize) -> Option<(Vec<Page>, Vec<Page>)> {
    if from.len() == to.len() {
        return Some((from.to_vec(), to.to_vec()));
    }
    if keys == 0 {
        return None;
    }
    let split = |units: &[Page], pages: &[Page]| -> Option<Vec<Page>> {
        let shape = pages.len() / keys;
        let mut out = Vec::with_capacity(pages.len());
        for (unit, block) in units.iter().zip(pages.chunks(shape)) {
            let mut offset = 0u64;
            for page in block {
                out.push(Page {
                    arena: unit.arena,
                    offset: unit.offset.checked_add(offset)?,
                    bytes: page.bytes,
                });
                offset = offset.checked_add(page.bytes)?;
            }
            if offset > unit.bytes {
                return None;
            }
        }
        Some(out)
    };
    if to.len() == keys && from.len().is_multiple_of(keys) {
        return Some((from.to_vec(), split(to, from)?));
    }
    if from.len() == keys && to.len().is_multiple_of(keys) {
        return Some((split(from, to)?, to.to_vec()));
    }
    None
}

impl PageTable<HostTableStorage> {
    /// Creates an empty host-only page table for a rank of `group` mapping `regions` (region
    /// number -> part bytes per unit) over classes with `shapes` pages per block.
    pub fn new(group: GroupId, regions: &[(u8, u64)], shapes: &[usize]) -> Self {
        Self {
            host: HostAuthority {
                group,
                regions: regions.iter().copied().collect(),
                shapes: shapes.to_vec(),
                ..HostAuthority::default()
            },
            mirror: (),
            storage: HostTableStorage,
        }
    }

    /// Logical bytes of dense page tables for `layout`, `slots` request slots, and `width` blocks
    /// per row.
    pub(crate) fn bytes(layout: &CacheLayout, slots: u32, width: u32) -> u64 {
        DenseTableMirror::bytes(layout, slots, width)
    }

    /// Exact physical GPU bytes mapped by a [`TableRing`] of depth `queue_depth.max(1) + 1` at
    /// VMM `granularity` (zero estimation).
    pub(crate) fn ring_bytes(
        layout: &CacheLayout,
        slots: u32,
        width: u32,
        step_desc: StepDescShape,
        queue_depth: usize,
        granularity: u64,
    ) -> u64 {
        let tables_bytes = DenseTableMirror::bytes(layout, slots, width);
        let desc_bytes = StepDescLayout::new(layout, width, step_desc)
            .map_or(0, |desc| desc.total_bytes() as u64);
        TableRing::exact_mapped_bytes(tables_bytes, desc_bytes, queue_depth, granularity)
    }

    /// Builds the `Request::Moved` reporting `moved` carried out (`ok`) after `after`.
    pub(crate) fn moved_request(moved: &PageMove, ok: bool, after: Stamps) -> Request {
        Request::Moved {
            id: moved.id,
            ok,
            after,
        }
    }
}

impl PageTable<MetaTableStorage> {
    /// Creates a meta page table over `layout` for `slots` request slots and `width` blocks per
    /// row, producing aligned `ops::meta_at` tensors with zero device allocations.
    pub fn meta(layout: &CacheLayout, slots: u32, width: u32) -> Result<Self> {
        let mirror = DenseTableMirror::new(layout, slots, width)?;
        Ok(Self {
            host: HostAuthority::default(),
            mirror,
            storage: MetaTableStorage,
        })
    }

    /// Attaches host buffer-pool protocol metadata (`group`, `regions`, `shapes`) to this meta
    /// page table so it can be driven directly via [`Self::map`] / [`Self::apply_request`] and
    /// [`Self::flush`].
    #[cfg(test)]
    pub(crate) fn with_authority(
        mut self,
        group: GroupId,
        regions: &[(u8, u64)],
        shapes: &[usize],
    ) -> Self {
        self.host.group = group;
        self.host.regions = regions.iter().copied().collect();
        self.host.shapes = shapes.to_vec();
        self
    }
}

impl PageTable<TableRingStorage> {
    /// Opens a hardware write-protected [`TableRing`]-backed page table with default queue depth
    /// and no merged `StepDesc` reservation.
    #[cfg(test)]
    pub(crate) fn open(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        Self::open_ring(
            layout,
            (slots, width),
            StepDescShape::default(),
            DEFAULT_QUEUE_DEPTH,
            (device, stream),
            staging,
        )
    }

    /// Opens a hardware write-protected [`TableRing`]-backed page table of depth
    /// `queue_depth.max(1) + 1`, optionally carrying merged [`StepDescShape`] buffers.
    pub fn open_ring(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        step_desc: StepDescShape,
        queue_depth: usize,
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let mirror = DenseTableMirror::new(layout, slots, width)?;
        let storage = TableRingStorage::open(
            &mirror,
            layout,
            (slots, width),
            step_desc,
            queue_depth,
            (device, stream),
            staging,
        )?;
        Ok(Self {
            host: HostAuthority::default(),
            mirror,
            storage,
        })
    }
}

impl PageTable<LinearTableStorage> {
    /// Opens a linear device-backed page table (`write_protection = "off"`).
    pub fn open_linear(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let mirror = DenseTableMirror::new(layout, slots, width)?;
        let storage =
            LinearTableStorage::open(&mirror, layout, (slots, width), (device, stream), staging)?;
        Ok(Self {
            host: HostAuthority::default(),
            mirror,
            storage,
        })
    }
}

impl PageTable<DeviceTableStorage> {
    /// Creates a runtime-dispatched meta page table for `KvStorage::meta`.
    pub(crate) fn meta_device(layout: &CacheLayout, slots: u32, width: u32) -> Result<Self> {
        let mirror = DenseTableMirror::new(layout, slots, width)?;
        Ok(Self {
            host: HostAuthority::default(),
            mirror,
            storage: DeviceTableStorage::Meta(MetaTableStorage),
        })
    }

    /// Opens a runtime-dispatched hardware write-protected [`TableRing`] page table.
    pub(crate) fn open_ring_device(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        step_desc: StepDescShape,
        queue_depth: usize,
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let table = PageTable::<TableRingStorage>::open_ring(
            layout,
            (slots, width),
            step_desc,
            queue_depth,
            (device, stream),
            staging,
        )?;
        Ok(Self {
            host: table.host,
            mirror: table.mirror,
            storage: DeviceTableStorage::Ring(Box::new(table.storage)),
        })
    }

    /// Opens a runtime-dispatched unprotected linear page table (`write_protection = "off"`).
    pub(crate) fn open_linear_device(
        layout: &CacheLayout,
        (slots, width): (u32, u32),
        (device, stream): (DeviceId, &Stream),
        staging: usize,
    ) -> Result<Self> {
        let table = PageTable::<LinearTableStorage>::open_linear(
            layout,
            (slots, width),
            (device, stream),
            staging,
        )?;
        Ok(Self {
            host: table.host,
            mirror: table.mirror,
            storage: DeviceTableStorage::Linear(table.storage),
        })
    }
}

impl<B: PageTableStorage> PageTable<B> {
    /// Sets per-host-region copy part bits (`storage::runtime::Group::parts`).
    pub(crate) fn with_parts(mut self, parts: &[(u8, Option<u32>)]) -> Self {
        self.host.parts = parts.iter().copied().collect();
        self
    }

    /// Declares which mapped region numbers are hardware read-only `ImmutableArena` (`kv_ro`)
    /// regions in dual-arena mode so [`Self::map`] and [`Self::moved`] preserve the read-only
    /// invariant across multi-slot imports and `kv_rw -> kv_ro` publication moves.
    pub(crate) fn with_immutable_regions(mut self, regions: &[u8]) -> Self {
        self.host.immutable_regions = regions.iter().copied().collect();
        self
    }

    /// Registers dynamically attached temporary switch-time host regions and their per-rank copy
    /// part bits so [`Self::map`] admits both device->host `Store` and host->device `Load` copies
    /// over those regions.
    pub(crate) fn attach_host_regions(
        &mut self,
        regions: &[(u8, u64)],
        parts: &[(u8, Option<u32>)],
    ) {
        for &(region, part_bytes) in regions {
            self.host.regions.insert(region, part_bytes);
        }
        for &(region, bit) in parts {
            self.host.parts.insert(region, bit);
        }
    }

    /// Removes detached temporary switch-time host regions from this rank's mapped region table.
    pub(crate) fn detach_host_regions(&mut self, regions: &[u8]) {
        for region in regions {
            self.host.regions.remove(region);
            self.host.parts.remove(region);
        }
    }

    /// The worker group whose rank this page table belongs to.
    pub(crate) fn group(&self) -> GroupId {
        self.host.group
    }

    /// The slot under which `owner`'s entries are kept; `None` if unknown.
    pub(crate) fn slot(&self, owner: OwnerId) -> Option<u32> {
        self.host.slots.get(&owner).map(|(slot, _)| *slot)
    }

    /// Pages of the block at `(slot, class, position)` in this rank's mapped storage; empty when
    /// absent.
    pub(crate) fn pages(&self, slot: u32, class: u8, position: u32) -> &[Page] {
        self.host
            .entries
            .get(&(slot, class, position))
            .map_or(&[], |entry| entry.pages.as_slice())
    }

    /// Borrowed pages of the block at `(slot, class, position)` in this rank's mapped storage, or
    /// `None` when absent. Zero heap allocation.
    pub(crate) fn own(&self, slot: u32, class: u8, position: u32) -> Option<&[Page]> {
        let pages = self.pages(slot, class, position);
        (!pages.is_empty()).then_some(pages)
    }

    /// Whether a batch may write `(slot, class, position)`.
    pub fn writable(&self, slot: u32, class: u8, position: u32) -> bool {
        self.host
            .entries
            .get(&(slot, class, position))
            .is_some_and(|entry| entry.writable)
    }

    /// Entries of `slot` in `class` held in this rank's mapped storage, in position order.
    pub fn entries(&self, slot: u32, class: u8) -> impl Iterator<Item = (u32, &[Page])> + '_ {
        self.host
            .entries
            .range((slot, class, 0)..=(slot, class, u32::MAX))
            .filter_map(|(&(_, _, pos), entry)| {
                (!entry.pages.is_empty()).then_some((pos, entry.pages.as_slice()))
            })
    }

    /// Whether any host entry changed since [`Self::mark_written`].
    pub(crate) fn has_pending(&self) -> bool {
        !self.host.dirty.is_empty()
    }

    /// Number of host positions changed since [`Self::mark_written`].
    pub(crate) fn pending_len(&self) -> usize {
        self.host.dirty.len()
    }

    /// Borrowed iterator over every position changed since [`Self::mark_written`], in deterministic
    /// `(slot, class, position)` order, with zero heap allocations.
    pub fn pending(&self) -> impl Iterator<Item = PendingEntry<'_>> + '_ {
        self.host.dirty.iter().map(|&(slot, class, position)| {
            match self.host.entries.get(&(slot, class, position)) {
                Some(entry) => PendingEntry {
                    slot,
                    class,
                    position,
                    pages: entry.pages.as_slice(),
                    writable: entry.writable,
                    reset: entry.reset && entry.writable,
                    imported: entry.imported,
                },
                None => PendingEntry {
                    slot,
                    class,
                    position,
                    pages: &[],
                    writable: false,
                    reset: false,
                    imported: false,
                },
            }
        })
    }

    /// Marks every currently pending host position written once all runners succeeded.
    pub(crate) fn mark_written(&mut self) {
        for key in std::mem::take(&mut self.host.dirty) {
            if let Some(entry) = self.host.entries.get_mut(&key) {
                entry.reset = false;
                entry.imported = false;
            }
        }
    }

    /// Copies no batch has started, oldest first, with their total moved bytes.
    pub(crate) fn queued_copies(&self) -> impl Iterator<Item = (&BlockCopy, u64)> + '_ {
        self.host.queued.iter().map(|(copy, bytes)| (copy, *bytes))
    }

    /// Takes the oldest unstarted copy for the batch about to launch.
    pub(crate) fn start_copy(&mut self) -> Option<BlockCopy> {
        self.host.queued.pop_front().map(|(copy, _)| copy)
    }

    /// Whether page moves wait for a batch to carry them out.
    pub(crate) fn has_moves(&self) -> bool {
        !self.host.moves.is_empty()
    }

    /// Takes the oldest moves admitted together under `budget` (a move larger than `budget` starts
    /// alone).
    pub(crate) fn start_moves(&mut self, budget: u64) -> Vec<PageMove> {
        let mut started = Vec::new();
        let mut bytes: u64 = 0;
        while let Some(next) = self.host.moves.front() {
            let after = bytes.saturating_add(next.page.bytes);
            if !started.is_empty() && after > budget {
                break;
            }
            bytes = after;
            started.extend(self.host.moves.pop_front());
        }
        started
    }

    /// Records whether `moved` was carried out (`ok`): repoints every entry, queued copy, pending
    /// destination, and `carried` translation when `ok`, marking repointed entries dirty without
    /// altering their reset/imported state — except when `moved.to` resides in a hardware
    /// read-only `ImmutableArena` (`kv_ro`), in which case every repointed entry becomes read-only
    /// (`writable = false`, `reset = false`) so multi-slot imports sharing a block published via
    /// `kv_rw -> kv_ro` never emit a writable entry targeting `ImmutableArena`.
    pub(crate) fn moved(&mut self, moved: &PageMove, ok: bool) {
        if !ok {
            return;
        }
        let published_ro = self.is_immutable_page(&moved.to);

        for to in self.host.carried.values_mut() {
            if *to == moved.page {
                *to = moved.to;
            }
        }
        self.host
            .carried
            .insert((moved.page.arena, moved.page.offset), moved.to);

        let repoint = |page: &mut Page| {
            if *page == moved.page {
                *page = moved.to;
            }
        };
        for (copy, _) in &mut self.host.queued {
            for (source, target) in &mut copy.pages {
                repoint(source);
                repoint(target);
            }
        }
        for (_, _, entries) in self.host.destinations.values_mut() {
            for (_, _, pages, writable) in entries {
                let mut repointed = false;
                for page in pages.iter_mut() {
                    if *page == moved.page {
                        *page = moved.to;
                        repointed = true;
                    }
                }
                if repointed && published_ro {
                    *writable = false;
                }
            }
        }

        let Some(positions) = self
            .host
            .named
            .remove(&(moved.page.arena, moved.page.offset))
        else {
            return;
        };

        for key in &positions {
            if let Some(entry) = self.host.entries.get_mut(key) {
                let mut repointed = false;
                for page in entry.pages.iter_mut().filter(|page| **page == moved.page) {
                    *page = moved.to;
                    repointed = true;
                }
                if repointed && published_ro {
                    entry.writable = false;
                    entry.reset = false;
                }
                self.host.dirty.insert(*key);
            }
        }
        self.host
            .named
            .entry((moved.to.arena, moved.to.offset))
            .or_default()
            .extend(positions);
    }

    /// Applies one buffer-pool `(request, completion)` pair to the host authority.
    pub(crate) fn map(
        &mut self,
        slot: u32,
        id: RequestId,
        request: Option<&Request>,
        completion: &Completion,
    ) -> Result<()> {
        let Some(request) = request else {
            return match completion {
                Completion::Move { id, page, to, .. } => self.queue_move(*id, *page, *to),
                Completion::Freed { pages } => {
                    self.check_freed(pages)?;
                    self.forget_carried(pages);
                    Ok(())
                }
                other => Err(Error::Invalid(format!(
                    "request {}: {other:?} responds to a request, and none is given",
                    id.0
                ))),
            };
        };

        match (request, completion) {
            (Request::Attach { owner, group }, Completion::Attached { slot: stated }) => {
                self.check_group(*group)?;
                check_stated(slot, *stated)?;
                self.check_attach(*owner, slot)?;

                self.host.slots.insert(*owner, (slot, true));
                Ok(())
            }

            (Request::Grow { group, items, .. }, Completion::Place { owner, blocks, .. }) => {
                self.check_group(*group)?;
                if !items.iter().any(|(item, _)| item == owner) {
                    return Err(Error::Invalid(format!(
                        "`Place` names owner {}, whom the `Grow` it responds to grows not",
                        owner.0
                    )));
                }

                let mut entries = Vec::with_capacity(blocks.len());
                for (class, position, pages) in blocks {
                    self.check_block(*class, pages)?;
                    let reached = self.reached(pages)?;
                    if !reached.is_empty() {
                        entries.push((*class, *position, reached, true));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, true, false);
                Ok(())
            }

            (
                Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Pinned { blocks, .. },
            ) => {
                if blocks.len() > keys.len() {
                    return Err(Error::Invalid(format!(
                        "`Pinned` states {} blocks for {} keys",
                        blocks.len(),
                        keys.len()
                    )));
                }

                let mut entries = Vec::with_capacity(blocks.len());
                for (index, block) in blocks.iter().enumerate() {
                    self.check_block(*class, block)?;
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((*class, position(*at, index)?, reached, false));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, false, false);
                Ok(())
            }

            (
                Request::Take {
                    owner,
                    class,
                    at,
                    count,
                    ..
                },
                Completion::Taken { blocks },
            ) => {
                if blocks.len() > *count as usize {
                    return Err(Error::Invalid(format!(
                        "`Taken` states {} blocks for {count} positions",
                        blocks.len()
                    )));
                }

                let mut entries = Vec::with_capacity(blocks.len());
                for (index, block) in blocks.iter().enumerate() {
                    self.check_block(*class, block)?;
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((*class, position(*at, index)?, reached, false));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, false, false);
                Ok(())
            }

            (Request::Import { owner, tables, .. }, Completion::Imported { pages }) => {
                let mut blocks = Vec::new();
                for &(class, at, count) in tables {
                    for index in 0..count {
                        blocks.push((class, at.saturating_add(index), self.shape(class)?));
                    }
                }
                let stated: usize = blocks.iter().map(|(.., shape)| shape).sum();
                let sized = blocks.iter().filter(|(.., shape)| *shape == 0).count();
                let share = match (pages.len().checked_sub(stated), sized) {
                    (Some(0), 0) => 0,
                    (Some(left), sized) if sized > 0 && left.is_multiple_of(sized) => left / sized,
                    _ => {
                        return Err(Error::Invalid(format!(
                            "`Imported` states {} pages for blocks of {stated} and {sized} blocks \
                             of units",
                            pages.len()
                        )));
                    }
                };
                for block in &mut blocks {
                    if block.2 == 0 {
                        block.2 = share;
                    }
                }

                let mut entries = Vec::with_capacity(blocks.len());
                let mut rest = pages.as_slice();
                for (class, position, shape) in blocks {
                    let (block, after) = rest.split_at(shape);
                    rest = after;
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        // Pages already residing in (or carried into) a hardware read-only
                        // `ImmutableArena` (`kv_ro`) enter read-only; uncommitted private blocks
                        // in `MutableArena` (`kv_rw`) remain writable.
                        let writable = !reached.iter().any(|page| self.is_immutable_page(page));
                        entries.push((class, position, reached, writable));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, false, true);
                Ok(())
            }

            (
                Request::Load {
                    owner, class, at, ..
                },
                Completion::Copy {
                    group,
                    keys,
                    from,
                    to,
                    encodings,
                    parts,
                },
            ) => self.queue(
                id,
                (*group, keys.len()),
                (from, to, *encodings, parts),
                Some((*owner, slot, *class, *at, false)),
            ),

            (
                Request::Clone {
                    owner, class, at, ..
                },
                Completion::Copy {
                    group,
                    keys,
                    from,
                    to,
                    encodings,
                    parts,
                },
            ) => self.queue(
                id,
                (*group, keys.len()),
                (from, to, *encodings, parts),
                Some((*owner, slot, *class, *at, true)),
            ),

            (
                Request::Store { .. } | Request::Save { .. } | Request::Restore { .. },
                Completion::Copy {
                    group,
                    keys,
                    from,
                    to,
                    encodings,
                    parts,
                },
            ) => self.queue(
                id,
                (*group, keys.len()),
                (from, to, *encodings, parts),
                None,
            ),

            (
                Request::Replicate {
                    owner,
                    class,
                    at,
                    group,
                    ..
                },
                Completion::Replicated { pages },
            ) => {
                self.check_group(*group)?;
                if pages.is_empty() {
                    return Err(Error::Invalid(format!(
                        "`Replicated` states no page for position {at} of class {class}"
                    )));
                }
                let reached = self.reached(pages)?;
                self.check_held(*owner, slot)?;

                if let Some(entry) = self.host.entries.get(&(slot, *class, *at))
                    && entry.owner == *owner
                    && entry.pages == reached
                {
                    return Ok(());
                }
                let entries = if reached.is_empty() {
                    Vec::new()
                } else {
                    vec![(*class, *at, reached, false)]
                };
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, false, false);
                Ok(())
            }

            (
                Request::Finish { copy, ok: true, .. },
                Completion::Loaded | Completion::Duplicate | Completion::Cloned,
            ) => self.fill(slot, *copy),

            (
                _,
                Completion::Attached { .. }
                | Completion::Place { .. }
                | Completion::Pinned { .. }
                | Completion::Taken { .. }
                | Completion::Imported { .. }
                | Completion::Copy { .. }
                | Completion::Cloned
                | Completion::Replicated { .. }
                | Completion::Move { .. }
                | Completion::Freed { .. },
            ) => Err(Error::Invalid(format!(
                "{completion:?} does not respond {request:?}"
            ))),

            _ => Ok(()),
        }
    }

    /// Applies one stamped buffer-pool request (`Release`, `Detach`, `Lend`, `Commit`,
    /// `Replicate`, `Moved`, or `Finish`) before the worker stamps and submits it.
    pub(crate) fn apply_request(&mut self, request: &Request) -> Result<()> {
        match request {
            Request::Release {
                owner,
                class,
                at,
                count,
                ..
            } => {
                if let (Some(slot), Some(further)) = (self.slot(*owner), count.checked_sub(1)) {
                    let last = at.saturating_add(further);
                    self.remove(*owner, (slot, *class, *at)..=(slot, *class, last));
                }
                Ok(())
            }

            Request::Detach { owner, .. } | Request::Lend { owner, .. } => {
                if let Some((slot, _)) = self.host.slots.remove(owner) {
                    self.remove(*owner, (slot, 0, 0)..=(slot, u8::MAX, u32::MAX));
                }
                self.host
                    .destinations
                    .retain(|_, (holder, ..)| holder != owner);
                Ok(())
            }

            Request::Commit {
                owner, class, at, ..
            }
            | Request::Replicate {
                owner, class, at, ..
            } => {
                let key = self.slot(*owner).map(|slot| (slot, *class, *at));
                let mut turned = false;
                if let Some(entry) = key.and_then(|key| self.host.entries.get_mut(&key))
                    && entry.owner == *owner
                {
                    turned = entry.writable;
                    entry.writable = false;
                    // Obligation 4: a committed entry is never reset by the next batch.
                    entry.reset = false;
                }
                if let Some(key) = key.filter(|_| turned) {
                    self.host.dirty.insert(key);
                }
                Ok(())
            }

            Request::Moved { .. } => Ok(()),

            Request::Finish { copy, ok: true, .. } => {
                if self
                    .host
                    .queued
                    .iter()
                    .any(|(queued, _)| queued.request == *copy)
                {
                    return Err(Error::Invalid(format!(
                        "a `Finish` reports copy {} as run, and no batch has started it",
                        copy.0
                    )));
                }

                if let Some((_, ended, _)) = self.host.destinations.get_mut(copy) {
                    *ended = true;
                }
                Ok(())
            }

            Request::Finish {
                copy, ok: false, ..
            } => {
                self.host
                    .queued
                    .retain(|(queued, _)| queued.request != *copy);

                let open = self
                    .host
                    .destinations
                    .get(copy)
                    .is_some_and(|(_, ended, _)| !ended);
                if open {
                    self.host.destinations.remove(copy);
                }
                Ok(())
            }

            other => Err(Error::Invalid(format!(
                "{other:?} is not a request a worker stamps"
            ))),
        }
    }

    fn shape(&self, class: u8) -> Result<usize> {
        self.host
            .shapes
            .get(class as usize)
            .copied()
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "a completion names class {class}, and the session states {}",
                    self.host.shapes.len()
                ))
            })
    }

    fn check_block(&self, class: u8, pages: &[Page]) -> Result<()> {
        let shape = self.shape(class)?;
        if pages.len() != shape && !(shape == 0 && !pages.is_empty()) {
            return Err(Error::Invalid(format!(
                "a completion states a block of class {class} of {} pages, and its blocks hold \
                 {shape}",
                pages.len()
            )));
        }
        pages.iter().try_for_each(check_page)
    }

    fn mine(&self, page: &Page) -> Result<bool> {
        check_page(page)?;
        Ok(region(page).is_some_and(|region| self.host.regions.contains_key(&region)))
    }

    fn writes_part(&self, region: u8, parts: u64) -> bool {
        match self.host.parts.get(&region) {
            None => true,
            Some(None) => false,
            Some(Some(bit)) => parts & 1u64.checked_shl(*bit).unwrap_or(0) != 0,
        }
    }

    fn reaches(&self, page: &Page) -> bool {
        region(page).is_some_and(|region| self.host.regions.contains_key(&region))
    }

    fn is_immutable_page(&self, page: &Page) -> bool {
        region(page).is_some_and(|region| self.host.immutable_regions.contains(&region))
    }

    fn reached(&self, block: &[Page]) -> Result<Vec<Page>> {
        let mut kept = Vec::with_capacity(block.len());
        for page in block {
            check_page(page)?;
            if self.reaches(page) {
                kept.push(self.current(*page));
            }
        }
        Ok(kept)
    }

    fn current(&self, page: Page) -> Page {
        self.host
            .carried
            .get(&(page.arena, page.offset))
            .copied()
            .unwrap_or(page)
    }

    fn check_group(&self, group: GroupId) -> Result<()> {
        if group != self.host.group {
            return Err(Error::Invalid(format!(
                "the tables of group {} are passed a completion for group {}",
                self.host.group.0, group.0
            )));
        }
        Ok(())
    }

    fn check_held(&self, owner: OwnerId, slot: u32) -> Result<()> {
        if slot == 0 || slot == u32::MAX {
            return Err(Error::Invalid(format!(
                "the entries of owner {} are mapped under slot {slot}, which addresses nothing",
                owner.0
            )));
        }

        match self.slot(owner) {
            Some(held) if held != slot => Err(Error::Invalid(format!(
                "the entries of owner {} are mapped under slot {slot} and kept under slot {held}",
                owner.0
            ))),
            _ => Ok(()),
        }
    }

    fn check_attach(&self, owner: OwnerId, slot: u32) -> Result<()> {
        self.check_held(owner, slot)?;
        if self
            .host
            .slots
            .get(&owner)
            .is_some_and(|(_, attached)| *attached)
        {
            return Err(Error::Invalid(format!(
                "owner {} is attached to group {} twice",
                owner.0, self.host.group.0
            )));
        }

        let holder = self
            .host
            .slots
            .iter()
            .find(|(held, (at, attached))| *attached && *at == slot && **held != owner);
        if let Some((holder, _)) = holder {
            return Err(Error::Invalid(format!(
                "owner {} is given slot {slot}, which owner {} holds",
                owner.0, holder.0
            )));
        }

        Ok(())
    }

    fn check_vacant(&self, slot: u32, entries: &[Entry]) -> Result<()> {
        if entries.is_empty()
            || self
                .host
                .entries
                .range((slot, 0, 0)..=(slot, u8::MAX, u32::MAX))
                .next()
                .is_none()
        {
            return Ok(());
        }
        let occupied = entries.iter().find(|(class, position, ..)| {
            self.host.entries.contains_key(&(slot, *class, *position))
        });

        match occupied {
            Some((class, position, ..)) => Err(Error::Invalid(format!(
                "a completion gives pages for position {position} of class {class} in slot \
                 {slot}, which holds an entry"
            ))),
            None => Ok(()),
        }
    }

    fn check_freed(&self, pages: &[Page]) -> Result<()> {
        match pages.iter().find_map(|page| {
            self.host
                .named
                .get(&(page.arena, page.offset))
                .map(|at| (page, at))
        }) {
            Some((page, at)) => Err(Error::Invalid(format!(
                "`Freed` states the page at byte {} of arena {} free, and the tables name it at \
                 {at:?}",
                page.offset, page.arena
            ))),
            None => Ok(()),
        }
    }

    fn forget_carried(&mut self, pages: &[Page]) {
        if self.host.carried.is_empty() {
            return;
        }
        let freed: HashSet<(u32, u64)> =
            pages.iter().map(|page| (page.arena, page.offset)).collect();
        self.host
            .carried
            .retain(|from, to| !freed.contains(from) && !freed.contains(&(to.arena, to.offset)));
    }

    fn queue_move(&mut self, id: u64, page: Page, to: Location) -> Result<()> {
        check_page(&page)?;
        let (to, copies, possible) = match to {
            Location::Page(to) => {
                check_page(&to)?;
                if to.bytes != page.bytes {
                    return Err(Error::Invalid(format!(
                        "move {id} copies a page of {} bytes into one of {}",
                        page.bytes, to.bytes
                    )));
                }
                let (from_here, to_here) = (self.mine(&page)?, self.mine(&to)?);
                (to, from_here && to_here, from_here == to_here)
            }
            Location::Tier(_) => (page, false, false),
        };

        self.host.moves.push_back(PageMove {
            id,
            page,
            to,
            copies,
            possible,
        });
        Ok(())
    }

    fn put(&mut self, owner: OwnerId, slot: u32, entries: Vec<Entry>, reset: bool, imported: bool) {
        self.host.slots.entry(owner).or_insert((slot, false));
        self.host.named.reserve(entries.len());

        for (class, position, pages, writable) in entries {
            let key = (slot, class, position);
            for page in &pages {
                self.host
                    .named
                    .entry((page.arena, page.offset))
                    .or_default()
                    .insert(key);
            }
            self.host.entries.insert(
                key,
                HostEntry {
                    pages,
                    writable,
                    owner,
                    reset: reset && writable,
                    imported,
                },
            );
            self.host.dirty.insert(key);
        }
    }

    fn remove(&mut self, owner: OwnerId, range: RangeInclusive<Position>) {
        let left: Vec<_> = self
            .host
            .entries
            .range(range)
            .filter(|(_, entry)| entry.owner == owner)
            .map(|(key, _)| *key)
            .collect();

        for key in left {
            if let Some(entry) = self.host.entries.remove(&key) {
                for page in entry.pages {
                    let place = (page.arena, page.offset);
                    if let Some(named) = self.host.named.get_mut(&place) {
                        named.remove(&key);
                        if named.is_empty() {
                            self.host.named.remove(&place);
                        }
                    }
                }
            }
            self.host.dirty.insert(key);
        }
    }

    fn queue(
        &mut self,
        id: RequestId,
        (group, keys): (GroupId, usize),
        (from, to, encodings, parts): (&[Page], &[Page], Option<Encodings>, &[u64]),
        destination: Option<(OwnerId, u32, u8, u32, bool)>,
    ) -> Result<()> {
        self.check_group(group)?;
        let (from, to) = split_units(from, to, keys).unwrap_or_default();
        let from: Vec<Page> = from.into_iter().map(|page| self.current(page)).collect();
        let to: Vec<Page> = to.into_iter().map(|page| self.current(page)).collect();
        let (from, to) = (from.as_slice(), to.as_slice());
        if keys == 0
            || from.is_empty()
            || from.len() != to.len()
            || !from.len().is_multiple_of(keys)
            || !(parts.is_empty() || parts.len() == keys)
        {
            return Err(Error::Invalid(format!(
                "`Copy` states {} sources, {} destinations and the host parts of {} for {keys} \
                 keys",
                from.len(),
                to.len(),
                parts.len()
            )));
        }
        let shape = from.len() / keys;

        let destination = destination.filter(|(owner, ..)| self.host.slots.contains_key(owner));
        if let Some((owner, slot, class, ..)) = destination {
            self.check_held(owner, slot)?;
            if ![0, shape].contains(&self.shape(class)?) {
                return Err(Error::Invalid(format!(
                    "`Copy` fills blocks of {shape} pages of class {class}, whose blocks hold {}",
                    self.shape(class)?
                )));
            }
        }

        let mut pages = Vec::new();
        let mut entries = Vec::new();
        let mut bytes: u64 = 0;
        for (index, (sources, targets)) in from.chunks(shape).zip(to.chunks(shape)).enumerate() {
            let named = parts.get(index).copied();
            let mut filled = Vec::new();
            for (source, target) in sources.iter().zip(targets) {
                let (reads, writes) = (self.mine(source)?, self.mine(target)?);
                bytes = bytes.saturating_add(source.bytes.max(target.bytes));

                if writes && !reads && destination.is_some() {
                    return Err(Error::Invalid(format!(
                        "`Copy` fills arena {}, which the rank maps, from arena {}, which it \
                         does not",
                        target.arena, source.arena
                    )));
                }
                let part = named.is_none_or(|parts| {
                    region(target).is_some_and(|region| self.writes_part(region, parts))
                });
                if reads && writes && part {
                    pages.push((*source, *target));
                }
                if self.reaches(target) {
                    filled.push(*target);
                }
            }

            if let Some((_, _, class, at, cloned)) = destination
                && !filled.is_empty()
            {
                entries.push((class, position(at, index)?, filled, cloned));
            }
        }

        let copy = BlockCopy {
            request: id,
            pages,
            encodings,
        };
        self.host.queued.push_back((copy, bytes));
        if let Some((owner, ..)) = destination {
            self.host.destinations.insert(id, (owner, false, entries));
        }
        Ok(())
    }

    fn fill(&mut self, slot: u32, copy: RequestId) -> Result<()> {
        let Some((owner, _, entries)) = self.host.destinations.get(&copy) else {
            return Ok(());
        };
        let owner = *owner;
        self.check_held(owner, slot)?;
        self.check_vacant(slot, entries)?;

        if let Some((_, _, entries)) = self.host.destinations.remove(&copy) {
            self.put(owner, slot, entries, false, false);
        }
        Ok(())
    }
}

impl<B: PageTableStorage<Mirror = DenseTableMirror>> PageTable<B> {
    /// Whether device tables are backed by hardware-RO [`DualMapping`] [`TableRing`].
    pub fn is_dual_protected(&self) -> bool {
        self.storage.is_dual_protected()
    }

    /// Number of slots in the underlying [`TableRing`] (`0` for meta or linear tables).
    pub fn ring_depth(&self) -> usize {
        self.storage.ring_depth()
    }

    /// Currently active [`TableRing`] slot (`0` for meta or linear tables).
    pub fn active_slot(&self) -> usize {
        self.storage.active_slot()
    }

    /// Exact physical GPU bytes mapped by the underlying table backing (`0` for meta tables).
    pub fn mapped_bytes(&self) -> usize {
        self.storage.mapped_bytes()
    }

    /// Appended class `class`'s page table tensor in the active slot,
    /// `[layers, slots + 1, width]` U32.
    pub(crate) fn pages_tensor(&self, class: u8) -> Result<Tensor> {
        self.slot_pages_tensor(self.active_slot(), class)
    }

    /// Appended class `class`'s page table tensor in explicit `slot`.
    pub(crate) fn slot_pages_tensor(&self, slot: usize, class: u8) -> Result<Tensor> {
        let index = self.mirror.appended_index(class)?;
        let shape = [
            self.mirror.appended[index].layers,
            self.mirror.slots + 1,
            self.mirror.width,
        ];
        self.storage
            .slot_tensor(slot, self.mirror.pages_offset(index), &shape)
    }

    /// Appended class `class`'s writable-bits tensor in the active slot, `[slots + 1, width]` U32.
    pub(crate) fn writable_tensor(&self, class: u8) -> Result<Tensor> {
        self.slot_writable_tensor(self.active_slot(), class)
    }

    /// Appended class `class`'s writable-bits tensor in explicit `slot`.
    pub(crate) fn slot_writable_tensor(&self, slot: usize, class: u8) -> Result<Tensor> {
        let index = self.mirror.appended_index(class)?;
        self.storage.slot_tensor(
            slot,
            self.mirror.writable_offset(index),
            &[self.mirror.slots + 1, self.mirror.width],
        )
    }

    /// State table `[slots + 1, columns, fields]` U32 and alignments `[fields]` U32 in the active
    /// slot; `None` for models with no overwritten context.
    pub(crate) fn state_tensors(&self) -> Result<Option<(Tensor, Tensor)>> {
        self.slot_state_tensors(self.active_slot())
    }

    /// State table and alignments in explicit `slot`.
    pub(crate) fn slot_state_tensors(&self, slot: usize) -> Result<Option<(Tensor, Tensor)>> {
        if self.mirror.aligns.is_empty() {
            return Ok(None);
        }
        let fields = self.mirror.aligns.len();
        let table = self.storage.slot_tensor(
            slot,
            self.mirror.state_offset(),
            &[self.mirror.slots + 1, self.mirror.columns, fields],
        )?;
        let aligns = self
            .storage
            .slot_tensor(slot, self.mirror.aligns_offset(), &[fields])?;
        Ok(Some((table, aligns)))
    }

    /// Page index of `slot`'s live state of layer field `field` (column 0), in alignment units.
    pub(crate) fn live(&self, slot: u32, field: usize) -> Result<Option<u32>> {
        let row = self.mirror.row(slot)?;
        let fields = self.mirror.aligns.len();
        if field >= fields {
            return Err(Error::Invalid(format!(
                "layer field {field} of a state table of {fields}"
            )));
        }
        let entry = self.mirror.state[row * self.mirror.columns * fields + field];
        Ok((entry != NO_PAGE).then_some(entry))
    }

    /// Appended class `class`'s page table mirror on the host, `[layers, slots + 1, width]`.
    #[cfg(test)]
    pub(crate) fn host_pages(&self, class: u8) -> &[u32] {
        &self.mirror.appended[self.mirror.appended_index(class).unwrap()].pages
    }

    /// State table mirror on the host, `[slots + 1, columns, fields]`.
    #[cfg(test)]
    pub(crate) fn host_state(&self) -> &[u32] {
        &self.mirror.state
    }

    #[cfg(test)]
    pub(crate) fn host_snapshot_words(&self) -> Vec<u32> {
        let mut out = Vec::new();
        self.mirror.fill_snapshot_words(&mut out);
        out
    }

    /// Records an [`Event<Pending>`] read lease on `stream` for `slot`'s `table_ro`.
    pub fn record_read(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        self.storage.record_read(slot, stream)
    }

    /// Attaches an externally created [`Event<Pending>`] read lease to `slot`.
    pub fn attach_read_lease(&mut self, slot: usize, pending: Event<Pending>) -> Result<()> {
        self.storage.attach_read_lease(slot, pending)
    }

    /// Returns whether `slot` still has an in-flight read lease.
    pub fn slot_busy(&mut self, slot: usize) -> Result<bool> {
        self.storage.slot_busy(slot)
    }

    /// Drains every [`Event<Pending>`] read lease attached to `slot`.
    pub fn drain_slot(&mut self, slot: usize) -> Result<()> {
        self.storage.drain_slot(slot)
    }

    /// Advances to the next [`TableRing`] slot (draining its [`Event<Pending>`] read leases), optionally
    /// applies `entries` to the host mirror, and executes the exact `TableSync` plan emitted by
    /// `hlse_core::dual_pool::TableRingModel` on `stream`.
    pub fn advance_slot(&mut self, entries: &[TableEntry], stream: &Stream) -> Result<usize> {
        if !self.storage.is_dual_protected() {
            return Err(Error::State("PageTable storage holds no TableRing"));
        }
        let total_words = self.mirror.total_words();
        self.mirror.apply_entries(entries, true)?;
        self.storage.advance_and_sync(
            self.mirror.scratch_updates(),
            total_words,
            |buf| self.mirror.fill_snapshot_words(buf),
            stream,
        )
    }

    /// Stages all 10 merged [`StepDescData`] fields into the active [`TableRing`] slot's
    /// base-private `table_rw` in one stream-ordered copy (zero per-step allocation) and returns
    /// hardware-RO [`StepDescView`] tensor views over `table_ro`.
    pub fn stage_step(&mut self, data: &StepDescData<'_>, stream: &Stream) -> Result<StepDescView> {
        self.storage.stage_step(data, stream)
    }

    /// Atomically validates and applies `entries` to the dense host mirror and static-dispatched
    /// device storage backend.
    pub(crate) fn apply_entries(
        &mut self,
        entries: &[TableEntry],
        stream: Option<&Stream>,
    ) -> Result<()> {
        let device_present = self.storage.has_device();
        if device_present != stream.is_some() {
            return Err(Error::Invalid(
                "device tables are written on a stream exactly when they are on a device".into(),
            ));
        }
        let total_words = self.mirror.total_words();
        let has_updates = self.mirror.apply_entries(entries, device_present)?;
        if !has_updates {
            return Ok(());
        }
        self.storage.sync_words(
            self.mirror.scratch_updates(),
            total_words,
            |buf| self.mirror.fill_snapshot_words(buf),
            stream,
        )
    }

    /// Flushes pending host authority mutations directly into this table's dense mirror and
    /// storage backend, clearing the pending set on success (no intermediate `Change` queue).
    #[cfg(test)]
    pub(crate) fn flush(&mut self, stream: Option<&Stream>) -> Result<()> {
        if !self.has_pending() {
            return Ok(());
        }
        let mut entries = Vec::with_capacity(self.host.dirty.len());
        for pending in self.pending() {
            let page = match pending.pages {
                [] => None,
                [single] => Some(*single),
                many => {
                    return Err(Error::Invalid(format!(
                        "the change of position {} of class {} of request slot {} is refused: \
                         {} pages for a block of one",
                        pending.position,
                        pending.class,
                        pending.slot,
                        many.len()
                    )));
                }
            };
            entries.push(TableEntry {
                slot: pending.slot,
                class: pending.class,
                position: pending.position,
                page,
                writable: pending.writable,
            });
        }
        self.apply_entries(&entries, stream)?;
        self.mark_written();
        Ok(())
    }
}

#[cfg(test)]
mod tests;
