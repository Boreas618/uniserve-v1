//! Per-rank page tables: host buffer-pool protocol authority ([`PageTable`]) and dense GPU page
//! tables ([`DeviceTables`]).
//!
//! The buffer pool in the Storage Server is the authority for every block a request holds and
//! where each of its pages lies. [`PageTable`] keeps the rank's host copy of what buffer-pool
//! completions and stamped requests state, and [`KvStorage`](super::KvStorage) synchronizes
//! borrowed pending updates ([`PendingEntry`]) directly into [`DeviceTables`] with zero
//! intermediate `Change`/`Origin` queues and zero steady-state per-step heap allocations.
//!
//! ## Control-plane obligations
//!
//! | Method | Obligation |
//! | --- | --- |
//! | [`PageTable::map`] | An entry exists only as pages a completion gave at the requested position; writable only from `Place`, `Cloned`, or `Imported`. Load/clone destinations enter only after `Finish` responds. |
//! | [`PageTable::apply_request`] | `Release`, `Detach`, and `Lend` remove entries; `Commit` and `Replicate` make entries read-only and clear any pending reset; failed unstarted copies are dropped. |
//! | [`PageTable::pages`], [`PageTable::writable`] | Single authoritative source for kernel addresses and write checks. |
//! | [`PageTable::pending`], [`PageTable::mark_written`] | Borrowed dirty entries pending device sync until every runner succeeds; failed writes remain pending whole for retry. |
//! | [`PageTable::start_copy`] | Each copy starts once with the batch that takes it. |
//! | [`PageTable::start_moves`], [`PageTable::moved`] | Repoints entries and queued copies only once the move's copy was issued, keeping the old place's translation ([`Translations`]) until `Freed`. |

mod storage;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::RangeInclusive;

use ::storage::runtime::{
    Completion, GroupId, Location, OwnerId, Page, Request, RequestId, Stamps,
};

#[cfg(test)]
use self::storage::NO_PAGE;
pub(crate) use self::storage::{DeviceTables, PreparedTableWrites, STAGING_BYTES};
use crate::error::{Error, Result};

/// Borrowed view of one pending host position update in [`PageTable::pending`].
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

/// One validated single-page entry written into [`DeviceTables`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableEntry {
    pub(crate) slot: u32,
    pub(crate) class: u8,
    pub(crate) position: u32,
    /// Block page in arena offsets, or `None` to clear the entry.
    pub(crate) page: Option<Page>,
    /// Whether a batch may write this entry. Ignored (cleared to `0`) when `page` is `None`.
    pub(crate) writable: bool,
}

/// The copies the rank runs for one request: a `Load`, `Clone`, `Store`, `Save`, or `Restore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCopy {
    /// The request that started the copies, which their `Finish` names.
    pub request: RequestId,
    /// The context class the request explicitly names (`Load`, `Clone`), or `None` for untyped /
    /// multi-class copies (`Store`, `Save`, `Restore`, `SwapOut`).
    pub class: Option<u8>,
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
    /// Whether the repointed entry targets a shared read-only block (`Completion::Repoint`),
    /// forcing `writable = false, reset = false` even when `to` resides in a mutable arena.
    pub read_only: bool,
}

/// A position of the tables: its slot, its class, and its position in the class.
type Position = (u32, u8, u32);

/// An entry of one slot's tables as a completion gives it: class, position, reached pages, and
/// whether writable.
type Entry = (u8, u32, Vec<Page>, bool);

/// The encoding a copy reads and the encoding of the class it writes.
type Encodings = ([u8; 32], [u8; 32]);

/// The place of a page: its arena and its byte offset in the arena.
type Place = (u32, u64);

/// The place `page` lies at.
fn place(page: &Page) -> Place {
    (page.arena, page.offset)
}

/// Translations of the places pages moved away from, each kept until the buffer pool states its
/// old place or the page's current place free: a completion the pool wrote before a move ended
/// still names the old place. A place holds one page at a time, so a translation is known by the
/// place it starts at and followed by the place it leads to.
///
/// Both directions are indexed, so a move touches only the translations that lead to the moved
/// page and a `Freed` only those that start or end at the freed place, whatever the number of
/// translations kept.
#[derive(Default)]
struct Translations {
    /// Old place -> the page that holds its bytes now.
    current: HashMap<Place, Page>,
    /// Place of a current page -> the old places translated to it, each old place under exactly
    /// the place its translation leads to. No list is empty.
    sources: HashMap<Place, Vec<Place>>,
    /// Translations a move or a `Freed` has read or changed so far, which states their work.
    #[cfg(test)]
    visited: usize,
}

impl Translations {
    /// The page that holds the bytes of `page` now: `page` itself unless its place moved.
    fn resolve(&self, page: Page) -> Page {
        self.current.get(&place(&page)).copied().unwrap_or(page)
    }

    /// Records that `page` moved to `to`: every old place translated to `page` follows it, and
    /// the place of `page` is translated to `to` from now on.
    fn moved(&mut self, page: Page, to: Page) {
        let from = place(&page);

        // A translation the moved place already had is replaced by this one.
        self.forget(from);

        let mut followers = self.sources.remove(&from).unwrap_or_default();
        followers.push(from);
        for source in &followers {
            self.current.insert(*source, to);
        }
        #[cfg(test)]
        {
            self.visited += followers.len();
        }

        self.sources
            .entry(place(&to))
            .or_default()
            .append(&mut followers);
    }

    /// Drops every translation that starts at one of the freed `pages` or leads to one: the old
    /// place may be given out again, and a page at a freed place holds no block's bytes.
    fn freed(&mut self, pages: &[Page]) {
        for page in pages {
            let freed = place(page);
            self.forget(freed);

            let sources = self.sources.remove(&freed).unwrap_or_default();
            for source in &sources {
                self.current.remove(source);
            }
            #[cfg(test)]
            {
                self.visited += sources.len();
            }
        }
    }

    /// Drops the translation that starts at `from`, if one is kept.
    fn forget(&mut self, from: Place) {
        let Some(page) = self.current.remove(&from) else {
            return;
        };

        let target = place(&page);
        if let Some(sources) = self.sources.get_mut(&target) {
            #[cfg(test)]
            {
                self.visited += sources.len();
            }
            sources.retain(|source| *source != from);
            if sources.is_empty() {
                self.sources.remove(&target);
            }
        }
    }
}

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

/// Per-rank host buffer-pool protocol authority: slot ownership, logical entries, copy/move
/// queues, and pending dirty positions.
pub struct PageTable {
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
    /// Reverse index for attached slots: `slot -> owner`, keeping `check_attach` O(1).
    attached_slots: HashMap<u32, OwnerId>,
    /// `(slot, class, position)` -> authoritative host entry (every page lies in `self.regions`).
    entries: BTreeMap<Position, HostEntry>,
    /// Place -> all positions currently naming the page at it.
    named: HashMap<Place, BTreeSet<Position>>,
    /// Positions modified since [`Self::mark_written`], in deterministic order.
    dirty: BTreeSet<Position>,
    /// The position, among the group's table jobs, of the job the rank applied last
    /// ([`Self::advance`]): what the tables state, they state up to this job.
    position: u64,
    /// Unstarted copies, oldest first, with total moved bytes and the position of the job that
    /// queued each.
    queued: VecDeque<(BlockCopy, u64, u64)>,
    /// Unstarted moves, oldest first, with the position of the job that queued each.
    moves: VecDeque<(PageMove, u64)>,
    /// Old place -> current page for moves carried out before the pool emits `Freed`.
    carried: Translations,
    /// Pending `Load`/`Clone` destinations: request -> `(owner, finish_applied, entries)`.
    destinations: HashMap<RequestId, (OwnerId, bool, Vec<Entry>)>,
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

impl PageTable {
    /// Creates an empty host page table for a rank of `group` mapping `regions` (region number ->
    /// part bytes per unit) over classes with `shapes` pages per block.
    pub fn new(group: GroupId, regions: &[(u8, u64)], shapes: &[usize]) -> Self {
        Self {
            group,
            regions: regions.iter().copied().collect(),
            immutable_regions: BTreeSet::new(),
            parts: HashMap::new(),
            shapes: shapes.to_vec(),
            slots: HashMap::new(),
            attached_slots: HashMap::new(),
            entries: BTreeMap::new(),
            named: HashMap::new(),
            dirty: BTreeSet::new(),
            position: 0,
            queued: VecDeque::new(),
            moves: VecDeque::new(),
            carried: Translations::default(),
            destinations: HashMap::new(),
        }
    }

    /// Builds the `Request::Moved` reporting `moved` carried out (`ok`) after `after`.
    pub(crate) fn moved_request(moved: &PageMove, ok: bool, after: Stamps) -> Request {
        Request::Moved {
            id: moved.id,
            ok,
            after,
        }
    }

    /// Sets per-host-region copy part bits (`storage::runtime::Group::parts`).
    pub(crate) fn with_parts(mut self, parts: &[(u8, Option<u32>)]) -> Self {
        self.parts = parts.iter().copied().collect();
        self
    }

    /// Declares which mapped region numbers are hardware read-only `ImmutableArena` (`kv_ro`)
    /// regions in dual-arena mode so [`Self::map`] and [`Self::moved`] preserve the read-only
    /// invariant across multi-slot imports and `kv_rw -> kv_ro` publication moves.
    pub(crate) fn with_immutable_regions(mut self, regions: &[u8]) -> Self {
        self.immutable_regions = regions.iter().copied().collect();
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
            self.regions.insert(region, part_bytes);
        }
        for &(region, bit) in parts {
            self.parts.insert(region, bit);
        }
    }

    /// Removes detached temporary switch-time host regions from this rank's mapped region table.
    pub(crate) fn detach_host_regions(&mut self, regions: &[u8]) {
        for region in regions {
            self.regions.remove(region);
            self.parts.remove(region);
        }
    }

    /// The worker group whose rank this page table belongs to.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// The slot under which `owner`'s entries are kept; `None` if unknown.
    pub(crate) fn slot(&self, owner: OwnerId) -> Option<u32> {
        self.slots.get(&owner).map(|(slot, _)| *slot)
    }

    /// Pages of the block at `(slot, class, position)` in this rank's mapped storage; empty when
    /// absent.
    pub(crate) fn pages(&self, slot: u32, class: u8, position: u32) -> &[Page] {
        self.entries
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
        self.entries
            .get(&(slot, class, position))
            .is_some_and(|entry| entry.writable)
    }

    /// Entries of `slot` in `class` held in this rank's mapped storage, in position order.
    pub fn entries(&self, slot: u32, class: u8) -> impl Iterator<Item = (u32, &[Page])> + '_ {
        self.entries
            .range((slot, class, 0)..=(slot, class, u32::MAX))
            .filter_map(|(&(_, _, pos), entry)| {
                (!entry.pages.is_empty()).then_some((pos, entry.pages.as_slice()))
            })
    }

    /// Whether any host entry changed since [`Self::mark_written`].
    pub(crate) fn has_pending(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// Number of host positions changed since [`Self::mark_written`].
    pub(crate) fn pending_len(&self) -> usize {
        self.dirty.len()
    }

    /// Borrowed iterator over every position changed since [`Self::mark_written`], in deterministic
    /// `(slot, class, position)` order, with zero heap allocations.
    pub fn pending(&self) -> impl Iterator<Item = PendingEntry<'_>> + '_ {
        self.dirty.iter().map(|&(slot, class, position)| {
            match self.entries.get(&(slot, class, position)) {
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
        for key in &self.dirty {
            if let Some(entry) = self.entries.get_mut(key) {
                entry.reset = false;
                entry.imported = false;
            }
        }
        self.dirty.clear();
    }

    /// States that what the rank applies from here on is the group's table job numbered
    /// `position`: the tables state the group's table jobs up to it, and a copy or a move it
    /// queues starts with a batch that reads the tables at or behind it.
    pub(crate) fn advance(&mut self, position: u64) {
        self.position = position;
    }

    /// The position of the last of the group's table jobs the tables state ([`Self::advance`]).
    pub(crate) fn position(&self) -> u64 {
        self.position
    }

    /// Copies no batch has started that the group's table jobs up to `through` queued, oldest
    /// first, with their total moved bytes.
    #[cfg(test)]
    pub(crate) fn queued_copies(
        &self,
        through: u64,
    ) -> impl Iterator<Item = (&BlockCopy, u64)> + '_ {
        self.queued
            .iter()
            .take_while(move |(_, _, position)| *position <= through)
            .map(|(copy, bytes, _)| (copy, *bytes))
    }

    /// Takes the oldest unstarted copy the group's table jobs up to `through` queued, for the
    /// batch about to launch.
    pub(crate) fn start_copy(&mut self, through: u64) -> Option<BlockCopy> {
        let (_, _, position) = self.queued.front()?;
        if *position > through {
            return None;
        }
        self.queued.pop_front().map(|(copy, _, _)| copy)
    }

    /// Whether page moves the group's table jobs up to `through` queued wait for a batch to
    /// carry them out.
    pub(crate) fn has_moves(&self, through: u64) -> bool {
        self.moves
            .front()
            .is_some_and(|(_, position)| *position <= through)
    }

    /// Takes the oldest moves the group's table jobs up to `through` queued that are admitted
    /// together under `budget` (a move larger than `budget` starts alone).
    #[cfg(test)]
    pub(crate) fn start_moves(&mut self, budget: u64, through: u64) -> Vec<PageMove> {
        self.start_moves_budgeted(budget, through, |_| (false, false))
            .into_iter()
            .map(|(page_move, _)| page_move)
            .collect()
    }

    /// Like [`Self::start_moves`], classifying each queued move with `classify` returning
    /// `(is_alias, zero_copy)`: an alias move charges 0 bytes against `budget` (so all alias
    /// moves start together in one batch), and each returned entry pairs its [`PageMove`] with
    /// `zero_copy` so the worker skips issuing any device copy when `zero_copy` is true.
    pub(crate) fn start_moves_budgeted(
        &mut self,
        budget: u64,
        through: u64,
        mut classify: impl FnMut(&PageMove) -> (bool, bool),
    ) -> Vec<(PageMove, bool)> {
        let mut started = Vec::new();
        let mut bytes: u64 = 0;
        while let Some((next, position)) = self.moves.front() {
            if *position > through {
                break;
            }
            let (is_alias, zero_copy) = if next.copies {
                classify(next)
            } else {
                (false, false)
            };
            let charge = if !next.copies || is_alias {
                0
            } else {
                next.page.bytes
            };
            let after = bytes.saturating_add(charge);
            if budget > 0 && !is_alias && !started.is_empty() && after > budget {
                break;
            }
            bytes = after;
            if let Some((page_move, _)) = self.moves.pop_front() {
                started.push((page_move, zero_copy));
            }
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
        // For zero-copy repoints (`moved.read_only`), resolve `moved.to` through `self.carried` so
        // a repoint onto an existing block whose page has already migrated in an earlier move lands
        // on its current physical page rather than a stale vacated offset. Copying moves
        // (`!moved.read_only`) always copy bytes into their exact freshly allocated `moved.to`.
        let to = if moved.read_only {
            self.carried.resolve(moved.to)
        } else {
            moved.to
        };
        if moved.read_only && place(&to) == place(&moved.page) {
            return;
        }
        let read_only = moved.read_only || self.is_immutable_page(&to);

        self.carried.moved(moved.page, to);

        let repoint = |page: &mut Page| {
            if *page == moved.page {
                *page = to;
            }
        };
        for (copy, _, _) in &mut self.queued {
            for (source, target) in &mut copy.pages {
                repoint(source);
                repoint(target);
            }
        }
        for (_, _, entries) in self.destinations.values_mut() {
            for (_, _, pages, writable) in entries {
                let mut repointed = false;
                for page in pages.iter_mut() {
                    if *page == moved.page {
                        *page = to;
                        repointed = true;
                    }
                }
                if repointed && read_only {
                    *writable = false;
                }
            }
        }

        let Some(positions) = self.named.remove(&place(&moved.page)) else {
            return;
        };

        for key in &positions {
            if let Some(entry) = self.entries.get_mut(key) {
                let mut repointed = false;
                for page in entry.pages.iter_mut().filter(|page| **page == moved.page) {
                    *page = to;
                    repointed = true;
                }
                if repointed && read_only {
                    entry.writable = false;
                    entry.reset = false;
                }
                self.dirty.insert(*key);
            }
        }
        let holders = self.named.entry(place(&to)).or_default();
        holders.extend(positions);
        if holders.len() > 1 {
            // Any physical page referenced by more than one position is shared (`Held::Shared`)
            // and must remain read-only across every holder.
            for &key in holders.iter() {
                if let Some(entry) = self.entries.get_mut(&key)
                    && (entry.writable || entry.reset)
                {
                    entry.writable = false;
                    entry.reset = false;
                    self.dirty.insert(key);
                }
            }
        }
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
                Completion::Repoint { id, page, to, .. } => self.queue_repoint(*id, *page, *to),
                Completion::Freed { pages } => {
                    self.check_freed(pages)?;
                    self.carried.freed(pages);
                    Ok(())
                }
                Completion::Undone { .. } => Ok(()),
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

                self.slots.insert(*owner, (slot, true));
                self.attached_slots.insert(slot, *owner);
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

            // A swap-out copies each device block of a lent owner into its host block: the copy
            // names no key, and states one host part set per block (`parts`), so the blocks are
            // counted by their parts. Nothing is filled in the rank's tables: the owner's
            // positions take their host blocks at the pool when the copy's `Finish` lands, and no
            // step reads a lent owner's blocks.
            (
                Request::SwapOut { .. },
                Completion::Copy {
                    group,
                    from,
                    to,
                    encodings,
                    parts,
                    ..
                },
            ) => self.queue(
                id,
                (*group, parts.len()),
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

                if let Some(entry) = self.entries.get(&(slot, *class, *at))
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
                | Completion::Repoint { .. }
                | Completion::Freed { .. },
            ) => Err(Error::Invalid(format!(
                "{completion:?} does not respond {request:?}"
            ))),

            // A `Finish { ok: true }` that completed with a refusal or other non-fill response
            // drops its pending destination so `self.destinations` never leaks until `Detach`.
            (Request::Finish { copy, ok: true, .. }, _) => {
                self.destinations.remove(copy);
                Ok(())
            }

            _ => Ok(()),
        }
    }

    /// Applies one stamped buffer-pool request (`Release`, `Detach`, `Lend`, `Commit`, `Seal`,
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
                if let Some((slot, attached)) = self.slots.remove(owner) {
                    if attached && self.attached_slots.get(&slot) == Some(owner) {
                        self.attached_slots.remove(&slot);
                    }
                    self.remove(*owner, (slot, 0, 0)..=(slot, u8::MAX, u32::MAX));
                }
                self.destinations.retain(|_, (holder, ..)| holder != owner);
                Ok(())
            }

            Request::Commit {
                owner, class, at, ..
            }
            | Request::Seal {
                owner, class, at, ..
            }
            | Request::Replicate {
                owner, class, at, ..
            } => {
                let key = self.slot(*owner).map(|slot| (slot, *class, *at));
                let mut turned = false;
                if let Some(entry) = key.and_then(|key| self.entries.get_mut(&key))
                    && entry.owner == *owner
                {
                    turned = entry.writable;
                    entry.writable = false;
                    // Obligation 4: a committed entry is never reset by the next batch.
                    entry.reset = false;
                }
                if let Some(key) = key.filter(|_| turned) {
                    self.dirty.insert(key);
                }
                Ok(())
            }

            Request::Moved { .. } => Ok(()),

            Request::Finish { copy, ok: true, .. } => {
                if self
                    .queued
                    .iter()
                    .any(|(queued, _, _)| queued.request == *copy)
                {
                    return Err(Error::Invalid(format!(
                        "a `Finish` reports copy {} as run, and no batch has started it",
                        copy.0
                    )));
                }

                if let Some((_, ended, _)) = self.destinations.get_mut(copy) {
                    *ended = true;
                }
                Ok(())
            }

            Request::Finish {
                copy, ok: false, ..
            } => {
                self.queued.retain(|(queued, _, _)| queued.request != *copy);

                let open = self
                    .destinations
                    .get(copy)
                    .is_some_and(|(_, ended, _)| !ended);
                if open {
                    self.destinations.remove(copy);
                }
                Ok(())
            }

            // Exhaustive over all non-stamped `Request` variants so adding a new stamped variant
            // fails at compile time rather than silently falling through at runtime.
            Request::Attach { .. }
            | Request::Pin { .. }
            | Request::Take { .. }
            | Request::Clone { .. }
            | Request::Evict { .. }
            | Request::EvictHost { .. }
            | Request::Load { .. }
            | Request::Store { .. }
            | Request::Save { .. }
            | Request::Restore { .. }
            | Request::Prefetch { .. }
            | Request::List
            | Request::SetTarget { .. }
            | Request::Import { .. }
            | Request::Grow { .. }
            | Request::Reply { .. }
            | Request::Instance
            | Request::Lease { .. }
            | Request::Owners
            | Request::SwapOut { .. }
            | Request::Admission { .. } => Err(Error::Invalid(format!(
                "{request:?} is not a request a worker stamps"
            ))),
        }
    }

    fn shape(&self, class: u8) -> Result<usize> {
        self.shapes.get(class as usize).copied().ok_or_else(|| {
            Error::Invalid(format!(
                "a completion names class {class}, and the session states {}",
                self.shapes.len()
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
        Ok(region(page).is_some_and(|region| self.regions.contains_key(&region)))
    }

    fn writes_part(&self, region: u8, parts: u64) -> bool {
        match self.parts.get(&region) {
            None => true,
            Some(None) => false,
            Some(Some(bit)) => parts & 1u64.checked_shl(*bit).unwrap_or(0) != 0,
        }
    }

    fn reaches(&self, page: &Page) -> bool {
        region(page).is_some_and(|region| self.regions.contains_key(&region))
    }

    fn is_immutable_page(&self, page: &Page) -> bool {
        region(page).is_some_and(|region| self.immutable_regions.contains(&region))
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
        self.carried.resolve(page)
    }

    fn check_group(&self, group: GroupId) -> Result<()> {
        if group != self.group {
            return Err(Error::Invalid(format!(
                "the tables of group {} are passed a completion for group {}",
                self.group.0, group.0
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
            .slots
            .get(&owner)
            .is_some_and(|(_, attached)| *attached)
        {
            return Err(Error::Invalid(format!(
                "owner {} is attached to group {} twice",
                owner.0, self.group.0
            )));
        }

        if let Some(&holder) = self.attached_slots.get(&slot)
            && holder != owner
        {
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
                .entries
                .range((slot, 0, 0)..=(slot, u8::MAX, u32::MAX))
                .next()
                .is_none()
        {
            return Ok(());
        }
        let occupied = entries
            .iter()
            .find(|(class, position, ..)| self.entries.contains_key(&(slot, *class, *position)));

        match occupied {
            Some((class, position, ..)) => Err(Error::Invalid(format!(
                "a completion gives pages for position {position} of class {class} in slot \
                 {slot}, which holds an entry"
            ))),
            None => Ok(()),
        }
    }

    fn check_freed(&self, pages: &[Page]) -> Result<()> {
        match pages
            .iter()
            .find_map(|page| self.named.get(&place(page)).map(|at| (page, at)))
        {
            Some((page, at)) => Err(Error::Invalid(format!(
                "`Freed` states the page at byte {} of arena {} free, and the tables name it at \
                 {at:?}",
                page.offset, page.arena
            ))),
            None => Ok(()),
        }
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

        self.moves.push_back((
            PageMove {
                id,
                page,
                to,
                copies,
                possible,
                read_only: false,
            },
            self.position,
        ));
        Ok(())
    }

    fn queue_repoint(&mut self, id: u64, page: Page, to: Page) -> Result<()> {
        check_page(&page)?;
        check_page(&to)?;
        if to.bytes != page.bytes {
            return Err(Error::Invalid(format!(
                "repoint {id} redirects a page of {} bytes into one of {}",
                page.bytes, to.bytes
            )));
        }
        let (from_here, to_here) = (self.mine(&page)?, self.mine(&to)?);
        self.moves.push_back((
            PageMove {
                id,
                page,
                to,
                copies: false,
                possible: from_here == to_here,
                read_only: true,
            },
            self.position,
        ));
        Ok(())
    }

    fn put(&mut self, owner: OwnerId, slot: u32, entries: Vec<Entry>, reset: bool, imported: bool) {
        self.slots.entry(owner).or_insert((slot, false));
        self.named.reserve(entries.len());

        for (class, position, pages, mut writable) in entries {
            let key = (slot, class, position);
            for page in &pages {
                let holders = self.named.entry(place(page)).or_default();
                let had_len = holders.len();
                holders.insert(key);
                if holders.len() > 1 {
                    // A physical page referenced by more than one table position is shared
                    // (`Held::Shared` in `BufferPool`, e.g. `imported_sources` dedup inside
                    // `MutableArena`) and must never remain writable for any holder.
                    //
                    // Invariant: once a page has >= 2 holders, every existing holder already had
                    // `writable = false` and `reset = false` cleared (and no operation ever
                    // restores `writable`/`reset` on a shared page), so only the 1 -> 2
                    // transition needs to clear the sole previous holder.
                    writable = false;
                    if had_len == 1 {
                        for &other in holders.iter() {
                            if other != key
                                && let Some(existing) = self.entries.get_mut(&other)
                                && (existing.writable || existing.reset)
                            {
                                existing.writable = false;
                                existing.reset = false;
                                self.dirty.insert(other);
                            }
                        }
                    }
                }
            }
            self.entries.insert(
                key,
                HostEntry {
                    pages,
                    writable,
                    owner,
                    reset: reset && writable,
                    imported,
                },
            );
            self.dirty.insert(key);
        }
    }

    fn remove(&mut self, owner: OwnerId, range: RangeInclusive<Position>) {
        let left: Vec<_> = self
            .entries
            .range(range)
            .filter(|(_, entry)| entry.owner == owner)
            .map(|(key, _)| *key)
            .collect();

        for key in left {
            if let Some(entry) = self.entries.remove(&key) {
                for page in entry.pages {
                    let at = place(&page);
                    if let Some(named) = self.named.get_mut(&at) {
                        named.remove(&key);
                        if named.is_empty() {
                            self.named.remove(&at);
                        }
                    }
                }
            }
            self.dirty.insert(key);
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

        let destination = destination.filter(|(owner, ..)| self.slots.contains_key(owner));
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
            class: destination.map(|(_, _, class, ..)| class),
            pages,
            encodings,
        };
        self.queued.push_back((copy, bytes, self.position));
        if let Some((owner, ..)) = destination {
            self.destinations.insert(id, (owner, false, entries));
        }
        Ok(())
    }

    fn fill(&mut self, slot: u32, copy: RequestId) -> Result<()> {
        let Some((owner, _, entries)) = self.destinations.get(&copy) else {
            return Ok(());
        };
        let owner = *owner;
        self.check_held(owner, slot)?;
        self.check_vacant(slot, entries)?;

        if let Some((_, _, entries)) = self.destinations.remove(&copy) {
            self.put(owner, slot, entries, false, false);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
