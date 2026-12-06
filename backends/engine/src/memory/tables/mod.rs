//! The device tables of one rank of a worker group, as its worker keeps them on the host.
//!
//! The buffer pool in the Storage Server is the authority for every block a request holds and
//! for where each of its pages lies; the device tables are a copy of what its completions state,
//! and the kernels' addresses come only from them. [`BlockTables`] is that copy on the host side:
//! for every class, by slot and position, the pages of the block in the memory the rank's process
//! maps and whether a batch may write it. The runner writes its changes into the device tables
//! and derives every address of a batch from them; a batch from the scheduler carries slots and
//! positions, never pages.
//!
//! A value is the table of one rank and is owned by that rank's worker thread: every method
//! takes `&self` or `&mut self`, nothing is shared and nothing locks. The ranks of a group are
//! passed the same pairs and requests in the same order, and the ranks of a group share every
//! page's offset, so their tables differ only in which arenas each maps.
//!
//! Every entry belongs to the owner whose request gave it. A slot holds the entries of the owner
//! attached to the group there and, in a group that reads a class another group writes, the
//! entries of that class's owner too; a request that takes entries away takes only its owner's.
//!
//! ## Pages
//!
//! A block of a class the model's contexts declare is one page of every shape of the class
//! (`crate::memory::pool::layout`): an appended context's page of each layer, an overwritten
//! context's page of each layer field, in the order the placement states them. A block of any
//! other class (a media product, a stored trajectory) is one page of units of a region: its
//! offset is its first unit times the region's part bytes, the bytes of one rank's part of a
//! unit, so the table states it as a run of units.
//! A page lies in an arena by the number the response to `Open` gave its region; the table keeps,
//! of each block, the pages that lie in memory the process maps and gives a block with none there
//! no entry.
//!
//! ## What feeds the table
//!
//! Only two things change it, and both come from the scheduler through the worker's queue:
//!
//! - [`BlockTables::map`]: a completion of the buffer pool, with the request it responds (none for
//!   a `Move` or a `Freed`), under the slot the scheduler keeps the request's entries under in this
//!   group. `(Attach, Attached)` attaches an owner to the group in the slot it states.
//!   `(Grow, Place)` enters each new block of the owner at its class and position, writable, its
//!   pages to be reset before a batch reads them. `(Pin, Pinned)`, `(Import, Imported)` and
//!   `(Replicate, Replicated)` enter blocks whose content is written already: a pinned or
//!   replicated one read-only, an imported one writable. A `Copy` that responds to a `Load`,
//!   `Clone`, `Store`, `Save` or `Restore` queues the copies the rank must run, and the response of
//!   a `Finish` to a `Load` or a `Clone` (`Loaded`, `Duplicate`, `Cloned`) enters the destination
//!   pages at the positions the request named. A `Move` queues a move of one page
//!   ([`BlockTables::start_moves`]): the worker copies the page to its new place behind the batches
//!   that read it and repoints every entry that names it ([`BlockTables::moved`]). A `Freed`
//!   states pages no entry may name any more, which the table checks. Any other pair gives the
//!   table nothing.
//! - [`BlockTables::apply`]: a `Release`, `Detach`, `Commit`, `Lend`, `Replicate`, `Moved` or
//!   `Finish` on its way to the submission queue, before the worker stamps it.
//!
//! ## Moves carried out before the pool learns of their end
//!
//! The pool repoints its own record of a moved block only when it takes the move's `Moved`,
//! which the worker reports after it carried the move out. A completion the pool wrote in
//! between still names the page's old place: the pin of a shared block a resumed request maps,
//! the copy of a store or a clone that reads it. Such a completion may reach the table after the
//! worker repointed every entry, so the table keeps each moved page's new place until the pool
//! states the old one free (`Freed`, which follows the `Moved`), and every page a completion
//! names in that time is taken at its new place ([`BlockTables::current`]). An entry that kept
//! the old place would name a page the pool frees and places again under other blocks while
//! batches still read it.
//!
//! The translation is the table's because only the rank knows whether it carried a move out:
//! until its batch copied the page, the old place holds the block's bytes and the new one holds
//! nothing yet. A pool that named the new place as soon as it asked for the move would have the
//! table enter pages before their bytes arrive.
//!
//! ## The obligations of the control plane each method serves
//!
//! | Method | Obligation |
//! | --- | --- |
//! | [`BlockTables::map`] | 1: an entry exists only as pages a completion gave, at the position its request named. 4: an entry is writable only when it came from `Place`, from a `Clone` responded to with `Cloned` or from `Imported`; the destination of a load or a clone is no entry until the `Finish` of its copy is responded to, so only the copy writes it |
//! | [`BlockTables::apply`] | 2, the part before the stamp: the entries of a `Release`, a `Detach` or a `Lend` leave, the entry of a `Commit` or a `Replicate` becomes read-only, a given-up copy that no batch has started is dropped |
//! | [`BlockTables::pages`] | 1: the only source of a kernel's addresses and of a copy's |
//! | [`BlockTables::writable`] | 4: whether a batch may write a position |
//! | [`BlockTables::changes`], [`BlockTables::written`] | 1: what the runner writes into the device tables, each change until every runner wrote it. A page is stated for reset only while its entry is in the table and a batch may write it, so a page a `Commit` marked before the next batch is never reset |
//! | [`BlockTables::queued_copies`], [`BlockTables::start_copy`] | 2 and 4: a copy is started once, by the batch that takes it, and only that copy writes its destination |
//! | [`BlockTables::start_moves`], [`BlockTables::moved`] | A move's destination is entered only once its copy was issued, behind every batch that read the page before it |

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::RangeInclusive;

use storage::runtime::{Completion, GroupId, Location, OwnerId, Page, Request, RequestId, Stamps};

use crate::error::{Error, Result};

/// What gave a changed entry its pages since the tables were last written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    /// `Place`: new pages, whose per-page state is reset.
    Placed,
    /// `Imported`: pages an import's copies filled, whose written flags are raised.
    Imported,
    /// Anything else: pages whose per-page state stays as it is.
    Held,
}

/// One position whose entry changed since the changes were last taken: what the rank's device
/// tables must hold there now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// The slot whose table changed.
    pub slot: u32,
    /// The class of the table.
    pub class: u8,
    /// The position in the slot's table of the class: an appended context's block index, an
    /// overwritten context's state column.
    pub position: u32,
    /// The block's pages in the rank's own arenas, one per page of the class's block; `None` when
    /// the position holds no entry, or one whose pages lie in other memory alone, so the device
    /// tables address nothing there.
    pub pages: Option<Vec<Page>>,
    /// Whether the pages were placed by `Place` since the changes were last taken: the runner
    /// resets their per-page state (written flags, scales) before a batch addresses them. Never
    /// set for a position without an entry, nor for an entry a batch may not write, since a reset
    /// writes the pages' state.
    pub reset: bool,
    /// Whether an import's copies filled the pages since the changes were last taken: the runner
    /// raises their written flags, as for pages a batch wrote, since the import copied their
    /// content and its per-page scales (an E4M3 page's write grows from the scale it holds only
    /// under a raised flag).
    pub imported: bool,
    /// Whether a batch may write this entry. False when `pages` is `None`.
    pub writable: bool,
}

/// The copies the rank runs for one request: a `Load`, `Clone`, `Store`, `Save` or `Restore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCopy {
    /// The request that started the copies, which their `Finish` names.
    pub request: RequestId,
    /// Each copy, from a page to a page of as many bytes, in the order the completion stated
    /// them. Empty when every copy of the request lies in other ranks' memory; the request still
    /// counts as run by this rank once it is started.
    pub pages: Vec<(Page, Page)>,
    /// The encoding the pages read were written in and the encoding of the class they write,
    /// when they differ (`storage::runtime::Completion::Copy`). The arena copies a page's bytes
    /// as they are and converts no encoding, so the runner refuses such copies and the worker
    /// reports them failed.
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
    /// Whether the rank copies the page: its own memory holds both places.
    pub copies: bool,
    /// Whether the rank can carry the move out: it maps both places, or neither, which leaves it
    /// nothing to copy and no entry to repoint. A rank that maps one place alone, or a move to a
    /// tier, which no device copy reaches, cannot.
    pub possible: bool,
}

/// A position of the tables: its slot, its class and its position in the class.
type Position = (u32, u8, u32);

/// The device tables of one rank of a worker group on the host: see the module documentation.
pub struct BlockTables {
    group: GroupId,
    /// The regions whose memory the rank maps, each with the bytes of one rank's part of a unit
    /// of it: its arena, its slot rows, its parts of the host regions, its product buffer.
    regions: BTreeMap<u8, u64>,
    /// By host region number, the bit of the rank's host part in a copy's statement of the parts
    /// it writes (`storage::runtime::Completion::Copy::parts`), `None` where they do not include
    /// it. A region not named is one whose group states no host part, whose every rank writes its
    /// own.
    parts: HashMap<u8, Option<u32>>,
    /// The pages of one block of each class, in class order: a context class's every page, and
    /// zero for a class of units, whose block is one page on each rank that backs it.
    shapes: Vec<usize>,
    /// The slot under which each owner's entries are kept, and whether the owner is attached to
    /// the group there; an owner of another group, whose class this group reads, is not.
    slots: HashMap<OwnerId, (u32, bool)>,
    /// By slot, class and position: the pages of the block the process maps, in the order the
    /// completion stated them; whether a batch may write it; and the owner whose request gave it.
    entries: BTreeMap<(u32, u8, u32), Kept>,
    /// By page `(arena, offset)`, every position whose entry names it: a shared block is named
    /// by every slot that pinned it.
    named: HashMap<(u32, u64), BTreeSet<Position>>,
    /// The positions that changed since the tables were last written, each with whether its
    /// entry's pages were placed since then. The latest change of a position replaces the
    /// earlier ones.
    changed: BTreeMap<(u32, u8, u32), Origin>,
    /// The copies no batch has started, oldest first, each with the bytes it moves.
    queued: VecDeque<(BlockCopy, u64)>,
    /// The moves no batch has started, oldest first.
    moves: VecDeque<PageMove>,
    /// By page `(arena, offset)`, the place a move the rank carried out took it to, until the
    /// pool states the old place free: a completion the pool wrote before it took the move's
    /// `Moved` still names the old place (module documentation).
    carried: HashMap<(u32, u64), Page>,
    /// By the request that started the copies of a `Load` or a `Clone`: its owner, whether the
    /// `Finish` that reports the copies run was applied, and the entries the owner gets when that
    /// `Finish` is responded to.
    destinations: HashMap<RequestId, (OwnerId, bool, Vec<Entry>)>,
}

/// An entry of one slot's tables as a completion gives it: the class, the position, the pages
/// the process maps, and whether a batch may write it.
type Entry = (u8, u32, Vec<Page>, bool);

/// An entry as the table keeps it: the pages, whether a batch may write it, and its owner.
type Kept = (Vec<Page>, bool, OwnerId);

/// The encoding a copy reads and the encoding of the class it writes.
type Encodings = ([u8; 32], [u8; 32]);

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

/// Whether `page` is a page: it has bytes, and its last byte is on the offset axis.
fn check_page(page: &Page) -> Result<()> {
    if page.bytes == 0 || page.offset.checked_add(page.bytes).is_none() {
        return Err(Error::Invalid(format!(
            "a completion states {} bytes from byte {} of arena {}, which is no page",
            page.bytes, page.offset, page.arena
        )));
    }

    Ok(())
}

/// Whether `slot`, under which a completion is mapped, is the slot the completion states.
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

/// A copy's sources and destinations page by page, for `keys` keys. A host unit holds one rank's
/// pages of a block back to back, in the order of the class's pages, so a copy to the host
/// states one destination per key for the block's pages, and a copy from the host one source:
/// that unit is split into the pages of the other side, each at its offset in the unit. `None`
/// when the two sides fit neither way, or a unit is smaller than the pages it holds.
fn split_units(from: &[Page], to: &[Page], keys: usize) -> Option<(Vec<Page>, Vec<Page>)> {
    if from.len() == to.len() {
        return Some((from.to_vec(), to.to_vec()));
    }
    if keys == 0 {
        return None;
    }
    // Each unit, split after the pages of its block on the other side.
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

impl BlockTables {
    /// The empty table of a rank of `group` that maps the memory of `regions`, by the numbers
    /// the response to `Open` gave them, each with the bytes of one rank's part of a unit of it:
    /// the group's arena, its slot rows, the host regions the rank copies with and its own
    /// product buffer. `shapes` states the pages of one block of each class, in class order
    /// (`storage::runtime::Class::pages`; zero for a class of units, whose blocks hold a page on
    /// each rank that backs them).
    pub fn new(group: GroupId, regions: &[(u8, u64)], shapes: &[usize]) -> Self {
        Self {
            group,
            regions: regions.iter().copied().collect(),
            parts: HashMap::new(),
            shapes: shapes.to_vec(),
            slots: HashMap::new(),
            entries: BTreeMap::new(),
            named: HashMap::new(),
            changed: BTreeMap::new(),
            queued: VecDeque::new(),
            moves: VecDeque::new(),
            carried: HashMap::new(),
            destinations: HashMap::new(),
        }
    }

    /// The table of a rank whose group states the host parts it copies with: `parts` states, per
    /// host region by the number the response to `Open` gave it, the place of the rank's own host
    /// part among the group's host parts of the class the region holds copies of
    /// (`storage::runtime::Group::parts`), `None` where they do not include it. A copy to the
    /// host is the rank's to run only where its response names the rank's part among those it
    /// writes. Called before the table is fed.
    pub(crate) fn with_parts(mut self, parts: &[(u8, Option<u32>)]) -> Self {
        self.parts = parts.iter().copied().collect();
        self
    }

    /// Registers dynamically attached temporary switch-time host regions and their per-rank copy
    /// part bits so `BlockTables::map` admits both device->host `Store` and host->device `Load`
    /// copies over those regions.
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

    /// The worker group whose rank the table belongs to.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// The slot under which the entries of `owner` are kept: the one its `Attached` stated, or for
    /// an owner of another group the one its first completion here was mapped under. `None` for
    /// an owner the table does not hold.
    pub(crate) fn slot(&self, owner: OwnerId) -> Option<u32> {
        self.slots.get(&owner).map(|(slot, _)| *slot)
    }

    /// Every page of the block that `slot` holds at `position` of `class` in the memory the
    /// process maps, in the order the completion stated them; empty where the slot holds no
    /// entry.
    pub(crate) fn pages(&self, slot: u32, class: u8, position: u32) -> &[Page] {
        self.entries
            .get(&(slot, class, position))
            .map_or(&[], |(pages, ..)| pages.as_slice())
    }

    /// The pages of the block that `slot` holds at `position` of `class` in the rank's own
    /// memory; `None` where the slot holds no entry, or one whose pages lie in other ranks'
    /// memory alone.
    pub(crate) fn own(&self, slot: u32, class: u8, position: u32) -> Option<Vec<Page>> {
        let own: Vec<Page> = self
            .pages(slot, class, position)
            .iter()
            .copied()
            .filter(|page| region(page).is_some_and(|region| self.regions.contains_key(&region)))
            .collect();
        (!own.is_empty()).then_some(own)
    }

    /// Whether a batch may write the block that `slot` holds at `position` of `class`: the
    /// entry came from `Place`, from `Cloned` or from `Imported`, and no `Commit` or `Replicate`
    /// has named it. A position without an entry is not writable.
    pub fn writable(&self, slot: u32, class: u8, position: u32) -> bool {
        self.entries
            .get(&(slot, class, position))
            .is_some_and(|(_, writable, _)| *writable)
    }

    /// The entries of `slot` in `class` whose block has pages in the rank's own memory, in
    /// position order: each position with those pages.
    pub fn entries(&self, slot: u32, class: u8) -> impl Iterator<Item = (u32, Vec<Page>)> + '_ {
        self.entries
            .range((slot, class, 0)..=(slot, class, u32::MAX))
            .filter_map(move |(&(_, _, position), _)| {
                self.own(slot, class, position)
                    .map(|pages| (position, pages))
            })
    }

    /// The changes since the tables were last written ([`Self::written`]), in slot, class and
    /// position order, one per position that changed: the state the position has now, whatever
    /// it passed through. They stay stated until [`Self::written`], so a write that failed is
    /// stated again, whole, to the next one.
    ///
    /// A change asks for a reset only of an entry that `Place` gave since the tables were last
    /// written and that a batch may still write: a `Commit` passed between the `Place` and the
    /// next batch made the block read-only (obligation 4). Stating a change again is harmless: it
    /// states the position's whole entry, and no batch runs between a failed write and the next
    /// one, so a repeated reset clears state no batch wrote.
    pub(crate) fn changes(&self) -> Vec<Change> {
        self.changed
            .iter()
            .map(|(&(slot, class, position), &origin)| {
                let pages = self.own(slot, class, position);
                let writable = pages.is_some() && self.writable(slot, class, position);

                Change {
                    slot,
                    class,
                    position,
                    imported: origin == Origin::Imported && pages.is_some(),
                    pages,
                    reset: origin == Origin::Placed && writable,
                    writable,
                }
            })
            .collect()
    }

    /// Every runner of the rank wrote [`Self::changes`]: they are not stated again. Called only
    /// once every write succeeded; a rank whose write failed keeps them stated, and the batch
    /// that would have read the tables fails instead.
    pub(crate) fn written(&mut self) {
        self.changed.clear();
    }

    /// The copies no batch has started, oldest first, each with the bytes it moves: every key at
    /// the larger of what it reads and what it writes, counted from the pages its completion
    /// states, also those in other ranks' memory. The figure is the same on every rank of the
    /// group, whose ranks share every page's place.
    pub(crate) fn queued_copies(&self) -> impl Iterator<Item = (&BlockCopy, u64)> + '_ {
        self.queued.iter().map(|(copy, bytes)| (copy, *bytes))
    }

    /// Takes the oldest copy that no batch has started, for the batch about to launch: the
    /// copy is started and is not offered again. `None` when nothing is queued.
    pub(crate) fn start_copy(&mut self) -> Option<BlockCopy> {
        self.queued.pop_front().map(|(copy, _)| copy)
    }

    /// Whether moves wait for a batch to carry them out.
    pub(crate) fn has_moves(&self) -> bool {
        !self.moves.is_empty()
    }

    /// Takes the oldest moves no batch has started whose bytes `budget` admits together, for the
    /// batch about to launch, in the order the buffer pool asked for them (`migrate`'s): a move
    /// larger than the budget starts alone, and the rest wait for later batches. The worker copies
    /// each whose places the rank's memory holds ([`PageMove::copies`]) behind the batches
    /// launched before, then reports each with [`Self::moved`]. Every rank of a group states the
    /// same pages, so every rank starts the same moves.
    pub(crate) fn start_moves(&mut self, budget: u64) -> Vec<PageMove> {
        let mut started = Vec::new();
        let mut bytes: u64 = 0;
        while let Some(next) = self.moves.front() {
            let after = bytes.saturating_add(next.page.bytes);
            if !started.is_empty() && after > budget {
                break;
            }
            bytes = after;
            started.extend(self.moves.pop_front());
        }
        started
    }

    /// The move `moved` was carried out (`ok`) or not: when it was, every entry that names its
    /// page names its new place from now on, and is a change, and so do the copies no batch has
    /// started and every page a completion names until the pool states the old place free
    /// ([`Self::current`]); when it was not, every entry keeps the page it names, whose bytes the
    /// move left as they were.
    pub(crate) fn moved(&mut self, moved: &PageMove, ok: bool) {
        if !ok {
            return;
        }

        // A page an earlier carried move took to this move's page lies at its destination now.
        for to in self.carried.values_mut() {
            if *to == moved.page {
                *to = moved.to;
            }
        }
        self.carried
            .insert((moved.page.arena, moved.page.offset), moved.to);

        // The copies queued for later batches, and the entries a load or a clone fills once its
        // copies ran, read and write the page's new place.
        let repoint = |page: &mut Page| {
            if *page == moved.page {
                *page = moved.to;
            }
        };
        for (copy, _) in &mut self.queued {
            for (source, target) in &mut copy.pages {
                repoint(source);
                repoint(target);
            }
        }
        for (_, _, entries) in self.destinations.values_mut() {
            for (_, _, pages, _) in entries {
                pages.iter_mut().for_each(repoint);
            }
        }

        let Some(positions) = self.named.remove(&(moved.page.arena, moved.page.offset)) else {
            return;
        };

        for key in &positions {
            if let Some((pages, ..)) = self.entries.get_mut(key) {
                for page in pages.iter_mut().filter(|page| **page == moved.page) {
                    *page = moved.to;
                }
                // A moved page keeps its per-page state: the move copied it, and the position is
                // stated again with its new place and no reset.
                self.changed.entry(*key).or_insert(Origin::Held);
            }
        }
        self.named
            .entry((moved.to.arena, moved.to.offset))
            .or_default()
            .extend(positions);
    }

    /// Takes the completion of `request`, whose number is `id` (`None` for a completion that
    /// responds to no request: a `Move` or a `Freed`), and changes the table by what it gives:
    /// an owner's slot, pages at the positions the request named, copies or a move to run.
    /// `slot` is the slot under which the scheduler keeps the request's entries in this group
    /// (module documentation), `u32::MAX` for a completion that names no owner.
    ///
    /// A pair that gives the table nothing (`Done`, `Refused`, `Shortage`, `Committed`,
    /// `Evicted` and the like, a `Load` or a `Store` responded at once, the response of a
    /// `Finish` whose copies fill no position here) changes nothing. A `Copy` of a `Load` or a
    /// `Clone` whose owner left the group before it arrived queues the copies, which must run and
    /// end, and fills nothing.
    ///
    /// # Errors
    ///
    /// Nothing changes when the pair is refused: a completion that carries a slot, pages, copies
    /// or a move and does not respond to a request of its kind; a group that is not the table's;
    /// slot 0, which addresses nothing, or a slot other than the one the completion states or the
    /// owner's entries are kept under; an owner attached twice; a slot another owner attached to
    /// the group holds; a position that holds an entry already, other than the entry a
    /// `Replicated` names again; pages that do not divide into the request's blocks; a load or a
    /// clone whose destination the rank maps and whose source it does not; a `Freed` page an
    /// entry still names.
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

                self.slots.insert(*owner, (slot, true));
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
                self.put(*owner, slot, entries, Origin::Placed);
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
                // The leading keys that were pinned, a block each with every page it holds.
                if blocks.len() > keys.len() {
                    return Err(Error::Invalid(format!(
                        "`Pinned` states {} blocks for {} keys",
                        blocks.len(),
                        keys.len()
                    )));
                }

                let mut entries = Vec::new();
                for (index, block) in blocks.iter().enumerate() {
                    self.check_block(*class, block)?;
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((*class, position(*at, index)?, reached, false));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, Origin::Held);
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
                // The leading positions taken from the lent owner, a block each with every page it
                // holds.
                if blocks.len() > *count as usize {
                    return Err(Error::Invalid(format!(
                        "`Taken` states {} blocks for {count} positions",
                        blocks.len()
                    )));
                }

                let mut entries = Vec::new();
                for (index, block) in blocks.iter().enumerate() {
                    self.check_block(*class, block)?;
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((*class, position(*at, index)?, reached, false));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, Origin::Held);
                Ok(())
            }

            (Request::Import { owner, tables, .. }, Completion::Imported { pages }) => {
                // The pages of each block, in the order of the import's tables and their
                // positions.
                let mut blocks = Vec::new();
                for &(class, at, count) in tables {
                    for index in 0..count {
                        blocks.push((class, at.saturating_add(index), self.shape(class)?));
                    }
                }
                // A block of a class of units takes an equal share of the pages the context
                // classes' blocks leave: a page on each rank that backs it.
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

                let mut entries = Vec::new();
                let mut rest = pages.as_slice();
                for (class, position, shape) in blocks {
                    let (block, after) = rest.split_at(shape);
                    rest = after;
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((class, position, reached, true));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                // The import's task wrote the blocks' content: nothing is reset, and their
                // written flags are raised.
                self.put(*owner, slot, entries, Origin::Imported);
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

                // A block its placement already gave this process stays the entry it is: the
                // crossing wrote other memory.
                if let Some((held, _, holder)) = self.entries.get(&(slot, *class, *at))
                    && holder == owner
                    && *held == reached
                {
                    return Ok(());
                }
                let entries = if reached.is_empty() {
                    Vec::new()
                } else {
                    vec![(*class, *at, reached, false)]
                };
                self.check_vacant(slot, &entries)?;

                // The crossing wrote the block's content into the pages here: nothing is reset,
                // and no batch writes a copy another memory's readers hold too.
                self.put(*owner, slot, entries, Origin::Held);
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

    /// Applies a request that the worker stamps, before it is stamped and submitted:
    ///
    /// - `Release`: the owner's entries at the positions it names leave;
    /// - `Detach`, `Lend`: the owner leaves with every entry of it, and the destinations of a
    ///   copy that was to fill a position of it are no longer awaited. The entries other owners
    ///   keep in the same slot stay. Its copies that no batch has started stay queued until their
    ///   `Finish`: the buffer pool holds what a copy reads and writes until then;
    /// - `Commit`, `Replicate`: the entry it names becomes read-only, whatever the response: a
    ///   crossing reads the block once no batch in flight writes it, and none launched after the
    ///   stamp does. An entry that was writable is a change, which clears its writable bit in the
    ///   device tables before the next batch;
    /// - `Moved`: nothing; the worker repointed the entries when it carried the move out;
    /// - `Finish` that reports a copy run: the copy is offered to no further batch, which it
    ///   already is once started;
    /// - `Finish` that gives a copy up: a copy that no batch has started is dropped and never
    ///   runs, and the destinations of a load or a clone are no longer awaited, unless the
    ///   copy's own `Finish` was applied before, which ends it.
    ///
    /// A request that names an owner, a position or a copy the table does not hold changes
    /// nothing: every group that reads a class is passed the request, whether or not its table
    /// holds the entries.
    ///
    /// # Errors
    ///
    /// Nothing changes when the request is refused: a request a worker does not stamp, or a
    /// `Finish` that reports as run a copy no batch has started.
    pub(crate) fn apply(&mut self, request: &Request) -> Result<()> {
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
                if let Some((slot, _)) = self.slots.remove(owner) {
                    self.remove(*owner, (slot, 0, 0)..=(slot, u8::MAX, u32::MAX));
                }
                self.destinations.retain(|_, (holder, ..)| holder != owner);
                Ok(())
            }

            // A crossing reads the block in the memory its writer wrote it in, so no later batch
            // writes it, as no later batch writes a block a commit shares.
            Request::Commit {
                owner, class, at, ..
            }
            | Request::Replicate {
                owner, class, at, ..
            } => {
                let key = self.slot(*owner).map(|slot| (slot, *class, *at));
                let mut turned = false;
                if let Some((_, writable, holder)) = key.and_then(|key| self.entries.get_mut(&key))
                    && holder == owner
                {
                    turned = *writable;
                    *writable = false;
                }
                // The entry's writable bit in the device tables clears with the next write of the
                // tables: the position is a change, its pages unchanged. A placement not yet
                // written stays marked as one, and is reset by no change: it is read-only.
                if let Some(key) = key.filter(|_| turned) {
                    self.changed.entry(key).or_insert(Origin::Held);
                }
                Ok(())
            }

            Request::Moved { .. } => Ok(()),

            Request::Finish { copy, ok: true, .. } => {
                if self
                    .queued
                    .iter()
                    .any(|(queued, _)| queued.request == *copy)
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
                self.queued.retain(|(queued, _)| queued.request != *copy);

                let open = self
                    .destinations
                    .get(copy)
                    .is_some_and(|(_, ended, _)| !ended);
                if open {
                    self.destinations.remove(copy);
                }
                Ok(())
            }

            other => Err(Error::Invalid(format!(
                "{other:?} is not a request a worker stamps"
            ))),
        }
    }

    /// The `Moved` of `moved`, which the worker carried out (`ok`) or not, after `after`, the
    /// stamps of the last batches launched with its page's old place.
    pub(crate) fn moved_request(moved: &PageMove, ok: bool, after: Stamps) -> Request {
        Request::Moved {
            id: moved.id,
            ok,
            after,
        }
    }

    /// The pages of one block of `class`.
    fn shape(&self, class: u8) -> Result<usize> {
        self.shapes.get(class as usize).copied().ok_or_else(|| {
            Error::Invalid(format!(
                "a completion names class {class}, and the session states {}",
                self.shapes.len()
            ))
        })
    }

    /// Whether `pages` are one block of `class`: its pages (at least one for a class of units),
    /// each a page.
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

    /// Whether the rank's own memory holds `page`.
    ///
    /// # Errors
    ///
    /// As [`check_page`].
    fn mine(&self, page: &Page) -> Result<bool> {
        check_page(page)?;
        Ok(region(page).is_some_and(|region| self.regions.contains_key(&region)))
    }

    /// Whether a copy into host region `region` that writes the host parts `parts` (a bit per
    /// host part of the group, `storage::runtime::Completion::Copy::parts`) writes the rank's
    /// own: always where the group states no host part of the region's class.
    fn writes_part(&self, region: u8, parts: u64) -> bool {
        match self.parts.get(&region) {
            None => true,
            Some(None) => false,
            Some(Some(bit)) => parts & 1u64.checked_shl(*bit).unwrap_or(0) != 0,
        }
    }

    /// Whether the rank maps `page`: it lies in the rank's own memory.
    fn reaches(&self, page: &Page) -> bool {
        region(page).is_some_and(|region| self.regions.contains_key(&region))
    }

    /// Of the pages of one block, those the process maps, in their order; empty for a block
    /// that lies in memory the process does not map. A block lies whole in one memory or is
    /// kept whole: the kernels address every page of a block through one table.
    ///
    /// # Errors
    ///
    /// A page that is no page ([`check_page`]).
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

    /// Where `page`, as a completion names it, lies now: the place a move the rank carried out
    /// took it to while the pool still named the old one, else the page itself (module
    /// documentation, "Moves carried out before the pool learns of their end").
    fn current(&self, page: Page) -> Page {
        self.carried
            .get(&(page.arena, page.offset))
            .copied()
            .unwrap_or(page)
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

    /// Whether the entries `owner` is given may be kept under `slot`: a slot that addresses
    /// something, and the one the owner's entries are kept under already, if any.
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

    /// Whether `owner` can attach to the group in `slot`: it is not attached already, its
    /// entries are not kept under another slot, and no other owner attached to the group holds
    /// the slot. Owners of other groups whose classes this group reads share the slot.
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

        let holder = self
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

    /// Whether every position of `entries` is without an entry in `slot`.
    fn check_vacant(&self, slot: u32, entries: &[Entry]) -> Result<()> {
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

    /// Whether no entry names any of `pages`, which the buffer pool states free.
    fn check_freed(&self, pages: &[Page]) -> Result<()> {
        match pages.iter().find_map(|page| {
            self.named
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

    /// Forgets the new places of the moved pages among `pages`, which the pool states free: no
    /// completion names them as their blocks' any more, and the pool may place them again. A new
    /// place the pool frees as well leaves with them.
    fn forget_carried(&mut self, pages: &[Page]) {
        if self.carried.is_empty() {
            return;
        }
        let freed: HashSet<(u32, u64)> =
            pages.iter().map(|page| (page.arena, page.offset)).collect();
        self.carried
            .retain(|from, to| !freed.contains(from) && !freed.contains(&(to.arena, to.offset)));
    }

    /// Queues the move `id` of `page` to `to`: a move to a tier, which no device copy reaches,
    /// is queued as one the rank cannot carry out.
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
                // A rank that maps neither place keeps no entry of the page: the move is done
                // for it once reported.
                (to, from_here && to_here, from_here == to_here)
            }
            Location::Tier(_) => (page, false, false),
        };

        self.moves.push_back(PageMove {
            id,
            page,
            to,
            copies,
            possible,
        });
        Ok(())
    }

    /// Puts `entries` of `owner` into `slot`'s tables and records the change of each, keeping
    /// the owner's entries under `slot` from here on; `placed` states that their pages were
    /// placed by `Place`.
    fn put(&mut self, owner: OwnerId, slot: u32, entries: Vec<Entry>, origin: Origin) {
        self.slots.entry(owner).or_insert((slot, false));

        for (class, position, pages, writable) in entries {
            let key = (slot, class, position);
            for page in &pages {
                self.named
                    .entry((page.arena, page.offset))
                    .or_default()
                    .insert(key);
            }
            self.entries.insert(key, (pages, writable, owner));
            self.changed.insert(key, origin);
        }
    }

    /// Removes the entries of `owner` in `range` and records the change of each.
    fn remove(&mut self, owner: OwnerId, range: RangeInclusive<(u32, u8, u32)>) {
        let left: Vec<_> = self
            .entries
            .range(range)
            .filter(|(_, (.., holder))| *holder == owner)
            .map(|(key, _)| *key)
            .collect();

        for key in left {
            if let Some((pages, ..)) = self.entries.remove(&key) {
                for page in pages {
                    let place = (page.arena, page.offset);
                    if let Some(named) = self.named.get_mut(&place) {
                        named.remove(&key);
                        if named.is_empty() {
                            self.named.remove(&place);
                        }
                    }
                }
            }
            self.changed.insert(key, Origin::Held);
        }
    }

    /// Queues the copies of request `id`, which its completion states for `keys` keys of
    /// `group`: page by page, from `from` to `to`, in `encodings` when the source's is not the
    /// destination's, writing the host parts `parts` names for a copy to the host (one statement
    /// per key, none for any other), with the bytes they move. `destination` is the owner, the
    /// slot its entries are kept under, the class, the first position and whether the request is
    /// a clone, for a request whose copies fill positions.
    ///
    /// The copy of an owner the table no longer holds, whose `Detach` or `Lend` was applied
    /// before its `Copy` arrived, is queued all the same, since it must run and end with its
    /// `Finish`, and fills nothing.
    fn queue(
        &mut self,
        id: RequestId,
        (group, keys): (GroupId, usize),
        (from, to, encodings, parts): (&[Page], &[Page], Option<Encodings>, &[u64]),
        destination: Option<(OwnerId, u32, u8, u32, bool)>,
    ) -> Result<()> {
        self.check_group(group)?;
        let (from, to) = split_units(from, to, keys).unwrap_or_default();
        // A page a move the rank carried out took elsewhere is read and written at its new place.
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

        // A copy's group is its owner's, so an owner this table does not hold has left the
        // group: the slot the scheduler names for it is no longer the owner's to fill.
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
            // A copy to the host writes only the host parts its response names: a rank whose
            // part holds the key's host copy already leaves it as it is.
            let named = parts.get(index).copied();
            let mut filled = Vec::new();
            for (source, target) in sources.iter().zip(targets) {
                let (reads, writes) = (self.mine(source)?, self.mine(target)?);
                bytes = bytes.saturating_add(source.bytes.max(target.bytes));

                // A position whose block lies in the rank's memory gets an entry, so the rank
                // must be able to fill it.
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

            // A destination the process maps becomes an entry: in the rank's own memory the rank
            // fills it, in another rank's product buffer that rank does. Only a clone's block is
            // its owner's to write; a loaded one is read-only whatever responds to the `Finish`.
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
        self.queued.push_back((copy, bytes));
        if let Some((owner, ..)) = destination {
            self.destinations.insert(id, (owner, false, entries));
        }
        Ok(())
    }

    /// The response of the `Finish` of `copy` reports the copies of a `Load` or of a `Clone`
    /// done: their destinations become entries at the positions the request named, under
    /// `slot`, which is where the request's owner keeps its entries.
    fn fill(&mut self, slot: u32, copy: RequestId) -> Result<()> {
        // A copy that fills no position here: a store, a save, a restore, or a copy that was
        // given up or whose owner left since.
        let Some((owner, _, entries)) = self.destinations.get(&copy) else {
            return Ok(());
        };
        let owner = *owner;
        self.check_held(owner, slot)?;
        self.check_vacant(slot, entries)?;

        // The copy wrote the blocks' content: nothing is reset.
        if let Some((_, _, entries)) = self.destinations.remove(&copy) {
            self.put(owner, slot, entries, Origin::Held);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
