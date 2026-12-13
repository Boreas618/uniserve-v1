//! Data types, protocol inputs, outputs, and view abstractions for the arena ledger.

use vstd::prelude::*;

use crate::storage::{GroupId, Medium};

use super::extents::Extents;
#[cfg(verus_keep_ghost)]
use super::invariants::ordered;
use super::{BlockId, ClientId, LedgerId, QueueId};

verus! {

// ---------------------------------------------------------------------------------------------
// Plain data: pages, places, demands and holds
// ---------------------------------------------------------------------------------------------

/// A batch stamp across sessions: a worker group, by its session's client and its number in the
/// session, and the sequence number of one of its batches. A stamp is reached once the group's
/// `completed` word is at least the sequence; a sequence of 0 is reached from the start.
pub type Stamp = (ClientId, GroupId, u64);

/// A page's place ([`crate::storage::Page`]): plain data that grants nothing. An allocator states
/// places with it, and only the arena's ledger decides what a place holds. Where a page's bytes
/// are, or go: [`crate::storage::Location`]. A page a step needs or copies:
/// [`crate::storage::Demand`] (paired internally with its [`BlockId`] as `(BlockId, Demand)`).
pub use crate::storage::{Demand, Location, Page};

/// What a held range of an arena is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum Hold {
    /// A page of the block, which its holders read and the block's writers write.
    Live(BlockId),
    /// Bytes a page left, which steps may still read: they return to the arena once every stamp
    /// of the retirement `retirement` is reached.
    Retired { retirement: u64 },
    /// The destination of the move `move_id`, which its copy writes and nothing reads yet.
    Moving { move_id: u64 },
}

/// Active compaction pins held on a single live page: an idempotent cross-ledger publish pin
/// (`publish`) and a count of active copy writers (`writes`) writing directly to the page's
/// physical offset (such as Transfer Server `Import`/`Follow` or worker `Clone`/`Load`).
/// A page is unmovable whenever `publish || writes > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagePin {
    pub publish: bool,
    pub writes: u64,
}

/// One held range of an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Held {
    pub offset: u64,
    pub bytes: u64,
    /// The alignment it was placed at; its offset is a multiple of it.
    pub align: u64,
    pub hold: Hold,
}

/// The stamps the bytes of retired ranges wait for, under one number.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Retirement {
    pub id: u64,
    /// Every batch that may read or write the ranges: they return once all are reached.
    pub readers: Vec<Stamp>,
    /// The queue pair whose workers carried out the successful move that retired these ranges, if
    /// any. Retained across lease handoffs so its tables still learn `Freed` before another
    /// allocation reuses the moved-from address.
    pub mover: Option<QueueId>,
}

/// A move in flight: the copy of a block's page to `to`, which ends with [`Move::finished`].
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Flight {
    pub id: u64,
    pub block: BlockId,
    /// The page's place, which stays the block's until the move ends.
    pub from: Page,
    pub to: Location,
    /// The alignment of the page.
    pub align: u64,
    /// The readers' stamps of a release of the block while the page moves: the source and the
    /// destination are retired under them when the move ends.
    pub released: Option<Vec<Stamp>>,
    /// The queue pair whose allocator named the move, the lessee then: its workers copy the page,
    /// repoint their tables and report the end, so the move's token is held for it whoever holds
    /// the lease since ([`Arenas::outstanding`]).
    pub owner: QueueId,
    /// Whether `from` belongs to a separate ledger (cross-ledger dual-arena publish from an
    /// epoch-private mutable ledger into the shared immutable ledger): `from` is not held in this
    /// ledger's arenas and its lifecycle is finalized by the composing pool on completion.
    pub external: bool,
    /// Whether this flight is a zero-copy page-table repoint (`Input::Repoint`) rather than a
    /// copying move: `to` is an already-resident shared page (not held as `Hold::Moving` in this
    /// ledger's arenas), no bytes are copied, and `from` retires once `Request::Moved` completes.
    /// Omitted from positional `Flight` serde so older snapshot formats (21..=27) stay byte-for-byte
    /// compatible; format 28+ persists repoint IDs in `LedgerSnapshot::repoints`.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(skip))]
    pub repoint: bool,
}

/// The question the owner's allocator is answering, or the episode it is in.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum Question {
    /// No question is open.
    Idle,
    /// `allocate(demands)` is asked; `second` when it is asked again after migrating.
    Allocate { id: u64, demands: Vec<(BlockId, Demand)>, second: bool },
    /// `migrate(unplaced)` is asked for the demands `allocate` left without an offset, and
    /// `retry` holds every demand of their blocks, which `allocate` is asked for again; with none
    /// unplaced, at a step's end.
    Migrate { id: u64, unplaced: Vec<(BlockId, Demand)>, retry: Vec<(BlockId, Demand)> },
    /// The moves `migrate(unplaced)` answered are in flight, or their sources wait for their
    /// readers: once none is left, `allocate(retry)` is asked again.
    Waiting { retry: Vec<(BlockId, Demand)>, flights: Vec<u64>, retirements: Vec<u64> },
    /// `allocate(demands)` asked to relocate existing live pages (`copy_of = Some(Page(src))`)
    /// into another arena or below a bound: accepted offsets start `Move` flights, and unplaced
    /// demands leave their sources live and emit [`Output::Unpublished`].
    Publish { id: u64, demands: Vec<(BlockId, Demand)> },
}

/// One arena: memory mapped once, a GPU's or a host's share, whose bytes its owner's allocator
/// places.
#[derive(Debug)]
pub struct ArenaState {
    pub(super) index: u32,
    pub(super) medium: Medium,
    pub(super) bytes: u64,
    /// Every range a live page, a retired page or a move's destination holds, by offset.
    pub(super) held: Extents,
}


// ---------------------------------------------------------------------------------------------
// Effects and responses: values only this module constructs
// ---------------------------------------------------------------------------------------------

/// The question `allocate(demands)`, put to the owner's allocator. Answering it consumes it
/// ([`Allocate::answer`] in the buffer pool or [`Allocate::answer_ledger`] on a standalone
/// [`super::Arenas`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Allocate {
    pub(super) id: u64,
    pub(super) owner: QueueId,
    /// The ledger that asked: its identity `(owner, tag)` in the composing pool.
    pub(in crate::buffer_pool) ledger: LedgerId,
    /// Target arena identifying the asking ledger when a queue pair leases dual ledgers.
    pub(in crate::buffer_pool) arena: Option<u32>,
    pub(super) demands: Vec<(BlockId, Demand)>,
    /// Every place the owner's arenas hold, for an allocator instance that answers its first
    /// question and knows nothing of them.
    pub(super) held: Option<Vec<Page>>,
}

/// The question `migrate(unplaced)`, put to the owner's allocator. Answering it consumes it
/// ([`Migrate::answer`] in the buffer pool or [`Migrate::answer_ledger`] on a standalone
/// [`super::Arenas`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Migrate {
    pub(super) id: u64,
    pub(super) owner: QueueId,
    /// The ledger that asked: its identity `(owner, tag)` in the composing pool.
    pub(in crate::buffer_pool) ledger: LedgerId,
    /// Target arena identifying the asking ledger when a queue pair leases dual ledgers.
    pub(in crate::buffer_pool) arena: Option<u32>,
    pub(super) unplaced: Vec<(BlockId, Demand)>,
}

/// The pages of a block that its readers and writers address from now on: the workers write
/// them into the tables before the next batch.
#[derive(Debug, PartialEq, Eq)]
pub struct Place {
    pub(super) block: BlockId,
    pub(super) pages: Vec<Page>,
}

/// A copy of a block's page to `to`, then the repointing of its tables; reporting its end
/// consumes it ([`Move::finished`] in the buffer pool or [`Move::finished_ledger`] on a
/// standalone [`super::Arenas`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Move {
    pub(super) id: u64,
    /// The queue pair whose workers carry the move out: the lessee whose allocator named it.
    pub(super) owner: QueueId,
    /// The ledger whose move it is: its identity `(owner, tag)` in the composing pool.
    pub(in crate::buffer_pool) ledger: LedgerId,
    pub(super) block: BlockId,
    pub(super) page: Page,
    pub(super) to: Location,
    /// The stamps of every batch stated to write the owner's pages when the move was accepted:
    /// the copy starts after them.
    pub(super) after: Vec<Stamp>,
    /// Whether this move is a zero-copy page-table repoint (`Completion::Repoint`).
    pub(super) repoint: bool,
}

/// A moved page's block reads its page at `to` from now on: the composing pool repoints its
/// records of the block (the workers repointed their tables when they carried the move out).
#[derive(Debug, PartialEq, Eq)]
pub struct Repointed {
    pub(super) block: BlockId,
    pub(super) from: Page,
    pub(super) to: Location,
    pub(super) after: Vec<Stamp>,
}

/// An external-source publish move ended without repointing (either the copy failed or the block
/// was released while in flight): the composing pool releases `from` in its owning ledger when
/// `released` is true, and unpins the temporary publish pin on `block`.
#[derive(Debug, PartialEq, Eq)]
pub struct ExternalEnded {
    pub(super) block: BlockId,
    pub(super) from: Page,
    pub(super) released: bool,
    pub(super) after: Vec<Stamp>,
}

/// Places that are free again, which the owner's allocator learns through `deallocate`.
#[derive(Debug, PartialEq, Eq)]
pub struct Deallocate {
    pub(super) owner: QueueId,
    /// Foreign previous mover to notify so its worker tables retire carried-move entries before
    /// the current lessee can reallocate these pages (`None` for the current lessee's own free
    /// notification).
    pub(super) mover: Option<QueueId>,
    pub(super) pages: Vec<Page>,
}

/// Live places whose fixity changed, which the owner's allocator learns through `fix`: `fixed`
/// when another queue pair's tables name their blocks, so that the ledger refuses to move them
/// ([`fixed`]); movable again otherwise. The allocator learns it before any question after it,
/// so that it neither names a move the ledger refuses nor counts the room such a move frees.
#[derive(Debug, PartialEq, Eq)]
pub struct Fixed {
    pub(super) owner: QueueId,
    pub(super) pages: Vec<Page>,
    pub(super) fixed: bool,
}

/// The demands of the blocks the allocator found no room for after migrating: the engine asks
/// `Schedule::preempt` what gives way.
#[derive(Debug, PartialEq, Eq)]
pub struct Shortage {
    pub(super) owner: QueueId,
    pub(super) unplaced: Vec<(BlockId, Demand)>,
}

/// The demands of a publish relocation that found no room in their destination arena: their source
/// pages stay live where they are and may be retried once room opens.
#[derive(Debug, PartialEq, Eq)]
pub struct Unpublished {
    pub(super) demands: Vec<(BlockId, Demand)>,
}

/// Values the ledger refused in one step: offsets and moves that break its invariants, and
/// answers or reports of nothing it asked for (`hlse_allocator_refusals_total`).
#[derive(Debug, PartialEq, Eq)]
pub struct Refused {
    pub(super) count: u64,
}

/// What the ledger asks to be done.
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    Allocate(Allocate),
    Migrate(Migrate),
    Place(Place),
    Move(Move),
    Repointed(Repointed),
    ExternalEnded(ExternalEnded),
    Deallocate(Deallocate),
    Fixed(Fixed),
    Shortage(Shortage),
    Unpublished(Unpublished),
    Refused(Refused),
}

/// The allocator's offsets for the demands of a question, as it returned them. Only
/// [`Allocate::answer`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Answered {
    pub(super) id: u64,
    pub(super) offsets: Vec<Option<u64>>,
}

/// The allocator's moves for a question, as it returned them. Only [`Migrate::answer`]
/// constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Migrated {
    pub(super) id: u64,
    pub(super) moves: Vec<(Page, Location)>,
}

/// The end of a move. Only [`Move::finished`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Finished {
    pub(super) id: u64,
    pub(super) ok: bool,
    /// The stamps of the last batches launched with the page's old place: its readers.
    pub(super) after: Vec<Stamp>,
}

/// What reaches the ledger.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// A step of the groups of queue pair `queue` (the queue pair whose `Grow` it is, whose
    /// client is `stamp.0`): the stamp its batch carries, which writes the owner's pages, and the
    /// pages it needs. A step of a session that does not hold the lease (`stamp.0` is not the
    /// lessee's client) is placed by the lessee's allocator, but `queue`'s tables name the pages:
    /// `queue` names the blocks of its demands from now on, which fixes them ([`fixed`]).
    Step { stamp: Stamp, queue: QueueId, demands: Vec<(BlockId, Demand)> },
    /// The allocator's offsets ([`Allocate::answer`]).
    Answered(Answered),
    /// The allocator's moves ([`Migrate::answer`]).
    Migrated(Migrated),
    /// A move ended ([`Move::finished`]).
    Finished(Finished),
    /// The block gives up its pages `pages`: `after` holds the stamps of every batch that may
    /// read or write them. Its names stay: a block may give up its pages a part at a time (a page
    /// set of the pool holds many of its blocks), and the pages it keeps are still named; the
    /// names of a queue pair go when its session closes ([`Input::Close`]).
    Release { block: BlockId, pages: Vec<Page>, after: Vec<Stamp> },
    /// What a group's workers wrote into its `completed` word.
    Advance { client: ClientId, group: GroupId, completed: u64 },
    /// A new allocator instance answers the owner's questions from now on.
    Instance,
    /// The queue pair `lessee` holds the lease of the arenas from now on: the previous lessee's
    /// open question and the demands waiting behind it end short, and the next question states
    /// every place held. While the previous lessee's session is open its tables name every block
    /// live now, so it names each of them from now on, which fixes them; the new lessee's
    /// allocator is told the fixity of every live page ([`Output::Fixed`]).
    Lease { lessee: QueueId },
    /// The tables (or a copy) of queue pair `queue` name the pages of `block` from now on: a pin
    /// of a key another session, or the queue pair's own, published. A queue pair that does not
    /// hold the lease is no carrier of the lessee's moves, whose workers alone repoint tables at
    /// a move's end, so it names the block from now on, which fixes it ([`fixed`]); a pin of the
    /// lessee changes nothing.
    Pin { queue: QueueId, block: BlockId },
    /// Pins each caller-supplied live page of `block` against compaction in O(pages.len()) without
    /// fixing sibling pages of `block` in the same page set (used for cross-ledger dual-arena
    /// publish copies). Emits [`Output::Fixed`] only on per-page `unfixed -> fixed` transitions.
    PinPages { block: BlockId, pages: Vec<Page> },
    /// Releases the per-page publish pin on each page in `pages` in O(pages.len()). Any live page
    /// of `block` that was pinned and is neither block-fixed, copy-write-pinned, nor moving is
    /// stated movable again.
    UnpinPages { block: BlockId, pages: Vec<Page> },
    /// Pins each caller-supplied live page of `block` against compaction for an active copy writer
    /// (`writes += 1`) in O(pages.len()), refusing any in-flight `Migrate` answer that attempts to
    /// move it and emitting [`Output::Fixed`] only on per-page `unfixed -> fixed` transitions.
    PinWrite { block: BlockId, pages: Vec<Page> },
    /// Releases one copy-writer pin on each page in `pages` (`writes -= 1`) in O(pages.len()). Any
    /// live page of `block` whose pins drop to zero (`!publish && writes == 0`) and is neither
    /// block-fixed nor moving is stated movable again.
    UnpinWrite { block: BlockId, pages: Vec<Page> },
    /// The session of `client` closed: the tables of its queue pairs are gone, and they name no
    /// block any more. A block no other queue pair than the lessee names is movable again; when
    /// `client` is the lessee's, a later lease adds no name for it.
    Close { client: ClientId },
    /// The arena numbered `arena` takes `bytes` from now on: its quota changed. It grows freely
    /// and shrinks only once no range it holds reaches past its new end; otherwise it keeps its
    /// bytes.
    Resize { arena: u32, bytes: u64 },
    /// Relocation demands for existing live pages (`copy_of = Some(Page(src))`, `block` matching
    /// the live page's block): asks the lessee's allocator for destinations and starts `Move`
    /// flights for accepted offsets without emitting destructive shortages on lack of room.
    Publish { demands: Vec<(BlockId, Demand)> },
    /// Zero-copy page-table repoint of live pages `(from, to)` of `block` in this ledger to
    /// already-resident shared pages `to`: starts `repoint = true` flights emitting
    /// `Completion::Repoint`, retiring each `from` once `Request::Moved` completes.
    Repoint { block: BlockId, pages: Vec<(Page, Page)> },
}

impl Allocate {
    pub open(in crate::buffer_pool::arena) spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_ledger(&self) -> LedgerId {
        self.ledger
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_demands(&self) -> Seq<(BlockId, Demand)> {
        self.demands@
    }

    /// Stamps the disambiguating target arena onto an outgoing `Allocate` upcall when its lessee
    /// leases dual ledgers.
    pub(in crate::buffer_pool) fn with_arena(mut self, arena: Option<u32>) -> (res: Self)
        ensures
            res.spec_id() == self.spec_id(),
            res.spec_ledger() == self.spec_ledger(),
            res.spec_demands() == self.spec_demands(),
    {
        self.arena = arena;
        self
    }
}

impl Migrate {
    pub open(in crate::buffer_pool::arena) spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_ledger(&self) -> LedgerId {
        self.ledger
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_unplaced(&self) -> Seq<(BlockId, Demand)> {
        self.unplaced@
    }

    /// Stamps the disambiguating target arena onto an outgoing `Migrate` upcall when its lessee
    /// leases dual ledgers.
    pub(in crate::buffer_pool) fn with_arena(mut self, arena: Option<u32>) -> (res: Self)
        ensures
            res.spec_id() == self.spec_id(),
            res.spec_ledger() == self.spec_ledger(),
            res.spec_unplaced() == self.spec_unplaced(),
    {
        self.arena = arena;
        self
    }
}

impl Place {
    pub open(in crate::buffer_pool::arena) spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_pages(&self) -> Seq<Page> {
        self.pages@
    }
}

impl Move {
    pub open(in crate::buffer_pool::arena) spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_owner(&self) -> QueueId {
        self.owner
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_ledger(&self) -> LedgerId {
        self.ledger
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_page(&self) -> Page {
        self.page
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_to(&self) -> Location {
        self.to
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_repoint(&self) -> bool {
        self.repoint
    }
}

impl Repointed {
    pub open(in crate::buffer_pool::arena) spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_from(&self) -> Page {
        self.from
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_to(&self) -> Location {
        self.to
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }
}

impl ExternalEnded {
    pub open(in crate::buffer_pool::arena) spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_from(&self) -> Page {
        self.from
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_released(&self) -> bool {
        self.released
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }
}

impl Deallocate {
    pub open(in crate::buffer_pool::arena) spec fn spec_pages(&self) -> Seq<Page> {
        self.pages@
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_mover(&self) -> Option<QueueId> {
        self.mover
    }
}

impl Fixed {
    pub open(in crate::buffer_pool::arena) spec fn spec_owner(&self) -> QueueId {
        self.owner
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_pages(&self) -> Seq<Page> {
        self.pages@
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_fixed(&self) -> bool {
        self.fixed
    }
}

impl Refused {
    pub open(in crate::buffer_pool::arena) spec fn spec_count(&self) -> u64 {
        self.count
    }
}

impl Answered {
    pub open(in crate::buffer_pool::arena) spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_offsets(&self) -> Seq<Option<u64>> {
        self.offsets@
    }
}

impl Migrated {
    pub open(in crate::buffer_pool::arena) spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_moves(&self) -> Seq<(Page, Location)> {
        self.moves@
    }
}

impl Finished {
    pub open(in crate::buffer_pool::arena) spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_ok(&self) -> bool {
        self.ok
    }

    pub open(in crate::buffer_pool::arena) spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }

    /// The number of the move that ended.
    pub(crate) fn id(&self) -> (id: u64)
        ensures
            id == self.spec_id(),
    {
        self.id
    }

    /// Whether the move's copy and the repointing of its block's tables were carried out.
    pub(crate) fn ok(&self) -> (ok: bool)
        ensures
            ok == self.spec_ok(),
    {
        self.ok
    }

    /// The stamps of the last batches launched with the page's old place, taken out of the end
    /// by a pool that holds the end until its copies stop reading the move's block
    /// ([`crate::buffer_pool::pages::HeldEnd`]).
    pub(crate) fn into_after(self) -> (after: Vec<Stamp>)
        ensures
            after@ == self.spec_after(),
    {
        self.after
    }

    /// The end of move `id`, carried out, whose old place batches stamped `after` read: the end a
    /// held end states once its ledger takes it.
    pub(crate) fn carried(id: u64, after: Vec<Stamp>) -> (end: Finished)
        ensures
            end.spec_id() == id,
            end.spec_ok(),
            end.spec_after() == after@,
    {
        Finished { id, ok: true, after }
    }
}

impl Output {
    /// The notice of `count` refusals.
    pub open(in crate::buffer_pool::arena) spec fn spec_refused(count: u64) -> Output {
        Output::Refused(Refused { count })
    }
}

impl Place {
    /// The block and the pages it reads from now on, taken out of the placement by the pool that
    /// carries it out.
    pub(crate) fn into_parts(self) -> (parts: (BlockId, Vec<Page>))
        ensures
            parts.0 == self.spec_block(),
            parts.1@ == self.spec_pages(),
    {
        (self.block, self.pages)
    }
}

impl Repointed {
    /// The block, the place its page left, the place it reads it at from now on, and the reader
    /// stamps reported at move completion.
    pub(crate) fn into_parts(self) -> (parts: (BlockId, Page, Location, Vec<Stamp>))
        ensures
            parts.0 == self.spec_block(),
            parts.1 == self.spec_from(),
            parts.2 == self.spec_to(),
            parts.3@ == self.spec_after(),
    {
        (self.block, self.from, self.to, self.after)
    }
}

impl ExternalEnded {
    /// The block, its external source page, whether the block was released in flight, and the
    /// reader stamps to wait for before reusing `from`.
    pub(crate) fn into_parts(self) -> (parts: (BlockId, Page, bool, Vec<Stamp>))
        ensures
            parts.0 == self.spec_block(),
            parts.1 == self.spec_from(),
            parts.2 == self.spec_released(),
            parts.3@ == self.spec_after(),
    {
        (self.block, self.from, self.released, self.after)
    }
}

impl Deallocate {
    /// The places that are free again and the foreign previous mover to notify, if any.
    pub(crate) fn into_parts(self) -> (parts: (Vec<Page>, Option<QueueId>))
        ensures
            parts.0@ == self.spec_pages(),
            parts.1 == self.spec_mover(),
    {
        (self.pages, self.mover)
    }
}

impl Fixed {
    /// The places and whether they are fixed, taken out of the statement by the pool that
    /// forwards it to the allocator.
    pub(crate) fn into_parts(self) -> (parts: (Vec<Page>, bool))
        ensures
            parts.0@ == self.spec_pages(),
            parts.1 == self.spec_fixed(),
    {
        (self.pages, self.fixed)
    }
}

impl Shortage {
    /// The demands of the blocks found no room.
    pub(crate) fn into_unplaced(self) -> (unplaced: Vec<(BlockId, Demand)>) {
        self.unplaced
    }
}

impl Unpublished {
    /// The publish relocation demands that found no room.
    pub(crate) fn into_demands(self) -> (demands: Vec<(BlockId, Demand)>) {
        self.demands
    }
}

impl Refused {
    /// The number of values refused.
    pub(crate) fn count(&self) -> (count: u64)
        ensures
            count == self.spec_count(),
    {
        self.count
    }
}


/// One arena as the abstraction states it.
pub ghost struct ArenaView {
    pub index: u32,
    pub medium: Medium,
    pub bytes: u64,
    pub held: Seq<Held>,
}

/// The abstraction of [`Arenas`] that its steps are stated over: every field of the ledger but
/// the late-fixed blocks, which decide only whether a dropped move is counted, and every output
/// queued and not yet taken.
pub ghost struct ArenasView {
    pub owner: QueueId,
    pub tag: u8,
    pub lessee: QueueId,
    pub names: Map<BlockId, Vec<QueueId>>,
    pub page_pins: Map<(u32, u64, u64), PagePin>,
    pub lessee_open: bool,
    pub arenas: Seq<ArenaView>,
    pub completed: Seq<Stamp>,
    pub writers: Seq<Stamp>,
    pub retirements: Seq<Retirement>,
    pub flights: Seq<Flight>,
    pub question: Question,
    pub pending: Seq<Vec<(BlockId, Demand)>>,
    pub pending_publishes: Seq<Vec<(BlockId, Demand)>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
    pub outputs: Seq<Output>,
}

impl ArenaState {
    pub open(in crate::buffer_pool::arena) spec fn view(&self) -> ArenaView {
        ArenaView {
            index: self.index,
            medium: self.medium,
            bytes: self.bytes,
            held: self.held@,
        }
    }

    /// The arena's number, host-wide.
    pub(crate) fn index(&self) -> (index: u32)
        ensures
            index == self.view().index,
    {
        self.index
    }

    /// The arena's bytes.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> (bytes: u64)
        ensures
            bytes == self.view().bytes,
    {
        self.bytes
    }


    /// Every held range, in order of offset.
    pub fn held(&self) -> (held: Vec<Held>)
        ensures
            ordered(self.view().held) ==> held@ == self.view().held,
    {
        self.held.to_vec()
    }
}


} // verus!

// What an output states, and the responses made by consuming it. None of these constructs an
// effect, or a response other than the one its output answers.

impl Allocate {
    /// The question's number, which its answer carries.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The queue pair whose allocator answers.
    pub fn owner(&self) -> QueueId {
        self.owner
    }

    /// The pages asked for, in order: one block's demands after another.
    pub fn demands(&self) -> &[(BlockId, Demand)] {
        &self.demands
    }

    /// Every place the owner's arenas hold, for an allocator instance that has answered no
    /// question yet; `None` otherwise.
    pub fn held(&self) -> Option<&[Page]> {
        self.held.as_deref()
    }

    /// Target arena identifying the asking ledger when a queue pair leases dual ledgers.
    pub fn arena(&self) -> Option<u32> {
        self.arena
    }

    /// The allocator's offsets for the demands, in their order (`None` where it found no room or
    /// leaves an optional page out), as an input of a standalone [`super::Arenas`] ledger.
    pub fn answer_ledger(self, offsets: Vec<Option<u64>>) -> Input {
        Input::Answered(Answered {
            id: self.id,
            offsets,
        })
    }
}

impl Migrate {
    /// The question's number, which its answer carries.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The queue pair whose allocator answers.
    pub fn owner(&self) -> QueueId {
        self.owner
    }

    /// The required pages `allocate` left without room; none at a step's end.
    pub fn unplaced(&self) -> &[(BlockId, Demand)] {
        &self.unplaced
    }

    /// Target arena identifying the asking ledger when a queue pair leases dual ledgers.
    pub fn arena(&self) -> Option<u32> {
        self.arena
    }

    /// The pages the allocator moves, each to its new place, in the order the base moves them,
    /// as an input of a standalone [`super::Arenas`] ledger.
    pub fn answer_ledger(self, moves: Vec<(Page, Location)>) -> Input {
        Input::Migrated(Migrated { id: self.id, moves })
    }
}

impl Place {
    /// The block the pages are of.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// The block's pages, in the order of its demands.
    pub fn pages(&self) -> &[Page] {
        &self.pages
    }
}

impl Move {
    /// The move's number, which its end carries.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The queue pair whose workers carry the move out and report its end: the lessee whose
    /// allocator named it, whoever holds the lease since.
    pub fn owner(&self) -> QueueId {
        self.owner
    }

    /// The page's place now.
    pub fn page(&self) -> Page {
        self.page
    }

    /// Where the page goes.
    pub fn to(&self) -> Location {
        self.to
    }

    /// The cross-session stamps of every batch stated to write the owner's pages when the move
    /// was accepted: the copy starts after them.
    pub(crate) fn stamps(&self) -> &[Stamp] {
        &self.after
    }

    /// Whether this move is a zero-copy page-table repoint (`Completion::Repoint`).
    pub(crate) fn is_repoint(&self) -> bool {
        self.repoint
    }

    /// The copy and the repointing of the block's tables ended (`ok` when both succeeded);
    /// `after` holds the stamps of the last batches launched with the page's old place. An input
    /// of a standalone [`super::Arenas`] ledger.
    pub fn finished_ledger(self, ok: bool, after: Vec<Stamp>) -> Input {
        Input::Finished(Finished {
            id: self.id,
            ok,
            after,
        })
    }
}

#[cfg(test)]
impl Repointed {
    /// The page's old place.
    pub(crate) fn from(&self) -> Page {
        self.from
    }

    /// The page's new place.
    pub(crate) fn to(&self) -> Location {
        self.to
    }
}

#[cfg(test)]
impl ExternalEnded {
    /// The block whose external cross-ledger publish move ended.
    pub(crate) fn block(&self) -> BlockId {
        self.block
    }

    /// The source page in the external ledger.
    pub(crate) fn from(&self) -> Page {
        self.from
    }

    /// Whether the block was released while this external move was in flight.
    pub(crate) fn released(&self) -> bool {
        self.released
    }
}

#[cfg(test)]
impl Deallocate {
    /// The queue pair whose allocator learns it.
    pub(crate) fn owner(&self) -> QueueId {
        self.owner
    }

    /// The foreign previous mover to notify so its tables retire carried-move entries, if any.
    pub(crate) fn mover(&self) -> Option<QueueId> {
        self.mover
    }

    /// The places free again.
    pub(crate) fn pages(&self) -> &[Page] {
        &self.pages
    }
}

#[cfg(test)]
impl Fixed {
    /// The queue pair whose allocator learns the fixity: the lessee.
    pub(crate) fn owner(&self) -> QueueId {
        self.owner
    }

    /// The live places whose fixity changed.
    pub(crate) fn pages(&self) -> &[Page] {
        &self.pages
    }

    /// Whether the places are fixed from now on, or movable again.
    pub(crate) fn fixed(&self) -> bool {
        self.fixed
    }
}

#[cfg(test)]
impl Shortage {
    /// The required pages left without room.
    pub(crate) fn unplaced(&self) -> &[(BlockId, Demand)] {
        &self.unplaced
    }
}

#[cfg(test)]
impl Unpublished {
    /// The publish relocation demands that found no room.
    pub(crate) fn demands(&self) -> &[(BlockId, Demand)] {
        &self.demands
    }
}
