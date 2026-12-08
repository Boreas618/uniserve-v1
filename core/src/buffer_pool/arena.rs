//! The arena ledger: where every page of one owner's arenas lies, what holds each byte, and the
//! checks that keep a wrong allocator from costing more than room.
//!
//! An **arena** is memory mapped once (a GPU's, or a scheduler's share of a host's); a **page** is
//! what a kernel reads from one starting address; a **move** copies a page elsewhere and repoints
//! it (`hlse::allocator`). The `Allocator` package chooses offsets and moves and holds no
//! memory. [`Arenas`] is the machine that holds the arenas of one owner, the queue pair whose
//! allocator answers for them: per arena, every held range ([`Held`]) as one of
//!
//! - [`Hold::Live`]: a page of a block, read by its holders and written by the block's writers;
//! - [`Hold::Retired`]: bytes a page left, which steps may still read, waiting for the stamps of
//!   their retirement ([`Retirement`]);
//! - [`Hold::Moving`]: the destination of a move in flight ([`Flight`]), written by its copy.
//!
//! # What is proved
//!
//! The steps are stated over the abstraction `ArenasView` (every field, and every output queued
//! and not yet taken), and [`Machine::take`] is proved, in Verus, to be a step of `spec_take`
//! that keeps `spec_inv`:
//!
//! | Property | Statement | Where |
//! | --- | --- | --- |
//! | I1 | The held ranges of an arena are pairwise apart, inside it, each at a multiple of its alignment | `spec_arenas_wf`, in the invariant and every step |
//! | I2 | A retired range returns to free only on an `Advance` that reaches its retirement's stamps, and then a `Deallocate` names it; every such range is returned | `freed_ok`, `deallocated`, `spec_frees` |
//! | I3 | A `Move` carries the stamps of every batch stated to write the owner's pages; a move's destination becomes its block's page only when it ends well, its source then retired under the end's stamps; a failed move frees its destination and keeps its source; a release while it moves retires both once it ends | `emitted_one`, `turn`, `end_ok` |
//! | One holder | A live range is one block's, and turns into another hold only by its block's release or its move's end; it never becomes another block's | `turn`, `kept_one` |
//! | Deferred release | A step places ranges only in bytes no range held before it meets, so the bytes of a page are reused only after the stamps of every step that writes or reads it | `fresh_one` with I2 |
//! | Outputs | Every `Place` names live pages of its block; every `Deallocate` names free bytes; a question is the one open | `emitted_one` |
//! | Refusals | An offset that breaks I1 is refused and counted, and changes no range: the allocator's mistake costs room, never a page | `spec_counts`, `kept_one` |
//! | Unasked | An answer to no open question, or the end of no move in flight, changes nothing but the refusal count | `unasked`, `ignored` |
//! | Fixity | No move starts for a fixed block, one a queue pair other than the lessee names; names change only as `Step`, `Pin`, `Lease` and `Close` state; every `Fixed` states the fixity of live pages | `fixed`, `fixes`, `survives_close`, `migrating`, `spec_frame`, `emitted_one`, `fixity_stated` |
//!
//! The invariant also keeps every retired range's retirement and every moving range's move in
//! the ledger, so that no range is held for ever. The same rules are modelled in TLA+ as the arena
//! section of the buffer pool's model (`tools/verification/buffer-pool/model/Arena.tla`).
//!
//! # A question at a time, and the shortage episode
//!
//! One question is open per owner. A step's demands are asked as `allocate` ([`Allocate`]), or
//! wait in order behind the open question. A block (a run of consecutive demands of one block) is
//! placed whole or not at all: its pages are checked one by one against what the arenas hold, what
//! the answer already accepted or undid, and the block's other pages; a block with an offset
//! missing or refused is undone, and its pages, never published, are deallocated at once. When a
//! required block finds no room, the ledger asks `migrate(unplaced)` ([`Migrate`]) for the
//! demands that found no place, performs the moves it accepts, waits for them to end and their
//! sources to return, and asks `allocate` again for every demand of the blocks left unplaced; a
//! block still unplaced then is a [`Shortage`]. At the end of every step of the owner's session
//! with no question open, the ledger asks `migrate(&[])` for the moves the allocator wants on its
//! own.
//!
//! # Only the ledger makes effects, and a response is made by consuming what it answers
//!
//! Every output is a value only this module constructs: its fields are private, it has no public
//! constructor and it is not `Clone`. A question is answered only by consuming it
//! ([`Allocate::answer`], [`Migrate::answer`]), and a move's end is reported only by consuming
//! the move ([`Move::finished`]). The ledger still checks every response against what it asked,
//! refuses and counts ([`Arenas::refusals`]) what answers nothing, and changes nothing for it.
//!
//! A backend that places a page itself does not compile:
//!
//! ```compile_fail,E0451
//! use hlse_core::buffer_pool::arena::Place;
//! let forged = Place { block: 1, pages: Vec::new() };
//! ```
//!
//! Nor does one that answers in place of the allocator, or reports a move it was not handed:
//!
//! ```compile_fail,E0451
//! use hlse_core::buffer_pool::arena::{Answered, Input};
//! let forged = Input::Answered(Answered { id: 0, offsets: vec![Some(0)] });
//! ```
//!
//! ```compile_fail,E0451
//! use hlse_core::buffer_pool::arena::{Finished, Input};
//! let forged = Input::Finished(Finished { id: 0, ok: true, after: Vec::new() });
//! ```
//!
//! Nor one that answers a question twice:
//!
//! ```compile_fail,E0382
//! use hlse_core::Machine;
//! use hlse_core::buffer_pool::arena::{Arenas, Demand, Input, Output};
//! use hlse_core::storage::{GroupId, Medium, OwnerId};
//!
//! let mut arenas = Arenas::new((1, 0), &vec![(0, Medium::Device, 1 << 20)]).unwrap();
//! let demand = Demand {
//!     block: 1, owner: OwnerId(1), context: 0, position: 64, arena: 0,
//!     bytes: 4096, align: 4096, optional: false, copy_of: None,
//! };
//! arenas.take(Input::Step { stamp: (1, GroupId(0), 1), queue: (1, 0), demands: vec![demand] });
//! let Some(Output::Allocate(question)) = arenas.next() else { return };
//! let first = question.answer(vec![Some(0)]);
//! let second = question.answer(vec![Some(4096)]);
//! ```
//!
//! Nor one that carries a placement out twice:
//!
//! ```compile_fail,E0382
//! use hlse_core::Machine;
//! use hlse_core::buffer_pool::arena::{Arenas, Demand, Input, Output, Place};
//! use hlse_core::storage::{GroupId, Medium, OwnerId};
//!
//! fn write_tables(_: Place) {}
//!
//! let mut arenas = Arenas::new((1, 0), &vec![(0, Medium::Device, 1 << 20)]).unwrap();
//! let demand = Demand {
//!     block: 1, owner: OwnerId(1), context: 0, position: 64, arena: 0,
//!     bytes: 4096, align: 4096, optional: false, copy_of: None,
//! };
//! arenas.take(Input::Step { stamp: (1, GroupId(0), 1), queue: (1, 0), demands: vec![demand] });
//! let Some(Output::Allocate(question)) = arenas.next() else { return };
//! arenas.take(question.answer(vec![Some(0)]));
//! while let Some(output) = arenas.next() {
//!     if let Output::Place(place) = output {
//!         write_tables(place);
//!         write_tables(place);
//!     }
//! }
//! ```
//!
//! What the types allow, the same calls in their right order, through the one loop that joins a
//! machine and its backend ([`crate::machine::run`]):
//!
//! ```
//! use std::collections::VecDeque;
//! use hlse_core::buffer_pool::arena::{Arenas, Demand, Input, Output, Page};
//! use hlse_core::machine::{Backend, run};
//! use hlse_core::storage::{GroupId, Medium, OwnerId};
//!
//! /// A backend whose allocator places pages one after another, and whose workers write each
//! /// placement into the tables.
//! struct Workers {
//!     events: VecDeque<Input>,
//!     next: u64,
//!     tables: Vec<(usize, Vec<Page>)>,
//! }
//!
//! impl Backend<Arenas> for Workers {
//!     fn perform(&mut self, output: Output) {
//!         match output {
//!             // The allocator's answer; a real backend calls `Allocator::allocate` in its instance.
//!             Output::Allocate(question) => {
//!                 let offsets = question
//!                     .demands()
//!                     .iter()
//!                     .map(|demand| {
//!                         let offset = self.next.div_ceil(demand.align) * demand.align;
//!                         self.next = offset + demand.bytes;
//!                         Some(offset)
//!                     })
//!                     .collect();
//!                 self.events.push_back(question.answer(offsets));
//!             }
//!             Output::Migrate(question) => self.events.push_back(question.answer(Vec::new())),
//!             // The workers write the block's pages into the tables before the next batch.
//!             Output::Place(place) => self.tables.push((place.block(), place.pages().to_vec())),
//!             other => panic!("{other:?}"),
//!         }
//!     }
//!
//!     fn wait(&mut self) -> Option<Input> {
//!         self.events.pop_front()
//!     }
//! }
//!
//! let page = |block, bytes| Demand {
//!     block, owner: OwnerId(1), context: 0, position: 64, arena: 0,
//!     bytes, align: 4096, optional: false, copy_of: None,
//! };
//! let mut arenas = Arenas::new((1, 0), &vec![(0, Medium::Device, 1 << 20)]).unwrap();
//! let mut workers = Workers {
//!     events: VecDeque::from([Input::Step {
//!         stamp: (1, GroupId(0), 1),
//!         queue: (1, 0),
//!         demands: vec![page(1, 4096), page(1, 4096), page(2, 8192)],
//!     }]),
//!     next: 0,
//!     tables: Vec::new(),
//! };
//! run(&mut arenas, &mut workers);
//!
//! assert_eq!(workers.tables.len(), 2);
//! assert_eq!(workers.tables[1].1, [Page { arena: 0, offset: 8192, bytes: 8192 }]);
//! assert_eq!(arenas.refusals(), 0);
//! ```
//!
//! # How the buffer pool composes it
//!
//! The ledger is self-contained: it uses nothing of [`super::BufferPool`]. The pool holds one
//! [`Arenas`] per queue pair that owns arenas and turns its inputs into the ledger's (the pool's
//! side is `super::pages`):
//!
//! | `BufferPool` input | Ledger input |
//! | --- | --- |
//! | `Admit { client, open }` | [`Arenas::new`] for each scheduler queue pair of the session: the device arena of each of its groups and its share of the host arena |
//! | Queue-pair `Grow` of a step, of the lessee or of another session that maps the arenas | [`Input::Step`]: the step's batch stamp, its queue pair and the demands derived from the classes' page shapes; the queue pair of another session names the blocks of its step, which are fixed |
//! | The engine's answer to a held `Allocate` or `Migrate` | [`Allocate::answer`], [`Migrate::answer`] |
//! | A worker's end of a held `Move` | [`Move::finished`] |
//! | The drop of a paged block's last reference, by `Release`, `Evict`, `Detach` or a close | [`Input::Release`] with the block's pages; the stamps of the batches that read them are the ledger's own `Advance`s |
//! | `Advance { client, group, completed }` | [`Input::Advance`] to every owner's ledger (a shared page's readers may be of another session); a closed session's groups advance to `u64::MAX` |
//! | A new allocator instance of the queue pair (`Instance`) | [`Input::Instance`] |
//! | A queue pair that maps the arenas takes their lease (`Lease`, or its admission once the lessee's session closed) | [`Input::Lease`]: the previous lessee names every live block while its session is open |
//! | A `Pin` or a `Clone` of a queue pair whose tables or copy then name a paged block's pages | [`Input::Pin`]: the queue pair names the block, which is fixed, unless it holds the lease |
//! | The close of a session, before its ledgers retire | [`Input::Close`] to every ledger: the session's queue pairs name nothing any more |
//! | `Resize { arena, bytes }` of an arena the queue pair's ledger holds | [`Input::Resize`] |
//!
//! A block is **fixed** while a queue pair other than the lessee names it: that queue pair's tables
//! name its pages, and only the tables of the queue pair whose workers carry a move out are
//! repointed at its end, so no move of a fixed block starts. Fixity is stated to the lessee's
//! allocator ([`Output::Fixed`]) rather than learned from refusals: a fixed page it never proposes
//! to move costs no refused move. A move it proposed before it was told is dropped without a
//! refusal ([`Arenas::migrated`]), and its destination returns to the allocator as a refused
//! move's does.
//!
//! Its outputs: [`Output::Place`] becomes the pool's placement completion for the block's owner
//! table; [`Output::Repointed`] repoints the pool's record of the block's pages; [`Output::Fixed`]
//! goes to the lessee's allocator as the fixity of its pages; [`Output::Allocate`],
//! [`Output::Migrate`], [`Output::Move`], [`Output::Deallocate`], [`Output::Shortage`] and
//! [`Output::Refused`] leave through the pool to its backend as they are. An arena may grow at any
//! time, and shrinks only once no range reaches past its new end.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;
use crate::storage::{GroupId, Medium, OwnerId};

use super::util::vec_reverse;
use super::{BlockId, ClientId, QueueId};

mod extents;

pub use extents::Extents;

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
/// are, or go: [`crate::storage::Location`].
pub use crate::storage::{Location, Page};

/// A page a step needs, or a copy the base may keep: the allocator's `Demand`, with the block it
/// is a page of.
///
/// The ledger reads `block`, `arena`, `bytes`, `align` and `optional`; it carries `owner`,
/// `context`, `position` and `copy_of` to the allocator untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Demand {
    /// The page set the page belongs to. The demands of one block are listed one after another,
    /// and a block is placed whole or not at all.
    pub block: BlockId,
    /// The request whose context grows, or whose page the copy duplicates.
    pub owner: OwnerId,
    /// The context, as its index in the model's declaration.
    pub context: u32,
    /// The position after the page's last one.
    pub position: u32,
    /// The arena the page goes in.
    pub arena: u32,
    /// The page's bytes; a page of no bytes cannot be placed.
    pub bytes: u64,
    /// The alignment its kernel reads it at: the offset must be a multiple of it, and 0 cannot be
    /// placed.
    pub align: u64,
    /// Whether the base may go without the page: a copy kept only for later reuse.
    pub optional: bool,
    /// What the page copies: `None` for bytes a step computes, else where they are now.
    pub copy_of: Option<Location>,
}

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
    Allocate { id: u64, demands: Vec<Demand>, second: bool },
    /// `migrate(unplaced)` is asked for the demands `allocate` left without an offset, and
    /// `retry` holds every demand of their blocks, which `allocate` is asked for again; with none
    /// unplaced, at a step's end.
    Migrate { id: u64, unplaced: Vec<Demand>, retry: Vec<Demand> },
    /// The moves `migrate(unplaced)` answered are in flight, or their sources wait for their
    /// readers: once none is left, `allocate(retry)` is asked again.
    Waiting { retry: Vec<Demand>, flights: Vec<u64>, retirements: Vec<u64> },
    /// `allocate(demands)` asked to relocate existing live pages (`copy_of = Some(Page(src))`)
    /// into another arena or below a bound: accepted offsets start `Move` flights, and unplaced
    /// demands leave their sources live and emit [`Output::Unpublished`].
    Publish { id: u64, demands: Vec<Demand> },
}

/// One arena: memory mapped once, a GPU's or a host's share, whose bytes its owner's allocator
/// places.
#[derive(Debug)]
pub struct ArenaState {
    index: u32,
    medium: Medium,
    bytes: u64,
    /// The queue pair whose allocator answers for the arena.
    owner: QueueId,
    /// Every range a live page, a retired page or a move's destination holds, by offset.
    held: Extents,
}

// ---------------------------------------------------------------------------------------------
// I1: held ranges are apart, inside their arena, and aligned
// ---------------------------------------------------------------------------------------------

/// The byte after a held range's last.
pub open spec fn held_end(h: Held) -> int {
    h.offset as int + h.bytes as int
}

/// The range `h` and the bytes `[offset, offset + bytes)` share no byte.
pub open spec fn apart(h: Held, offset: int, bytes: int) -> bool {
    held_end(h) <= offset || offset + bytes <= h.offset as int
}

/// Ranges in order of offset, each ending at or before the next starts, none empty: pairwise
/// apart.
pub open spec fn ordered(s: Seq<Held>) -> bool {
    &&& forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).bytes > 0
    &&& forall|i: int, j: int|
        #![trigger s[i], s[j]]
        0 <= i < j < s.len() ==> held_end(s[i]) <= s[j].offset as int
}

/// One range lies inside an arena of `bytes` at a multiple of its alignment.
pub open spec fn within(h: Held, bytes: u64) -> bool {
    &&& held_end(h) <= bytes as int
    &&& h.align > 0
    &&& h.offset % h.align == 0
}

/// Every range lies inside an arena of `bytes` at a multiple of its alignment.
pub open spec fn bounded(s: Seq<Held>, bytes: u64) -> bool {
    forall|i: int| 0 <= i < s.len() ==> within(#[trigger] s[i], bytes)
}

/// I1 of one arena: its held ranges are pairwise apart, inside it, and aligned.
pub open spec fn arena_wf(s: Seq<Held>, bytes: u64) -> bool {
    ordered(s) && bounded(s, bytes)
}

/// No range of `s` meets the bytes `[offset, offset + bytes)`.
pub open spec fn free_in(s: Seq<Held>, offset: int, bytes: int) -> bool {
    forall|i: int| 0 <= i < s.len() ==> apart(#[trigger] s[i], offset, bytes)
}

/// Every range of `s` is apart from every range of `t`.
pub open spec fn apart_all(s: Seq<Held>, t: Seq<Held>) -> bool {
    forall|i: int, j: int|
        #![trigger s[i], t[j]]
        0 <= i < s.len() && 0 <= j < t.len() ==> apart(s[i], t[j].offset as int, t[j].bytes as int)
}

/// The page of the range `h` of arena `index`.
pub open spec fn page_of(index: u32, h: Held) -> Page {
    Page { arena: index, offset: h.offset, bytes: h.bytes }
}

proof fn lemma_ordered_before(s: Seq<Held>, i: int, j: int)
    requires
        ordered(s),
        0 <= i < j < s.len(),
    ensures
        s[i].offset < s[j].offset,
        held_end(s[i]) <= s[j].offset as int,
        apart(s[i], s[j].offset as int, s[j].bytes as int),
        apart(s[j], s[i].offset as int, s[i].bytes as int),
{
    assert(s[i].bytes > 0);
    assert(s[j].bytes > 0);
}

/// Two ranges of an ordered sequence at one offset are one range.
proof fn lemma_ordered_unique(s: Seq<Held>, i: int, j: int)
    requires
        ordered(s),
        0 <= i < s.len(),
        0 <= j < s.len(),
        s[i].offset == s[j].offset,
    ensures
        i == j,
{
    if i < j {
        lemma_ordered_before(s, i, j);
    } else if j < i {
        lemma_ordered_before(s, j, i);
    }
}

/// A sequence whose every range is one of `s` or of `t` lies within `bytes` when they do.
proof fn lemma_bounded_cover(u: Seq<Held>, s: Seq<Held>, t: Seq<Held>, bytes: u64)
    requires
        bounded(s, bytes),
        bounded(t, bytes),
        forall|x: Held| u.contains(x) ==> s.contains(x) || t.contains(x),
    ensures
        bounded(u, bytes),
{
    assert forall|i: int| 0 <= i < u.len() implies within(#[trigger] u[i], bytes) by {
        assert(u.contains(u[i]));
        if s.contains(u[i]) {
            let k = choose|k: int| 0 <= k < s.len() && s[k] == u[i];
            assert(within(s[k], bytes));
        } else {
            let k = choose|k: int| 0 <= k < t.len() && t[k] == u[i];
            assert(within(t[k], bytes));
        }
    };
}

/// Bytes free in `s` and `t` are free in a sequence whose every range is one of theirs.
proof fn lemma_free_cover(u: Seq<Held>, s: Seq<Held>, t: Seq<Held>, offset: int, bytes: int)
    requires
        free_in(s, offset, bytes),
        free_in(t, offset, bytes),
        forall|x: Held| u.contains(x) ==> s.contains(x) || t.contains(x),
    ensures
        free_in(u, offset, bytes),
{
    assert forall|i: int| 0 <= i < u.len() implies apart(#[trigger] u[i], offset, bytes) by {
        assert(u.contains(u[i]));
        if s.contains(u[i]) {
            let k = choose|k: int| 0 <= k < s.len() && s[k] == u[i];
            assert(apart(s[k], offset, bytes));
        } else {
            let k = choose|k: int| 0 <= k < t.len() && t[k] == u[i];
            assert(apart(t[k], offset, bytes));
        }
    };
}

/// The first range at or after `offset`: every range before it starts before `offset`.
fn lower(s: &Vec<Held>, offset: u64) -> (idx: usize)
    requires
        ordered(s@),
    ensures
        idx <= s@.len(),
        forall|k: int| 0 <= k < idx ==> (#[trigger] s@[k]).offset < offset,
        forall|k: int| idx <= k < s@.len() ==> (#[trigger] s@[k]).offset >= offset,
{
    let mut lo: usize = 0;
    let mut hi: usize = s.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= s@.len(),
            ordered(s@),
            forall|k: int| 0 <= k < lo ==> (#[trigger] s@[k]).offset < offset,
            forall|k: int| hi <= k < s@.len() ==> (#[trigger] s@[k]).offset >= offset,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if s[mid].offset < offset {
            proof {
                assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] s@[k]).offset < offset by {
                    if k < mid {
                        lemma_ordered_before(s@, k, mid as int);
                    }
                };
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < s@.len() implies (#[trigger] s@[k]).offset >= offset by {
                    if k > mid {
                        lemma_ordered_before(s@, mid as int, k);
                    }
                };
            }
            hi = mid;
        }
    }
    lo
}

/// Whether the bytes `[offset, offset + bytes)` meet no range of `s`.
fn fits(s: &Vec<Held>, offset: u64, bytes: u64) -> (ok: bool)
    requires
        ordered(s@),
        bytes > 0,
    ensures
        ok <==> free_in(s@, offset as int, bytes as int),
{
    let idx = lower(s, offset);
    // The range before `idx` starts before `offset`, so it must end by it; the range at `idx`
    // starts at or after `offset`, so the bytes must end by its start.
    let left = idx == 0 || s[idx - 1].bytes <= offset - s[idx - 1].offset;
    let right = idx == s.len() || (offset as u128) + (bytes as u128) <= s[idx].offset as u128;
    proof {
        let v = s@;
        if left && right {
            assert forall|k: int| 0 <= k < v.len() implies apart(#[trigger] v[k], offset as int, bytes as int) by {
                if k < idx as int - 1 {
                    lemma_ordered_before(v, k, idx as int - 1);
                } else if k > idx as int {
                    lemma_ordered_before(v, idx as int, k);
                }
            };
        }
        if !left {
            assert(!apart(v[idx as int - 1], offset as int, bytes as int));
        }
        if !right {
            assert(v[idx as int].bytes > 0);
            assert(!apart(v[idx as int], offset as int, bytes as int));
        }
    }
    left && right
}

proof fn lemma_contains_insert(s: Seq<Held>, idx: int, e: Held, x: Held)
    requires
        0 <= idx <= s.len(),
    ensures
        s.insert(idx, e).contains(x) <==> (s.contains(x) || x == e),
{
    s.insert_ensures(idx, e);
    let t = s.insert(idx, e);
    if t.contains(x) {
        let k = choose|k: int| 0 <= k < t.len() && t[k] == x;
        if k < idx {
            assert(s[k] == x);
        } else if k > idx {
            assert(t[(k - 1) + 1] == s[k - 1]);
            assert(s[k - 1] == x);
        }
    }
    if s.contains(x) {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
        if k < idx {
            assert(t[k] == x);
        } else {
            assert(t[k + 1] == x);
        }
    }
    if x == e {
        assert(t[idx] == x);
    }
}

/// Inserts `e`, whose bytes meet no range of `s`, at its place in order.
fn insert(s: &mut Vec<Held>, e: Held)
    requires
        ordered(old(s)@),
        e.bytes > 0,
        free_in(old(s)@, e.offset as int, e.bytes as int),
    ensures
        ordered(final(s)@),
        final(s)@.len() == old(s)@.len() + 1,
        forall|x: Held| final(s)@.contains(x) <==> (old(s)@.contains(x) || x == e),
{
    let idx = lower(s, e.offset);
    let ghost pre = s@;
    s.insert(idx, e);
    proof {
        let t = s@;
        pre.insert_ensures(idx as int, e);
        assert(t == pre.insert(idx as int, e));
        assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).bytes > 0 by {
            if i < idx as int {
                assert(t[i] == pre[i]);
            } else if i > idx as int {
                assert(t[(i - 1) + 1] == pre[i - 1]);
            }
        };
        assert forall|i: int, j: int|
            #![trigger t[i], t[j]]
            0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
            if j < idx as int {
                assert(t[i] == pre[i] && t[j] == pre[j]);
            } else if j == idx as int {
                // `pre[i]` starts before `e` and is apart from it.
                assert(t[i] == pre[i]);
                assert(apart(pre[i], e.offset as int, e.bytes as int));
            } else if i == idx as int {
                assert(t[(j - 1) + 1] == pre[j - 1]);
                assert(apart(pre[j - 1], e.offset as int, e.bytes as int));
                assert(pre[j - 1].offset >= e.offset);
                assert(pre[j - 1].bytes > 0);
            } else if i < idx as int {
                assert(t[i] == pre[i]);
                assert(t[(j - 1) + 1] == pre[j - 1]);
                lemma_ordered_before(pre, i, j - 1);
            } else {
                assert(t[(i - 1) + 1] == pre[i - 1]);
                assert(t[(j - 1) + 1] == pre[j - 1]);
                lemma_ordered_before(pre, i - 1, j - 1);
            }
        };
        assert forall|x: Held| t.contains(x) <==> (pre.contains(x) || x == e) by {
            lemma_contains_insert(pre, idx as int, e, x);
        };
    }
}

/// Whether `h` is retired under one of the retirements `due`.
pub open spec fn is_due(h: Hold, due: Seq<u64>) -> bool {
    match h {
        Hold::Retired { retirement } => due.contains(retirement),
        _ => false,
    }
}

/// Spec helper for `contains_id` in loop invariants.
pub open spec fn contains_id_spec(s: Seq<u64>, x: u64) -> bool {
    s.contains(x)
}

fn contains_id(s: &Vec<u64>, x: u64) -> (found: bool)
    ensures
        found <==> s@.contains(x),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            forall|k: int| 0 <= k < i ==> s@[k] != x,
        decreases s@.len() - i,
    {
        if s[i] == x {
            return true;
        }
        i = i + 1;
    }
    false
}

/// A range of an ordered sequence is free in any sequence of its other ranges.
proof fn lemma_free_without(s: Seq<Held>, t: Seq<Held>, x: Held)
    requires
        ordered(s),
        s.contains(x),
        forall|y: Held| t.contains(y) ==> s.contains(y) && y.offset != x.offset,
    ensures
        free_in(t, x.offset as int, x.bytes as int),
{
    let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
    assert forall|k: int| 0 <= k < t.len() implies apart(#[trigger] t[k], x.offset as int, x.bytes as int) by {
        assert(t.contains(t[k]));
        let j = choose|j: int| 0 <= j < s.len() && s[j] == t[k];
        if j < i {
            lemma_ordered_before(s, j, i);
        } else if i < j {
            lemma_ordered_before(s, i, j);
        }
    };
}

/// The ranges of `s` that are not retired under `due`, in order; the pages of those that are
/// pushed to `freed`.
fn compact(s: &Vec<Held>, due: &Vec<u64>, index: u32, freed: &mut Vec<Page>) -> (t: Vec<Held>)
    requires
        ordered(s@),
    ensures
        ordered(t@),
        forall|x: Held| t@.contains(x) <==> (s@.contains(x) && !is_due(x.hold, due@)),
        forall|x: Held| s@.contains(x) && is_due(x.hold, due@) ==> {
            &&& final(freed)@.contains(page_of(index, x))
            &&& free_in(t@, x.offset as int, x.bytes as int)
        },
        forall|p: Page| #[trigger] final(freed)@.contains(p) ==> old(freed)@.contains(p)
            || exists|x: Held| s@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
        forall|p: Page| old(freed)@.contains(p) ==> final(freed)@.contains(p),
{
    let mut t: Vec<Held> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            ordered(s@),
            ordered(t@),
            forall|x: Held| t@.contains(x) <==> (s@.subrange(0, i as int).contains(x) && !is_due(x.hold, due@)),
            forall|k: int| 0 <= k < t@.len() && i < s@.len() ==> held_end(#[trigger] t@[k]) <= s@[i as int].offset as int,
            forall|x: Held| s@.subrange(0, i as int).contains(x) && is_due(x.hold, due@) ==> freed@.contains(page_of(index, x)),
            forall|p: Page| #[trigger] freed@.contains(p) ==> old(freed)@.contains(p)
                || exists|x: Held| s@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
            forall|p: Page| old(freed)@.contains(p) ==> freed@.contains(p),
        decreases s@.len() - i,
    {
        let e = s[i];
        let gone = match e.hold {
            Hold::Retired { retirement } => contains_id(due, retirement),
            _ => false,
        };
        let ghost pre_t = t@;
        let ghost pre_freed = freed@;
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(e));
            assert(s@.contains(e));
        }
        if gone {
            freed.push(page_of_exec(index, e));
            proof {
                assert forall|x: Held| t@.contains(x) <==> (s@.subrange(0, i as int + 1).contains(x) && !is_due(x.hold, due@)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                };
                assert forall|x: Held| s@.subrange(0, i as int + 1).contains(x) && is_due(x.hold, due@) implies freed@.contains(page_of(index, x)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_freed, page_of(index, e), page_of(index, x));
                };
                assert forall|p: Page| #[trigger] freed@.contains(p) implies old(freed)@.contains(p)
                    || exists|x: Held| s@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_freed, page_of(index, e), p);
                };
                assert forall|p: Page| old(freed)@.contains(p) implies freed@.contains(p) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_freed, page_of(index, e), p);
                };
                assert forall|k: int| 0 <= k < t@.len() && i + 1 < s@.len() implies held_end(#[trigger] t@[k]) <= s@[i as int + 1].offset as int by {
                    lemma_ordered_before(s@, i as int, i as int + 1);
                };
            }
        } else {
            t.push(e);
            proof {
                assert forall|x: Held| t@.contains(x) <==> (s@.subrange(0, i as int + 1).contains(x) && !is_due(x.hold, due@)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_t, e, x);
                };
                assert forall|x: Held| s@.subrange(0, i as int + 1).contains(x) && is_due(x.hold, due@) implies freed@.contains(page_of(index, x)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                };
                assert(s@[i as int].bytes > 0);
                assert forall|k: int| 0 <= k < t@.len() && i + 1 < s@.len() implies held_end(#[trigger] t@[k]) <= s@[i as int + 1].offset as int by {
                    lemma_ordered_before(s@, i as int, i as int + 1);
                    if k < pre_t.len() {
                        assert(t@[k] == pre_t[k]);
                    }
                };
                assert forall|a: int, b: int|
                    #![trigger t@[a], t@[b]]
                    0 <= a < b < t@.len() implies held_end(t@[a]) <= t@[b].offset as int by {
                    if b < pre_t.len() {
                        assert(t@[a] == pre_t[a] && t@[b] == pre_t[b]);
                    } else {
                        assert(t@[a] == pre_t[a]);
                    }
                };
            }
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
        assert forall|x: Held| s@.contains(x) && is_due(x.hold, due@) implies free_in(t@, x.offset as int, x.bytes as int) by {
            assert forall|y: Held| t@.contains(y) implies s@.contains(y) && y.offset != x.offset by {
                let a = choose|a: int| 0 <= a < s@.len() && s@[a] == x;
                let b = choose|b: int| 0 <= b < s@.len() && s@[b] == y;
                if y.offset == x.offset {
                    lemma_ordered_unique(s@, a, b);
                }
            };
            lemma_free_without(s@, t@, x);
        };
    }
    t
}

/// Distinct positions of an ordered sequence hold distinct ranges.
proof fn lemma_ordered_distinct(s: Seq<Held>, i: int, j: int)
    requires
        ordered(s),
        0 <= i < s.len(),
        0 <= j < s.len(),
        i != j,
    ensures
        s[i] != s[j],
        s[i].offset != s[j].offset,
{
    if i < j {
        lemma_ordered_before(s, i, j);
    } else {
        lemma_ordered_before(s, j, i);
    }
}

/// Appends `src` to `dst`.
fn append_stamps(dst: &mut Vec<Stamp>, src: &Vec<Stamp>)
    ensures
        final(dst)@ == old(dst)@ + src@,
{
    let ghost start = dst@;
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            dst@ == start + src@.subrange(0, i as int),
        decreases src@.len() - i,
    {
        dst.push(src[i]);
        proof {
            assert(src@.subrange(0, i as int + 1) =~= src@.subrange(0, i as int).push(src@[i as int]));
            assert(dst@ =~= start + src@.subrange(0, i as int + 1));
        }
        i = i + 1;
    }
    proof {
        assert(src@.subrange(0, i as int) =~= src@);
    }
}

/// Removes the first `id` from `ids`; whether there was one.
fn remove_id(ids: &mut Vec<u64>, id: u64) -> (found: bool) {
    let mut i: usize = 0;
    while i < ids.len()
        decreases ids@.len() - i,
    {
        if ids[i] == id {
            ids.remove(i);
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether the bytes `[offset, offset + bytes)` are apart from every candidate of `run` in the
/// arena at position `p`.
fn run_apart(run: &Vec<(usize, Held)>, p: usize, offset: u64, bytes: u64) -> (ok: bool)
    ensures
        ok == forall|j: int| 0 <= j < run@.len() && (#[trigger] run@[j]).0 == p ==> apart(run@[j].1, offset as int, bytes as int),
{
    let mut j: usize = 0;
    while j < run.len()
        invariant
            0 <= j <= run@.len(),
            forall|k: int| 0 <= k < j && (#[trigger] run@[k]).0 == p ==> apart(run@[k].1, offset as int, bytes as int),
        decreases run@.len() - j,
    {
        let (q, e) = run[j];
        if q == p {
            let apart_now = (e.offset as u128) + (e.bytes as u128) <= offset as u128 || (offset as u128) + (bytes as u128)
                <= e.offset as u128;
            if !apart_now {
                return false;
            }
        }
        j = j + 1;
    }
    true
}

/// Stages the candidates of `run` into `target`, each in its arena's sequence.
fn stage(target: &mut Vec<Vec<Held>>, run: &Vec<(usize, Held)>)
    requires
        forall|p: int| 0 <= p < old(target)@.len() ==> ordered(#[trigger] old(target)@[p]@),
        forall|j: int| 0 <= j < run@.len() ==> {
            &&& (#[trigger] run@[j]).0 < old(target)@.len()
            &&& run@[j].1.bytes > 0
            &&& free_in(old(target)@[run@[j].0 as int]@, run@[j].1.offset as int, run@[j].1.bytes as int)
        },
        forall|j: int, k: int|
            #![trigger run@[j], run@[k]]
            0 <= j < run@.len() && 0 <= k < run@.len() && j != k && run@[j].0 == run@[k].0 ==> apart(
                run@[j].1,
                run@[k].1.offset as int,
                run@[k].1.bytes as int,
            ),
    ensures
        staged_run(old(target)@, final(target)@, run@),
{
    let ghost t0 = target@;
    let mut k: usize = 0;
    while k < run.len()
        invariant
            0 <= k <= run@.len(),
            target@.len() == t0.len(),
            t0 == old(target)@,
            forall|j: int| 0 <= j < run@.len() ==> (#[trigger] run@[j]).0 < t0.len() && run@[j].1.bytes > 0,
            forall|j: int, l: int|
                #![trigger run@[j], run@[l]]
                0 <= j < run@.len() && 0 <= l < run@.len() && j != l && run@[j].0 == run@[l].0 ==> apart(
                    run@[j].1,
                    run@[l].1.offset as int,
                    run@[l].1.bytes as int,
                ),
            forall|p: int| 0 <= p < target@.len() ==> ordered(#[trigger] target@[p]@),
            forall|p: int, x: Held|
                0 <= p < target@.len() ==> (#[trigger] target@[p]@.contains(x) <==> (t0[p]@.contains(x) || exists|j: int|
                    0 <= j < k && run@[j].0 == p && (#[trigger] run@[j]).1 == x)),
            forall|j: int|
                k <= j < run@.len() ==> free_in(target@[(#[trigger] run@[j]).0 as int]@, run@[j].1.offset as int, run@[j].1.bytes as int),
        decreases run@.len() - k,
    {
        let (p, e) = run[k];
        let ghost before = target@;
        insert(&mut target[p], e);
        proof {
            let after = target@;
            assert forall|q: int| 0 <= q < after.len() && q != p implies after[q] == before[q] by {};
            assert forall|q: int, x: Held|
                0 <= q < after.len() implies (#[trigger] after[q]@.contains(x) <==> (t0[q]@.contains(x) || exists|j: int|
                    0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x)) by {
                if q == p as int {
                    if x == e {
                        assert(run@[k as int].1 == x);
                    }
                    if exists|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x {
                        let j = choose|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x;
                        if j < k {
                            assert(exists|jj: int| 0 <= jj < k && run@[jj].0 == q && (#[trigger] run@[jj]).1 == x);
                        }
                    }
                } else {
                    if exists|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x {
                        let j = choose|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x;
                        assert(j != k);
                    }
                }
            };
            assert forall|j: int| k + 1 <= j < run@.len() implies free_in(after[(#[trigger] run@[j]).0 as int]@, run@[j].1.offset as int, run@[j].1.bytes as int) by {
                let q = run@[j].0 as int;
                assert(free_in(before[q]@, run@[j].1.offset as int, run@[j].1.bytes as int));
                if q == p as int {
                    assert(apart(e, run@[j].1.offset as int, run@[j].1.bytes as int));
                    assert forall|i: int| 0 <= i < after[q]@.len() implies apart(#[trigger] after[q]@[i], run@[j].1.offset as int, run@[j].1.bytes as int) by {
                        let y = after[q]@[i];
                        assert(after[q]@.contains(y));
                        if before[q]@.contains(y) {
                            let r = choose|r: int| 0 <= r < before[q]@.len() && before[q]@[r] == y;
                            assert(apart(before[q]@[r], run@[j].1.offset as int, run@[j].1.bytes as int));
                        }
                    };
                }
            };
        }
        k = k + 1;
    }
}

fn page_of_exec(index: u32, h: Held) -> (p: Page)
    ensures
        p == page_of(index, h),
{
    Page { arena: index, offset: h.offset, bytes: h.bytes }
}

// ---------------------------------------------------------------------------------------------
// Effects and responses: values only this module constructs
// ---------------------------------------------------------------------------------------------

/// The question `allocate(demands)`, put to the owner's allocator. Answering it consumes it
/// ([`Allocate::answer`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Allocate {
    id: u64,
    owner: QueueId,
    demands: Vec<Demand>,
    /// Every place the owner's arenas hold, for an allocator instance that answers its first
    /// question and knows nothing of them.
    held: Option<Vec<Page>>,
}

/// The question `migrate(unplaced)`, put to the owner's allocator. Answering it consumes it
/// ([`Migrate::answer`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Migrate {
    id: u64,
    owner: QueueId,
    unplaced: Vec<Demand>,
}

/// The pages of a block that its readers and writers address from now on: the workers write
/// them into the tables before the next batch.
#[derive(Debug, PartialEq, Eq)]
pub struct Place {
    block: BlockId,
    pages: Vec<Page>,
}

/// A copy of a block's page to `to`, then the repointing of its tables; reporting its end
/// consumes it ([`Move::finished`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Move {
    id: u64,
    /// The queue pair whose workers carry the move out: the lessee whose allocator named it.
    owner: QueueId,
    block: BlockId,
    page: Page,
    to: Location,
    /// The stamps of every batch stated to write the owner's pages when the move was accepted:
    /// the copy starts after them.
    after: Vec<Stamp>,
}

/// A moved page's block reads its page at `to` from now on: the composing pool repoints its
/// records of the block (the workers repointed their tables when they carried the move out).
#[derive(Debug, PartialEq, Eq)]
pub struct Repointed {
    block: BlockId,
    from: Page,
    to: Location,
    after: Vec<Stamp>,
}

/// An external-source publish move ended without repointing (either the copy failed or the block
/// was released while in flight): the composing pool releases `from` in its owning ledger when
/// `released` is true, and unpins the temporary publish pin on `block`.
#[derive(Debug, PartialEq, Eq)]
pub struct ExternalEnded {
    block: BlockId,
    from: Page,
    released: bool,
    after: Vec<Stamp>,
}

/// Places that are free again, which the owner's allocator learns through `deallocate`.
#[derive(Debug, PartialEq, Eq)]
pub struct Deallocate {
    owner: QueueId,
    /// Foreign previous mover to notify so its worker tables retire carried-move entries before
    /// the current lessee can reallocate these pages (`None` for the current lessee's own free
    /// notification).
    mover: Option<QueueId>,
    pages: Vec<Page>,
}

/// Live places whose fixity changed, which the owner's allocator learns through `fix`: `fixed`
/// when another queue pair's tables name their blocks, so that the ledger refuses to move them
/// ([`fixed`]); movable again otherwise. The allocator learns it before any question after it,
/// so that it neither names a move the ledger refuses nor counts the room such a move frees.
#[derive(Debug, PartialEq, Eq)]
pub struct Fixed {
    owner: QueueId,
    pages: Vec<Page>,
    fixed: bool,
}

/// The demands of the blocks the allocator found no room for after migrating: the engine asks
/// `Schedule::preempt` what gives way.
#[derive(Debug, PartialEq, Eq)]
pub struct Shortage {
    owner: QueueId,
    unplaced: Vec<Demand>,
}

/// The demands of a publish relocation that found no room in their destination arena: their source
/// pages stay live where they are and may be retried once room opens.
#[derive(Debug, PartialEq, Eq)]
pub struct Unpublished {
    demands: Vec<Demand>,
}

/// Values the ledger refused in one step: offsets and moves that break its invariants, and
/// answers or reports of nothing it asked for (`hlse_allocator_refusals_total`).
#[derive(Debug, PartialEq, Eq)]
pub struct Refused {
    count: u64,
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
    id: u64,
    offsets: Vec<Option<u64>>,
}

/// The allocator's moves for a question, as it returned them. Only [`Migrate::answer`]
/// constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Migrated {
    id: u64,
    moves: Vec<(Page, Location)>,
}

/// The end of a move. Only [`Move::finished`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Finished {
    id: u64,
    ok: bool,
    /// The stamps of the last batches launched with the page's old place: its readers.
    after: Vec<Stamp>,
}

/// What reaches the ledger.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// A step of the groups of queue pair `queue` (the queue pair whose `Grow` it is, whose
    /// client is `stamp.0`): the stamp its batch carries, which writes the owner's pages, and the
    /// pages it needs. A step of a session that does not hold the lease (`stamp.0` is not the
    /// lessee's client) is placed by the lessee's allocator, but `queue`'s tables name the pages:
    /// `queue` names the blocks of its demands from now on, which fixes them ([`fixed`]).
    Step { stamp: Stamp, queue: QueueId, demands: Vec<Demand> },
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
    /// Like [`Input::Pin`], naming `block` for `queue` while probing only the caller-known
    /// `pages` of `block` in O(pages.len() * log N) to state fixity.
    PinPages { queue: QueueId, block: BlockId, pages: Vec<Page> },
    /// Removes `queue`'s name from `block`: when no other queue pair
    /// outside the lessee still names `block`, any live non-moving page among `pages` is stated
    /// movable again in O(pages.len() * log N).
    Unpin { queue: QueueId, block: BlockId, pages: Vec<Page> },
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
    Publish { demands: Vec<Demand> },
}

impl Allocate {
    pub closed spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub closed spec fn spec_demands(&self) -> Seq<Demand> {
        self.demands@
    }
}

impl Migrate {
    pub closed spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub closed spec fn spec_unplaced(&self) -> Seq<Demand> {
        self.unplaced@
    }
}

impl Place {
    pub closed spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub closed spec fn spec_pages(&self) -> Seq<Page> {
        self.pages@
    }
}

impl Move {
    pub closed spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub closed spec fn spec_owner(&self) -> QueueId {
        self.owner
    }

    pub closed spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub closed spec fn spec_page(&self) -> Page {
        self.page
    }

    pub closed spec fn spec_to(&self) -> Location {
        self.to
    }

    pub closed spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }
}

impl Repointed {
    pub closed spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub closed spec fn spec_from(&self) -> Page {
        self.from
    }

    pub closed spec fn spec_to(&self) -> Location {
        self.to
    }

    pub closed spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }
}

impl ExternalEnded {
    pub closed spec fn spec_block(&self) -> BlockId {
        self.block
    }

    pub closed spec fn spec_from(&self) -> Page {
        self.from
    }

    pub closed spec fn spec_released(&self) -> bool {
        self.released
    }

    pub closed spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }
}

impl Deallocate {
    pub closed spec fn spec_pages(&self) -> Seq<Page> {
        self.pages@
    }

    pub closed spec fn spec_mover(&self) -> Option<QueueId> {
        self.mover
    }
}

impl Fixed {
    pub closed spec fn spec_owner(&self) -> QueueId {
        self.owner
    }

    pub closed spec fn spec_pages(&self) -> Seq<Page> {
        self.pages@
    }

    pub closed spec fn spec_fixed(&self) -> bool {
        self.fixed
    }
}

impl Refused {
    pub closed spec fn spec_count(&self) -> u64 {
        self.count
    }
}

impl Answered {
    pub closed spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub closed spec fn spec_offsets(&self) -> Seq<Option<u64>> {
        self.offsets@
    }
}

impl Migrated {
    pub closed spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub closed spec fn spec_moves(&self) -> Seq<(Page, Location)> {
        self.moves@
    }
}

impl Finished {
    pub closed spec fn spec_id(&self) -> u64 {
        self.id
    }

    pub closed spec fn spec_ok(&self) -> bool {
        self.ok
    }

    pub closed spec fn spec_after(&self) -> Seq<Stamp> {
        self.after@
    }
}

impl Output {
    /// The notice of `count` refusals.
    pub closed spec fn spec_refused(count: u64) -> Output {
        Output::Refused(Refused { count })
    }
}

impl Place {
    /// The block and the pages it reads from now on, taken out of the placement by the pool that
    /// carries it out.
    pub fn into_parts(self) -> (parts: (BlockId, Vec<Page>))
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
    pub fn into_parts(self) -> (parts: (BlockId, Page, Location, Vec<Stamp>))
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
    pub fn into_parts(self) -> (parts: (BlockId, Page, bool, Vec<Stamp>))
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
    pub fn into_parts(self) -> (parts: (Vec<Page>, Option<QueueId>))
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
    pub fn into_parts(self) -> (parts: (Vec<Page>, bool))
        ensures
            parts.0@ == self.spec_pages(),
            parts.1 == self.spec_fixed(),
    {
        (self.pages, self.fixed)
    }
}

impl Shortage {
    /// The demands of the blocks found no room.
    pub fn into_unplaced(self) -> (unplaced: Vec<Demand>) {
        self.unplaced
    }
}

impl Unpublished {
    /// The publish relocation demands that found no room.
    pub fn into_demands(self) -> (demands: Vec<Demand>) {
        self.demands
    }
}

impl Refused {
    /// The number of values refused.
    pub fn count(&self) -> (count: u64)
        ensures
            count == self.spec_count(),
    {
        self.count
    }
}

// ---------------------------------------------------------------------------------------------
// The ledger of one owner's arenas, and its abstraction
// ---------------------------------------------------------------------------------------------

/// The arenas one owner's allocator answers for: what every byte of them holds, the question
/// the allocator is answering, the moves in flight, and the outputs not yet taken.
#[derive(Debug)]
pub struct Arenas {
    /// The queue pair whose admission made the ledger: its name in the composing pool, which
    /// every page set placed in its arenas records, whoever holds its lease since.
    owner: QueueId,
    /// The queue pair that holds the lease of the arenas: its allocator is asked every question,
    /// learns every free place and names every move, and only its steps place pages
    /// ([`Input::Lease`]).
    lessee: QueueId,
    /// Per block, the queue pairs whose tables (or a copy of them) name its pages. Only the
    /// lessee's workers repoint tables at a move's end, so a block another queue pair names is
    /// fixed ([`fixed`]): the ledger moves none of its pages. A queue pair names a block from the
    /// lease it passes on, its pin or its step that does not hold the lease, until its session
    /// closes ([`Input::Close`]).
    names: DenseMap<BlockId, Vec<QueueId>>,
    /// Whether the lessee's session is open: a lease passed on while it is names every live
    /// block for it; once it closed, its tables are gone and a lease names nothing for it.
    lessee_open: bool,
    /// The blocks whose fixity was stated ([`Output::Fixed`]) while the open `migrate` question
    /// was asked: the allocator answered without knowing it, so a move of such a block is dropped
    /// without a refusal ([`Arenas::refusals`]). Empty while no `migrate` question is open. It
    /// decides only what is counted, so the abstraction leaves it out.
    late: Vec<BlockId>,
    /// The pages retired while the open `migrate` question was asked: the allocator answered
    /// without knowing they left `Hold::Live`, so a move from one of them is dropped without a
    /// refusal ([`Arenas::refusals`]). Empty while no `migrate` question is open.
    late_retired: Vec<Page>,
    arenas: Vec<ArenaState>,
    /// Per group, the last batch its workers ended; a group not listed has ended none.
    completed: Vec<Stamp>,
    /// Per group, the last batch stated to write the owner's pages.
    writers: Vec<Stamp>,
    retirements: Vec<Retirement>,
    flights: Vec<Flight>,
    question: Question,
    /// Demands that wait, in order, for the open question to close.
    pending: FifoQueue<Vec<Demand>>,
    /// Publish relocation demands that wait behind active step demands for the open question to
    /// close.
    pending_publishes: FifoQueue<Vec<Demand>>,
    /// Whether the next question goes to an allocator instance that has answered none.
    fresh: bool,
    /// The number of the next question, move or retirement.
    next_id: u64,
    refusals: u64,
    outputs: FifoQueue<Output>,
}

/// One arena as the abstraction states it.
pub ghost struct ArenaView {
    pub index: u32,
    pub medium: Medium,
    pub bytes: u64,
    pub owner: QueueId,
    pub held: Seq<Held>,
}

/// The abstraction of [`Arenas`] that its steps are stated over: every field of the ledger but
/// the late-fixed blocks, which decide only whether a dropped move is counted, and every output
/// queued and not yet taken.
pub ghost struct ArenasView {
    pub owner: QueueId,
    pub lessee: QueueId,
    pub names: Map<BlockId, Vec<QueueId>>,
    pub lessee_open: bool,
    pub arenas: Seq<ArenaView>,
    pub completed: Seq<Stamp>,
    pub writers: Seq<Stamp>,
    pub retirements: Seq<Retirement>,
    pub flights: Seq<Flight>,
    pub question: Question,
    pub pending: Seq<Vec<Demand>>,
    pub pending_publishes: Seq<Vec<Demand>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
    pub outputs: Seq<Output>,
}

impl ArenaState {
    pub closed spec fn view(&self) -> ArenaView {
        ArenaView {
            index: self.index,
            medium: self.medium,
            bytes: self.bytes,
            owner: self.owner,
            held: self.held@,
        }
    }

    /// The arena's number, host-wide.
    pub fn index(&self) -> (index: u32)
        ensures
            index == self.view().index,
    {
        self.index
    }

    /// The arena's bytes.
    pub fn bytes(&self) -> (bytes: u64)
        ensures
            bytes == self.view().bytes,
    {
        self.bytes
    }

    /// The queue pair whose allocator answers for the arena.
    pub fn owner(&self) -> (owner: QueueId)
        ensures
            owner == self.view().owner,
    {
        self.owner
    }

    /// Every held range, in order of offset.
    pub fn held(&self) -> (held: Vec<Held>)
        ensures
            ordered(self.view().held) ==> held@ == self.view().held,
    {
        self.held.to_vec()
    }
}

/// `x` raised by one, saturating.
pub open spec fn spec_inc(x: u64) -> u64 {
    if x < u64::MAX { (x + 1) as u64 } else { x }
}

/// Arena position `a` is the arena numbered `index`.
pub open spec fn at_arena(v: ArenasView, a: int, index: u32) -> bool {
    0 <= a < v.arenas.len() && v.arenas[a].index == index
}

/// The arena numbered `p.arena` holds a range at the page's offset, of its bytes, as `hold`.
pub open spec fn holds(v: ArenasView, p: Page, hold: Hold) -> bool {
    exists|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset
            == p.offset && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == hold
}

/// No range of the arena numbered `p.arena` meets the page's bytes.
pub open spec fn free_page(v: ArenasView, p: Page) -> bool {
    forall|a: int| #[trigger] at_arena(v, a, p.arena) ==> free_in(v.arenas[a].held, p.offset as int, p.bytes as int)
}

/// The names `names` say that queue pair `q`'s tables, or a copy of them, name block `b`'s pages.
pub open spec fn names_has(names: Map<BlockId, Vec<QueueId>>, b: BlockId, q: QueueId) -> bool {
    names.dom().contains(b) && names[b]@.contains(q)
}

/// Queue pair `q` names block `b` in the ledger `v`.
pub open spec fn named(v: ArenasView, b: BlockId, q: QueueId) -> bool {
    names_has(v.names, b, q)
}

/// Synthetic pin namer held on a block in its epoch-private mutable ledger while a cross-ledger
/// publish copy into the shared immutable ledger is pending or in flight, preventing compaction
/// from relocating the source page mid-copy. Released via [`Input::Unpin`] once publish ends.
pub const PUBLISH_PIN: QueueId = (0, 0xfffe);

/// The name of queue pair `q` fixes a block while `lessee` holds the lease: `q` is not the
/// lessee, whose workers alone repoint tables at a move's end.
pub open spec fn fixes(q: QueueId, lessee: QueueId) -> bool {
    q != lessee
}

/// The name of queue pair `q` stays when the session of `client` closes: `q` is not one of its
/// queue pairs.
pub open spec fn survives_close(q: QueueId, client: ClientId) -> bool {
    q.0 != client
}

/// Block `b` is fixed under the names `names` and the lessee `lessee`: a queue pair whose name
/// fixes it while `lessee` holds the lease names it ([`fixes`]).
pub open spec fn fixed_by(names: Map<BlockId, Vec<QueueId>>, lessee: QueueId, b: BlockId) -> bool {
    exists|q: QueueId| #[trigger] names_has(names, b, q) && fixes(q, lessee)
}

/// Block `b` is fixed in the ledger `v`: a queue pair other than the lessee names its pages, and
/// only the lessee's workers repoint tables at a move's end, so no move of it may start.
pub open spec fn fixed(v: ArenasView, b: BlockId) -> bool {
    fixed_by(v.names, v.lessee, b)
}

/// Whether held page `p` is unmovable in `v`: a live page of a fixed block, a live page
/// currently moving as a flight's source, a retired page awaiting readers, or a flight's moving
/// destination.
pub open spec fn page_fixed(v: ArenasView, p: Page) -> bool {
    ||| (exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p)))
    ||| (exists|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r }))
    ||| (exists|m: u64| #[trigger] holds(v, p, Hold::Moving { move_id: m }))
}

/// The page `p`'s fixity in `v` is `fixed`: what an [`Output::Fixed`] states of each of its
/// pages. `fixed == true` holds for any unmovable held page ([`page_fixed`]); `fixed == false`
/// holds for a live page whose block is not fixed by another queue pair and which is not moving.
pub open spec fn stated_fixity(v: ArenasView, p: Page, fixed: bool) -> bool {
    if fixed {
        page_fixed(v, p)
    } else {
        exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && !fixed_by(v.names, v.lessee, b) && !moving_from(v, p)
    }
}

/// Every name of `pre` is a name of `post`.
pub open spec fn names_kept(pre: Map<BlockId, Vec<QueueId>>, post: Map<BlockId, Vec<QueueId>>) -> bool {
    forall|b: BlockId, q: QueueId| #[trigger] names_has(pre, b, q) ==> names_has(post, b, q)
}

/// Some live range of `v` is a page of `b`.
pub open spec fn live_block(v: ArenasView, b: BlockId) -> bool {
    exists|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        0 <= a < v.arenas.len() && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].hold == Hold::Live(b)
}

/// The stamp `s` is reached in the table of sequences `table`.
pub open spec fn reached(s: Stamp, table: Seq<Stamp>) -> bool {
    s.2 == 0 || exists|i: int|
        0 <= i < table.len() && (#[trigger] table[i]).0 == s.0 && table[i].1 == s.1 && table[i].2 >= s.2
}

/// Every stamp of `readers` is reached in `table`.
pub open spec fn all_reached(readers: Seq<Stamp>, table: Seq<Stamp>) -> bool {
    forall|k: int| 0 <= k < readers.len() ==> reached(#[trigger] readers[k], table)
}

/// `post` is the table `pre` with the group `(client, group)` raised to `seq`: a stamp is reached
/// in `post` exactly when it is in `pre`, or it is of that group and at most `seq`.
pub open spec fn raised(pre: Seq<Stamp>, post: Seq<Stamp>, client: ClientId, group: GroupId, seq: u64) -> bool {
    forall|s: Stamp| reached(s, post) <==> (reached(s, pre) || (s.0 == client && s.1 == group && s.2 <= seq))
}

/// The retirement `r` waits for exactly `readers`.
pub open spec fn retired_with(v: ArenasView, r: u64, readers: Seq<Stamp>) -> bool {
    exists|i: int| 0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == r && v.retirements[i].readers@ == readers
}

/// The retirement `r` waits for exactly `readers` and records previous mover `mover`.
pub open spec fn retired_with_mover(v: ArenasView, r: u64, readers: Seq<Stamp>, mover: Option<QueueId>) -> bool {
    exists|i: int|
        0 <= i < v.retirements.len()
            && (#[trigger] v.retirements[i]).id == r
            && v.retirements[i].readers@ == readers
            && v.retirements[i].mover == mover
}

/// The mover recorded for a successful move's retirement, `None` for a failed-move release.
pub open spec fn finish_mover(f: Finished, fl: Flight) -> Option<QueueId> {
    if f.spec_ok() { Some(fl.owner) } else { None }
}

/// A `Deallocate` queued by the step notifies foreign previous mover `m` about `p` strictly
/// before any lessee-targeted `Deallocate` (`mover == None`) queued by the step.
pub open spec fn mover_notified_before_reuse(pre: ArenasView, post: ArenasView, p: Page, m: QueueId) -> bool {
    exists|k: int|
        pre.outputs.len() <= k < post.outputs.len()
            && match #[trigger] post.outputs[k] {
                Output::Deallocate(d) => d.spec_mover() == Some(m) && d.spec_pages().contains(p),
                _ => false,
            }
            && forall|l: int|
                pre.outputs.len() <= l < k ==> match #[trigger] post.outputs[l] {
                    Output::Deallocate(dl) => dl.spec_mover() is Some,
                    _ => false,
                }
}

/// Every stamp the retirement `r` waits for is reached in `table`.
pub open spec fn readers_ended(v: ArenasView, r: u64, table: Seq<Stamp>) -> bool {
    exists|i: int|
        0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == r && all_reached(v.retirements[i].readers@, table)
}

/// The page is the source of a move in flight.
pub open spec fn moving_from(v: ArenasView, p: Page) -> bool {
    exists|j: int| 0 <= j < v.flights.len() && (#[trigger] v.flights[j]).from == p
}

/// The stamps a move's source and destination wait for once it ends: its readers, and those of a
/// release of its block while it moved.
pub open spec fn finish_readers(f: Finished, fl: Flight) -> Seq<Stamp> {
    match fl.released {
        Some(rs) => f.spec_after() + rs@,
        None => f.spec_after(),
    }
}

pub open spec fn question_below(q: Question, n: u64) -> bool {
    match q {
        Question::Allocate { id, .. } => id < n,
        Question::Migrate { id, .. } => id < n,
        Question::Publish { id, .. } => id < n,
        _ => true,
    }
}

pub open spec fn is_publish_question(q: Question) -> bool {
    match q {
        Question::Publish { .. } => true,
        _ => false,
    }
}

pub open spec fn is_idle(q: Question) -> bool {
    match q {
        Question::Idle => true,
        _ => false,
    }
}

pub open spec fn is_answered(input: Input) -> bool {
    match input {
        Input::Answered(_) => true,
        _ => false,
    }
}

pub open spec fn is_migrated(input: Input) -> bool {
    match input {
        Input::Migrated(_) => true,
        _ => false,
    }
}

pub open spec fn is_advance(input: Input) -> bool {
    match input {
        Input::Advance { .. } => true,
        _ => false,
    }
}

pub open spec fn is_lease(input: Input) -> bool {
    match input {
        Input::Lease { .. } => true,
        _ => false,
    }
}

/// I1 of every arena, and arenas of one owner under distinct numbers.
pub open spec fn spec_arenas_wf(v: ArenasView) -> bool {
    &&& forall|a: int| 0 <= a < v.arenas.len() ==> {
        &&& arena_wf((#[trigger] v.arenas[a]).held, v.arenas[a].bytes)
        &&& v.arenas[a].owner == v.owner
    }
    &&& forall|a: int, b: int|
        #![trigger v.arenas[a], v.arenas[b]]
        0 <= a < v.arenas.len() && 0 <= b < v.arenas.len() && a != b ==> v.arenas[a].index != v.arenas[b].index
}

/// Numbers are issued once: every question, move and retirement has its own.
pub open spec fn spec_ids_wf(v: ArenasView) -> bool {
    &&& forall|i: int| 0 <= i < v.retirements.len() ==> (#[trigger] v.retirements[i]).id < v.next_id
    &&& forall|j: int| 0 <= j < v.flights.len() ==> (#[trigger] v.flights[j]).id < v.next_id
    &&& forall|i: int, k: int|
        #![trigger v.retirements[i], v.retirements[k]]
        0 <= i < v.retirements.len() && 0 <= k < v.retirements.len() && i != k ==> v.retirements[i].id != v.retirements[k].id
    &&& forall|j: int, k: int|
        #![trigger v.flights[j], v.flights[k]]
        0 <= j < v.flights.len() && 0 <= k < v.flights.len() && j != k ==> v.flights[j].id != v.flights[k].id
            && v.flights[j].from != v.flights[k].from
    &&& forall|i: int, j: int|
        #![trigger v.retirements[i], v.flights[j]]
        0 <= i < v.retirements.len() && 0 <= j < v.flights.len() ==> v.retirements[i].id != v.flights[j].id
    &&& question_below(v.question, v.next_id)
}

/// No arena of `v` has index `index`.
pub open spec fn external_arena(v: ArenasView, index: u32) -> bool {
    forall|a: int| 0 <= a < v.arenas.len() ==> (#[trigger] v.arenas[a]).index != index
}

/// A move's source is its block's live page (or lies outside this ledger's arenas for an external
/// cross-ledger publish), and its destination in an arena is held for it.
pub open spec fn spec_flights_wf(v: ArenasView) -> bool {
    forall|j: int| 0 <= j < v.flights.len() ==> {
        &&& (!v.flights[j].external ==> holds(v, (#[trigger] v.flights[j]).from, Hold::Live(v.flights[j].block)))
        &&& (v.flights[j].external ==> external_arena(v, v.flights[j].from.arena))
        &&& match v.flights[j].to {
            Location::Page(q) => holds(v, q, Hold::Moving { move_id: v.flights[j].id }),
            Location::Tier(_) => !v.flights[j].external,
        }
    }
}

/// A retired range waits for a retirement that exists, and a moving range is the destination of
/// a move in flight: neither is held for ever.
pub open spec fn spec_holds_wf(v: ArenasView) -> bool {
    forall|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        0 <= a < v.arenas.len() && 0 <= k < v.arenas[a].held.len() ==> match v.arenas[a].held[k].hold {
            Hold::Retired { retirement } => exists|i: int|
                0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == retirement,
            Hold::Moving { move_id } => exists|j: int|
                0 <= j < v.flights.len() && (#[trigger] v.flights[j]).id == move_id && v.flights[j].to
                    == Location::Page(page_of(v.arenas[a].index, v.arenas[a].held[k])),
            Hold::Live(_) => true,
        }
}

/// The ledger's invariant over its abstraction.
pub open spec fn spec_inv(v: ArenasView) -> bool {
    &&& spec_arenas_wf(v)
    &&& spec_ids_wf(v)
    &&& spec_flights_wf(v)
    &&& spec_holds_wf(v)
    &&& (is_idle(v.question) ==> v.pending.len() == 0 && v.pending_publishes.len() == 0)
}

// ---------------------------------------------------------------------------------------------
// The step relation
// ---------------------------------------------------------------------------------------------

/// The retirements a step keeps and adds: a retirement goes only on an `Advance` that reaches
/// its readers, and a new one has a new number, or the number of the move whose end makes it.
pub open spec fn spec_records(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    &&& forall|i: int| 0 <= i < pre.retirements.len() ==> {
        ||| post.retirements.contains(#[trigger] pre.retirements[i])
        ||| (is_advance(input) && all_reached(pre.retirements[i].readers@, post.completed))
    }
    &&& forall|k: int| 0 <= k < post.retirements.len() ==> {
        ||| pre.retirements.contains(#[trigger] post.retirements[k])
        ||| post.retirements[k].id >= pre.next_id
        ||| match input {
            Input::Finished(f) => post.retirements[k].id == f.spec_id(),
            _ => false,
        }
    }
}

/// A release of its block while it moves marks a move; the move otherwise stays as it was.
pub open spec fn marked(f0: Flight, f1: Flight, block: BlockId, pages: Seq<Page>, after: Seq<Stamp>) -> bool {
    &&& f1.id == f0.id
    &&& f1.block == f0.block
    &&& f0.block == block
    &&& f1.from == f0.from
    &&& f1.to == f0.to
    &&& f1.align == f0.align
    &&& f1.owner == f0.owner
    &&& f1.external == f0.external
    &&& f0.released.is_none()
    &&& match f1.released {
        Some(rs) => rs@ == after,
        None => false,
    }
    &&& pages.contains(f0.from)
}

/// The moves a step keeps, adds, ends and marks.
pub open spec fn spec_flights(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Migrated(_) => {
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> post.flights.contains(#[trigger] pre.flights[i])
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k]) || (
            post.flights[k].id >= pre.next_id && post.flights[k].released.is_none() && !fixed(pre, post.flights[k].block)
                && post.flights[k].owner == pre.lessee)
        },
        Input::Answered(_) if is_publish_question(pre.question) => {
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> post.flights.contains(#[trigger] pre.flights[i])
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k]) || (
            post.flights[k].id >= pre.next_id && post.flights[k].released.is_none() && !fixed(pre, post.flights[k].block)
                && post.flights[k].owner == pre.lessee)
        },
        Input::Finished(f) => {
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k])
                && post.flights[k].id != f.spec_id()
            &&& forall|i: int| 0 <= i < pre.flights.len() && (#[trigger] pre.flights[i]).id != f.spec_id()
                ==> post.flights.contains(pre.flights[i])
        },
        Input::Release { block, pages, after } => {
            &&& post.flights.len() == pre.flights.len()
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> #[trigger] post.flights[i] == pre.flights[i] || marked(
                pre.flights[i],
                post.flights[i],
                block,
                pages@,
                after@,
            )
        },
        _ => post.flights == pre.flights,
    }
}

/// The names after a step of queue pair `queue`: every name is kept, and a step of a session that
/// does not hold the lease names the blocks it asks pages for, since `queue`'s tables name them
/// and the lessee's workers repoint none of them at a move's end; nothing else is named. Opaque:
/// only a step's proof reveals it, so the proofs of the other inputs do not instantiate its
/// quantifiers.
#[verifier::opaque]
pub open spec fn step_named(pre: ArenasView, post: ArenasView, stamp: Stamp, queue: QueueId, demands: Seq<Demand>) -> bool {
    &&& names_kept(pre.names, post.names)
    &&& stamp.0 != pre.lessee.0 ==> forall|i: int| 0 <= i < demands.len() ==> named(post, #[trigger] demands[i].block, queue)
    &&& forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) ==> named(pre, b, q) || (q == queue && stamp.0 != pre.lessee.0
        && exists|i: int| 0 <= i < demands.len() && (#[trigger] demands[i]).block == b)
}

/// The names after a pin of `block` by queue pair `queue`: every name is kept, and a queue pair
/// that does not hold the lease names the block; nothing else is named.
#[verifier::opaque]
pub open spec fn pin_named(pre: ArenasView, post: ArenasView, queue: QueueId, block: BlockId) -> bool {
    &&& names_kept(pre.names, post.names)
    &&& queue != pre.lessee ==> named(post, block, queue)
    &&& forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) ==> named(pre, b, q) || (b == block && q == queue
        && queue != pre.lessee)
}

/// The names after an unpin of `block` by queue pair `queue`: `queue`'s name on `block` is gone,
/// and every other name is kept.
#[verifier::opaque]
pub open spec fn unpin_named(pre: ArenasView, post: ArenasView, queue: QueueId, block: BlockId) -> bool {
    forall|b: BlockId, q: QueueId|
        #[trigger] named(post, b, q) <==> (named(pre, b, q) && !(b == block && q == queue))
}

/// The names after a lease passes from `pre.lessee`: every name is kept, and while the previous
/// lessee's session is open its tables name every block live now (and every block with a move in
/// flight), which it names from now on; nothing else is named.
#[verifier::opaque]
pub open spec fn lease_named(pre: ArenasView, post: ArenasView) -> bool {
    &&& names_kept(pre.names, post.names)
    &&& pre.lessee_open ==> forall|b: BlockId| #[trigger] live_block(pre, b) ==> named(post, b, pre.lessee)
    &&& pre.lessee_open ==> forall|j: int| 0 <= j < pre.flights.len() ==> named(post, (#[trigger] pre.flights[j]).block, pre.lessee)
    &&& forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) ==> named(pre, b, q) || (q == pre.lessee && pre.lessee_open
        && (live_block(pre, b) || exists|j: int| 0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).block == b))
}

/// The names after the session of `client` closed: exactly those of its queue pairs are gone
/// ([`survives_close`]).
#[verifier::opaque]
pub open spec fn close_named(pre: ArenasView, post: ArenasView, client: ClientId) -> bool {
    forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) <==> (named(pre, b, q) && survives_close(q, client))
}

/// What a step leaves as it was, or only lets grow.
pub open spec fn spec_frame(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    &&& post.owner == pre.owner
    &&& match input {
        Input::Lease { .. } => true,
        Input::Step { stamp, queue, demands } => post.lessee == pre.lessee && post.lessee_open == pre.lessee_open
            && step_named(pre, post, stamp, queue, demands@),
        Input::Pin { queue, block } | Input::PinPages { queue, block, .. } => post.lessee == pre.lessee
            && post.lessee_open == pre.lessee_open && pin_named(pre, post, queue, block),
        Input::Unpin { queue, block, .. } => post.lessee == pre.lessee && post.lessee_open == pre.lessee_open
            && unpin_named(pre, post, queue, block),
        Input::Close { client } => post.lessee == pre.lessee && post.lessee_open == (pre.lessee_open && client
            != pre.lessee.0) && close_named(pre, post, client),
        _ => post.lessee == pre.lessee && post.lessee_open == pre.lessee_open && post.names == pre.names,
    }
    &&& post.arenas.len() == pre.arenas.len()
    &&& forall|a: int| 0 <= a < pre.arenas.len() ==> {
        &&& (#[trigger] post.arenas[a]).index == pre.arenas[a].index
        &&& post.arenas[a].medium == pre.arenas[a].medium
        &&& (post.arenas[a].bytes == pre.arenas[a].bytes || resizes(input, pre.arenas[a].index))
        &&& post.arenas[a].owner == pre.arenas[a].owner
    }
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& pre.refusals <= post.refusals
    &&& pre.next_id <= post.next_id
    &&& match input {
        Input::Advance { client, group, completed } => raised(pre.completed, post.completed, client, group, completed),
        _ => post.completed == pre.completed,
    }
    &&& match input {
        Input::Step { stamp, .. } => raised(pre.writers, post.writers, stamp.0, stamp.1, stamp.2),
        _ => post.writers == pre.writers,
    }
    &&& spec_records(pre, post, input)
    &&& spec_flights(pre, post, input)
}

/// The holds a range may turn into, at its place, by `input`: a live page is retired by its
/// block's release (unless it is moving) or by the end of its move; a move's destination becomes
/// the block's page only when the move ends well (and its block is not released).
pub open spec fn turn(pre: ArenasView, post: ArenasView, input: Input, p: Page, from: Hold, to: Hold) -> bool {
    match input {
        Input::Release { block, pages, after } => {
            &&& from == Hold::Live(block)
            &&& pages@.contains(p)
            &&& !moving_from(pre, p)
            &&& match to {
                Hold::Retired { retirement } => retired_with(post, retirement, after@),
                _ => false,
            }
        },
        Input::Finished(f) => exists|j: int|
            0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id() && turn_by(
                post,
                f,
                pre.flights[j],
                p,
                from,
                to,
            ),
        _ => false,
    }
}

/// The holds the end `f` of the move `fl` turns its source and destination into.
pub open spec fn turn_by(post: ArenasView, f: Finished, fl: Flight, p: Page, from: Hold, to: Hold) -> bool {
    let retired = to == Hold::Retired { retirement: fl.id } && retired_with(post, fl.id, finish_readers(f, fl));
    ||| (fl.from == p && from == Hold::Live(fl.block) && (f.spec_ok() || fl.released.is_some()) && retired)
    ||| (fl.to == Location::Page(p) && from == Hold::Moving { move_id: fl.id } && f.spec_ok()
        && fl.released.is_none() && to == Hold::Live(fl.block))
    ||| (fl.to == Location::Page(p) && from == Hold::Moving { move_id: fl.id } && f.spec_ok()
        && fl.released.is_some() && retired)
}

/// I2 and I3: a retired range returns only on an `Advance` that reaches its readers; a move's
/// destination returns only when the move fails.
pub open spec fn freed_ok(pre: ArenasView, post: ArenasView, input: Input, from: Hold) -> bool {
    match input {
        Input::Advance { .. } => match from {
            Hold::Retired { retirement } => readers_ended(pre, retirement, post.completed),
            _ => false,
        },
        Input::Finished(f) => !f.spec_ok() && from == Hold::Moving { move_id: f.spec_id() },
        _ => false,
    }
}

/// A `Deallocate` the step queued names the page.
pub open spec fn deallocated(pre: ArenasView, post: ArenasView, p: Page) -> bool {
    exists|k: int|
        pre.outputs.len() <= k < post.outputs.len() && match #[trigger] post.outputs[k] {
            Output::Deallocate(d) => d.spec_pages().contains(p),
            _ => false,
        }
}

/// What became of one range `e` the arena at position `a` held before the step: it is held as it
/// was, or its hold turned as `turn` allows, or its bytes are free, as `freed_ok` allows, and a
/// `Deallocate` names it.
pub open spec fn kept_one(pre: ArenasView, post: ArenasView, input: Input, a: int, e: Held) -> bool {
    let held = post.arenas[a].held;
    let p = page_of(pre.arenas[a].index, e);
    ||| held.contains(e)
    ||| exists|k: int|
        0 <= k < held.len() && (#[trigger] held[k]).offset == e.offset && held[k].bytes == e.bytes
            && held[k].align == e.align && held[k].hold != e.hold && turn(pre, post, input, p, e.hold, held[k].hold)
    ||| (free_in(held, e.offset as int, e.bytes as int) && freed_ok(pre, post, input, e.hold) && deallocated(
        pre,
        post,
        p,
    ))
}

pub open spec fn spec_kept(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() ==> kept_one(pre, post, input, a, pre.arenas[a].held[i])
}

/// Some range of `s` starts at `offset`.
pub open spec fn starts_in(s: Seq<Held>, offset: u64) -> bool {
    exists|i: int| 0 <= i < s.len() && (#[trigger] s[i]).offset == offset
}

/// A range the step placed: in bytes no range held before the step meets (so bytes a page left
/// are reused only once its readers ended), as the open question's answer: a live page of an
/// asked demand, or the destination of a new move.
pub open spec fn fresh_one(pre: ArenasView, post: ArenasView, input: Input, a: int, x: Held) -> bool {
    &&& free_in(pre.arenas[a].held, x.offset as int, x.bytes as int)
    &&& match x.hold {
        Hold::Live(b) => match input {
            Input::Answered(ans) => match pre.question {
                Question::Allocate { id, demands, .. } => id == ans.spec_id() && exists|d: int|
                    0 <= d < demands@.len() && (#[trigger] demands@[d]).block == b && demands@[d].arena
                        == pre.arenas[a].index && demands@[d].bytes == x.bytes && demands@[d].align == x.align,
                _ => false,
            },
            _ => false,
        },
        Hold::Moving { move_id } => match input {
            Input::Migrated(mig) => match pre.question {
                Question::Migrate { id, .. } => id == mig.spec_id() && move_id >= pre.next_id && exists|j: int|
                    0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                        == Location::Page(page_of(pre.arenas[a].index, x)),
                _ => false,
            },
            Input::Answered(ans) => match pre.question {
                Question::Publish { id, .. } => id == ans.spec_id() && move_id >= pre.next_id && exists|j: int|
                    0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                        == Location::Page(page_of(pre.arenas[a].index, x)),
                _ => false,
            },
            _ => false,
        },
        Hold::Retired { .. } => false,
    }
}

pub open spec fn spec_fresh(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() && !starts_in(
            pre.arenas[a].held,
            post.arenas[a].held[k].offset,
        ) ==> fresh_one(pre, post, input, a, post.arenas[a].held[k])
}

/// What one output the step queued states of the ledger after it.
pub open spec fn emitted_one(pre: ArenasView, post: ArenasView, input: Input, o: Output) -> bool {
    match o {
        Output::Allocate(q) => pre.next_id <= q.spec_id() < post.next_id && match post.question {
            Question::Allocate { id, demands, .. } | Question::Publish { id, demands } =>
                id == q.spec_id() && demands@ == q.spec_demands(),
            _ => false,
        },
        Output::Migrate(q) => pre.next_id <= q.spec_id() < post.next_id && match post.question {
            Question::Migrate { id, unplaced, .. } => id == q.spec_id() && unplaced@ == q.spec_unplaced(),
            _ => false,
        },
        Output::Place(pl) => is_answered(input) && forall|j: int|
            0 <= j < pl.spec_pages().len() ==> holds(post, #[trigger] pl.spec_pages()[j], Hold::Live(pl.spec_block())),
        Output::Move(m) => {
            &&& (is_migrated(input) || is_answered(input))
            &&& pre.next_id <= m.spec_id()
            &&& m.spec_after() == post.writers
            &&& exists|j: int|
                0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == m.spec_id() && post.flights[j].block
                    == m.spec_block() && post.flights[j].from == m.spec_page() && post.flights[j].to == m.spec_to()
                    && post.flights[j].released.is_none()
                    && (!post.flights[j].external ==> holds(post, m.spec_page(), Hold::Live(m.spec_block())))
            &&& match m.spec_to() {
                Location::Page(q) => holds(post, q, Hold::Moving { move_id: m.spec_id() }),
                Location::Tier(_) => true,
            }
        },
        Output::Repointed(r) => match input {
            Input::Finished(f) => f.spec_ok() && exists|j: int|
                0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id()
                    && pre.flights[j].released.is_none() && pre.flights[j].block == r.spec_block()
                    && pre.flights[j].from == r.spec_from() && pre.flights[j].to == r.spec_to(),
            _ => false,
        },
        Output::ExternalEnded(e) => match input {
            Input::Finished(f) => exists|j: int|
                0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id()
                    && pre.flights[j].external
                    && (!f.spec_ok() || pre.flights[j].released.is_some())
                    && pre.flights[j].block == e.spec_block()
                    && pre.flights[j].from == e.spec_from()
                    && e.spec_released() == pre.flights[j].released.is_some(),
            _ => false,
        },
        Output::Deallocate(d) => forall|j: int|
            0 <= j < d.spec_pages().len() ==> free_page(post, #[trigger] d.spec_pages()[j]) && (is_answered(input)
                || !free_page(pre, d.spec_pages()[j])),
        Output::Fixed(f) => f.spec_owner() == post.lessee && forall|j: int|
            0 <= j < f.spec_pages().len() ==> stated_fixity(post, #[trigger] f.spec_pages()[j], f.spec_fixed()),
        Output::Shortage(_) => post.next_id == u64::MAX || is_lease(input) || match input {
            Input::Answered(ans) => match pre.question {
                Question::Allocate { id, second, .. } => id == ans.spec_id() && second,
                _ => false,
            },
            _ => false,
        },
        Output::Unpublished(_) => is_answered(input) || is_lease(input),
        Output::Refused(r) => r.spec_count() > 0,
    }
}

pub open spec fn spec_emitted(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, input, #[trigger] post.outputs[k])
}

/// I3 at a move's end: the source is retired under its readers when the move ended well (or its
/// block was released), and is the block's page otherwise; the destination is the block's page
/// when the move ended well (unreleased), is free when it failed.
pub open spec fn end_ok(post: ArenasView, f: Finished, fl: Flight) -> bool {
    let readers = finish_readers(f, fl);
    let mover = finish_mover(f, fl);
    &&& forall|k: int| 0 <= k < post.flights.len() ==> (#[trigger] post.flights[k]).id != fl.id
    &&& if !fl.external {
        if f.spec_ok() || fl.released.is_some() {
            holds(post, fl.from, Hold::Retired { retirement: fl.id }) && retired_with_mover(post, fl.id, readers, mover)
        } else {
            holds(post, fl.from, Hold::Live(fl.block))
        }
    } else {
        (f.spec_ok() || fl.released.is_some()) ==> retired_with_mover(post, fl.id, readers, mover)
    }
    &&& match fl.to {
        Location::Page(q) => if !f.spec_ok() {
            free_page(post, q)
        } else if fl.released.is_none() {
            holds(post, q, Hold::Live(fl.block))
        } else {
            holds(post, q, Hold::Retired { retirement: fl.id }) && retired_with_mover(post, fl.id, readers, mover)
        },
        Location::Tier(_) => true,
    }
}

pub open spec fn spec_ends(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Finished(f) => forall|j: int|
            0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id() ==> end_ok(post, f, pre.flights[j]),
        _ => true,
    }
}

/// I2's other half: an `Advance` frees every retired range whose readers it reached, and notifies
/// any foreign previous mover (`mover == Some(m)` with `m != pre.lessee`) strictly before the
/// current lessee's `Deallocate` can expose the page for reallocation (`NoStaleCarryReuse`).
pub open spec fn spec_frees(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Advance { .. } => {
            &&& forall|a: int, i: int|
                #![trigger pre.arenas[a].held[i]]
                0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() ==> match pre.arenas[a].held[i].hold {
                    Hold::Retired { retirement } => readers_ended(pre, retirement, post.completed) ==> free_in(
                        post.arenas[a].held,
                        pre.arenas[a].held[i].offset as int,
                        pre.arenas[a].held[i].bytes as int,
                    ),
                    _ => true,
                }
            &&& forall|a: int, i: int, ri: int|
                #![trigger pre.arenas[a].held[i], pre.retirements[ri]]
                0 <= a < pre.arenas.len()
                    && 0 <= i < pre.arenas[a].held.len()
                    && 0 <= ri < pre.retirements.len()
                    && pre.arenas[a].held[i].hold == (Hold::Retired { retirement: pre.retirements[ri].id })
                    && all_reached(pre.retirements[ri].readers@, post.completed)
                    && pre.retirements[ri].mover is Some
                    && pre.retirements[ri].mover.unwrap() != pre.lessee
                    ==> mover_notified_before_reuse(
                        pre,
                        post,
                        page_of(pre.arenas[a].index, pre.arenas[a].held[i]),
                        pre.retirements[ri].mover.unwrap(),
                    )
        },
        _ => true,
    }
}

/// An offset that breaks I1 against what the arena held: the demand names no arena, or the page
/// would be empty, reach past the arena, sit off its alignment, or meet a held range.
pub open spec fn breaks(pre: ArenasView, d: Demand, offset: Option<u64>) -> bool {
    match offset {
        Some(o) => !exists|a: int| {
            &&& #[trigger] at_arena(pre, a, d.arena)
            &&& d.bytes > 0
            &&& within(Held { offset: o, bytes: d.bytes, align: d.align, hold: Hold::Live(d.block) }, pre.arenas[a].bytes)
            &&& free_in(pre.arenas[a].held, o as int, d.bytes as int)
        },
        None => false,
    }
}

/// An offset that breaks I1 is refused and counted: it costs room, never a page.
pub open spec fn spec_counts(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Answered(ans) => match pre.question {
            Question::Allocate { id, demands, .. } | Question::Publish { id, demands } => (id == ans.spec_id() && exists|i: int|
                0 <= i < demands@.len() && i < ans.spec_offsets().len() && breaks(pre, #[trigger] demands@[i], ans.spec_offsets()[i]))
                ==> (post.refusals > pre.refusals || pre.refusals == u64::MAX),
            _ => true,
        },
        _ => true,
    }
}

/// An answer or a report of nothing the ledger asked for.
pub open spec fn unasked(pre: ArenasView, input: Input) -> bool {
    match input {
        Input::Answered(ans) => match pre.question {
            Question::Allocate { id, .. } | Question::Publish { id, .. } => id != ans.spec_id(),
            _ => true,
        },
        Input::Migrated(mig) => match pre.question {
            Question::Migrate { id, .. } => id != mig.spec_id(),
            _ => true,
        },
        Input::Finished(f) => forall|j: int| 0 <= j < pre.flights.len() ==> (#[trigger] pre.flights[j]).id != f.spec_id(),
        _ => false,
    }
}

/// The ledger as it was, with one refusal counted and noticed.
pub open spec fn ignored(pre: ArenasView, post: ArenasView) -> bool {
    post == ArenasView { refusals: spec_inc(pre.refusals), outputs: pre.outputs.push(Output::spec_refused(1)), ..pre }
}

/// The input resizes the arena numbered `index`.
pub open spec fn resizes(input: Input, index: u32) -> bool {
    match input {
        Input::Resize { arena, .. } => arena == index,
        _ => false,
    }
}

/// No range of `s` reaches past `bytes`.
pub open spec fn within_end(s: Seq<Held>, bytes: u64) -> bool {
    forall|i: int| 0 <= i < s.len() ==> held_end(#[trigger] s[i]) <= bytes as int
}

/// A resize takes its bytes exactly when no range of its arena reaches past them, and changes
/// nothing else.
pub open spec fn spec_resized(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Resize { arena, bytes } => {
            &&& post == (ArenasView { arenas: post.arenas, ..pre })
            &&& post.arenas.len() == pre.arenas.len()
            &&& forall|a: int| 0 <= a < pre.arenas.len() ==> {
                &&& (#[trigger] post.arenas[a]).held == pre.arenas[a].held
                &&& post.arenas[a].bytes == if pre.arenas[a].index == arena && within_end(pre.arenas[a].held, bytes) {
                    bytes
                } else {
                    pre.arenas[a].bytes
                }
            }
        },
        _ => true,
    }
}

/// A lease to the queue pair that holds it changes nothing. A lease to another withdraws the
/// question open and the demands waiting (shortages are queued, naming them), so that an answer
/// of the previous lessee's allocator names no question open; the next question states every
/// place held; the previous lessee names every block live while its session is open
/// (`lease_named`), and the new lessee's session is open; only the fixity of live pages is
/// stated besides. No range, retirement or move changes.
pub open spec fn spec_leased(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Lease { lessee } => if lessee == pre.lessee {
            post == pre
        } else {
            &&& post == (ArenasView {
                lessee,
                names: post.names,
                lessee_open: true,
                question: Question::Idle,
                pending: Seq::empty(),
                pending_publishes: Seq::empty(),
                fresh: true,
                outputs: post.outputs,
                ..pre
            })
            &&& super::seq_extends(pre.outputs, post.outputs)
            &&& forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
                Output::Shortage(_) => true,
                Output::Unpublished(_) => true,
                Output::Fixed(_) => true,
                _ => false,
            }
            &&& lease_named(pre, post)
        },
        _ => true,
    }
}

/// The close of a session changes its names and states the fixity of live pages, and nothing
/// else: no range, retirement, move or question changes.
pub open spec fn spec_closed(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Close { .. } => {
            &&& post == (ArenasView { names: post.names, lessee_open: post.lessee_open, outputs: post.outputs, ..pre })
            &&& super::seq_extends(pre.outputs, post.outputs)
            &&& forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
                Output::Fixed(_) => true,
                _ => false,
            }
        },
        _ => true,
    }
}

/// One step of the ledger for `input`, from `pre` to `post`.
pub open spec fn spec_take(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    &&& spec_leased(pre, post, input)
    &&& spec_resized(pre, post, input)
    &&& spec_closed(pre, post, input)
    &&& spec_frame(pre, post, input)
    &&& spec_arenas_wf(post)
    &&& spec_kept(pre, post, input)
    &&& spec_fresh(pre, post, input)
    &&& spec_emitted(pre, post, input)
    &&& spec_ends(pre, post, input)
    &&& spec_frees(pre, post, input)
    &&& spec_counts(pre, post, input)
    &&& (unasked(pre, input) ==> ignored(pre, post))
}

/// A `Lease` handoff while the previous lessee's session is open fixes every block with a move in
/// flight so the new lessee cannot start a competing move of its source or destination block.
pub proof fn lemma_lease_fixes_flights(pre: ArenasView, post: ArenasView, lessee: QueueId)
    requires
        spec_inv(pre),
        lessee != pre.lessee,
        pre.lessee_open,
        spec_take(pre, post, Input::Lease { lessee }),
    ensures
        forall|j: int| 0 <= j < post.flights.len() ==> {
            let fl = #[trigger] post.flights[j];
            named(post, fl.block, pre.lessee) && fixed(post, fl.block)
        },
{
    reveal(lease_named);
    assert(post.flights == pre.flights);
    assert(post.lessee == lessee);
    assert(lease_named(pre, post));
    assert forall|j: int| 0 <= j < post.flights.len() implies {
        let fl = #[trigger] post.flights[j];
        named(post, fl.block, pre.lessee) && fixed(post, fl.block)
    } by {
        let fl = pre.flights[j];
        assert(named(post, fl.block, pre.lessee));
        assert(pre.lessee != post.lessee);
    };
}

/// A step that keeps every arena's ranges and number keeps every range, places none, and states
/// the same holds.
proof fn lemma_same_held(pre: ArenasView, post: ArenasView, input: Input)
    requires
        post.arenas.len() == pre.arenas.len(),
        forall|a: int| 0 <= a < pre.arenas.len() ==> (#[trigger] post.arenas[a]).held == pre.arenas[a].held
            && post.arenas[a].index == pre.arenas[a].index,
    ensures
        spec_kept(pre, post, input),
        spec_fresh(pre, post, input),
        forall|p: Page, h: Hold| holds(pre, p, h) <==> #[trigger] holds(post, p, h),
{
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(post.arenas[a].held[i] == pre.arenas[a].held[i]);
        assert(post.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        assert(pre.arenas[a].held[k].offset == post.arenas[a].held[k].offset);
    };
    assert forall|p: Page, h: Hold| holds(pre, p, h) <==> #[trigger] holds(post, p, h) by {
        if holds(pre, p, h) {
            let (a, k) = choose|a: int, k: int|
                #![trigger pre.arenas[a].held[k]]
                at_arena(pre, a, p.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset == p.offset
                    && pre.arenas[a].held[k].bytes == p.bytes && pre.arenas[a].held[k].hold == h;
            assert(post.arenas[a].held[k] == pre.arenas[a].held[k]);
            assert(at_arena(post, a, p.arena));
        }
        if holds(post, p, h) {
            let (a, k) = choose|a: int, k: int|
                #![trigger post.arenas[a].held[k]]
                at_arena(post, a, p.arena) && 0 <= k < post.arenas[a].held.len() && post.arenas[a].held[k].offset == p.offset
                    && post.arenas[a].held[k].bytes == p.bytes && post.arenas[a].held[k].hold == h;
            assert(pre.arenas[a].held[k] == post.arenas[a].held[k]);
            assert(at_arena(pre, a, p.arena));
        }
    };
}

/// A step that leaves every arena as it was keeps every range and places none.
proof fn lemma_held_unchanged(pre: ArenasView, post: ArenasView, input: Input)
    requires
        post.arenas == pre.arenas,
    ensures
        spec_kept(pre, post, input),
        spec_fresh(pre, post, input),
{
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(post.arenas[a].held[i] == pre.arenas[a].held[i]);
        assert(post.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        assert(pre.arenas[a].held[k].offset == post.arenas[a].held[k].offset);
    };
}

/// Two ledgers with the same arenas state the same holds and the same I1.
proof fn lemma_same_arenas(pre: ArenasView, post: ArenasView)
    requires
        post.arenas == pre.arenas,
        post.owner == pre.owner,
        spec_arenas_wf(pre),
    ensures
        spec_arenas_wf(post),
        forall|p: Page, h: Hold| holds(pre, p, h) ==> #[trigger] holds(post, p, h),
{
    assert forall|p: Page, h: Hold| holds(pre, p, h) implies #[trigger] holds(post, p, h) by {
        let (a, k) = choose|a: int, k: int|
            #![trigger pre.arenas[a].held[k]]
            at_arena(pre, a, p.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset == p.offset
                && pre.arenas[a].held[k].bytes == p.bytes && pre.arenas[a].held[k].hold == h;
        assert(post.arenas[a].held[k] == pre.arenas[a].held[k]);
        assert(at_arena(post, a, p.arena));
    };
}

/// The arena numbered `index` is at one position at most.
proof fn lemma_arena_unique(v: ArenasView, a: int, b: int, index: u32)
    requires
        spec_arenas_wf(v),
        at_arena(v, a, index),
        at_arena(v, b, index),
    ensures
        a == b,
{
    if a != b {
        assert(v.arenas[a].index != v.arenas[b].index);
    }
}

fn position(arenas: &Vec<ArenaState>, index: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(a) => a < arenas@.len() && arenas@[a as int].index == index,
            None => forall|a: int| 0 <= a < arenas@.len() ==> (#[trigger] arenas@[a]).index != index,
        },
{
    let mut a: usize = 0;
    while a < arenas.len()
        invariant
            0 <= a <= arenas@.len(),
            forall|b: int| 0 <= b < a ==> (#[trigger] arenas@[b]).index != index,
        decreases arenas@.len() - a,
    {
        if arenas[a].index == index {
            return Some(a);
        }
        a = a + 1;
    }
    None
}

fn copy_stamps(s: &Vec<Stamp>) -> (t: Vec<Stamp>)
    ensures
        t@ == s@,
{
    let mut t: Vec<Stamp> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
    }
    t
}

/// Whether `b` is one of `blocks`.
fn contains_block(blocks: &Vec<BlockId>, b: BlockId) -> (yes: bool)
    ensures
        yes == blocks@.contains(b),
{
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            0 <= i <= blocks@.len(),
            forall|j: int| 0 <= j < i ==> blocks@[j] != b,
        decreases blocks@.len() - i,
    {
        if blocks[i] == b {
            proof {
                assert(blocks@[i as int] == b);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

fn copy_blocks(s: &Vec<BlockId>) -> (t: Vec<BlockId>)
    ensures
        t@ == s@,
{
    let mut t: Vec<BlockId> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
    }
    t
}

fn contains_page(s: &Vec<Page>, p: Page) -> (found: bool)
    ensures
        found <==> s@.contains(p),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            forall|k: int| 0 <= k < i ==> s@[k] != p,
        decreases s@.len() - i,
    {
        if page_eq(s[i], p) {
            return true;
        }
        i = i + 1;
    }
    false
}

fn copy_pages(s: &Vec<Page>) -> (t: Vec<Page>)
    ensures
        t@ == s@,
{
    let mut t: Vec<Page> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
    }
    t
}

fn copy_demands(s: &Vec<Demand>) -> (t: Vec<Demand>)
    ensures
        t@ == s@,
{
    let mut t: Vec<Demand> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
    }
    t
}

/// Raises the group `(client, group)` of `table` to `seq`; whether its sequence grew.
fn raise(table: &mut Vec<Stamp>, client: ClientId, group: GroupId, seq: u64) -> (grew: bool)
    ensures
        raised(old(table)@, final(table)@, client, group, seq),
{
    let ghost pre = table@;
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
            table@ == pre,
            pre == old(table)@,
            forall|k: int| 0 <= k < i ==> !((#[trigger] table@[k]).0 == client && table@[k].1 == group),
        decreases table@.len() - i,
    {
        if table[i].0 == client && table[i].1.0 == group.0 {
            proof {
                assert(table@[i as int].1 == group);
            }
            if table[i].2 < seq {
                table.set(i, (client, group, seq));
                proof {
                    let post = table@;
                    assert forall|s: Stamp| reached(s, post) <==> (reached(s, pre) || (s.0 == client && s.1 == group
                        && s.2 <= seq)) by {
                        if s.2 != 0 {
                            if reached(s, post) {
                                let j = choose|j: int|
                                    0 <= j < post.len() && (#[trigger] post[j]).0 == s.0 && post[j].1 == s.1 && post[j].2 >= s.2;
                                if j != i {
                                    assert(pre[j] == post[j]);
                                }
                            }
                            if reached(s, pre) {
                                let j = choose|j: int|
                                    0 <= j < pre.len() && (#[trigger] pre[j]).0 == s.0 && pre[j].1 == s.1 && pre[j].2 >= s.2;
                                if j != i {
                                    assert(pre[j] == post[j]);
                                } else {
                                    assert(post[j].2 >= s.2);
                                }
                            }
                            if s.0 == client && s.1 == group && s.2 <= seq {
                                assert(post[i as int].0 == s.0 && post[i as int].1 == s.1 && post[i as int].2 >= s.2);
                            }
                        }
                    };
                }
                return true;
            }
            proof {
                assert forall|s: Stamp| reached(s, pre) <==> (reached(s, pre) || (s.0 == client && s.1 == group && s.2
                    <= seq)) by {
                    if s.0 == client && s.1 == group && s.2 <= seq && s.2 != 0 {
                        assert(pre[i as int].0 == s.0 && pre[i as int].1 == s.1 && pre[i as int].2 >= s.2);
                    }
                };
            }
            return false;
        }
        i = i + 1;
    }
    table.push((client, group, seq));
    proof {
        let post = table@;
        assert forall|s: Stamp| reached(s, post) <==> (reached(s, pre) || (s.0 == client && s.1 == group && s.2
            <= seq)) by {
            if s.2 != 0 {
                if reached(s, post) {
                    let j = choose|j: int|
                        0 <= j < post.len() && (#[trigger] post[j]).0 == s.0 && post[j].1 == s.1 && post[j].2 >= s.2;
                    if j < pre.len() {
                        assert(pre[j] == post[j]);
                    }
                }
                if reached(s, pre) {
                    let j = choose|j: int|
                        0 <= j < pre.len() && (#[trigger] pre[j]).0 == s.0 && pre[j].1 == s.1 && pre[j].2 >= s.2;
                    assert(post[j] == pre[j]);
                }
                if s.0 == client && s.1 == group && s.2 <= seq {
                    assert(post[pre.len() as int] == (client, group, seq));
                }
            }
        };
    }
    true
}

/// Whether the stamp is reached in `table`.
fn reached_exec(s: Stamp, table: &Vec<Stamp>) -> (yes: bool)
    ensures
        yes == reached(s, table@),
{
    if s.2 == 0 {
        return true;
    }
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
            forall|k: int| 0 <= k < i ==> !((#[trigger] table@[k]).0 == s.0 && table@[k].1 == s.1 && table@[k].2 >= s.2),
        decreases table@.len() - i,
    {
        if table[i].0 == s.0 && table[i].1.0 == s.1.0 && table[i].2 >= s.2 {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether every stamp of `readers` is reached in `table`.
fn all_reached_exec(readers: &Vec<Stamp>, table: &Vec<Stamp>) -> (yes: bool)
    ensures
        yes == all_reached(readers@, table@),
{
    let mut k: usize = 0;
    while k < readers.len()
        invariant
            0 <= k <= readers@.len(),
            forall|j: int| 0 <= j < k ==> reached(#[trigger] readers@[j], table@),
        decreases readers@.len() - k,
    {
        if !reached_exec(readers[k], table) {
            return false;
        }
        k = k + 1;
    }
    true
}

fn hold_is_live(h: Hold, block: BlockId) -> (yes: bool)
    ensures
        yes == (h == Hold::Live(block)),
{
    match h {
        Hold::Live(b) => b == block,
        _ => false,
    }
}

fn page_eq(p: Page, q: Page) -> (yes: bool)
    ensures
        yes == (p == q),
{
    p.arena == q.arena && p.offset == q.offset && p.bytes == q.bytes
}

/// `post` is `pre` with `allocate(demands)` asked under `pre`'s next number: the question is open
/// and its one output queued (the waiting demands are stated apart).
pub open spec fn asked_allocate(pre: ArenasView, post: ArenasView, demands: Seq<Demand>, second: bool) -> bool {
    &&& post == (ArenasView {
        question: post.question,
        next_id: (pre.next_id + 1) as u64,
        fresh: false,
        outputs: post.outputs,
        pending: post.pending,
        pending_publishes: post.pending_publishes,
        ..pre
    })
    &&& pre.next_id < u64::MAX
    &&& match post.question {
        Question::Allocate { id, demands: d, second: s } => id == pre.next_id && d@ == demands && s == second,
        _ => false,
    }
    &&& post.outputs.len() == pre.outputs.len() + 1
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& match post.outputs.last() {
        Output::Allocate(q) => q.spec_id() == pre.next_id && q.spec_demands() == demands,
        _ => false,
    }
}

/// `post` is `pre` with publish relocation `allocate(demands)` asked under `pre`'s next number:
/// the question is open and its one output queued (the waiting demands are stated apart).
pub open spec fn asked_publish(pre: ArenasView, post: ArenasView, demands: Seq<Demand>) -> bool {
    &&& post == (ArenasView {
        question: post.question,
        next_id: (pre.next_id + 1) as u64,
        fresh: false,
        outputs: post.outputs,
        pending: post.pending,
        pending_publishes: post.pending_publishes,
        ..pre
    })
    &&& pre.next_id < u64::MAX
    &&& match post.question {
        Question::Publish { id, demands: d } => id == pre.next_id && d@ == demands,
        _ => false,
    }
    &&& post.outputs.len() == pre.outputs.len() + 1
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& match post.outputs.last() {
        Output::Allocate(q) => q.spec_id() == pre.next_id && q.spec_demands() == demands,
        _ => false,
    }
}

/// `post` is `pre` with `migrate(unplaced)` asked under `pre`'s next number, `allocate(retry)` to
/// be asked again once its moves are done.
pub open spec fn asked_migrate(pre: ArenasView, post: ArenasView, unplaced: Seq<Demand>, retry: Seq<Demand>) -> bool {
    &&& post == (ArenasView { question: post.question, next_id: (pre.next_id + 1) as u64, outputs: post.outputs, ..pre })
    &&& pre.next_id < u64::MAX
    &&& match post.question {
        Question::Migrate { id, unplaced: u, retry: r } => id == pre.next_id && u@ == unplaced && r@ == retry,
        _ => false,
    }
    &&& post.outputs.len() == pre.outputs.len() + 1
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& match post.outputs.last() {
        Output::Migrate(q) => q.spec_id() == pre.next_id && q.spec_unplaced() == unplaced,
        _ => false,
    }
}

/// Whether the shortage episode waits for nothing more: its moves ended and their sources'
/// retirements are gone.
pub open spec fn settled(v: ArenasView) -> bool {
    match v.question {
        Question::Waiting { flights, retirements, .. } => flights@.len() == 0 && forall|k: int, i: int|
            0 <= k < retirements@.len() && 0 <= i < v.retirements.len() ==> (#[trigger] v.retirements[i]).id
                != #[trigger] retirements@[k],
        _ => false,
    }
}

/// The ledger once numbers ran out: no question is open, nothing waits, and every demand that
/// would have been asked is reported short.
pub open spec fn exhausted(pre: ArenasView, post: ArenasView) -> bool {
    &&& post == (ArenasView {
        question: Question::Idle,
        pending: Seq::empty(),
        pending_publishes: Seq::empty(),
        outputs: post.outputs,
        ..pre
    })
    &&& pre.next_id == u64::MAX
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
        Output::Shortage(_) => true,
        _ => false,
    }
}

/// The demands the shortage episode asks for again.
pub open spec fn waiting_demands(q: Question) -> Seq<Demand> {
    match q {
        Question::Waiting { retry, .. } => retry@,
        _ => Seq::empty(),
    }
}

impl Arenas {
    pub closed spec fn view(&self) -> ArenasView {
        ArenasView {
            owner: self.owner,
            lessee: self.lessee,
            names: self.names.map_view(),
            lessee_open: self.lessee_open,
            arenas: Seq::new(self.arenas@.len(), |a: int| self.arenas@[a].view()),
            completed: self.completed@,
            writers: self.writers@,
            retirements: self.retirements@,
            flights: self.flights@,
            question: self.question,
            pending: self.pending.view(),
            pending_publishes: self.pending_publishes.view(),
            fresh: self.fresh,
            next_id: self.next_id,
            refusals: self.refusals,
            outputs: self.outputs.view(),
        }
    }

    /// The invariant of the ledger: [`spec_inv`] of its abstraction, and well-formed queues.
    pub closed spec fn wf(&self) -> bool {
        &&& spec_inv(self.view())
        &&& self.outputs.wf()
        &&& self.pending.wf()
        &&& self.pending_publishes.wf()
        &&& self.names.wf()
    }

    /// The ledger of `owner`'s arenas, each `(index, medium, bytes)`, all free: `None` when two
    /// share a number or one is not a device's or a host's.
    pub fn new(owner: QueueId, arenas: &Vec<(u32, Medium, u64)>) -> (res: Option<Arenas>)
        ensures
            match res {
                Some(m) => m.wf() && m.view().owner == owner && m.view().lessee == owner && m.view().arenas.len()
                    == arenas@.len(),
                None => true,
            },
    {
        Self::new_with_first_id(owner, arenas, 0)
    }

    /// Like [`Self::new`], starting its question/move/retirement numbering at `first_id` so two
    /// ledgers leased by the same queue pair emit disjoint wire identifiers.
    pub fn new_with_first_id(owner: QueueId, arenas: &Vec<(u32, Medium, u64)>, first_id: u64) -> (res: Option<Arenas>)
        ensures
            match res {
                Some(m) => m.wf() && m.view().owner == owner && m.view().lessee == owner && m.view().arenas.len()
                    == arenas@.len(),
                None => true,
            },
    {
        let mut out: Vec<ArenaState> = Vec::new();
        let mut i: usize = 0;
        while i < arenas.len()
            invariant
                0 <= i <= arenas@.len(),
                out@.len() == i,
                forall|a: int| 0 <= a < out@.len() ==> (#[trigger] out@[a]).held@.len() == 0 && out@[a].owner == owner,
                forall|a: int, b: int|
                    #![trigger out@[a], out@[b]]
                    0 <= a < out@.len() && 0 <= b < out@.len() && a != b ==> out@[a].index != out@[b].index,
            decreases arenas@.len() - i,
        {
            let (index, medium, bytes) = arenas[i];
            let kind = match medium {
                Medium::Device => true,
                Medium::Host => true,
                Medium::Remote => false,
            };
            if !kind {
                return None;
            }
            if position(&out, index).is_some() {
                return None;
            }
            out.push(ArenaState { index, medium, bytes, owner, held: Extents::new() });
            i = i + 1;
        }
        let m = Arenas {
            owner,
            lessee: owner,
            names: DenseMap::new(),
            lessee_open: true,
            late: Vec::new(),
            late_retired: Vec::new(),
            arenas: out,
            completed: Vec::new(),
            writers: Vec::new(),
            retirements: Vec::new(),
            flights: Vec::new(),
            question: Question::Idle,
            pending: FifoQueue::new(),
            pending_publishes: FifoQueue::new(),
            fresh: true,
            next_id: first_id,
            refusals: 0,
            outputs: FifoQueue::new(),
        };
        proof {
            let v = m.view();
            assert forall|a: int, b: int|
                #![trigger v.arenas[a], v.arenas[b]]
                0 <= a < v.arenas.len() && 0 <= b < v.arenas.len() && a != b implies v.arenas[a].index != v.arenas[b].index by {
                assert(v.arenas[a] == m.arenas@[a].view());
                assert(v.arenas[b] == m.arenas@[b].view());
            };
            assert forall|a: int| 0 <= a < v.arenas.len() implies {
                &&& arena_wf((#[trigger] v.arenas[a]).held, v.arenas[a].bytes)
                &&& v.arenas[a].owner == v.owner
            } by {
                assert(v.arenas[a] == m.arenas@[a].view());
            };
        }
        Some(m)
    }

    /// The ledger of `owner` with no arena: what a composing pool puts in a ledger's place while
    /// it gives the ledger an input.
    pub fn empty(owner: QueueId) -> (res: Arenas)
        ensures
            res.wf(),
            res.view().owner == owner,
    {
        let m = Arenas {
            owner,
            lessee: owner,
            names: DenseMap::new(),
            lessee_open: true,
            late: Vec::new(),
            late_retired: Vec::new(),
            arenas: Vec::new(),
            completed: Vec::new(),
            writers: Vec::new(),
            retirements: Vec::new(),
            flights: Vec::new(),
            question: Question::Idle,
            pending: FifoQueue::new(),
            pending_publishes: FifoQueue::new(),
            fresh: true,
            next_id: 0,
            refusals: 0,
            outputs: FifoQueue::new(),
        };
        proof {
            assert(m.view().arenas =~= Seq::<ArenaView>::empty());
        }
        m
    }

    /// Whether one of the arenas is numbered `index` (spec).
    pub open spec fn holds_arena_spec(&self, index: u32) -> bool {
        exists|a: int| at_arena(self.view(), a, index)
    }

    /// The held ranges of arena `index` (empty when no arena is numbered `index`).
    pub open spec fn arena_held_spec(&self, index: u32) -> Seq<Held> {
        if self.holds_arena_spec(index) {
            let a = choose|a: int| at_arena(self.view(), a, index);
            self.view().arenas[a].held
        } else {
            Seq::empty()
        }
    }

    /// Whether one of the arenas is numbered `index`.
    pub fn holds_arena(&self, index: u32) -> (yes: bool)
        ensures
            yes == self.holds_arena_spec(index),
    {
        let p = position(&self.arenas, index);
        proof {
            match p {
                Some(idx) => {
                    assert(at_arena(self.view(), idx as int, index));
                },
                None => {
                    assert forall|a: int| 0 <= a < self.view().arenas.len() implies self.view().arenas[a].index != index by {
                        assert(self.arenas@[a].view() == self.view().arenas[a]);
                    };
                },
            }
        }
        p.is_some()
    }

    /// Every held range of arena `index`, in offset order (empty when no arena is numbered `index`).
    pub fn arena_held(&self, index: u32) -> (held: Vec<Held>)
        requires
            self.wf(),
        ensures
            held@ == self.arena_held_spec(index),
            forall|i: int| 0 <= i < held@.len() ==> held_end(#[trigger] held@[i]) <= u64::MAX as int,
    {
        let p = position(&self.arenas, index);
        match p {
            Some(idx) => {
                proof {
                    let v = self.view();
                    assert(at_arena(v, idx as int, index));
                    assert(self.holds_arena_spec(index));
                    let a = choose|a: int| at_arena(v, a, index);
                    lemma_arena_unique(v, a, idx as int, index);
                    assert(a == idx as int);
                    assert(self.arenas@[idx as int].view() == v.arenas[idx as int]);
                    assert(arena_wf(v.arenas[idx as int].held, v.arenas[idx as int].bytes));
                    assert forall|i: int| 0 <= i < v.arenas[idx as int].held.len()
                        implies held_end(#[trigger] v.arenas[idx as int].held[i]) <= u64::MAX as int
                    by {
                        assert(within(v.arenas[idx as int].held[i], v.arenas[idx as int].bytes));
                    };
                }
                self.arenas[idx].held.to_vec()
            },
            None => {
                proof {
                    assert forall|a: int| 0 <= a < self.view().arenas.len() implies self.view().arenas[a].index != index by {
                        assert(self.arenas@[a].view() == self.view().arenas[a]);
                    };
                    assert(!self.holds_arena_spec(index));
                }
                Vec::new()
            },
        }
    }

    /// Whether no arena holds a range and no move is in flight: every byte of the arenas is
    /// free.
    pub fn holds_nothing(&self) -> (yes: bool) {
        if self.flights.len() > 0 {
            return false;
        }
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
            decreases self.arenas@.len() - a,
        {
            if !self.arenas[a].held.is_empty() {
                return false;
            }
            a = a + 1;
        }
        true
    }

    /// The bytes of the arena numbered `index`, if one is.
    pub fn arena_bytes(&self, index: u32) -> (bytes: Option<u64>) {
        match position(&self.arenas, index) {
            Some(p) => Some(self.arenas[p].bytes),
            None => None,
        }
    }

    /// The byte after the last range the arena numbered `index` holds: it shrinks to no fewer
    /// bytes. `None` when no arena is numbered `index`.
    pub fn arena_reach(&self, index: u32) -> (end: Option<u64>)
        requires
            self.wf(),
    {
        match position(&self.arenas, index) {
            Some(p) => {
                proof {
                    let v = self.view();
                    let h = v.arenas[p as int].held;
                    assert(self.arenas@[p as int].view() == v.arenas[p as int]);
                    assert(arena_wf(h, v.arenas[p as int].bytes));
                    assert forall|i: int| 0 <= i < h.len() implies held_end(#[trigger] h[i]) <= u64::MAX as int by {
                        assert(within(h[i], v.arenas[p as int].bytes));
                    };
                }
                Some(self.arenas[p].held.end())
            },
            None => None,
        }
    }

    /// Whether the arenas hold `page` as a live page of block `block`.
    pub fn live_at(&self, page: Page, block: BlockId) -> (yes: bool)
        requires
            self.wf(),
    {
        let p = match position(&self.arenas, page.arena) {
            Some(p) => p,
            None => return false,
        };
        proof {
            assert(self.arenas@[p as int].view() == self.view().arenas[p as int]);
            assert(arena_wf(self.view().arenas[p as int].held, self.view().arenas[p as int].bytes));
        }
        match self.arenas[p].held.find(page.offset) {
            Some(h) => h.bytes == page.bytes && hold_is_live(h.hold, block),
            None => false,
        }
    }

    /// Takes every output queued, in the order the ledger produced them.
    pub fn drain(&mut self) -> (outputs: Vec<Output>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut outputs: Vec<Output> = Vec::new();
        while self.outputs.len() > 0
            invariant
                self.wf(),
            decreases self.outputs.view().len(),
        {
            let ghost pre = self.view();
            if let Some(output) = self.outputs.pop_front() {
                outputs.push(output);
            }
            proof {
                lemma_inv_kept(pre, self.view());
            }
        }
        outputs
    }

    /// The queue pair whose admission made the ledger: its name in the composing pool.
    pub fn owner(&self) -> (owner: QueueId)
        ensures
            owner == self.view().owner,
    {
        self.owner
    }

    /// The queue pair that holds the lease: its allocator answers for these arenas.
    pub fn lessee(&self) -> (lessee: QueueId)
        ensures
            lessee == self.view().lessee,
    {
        self.lessee
    }

    /// A word the ledger holds, if any: the first of its table of `completed` words. Reading it
    /// again raises no word.
    pub fn first_word(&self) -> (res: Option<Stamp>)
        ensures
            match res {
                Some(w) => self.view().completed.len() > 0 && w == self.view().completed[0],
                None => self.view().completed.len() == 0,
            },
    {
        if self.completed.len() > 0 {
            Some(self.completed[0])
        } else {
            None
        }
    }

    /// The arenas, in the order they were stated.
    pub fn arenas(&self) -> (arenas: &[ArenaState])
        ensures
            arenas@.len() == self.view().arenas.len(),
            forall|a: int| 0 <= a < arenas@.len() ==> (#[trigger] arenas@[a]).view() == self.view().arenas[a],
    {
        self.arenas.as_slice()
    }

    /// The values refused so far.
    pub fn refusals(&self) -> (refusals: u64)
        ensures
            refusals == self.view().refusals,
    {
        self.refusals
    }

    /// The moves in flight.
    pub fn flights(&self) -> (flights: &[Flight])
        ensures
            flights@ == self.view().flights,
    {
        self.flights.as_slice()
    }

    /// The question the owner's allocator is answering.
    pub fn question(&self) -> (question: &Question)
        ensures
            *question == self.view().question,
    {
        &self.question
    }

    /// Counts `count` refusals and queues their notice.
    fn refuse(&mut self, count: u64)
        requires
            old(self).outputs.wf(),
            count > 0,
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).view() == (ArenasView {
                refusals: if old(self).refusals as int + count as int <= u64::MAX as int {
                    (old(self).refusals + count) as u64
                } else {
                    u64::MAX
                },
                outputs: old(self).view().outputs.push(Output::spec_refused(count)),
                ..old(self).view()
            }),
    {
        self.refusals = if self.refusals <= u64::MAX - count { self.refusals + count } else { u64::MAX };
        self.outputs.push_back(Output::Refused(Refused { count }));
    }

    /// Every place the arenas hold, for an allocator instance that knows none of them.
    fn snapshot(&self) -> Vec<Page> {
        let mut pages: Vec<Page> = Vec::new();
        let mut a: usize = 0;
        while a < self.arenas.len()
            decreases self.arenas@.len() - a,
        {
            let held = self.arenas[a].held.to_vec();
            let mut k: usize = 0;
            while k < held.len()
                invariant
                    a < self.arenas@.len(),
                decreases held@.len() - k,
            {
                pages.push(page_of_exec(self.arenas[a].index, held[k]));
                k = k + 1;
            }
            a = a + 1;
        }
        pages
    }

    /// Asks `allocate(demands)` under the next number, and reports them short once numbers ran
    /// out.
    fn ask(&mut self, demands: Vec<Demand>, second: bool)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            old(self).next_id < u64::MAX ==> asked_allocate(old(self).view(), final(self).view(), demands@, second)
                && final(self).view().pending == old(self).view().pending
                && final(self).view().pending_publishes == old(self).view().pending_publishes,
            old(self).next_id == u64::MAX ==> exhausted(old(self).view(), final(self).view()),
    {
        if self.next_id == u64::MAX {
            self.shorten(demands);
            return;
        }
        let id = self.next_id;
        let held = if self.fresh { Some(self.snapshot()) } else { None };
        self.question = Question::Allocate { id, demands: copy_demands(&demands), second };
        self.next_id = id + 1;
        self.fresh = false;
        self.outputs.push_back(Output::Allocate(Allocate { id, owner: self.lessee, demands, held }));
    }

    /// Asks publish relocation `allocate(demands)` under the next number, clearing queued
    /// publishes without destructive shortages if numbers ran out.
    fn ask_publish(&mut self, demands: Vec<Demand>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            old(self).next_id < u64::MAX ==> asked_publish(old(self).view(), final(self).view(), demands@)
                && final(self).view().pending == old(self).view().pending
                && final(self).view().pending_publishes == old(self).view().pending_publishes,
            old(self).next_id == u64::MAX ==> exhausted(old(self).view(), final(self).view()),
    {
        if self.next_id == u64::MAX {
            let ghost pre = self.view();
            self.question = Question::Idle;
            while !self.pending.is_empty()
                invariant
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.view() == (ArenasView {
                        question: Question::Idle,
                        pending: self.view().pending,
                        outputs: self.view().outputs,
                        ..pre
                    }),
                    super::seq_extends(pre.outputs, self.view().outputs),
                    forall|k: int| pre.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                        Output::Shortage(_) => true,
                        _ => false,
                    },
                decreases self.pending.view().len(),
            {
                if let Some(waiting) = self.pending.pop_front() {
                    self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: waiting }));
                }
            }
            let ghost mid = self.view();
            while !self.pending_publishes.is_empty()
                invariant
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.view() == (ArenasView {
                        pending_publishes: self.view().pending_publishes,
                        ..mid
                    }),
                decreases self.pending_publishes.view().len(),
            {
                let _ = self.pending_publishes.pop_front();
            }
            proof {
                assert(self.view().pending =~= Seq::empty());
                assert(self.view().pending_publishes =~= Seq::empty());
            }
            return;
        }
        let id = self.next_id;
        let held = if self.fresh { Some(self.snapshot()) } else { None };
        self.question = Question::Publish { id, demands: copy_demands(&demands) };
        self.next_id = id + 1;
        self.fresh = false;
        self.outputs.push_back(Output::Allocate(Allocate { id, owner: self.lessee, demands, held }));
    }


    /// Reports `demands` and every waiting demand short, and closes the question: numbers ran out.
    fn shorten(&mut self, demands: Vec<Demand>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            old(self).next_id == u64::MAX ==> exhausted(old(self).view(), final(self).view()),
    {
        let ghost pre = self.view();
        self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: demands }));
        self.question = Question::Idle;
        while !self.pending.is_empty()
            invariant
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.view() == (ArenasView { question: Question::Idle, pending: self.view().pending, outputs: self.view().outputs, ..pre }),
                super::seq_extends(pre.outputs, self.view().outputs),
                forall|k: int| pre.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                    Output::Shortage(_) => true,
                    _ => false,
                },
            decreases self.pending.view().len(),
        {
            if let Some(waiting) = self.pending.pop_front() {
                self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: waiting }));
            }
        }
        let ghost mid = self.view();
        while !self.pending_publishes.is_empty()
            invariant
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.view() == (ArenasView {
                    pending_publishes: self.view().pending_publishes,
                    ..mid
                }),
            decreases self.pending_publishes.view().len(),
        {
            let _ = self.pending_publishes.pop_front();
        }
        proof {
            assert(self.view().pending =~= Seq::empty());
            assert(self.view().pending_publishes =~= Seq::empty());
        }
    }
}

/// The invariant holds of a ledger whose arenas, retirements and moves are those of one that
/// holds it, whose question is numbered below its next number, and that waits for nothing while
/// idle.
proof fn lemma_inv_kept(pre: ArenasView, post: ArenasView)
    requires
        spec_inv(pre),
        post.owner == pre.owner,
        post.arenas == pre.arenas,
        post.retirements == pre.retirements,
        post.flights == pre.flights,
        pre.next_id <= post.next_id,
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
    ensures
        spec_inv(post),
{
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(pre.retirements[i].id < pre.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(pre.flights[j].id < pre.next_id);
    };
}

/// The ledger's invariant but its question's holds of a ledger whose arenas, retirements and
/// moves are those of one that holds the invariant.
proof fn lemma_ledger_kept(pre: ArenasView, post: ArenasView)
    requires
        spec_inv(pre),
        post.owner == pre.owner,
        post.arenas == pre.arenas,
        post.retirements == pre.retirements,
        post.flights == pre.flights,
        pre.next_id <= post.next_id,
        question_below(post.question, post.next_id),
    ensures
        spec_arenas_wf(post),
        spec_ids_wf(post),
        spec_flights_wf(post),
        spec_holds_wf(post),
{
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(pre.retirements[i].id < pre.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(pre.flights[j].id < pre.next_id);
    };
}

/// A step that keeps every retirement keeps the retirements as `spec_records` states.
proof fn lemma_records_same(pre: ArenasView, post: ArenasView, input: Input)
    requires
        post.retirements == pre.retirements,
    ensures
        spec_records(pre, post, input),
{
    assert forall|i: int| 0 <= i < pre.retirements.len() implies post.retirements.contains(
        #[trigger] pre.retirements[i],
    ) by {
        assert(post.retirements[i] == pre.retirements[i]);
    };
    assert forall|k: int| 0 <= k < post.retirements.len() implies pre.retirements.contains(
        #[trigger] post.retirements[k],
    ) by {
        assert(post.retirements[k] == pre.retirements[k]);
    };
}

/// Ranges at the places of the ranges of an arena that keeps I1 keep it.
proof fn lemma_same_places(s: Seq<Held>, t: Seq<Held>, bytes: u64)
    requires
        arena_wf(s, bytes),
        t.len() == s.len(),
        forall|k: int|
            0 <= k < s.len() ==> (#[trigger] t[k]).offset == s[k].offset && t[k].bytes == s[k].bytes && t[k].align
                == s[k].align,
    ensures
        arena_wf(t, bytes),
{
    assert forall|i: int, j: int| #![trigger t[i], t[j]] 0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
        assert(held_end(s[i]) <= s[j].offset as int);
    };
    assert forall|i: int| 0 <= i < t.len() implies within(#[trigger] t[i], bytes) && t[i].bytes > 0 by {
        assert(within(s[i], bytes) && s[i].bytes > 0);
    };
}

/// The range a page names in an arena that keeps I1 is the one at its offset.
proof fn lemma_holds_at(v: ArenasView, p: Page, h: Hold, a: int, k: int)
    requires
        spec_arenas_wf(v),
        holds(v, p, h),
        at_arena(v, a, p.arena),
        0 <= k < v.arenas[a].held.len(),
        v.arenas[a].held[k].offset == p.offset,
    ensures
        v.arenas[a].held[k].bytes == p.bytes,
        v.arenas[a].held[k].hold == h,
{
    let (b, j) = choose|b: int, j: int|
        #![trigger v.arenas[b].held[j]]
        at_arena(v, b, p.arena) && 0 <= j < v.arenas[b].held.len() && v.arenas[b].held[j].offset == p.offset
            && v.arenas[b].held[j].bytes == p.bytes && v.arenas[b].held[j].hold == h;
    lemma_arena_unique(v, a, b, p.arena);
    assert(arena_wf(v.arenas[a].held, v.arenas[a].bytes));
    lemma_ordered_unique(v.arenas[a].held, j, k);
}

/// The range `x` at position `(a, k)` is the live page of `block` the arena held there before,
/// retired under `rid` by a release that names it while it does not move.
pub open spec fn retired_here(pre: ArenasView, a: int, k: int, x: Held, block: BlockId, pages: Seq<Page>, rid: u64) -> bool {
    let e = pre.arenas[a].held[k];
    &&& x.offset == e.offset
    &&& x.bytes == e.bytes
    &&& x.align == e.align
    &&& e.hold == Hold::Live(block)
    &&& x.hold == Hold::Retired { retirement: rid }
    &&& pages.contains(page_of(pre.arenas[a].index, e))
    &&& !moving_from(pre, page_of(pre.arenas[a].index, e))
}

/// The ledger partway through a release of `block`'s `pages` under the retirement `rid`.
pub open spec fn released(
    pre: ArenasView,
    cur: ArenasView,
    block: BlockId,
    pages: Seq<Page>,
    after: Seq<Stamp>,
    rid: u64,
) -> bool {
    &&& cur == (ArenasView {
        arenas: cur.arenas,
        retirements: cur.retirements,
        flights: cur.flights,
        next_id: (rid + 1) as u64,
        ..pre
    })
    &&& cur.retirements.len() == pre.retirements.len() + 1
    &&& forall|i: int| 0 <= i < pre.retirements.len() ==> #[trigger] cur.retirements[i] == pre.retirements[i]
    &&& cur.retirements.last().id == rid
    &&& cur.retirements.last().readers@ == after
    &&& cur.arenas.len() == pre.arenas.len()
    &&& forall|a: int| 0 <= a < pre.arenas.len() ==> {
        &&& (#[trigger] cur.arenas[a]).index == pre.arenas[a].index
        &&& cur.arenas[a].medium == pre.arenas[a].medium
        &&& cur.arenas[a].bytes == pre.arenas[a].bytes
        &&& cur.arenas[a].owner == pre.arenas[a].owner
        &&& cur.arenas[a].held.len() == pre.arenas[a].held.len()
    }
    &&& forall|a: int, k: int|
        #![trigger cur.arenas[a].held[k]]
        0 <= a < pre.arenas.len() && 0 <= k < pre.arenas[a].held.len() ==> cur.arenas[a].held[k]
            == pre.arenas[a].held[k] || retired_here(pre, a, k, cur.arenas[a].held[k], block, pages, rid)
    &&& cur.flights.len() == pre.flights.len()
    &&& forall|j: int| 0 <= j < pre.flights.len() ==> #[trigger] cur.flights[j] == pre.flights[j] || marked(
        pre.flights[j],
        cur.flights[j],
        block,
        pages,
        after,
    )
}

/// Marking the move from a released page keeps the release's progress.
proof fn lemma_released_mark(
    pre: ArenasView,
    cur: ArenasView,
    next: ArenasView,
    block: BlockId,
    pages: Seq<Page>,
    after: Seq<Stamp>,
    rid: u64,
    j: int,
)
    requires
        released(pre, cur, block, pages, after, rid),
        0 <= j < pre.flights.len(),
        cur.flights[j] == pre.flights[j],
        pre.flights[j].released.is_none(),
        pre.flights[j].block == block,
        pages.contains(pre.flights[j].from),
        next == (ArenasView { flights: next.flights, ..cur }),
        next.flights.len() == cur.flights.len(),
        forall|jj: int| 0 <= jj < cur.flights.len() && jj != j ==> #[trigger] next.flights[jj] == cur.flights[jj],
        next.flights[j].id == cur.flights[j].id,
        next.flights[j].block == cur.flights[j].block,
        next.flights[j].from == cur.flights[j].from,
        next.flights[j].to == cur.flights[j].to,
        next.flights[j].align == cur.flights[j].align,
        next.flights[j].owner == cur.flights[j].owner,
        next.flights[j].external == cur.flights[j].external,
        match next.flights[j].released {
            Some(rs) => rs@ == after,
            None => false,
        },
    ensures
        released(pre, next, block, pages, after, rid),
{
    assert(marked(pre.flights[j], next.flights[j], block, pages, after));
    assert forall|jj: int| 0 <= jj < pre.flights.len() implies #[trigger] next.flights[jj] == pre.flights[jj] || marked(
        pre.flights[jj],
        next.flights[jj],
        block,
        pages,
        after,
    ) by {
        if jj != j {
            assert(next.flights[jj] == cur.flights[jj]);
        }
    };
}

/// Retiring a released live page keeps the release's progress.
proof fn lemma_released_set(
    pre: ArenasView,
    cur: ArenasView,
    next: ArenasView,
    block: BlockId,
    pages: Seq<Page>,
    after: Seq<Stamp>,
    rid: u64,
    a: int,
    k: int,
)
    requires
        released(pre, cur, block, pages, after, rid),
        0 <= a < pre.arenas.len(),
        0 <= k < pre.arenas[a].held.len(),
        cur.arenas[a].held[k] == pre.arenas[a].held[k],
        pre.arenas[a].held[k].hold == Hold::Live(block),
        pages.contains(page_of(pre.arenas[a].index, pre.arenas[a].held[k])),
        !moving_from(pre, page_of(pre.arenas[a].index, pre.arenas[a].held[k])),
        next == (ArenasView { arenas: next.arenas, ..cur }),
        next.arenas.len() == cur.arenas.len(),
        forall|b: int| 0 <= b < cur.arenas.len() && b != a ==> #[trigger] next.arenas[b] == cur.arenas[b],
        next.arenas[a] == (ArenaView {
            held: cur.arenas[a].held.update(
                k,
                Held {
                    offset: pre.arenas[a].held[k].offset,
                    bytes: pre.arenas[a].held[k].bytes,
                    align: pre.arenas[a].held[k].align,
                    hold: Hold::Retired { retirement: rid },
                },
            ),
            ..cur.arenas[a]
        }),
    ensures
        released(pre, next, block, pages, after, rid),
{
    assert forall|b: int, kk: int|
        #![trigger next.arenas[b].held[kk]]
        0 <= b < pre.arenas.len() && 0 <= kk < pre.arenas[b].held.len() implies next.arenas[b].held[kk]
        == pre.arenas[b].held[kk] || retired_here(pre, b, kk, next.arenas[b].held[kk], block, pages, rid) by {
        if b != a {
            assert(next.arenas[b] == cur.arenas[b]);
            assert(cur.arenas[b].held[kk] == pre.arenas[b].held[kk] || retired_here(pre, b, kk, cur.arenas[b].held[kk], block, pages, rid));
        } else if kk != k {
            assert(next.arenas[b].held[kk] == cur.arenas[b].held[kk]);
            assert(cur.arenas[b].held[kk] == pre.arenas[b].held[kk] || retired_here(pre, b, kk, cur.arenas[b].held[kk], block, pages, rid));
        }
    };
    assert forall|b: int| 0 <= b < pre.arenas.len() implies {
        &&& (#[trigger] next.arenas[b]).index == pre.arenas[b].index
        &&& next.arenas[b].medium == pre.arenas[b].medium
        &&& next.arenas[b].bytes == pre.arenas[b].bytes
        &&& next.arenas[b].owner == pre.arenas[b].owner
        &&& next.arenas[b].held.len() == pre.arenas[b].held.len()
    } by {
        if b != a {
            assert(next.arenas[b] == cur.arenas[b]);
        }
    };
}

/// `post` holds the arenas, retirements and moves `done` holds.
pub open spec fn same_ledger(done: ArenasView, post: ArenasView) -> bool {
    &&& post.arenas == done.arenas
    &&& post.retirements == done.retirements
    &&& post.flights == done.flights
}

/// I1 after a release: every range is at a place the arena held.
proof fn lemma_release_wf(
    pre: ArenasView,
    done: ArenasView,
    post: ArenasView,
    block: BlockId,
    pages: Seq<Page>,
    after: Seq<Stamp>,
    rid: u64,
)
    requires
        spec_arenas_wf(pre),
        released(pre, done, block, pages, after, rid),
        same_ledger(done, post),
        post.owner == pre.owner,
    ensures
        spec_arenas_wf(post),
{
    assert forall|a: int| 0 <= a < post.arenas.len() implies {
        &&& arena_wf((#[trigger] post.arenas[a]).held, post.arenas[a].bytes)
        &&& post.arenas[a].owner == post.owner
    } by {
        assert(arena_wf(pre.arenas[a].held, pre.arenas[a].bytes));
        assert forall|k: int| 0 <= k < pre.arenas[a].held.len() implies (#[trigger] post.arenas[a].held[k]).offset
            == pre.arenas[a].held[k].offset && post.arenas[a].held[k].bytes == pre.arenas[a].held[k].bytes
            && post.arenas[a].held[k].align == pre.arenas[a].held[k].align by {
            assert(post.arenas[a].held[k] == pre.arenas[a].held[k] || retired_here(pre, a, k, post.arenas[a].held[k], block, pages, rid));
        };
        lemma_same_places(pre.arenas[a].held, post.arenas[a].held, pre.arenas[a].bytes);
    };
    assert forall|a: int, b: int|
        #![trigger post.arenas[a], post.arenas[b]]
        0 <= a < post.arenas.len() && 0 <= b < post.arenas.len() && a != b implies post.arenas[a].index
        != post.arenas[b].index by {
        assert(pre.arenas[a].index != pre.arenas[b].index);
    };
}

/// What a release does to each range: kept, or a released live page retired at its place.
proof fn lemma_release_kept(
    pre: ArenasView,
    done: ArenasView,
    post: ArenasView,
    block: BlockId,
    pages: Vec<Page>,
    after: Vec<Stamp>,
    rid: u64,
)
    requires
        released(pre, done, block, pages@, after@, rid),
        same_ledger(done, post),
    ensures
        spec_kept(pre, post, Input::Release { block, pages, after }),
        spec_fresh(pre, post, Input::Release { block, pages, after }),
{
    let input = Input::Release { block, pages, after };
    let last = pre.retirements.len() as int;
    assert(post.retirements[last].id == rid && post.retirements[last].readers@ == after@);
    assert(retired_with(post, rid, after@));
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        let e = pre.arenas[a].held[i];
        let x = post.arenas[a].held[i];
        if x == e {
            assert(post.arenas[a].held.contains(e));
        } else {
            assert(retired_here(pre, a, i, x, block, pages@, rid));
            assert(turn(pre, post, input, page_of(pre.arenas[a].index, e), e.hold, x.hold));
        }
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        assert(post.arenas[a].held[k] == pre.arenas[a].held[k] || retired_here(pre, a, k, post.arenas[a].held[k], block, pages@, rid));
        assert(pre.arenas[a].held[k].offset == post.arenas[a].held[k].offset);
    };
}

/// A release's retirement is numbered apart from every other number.
proof fn lemma_release_ids(
    pre: ArenasView,
    done: ArenasView,
    post: ArenasView,
    block: BlockId,
    pages: Vec<Page>,
    after: Vec<Stamp>,
    rid: u64,
)
    requires
        spec_ids_wf(pre),
        released(pre, done, block, pages@, after@, rid),
        same_ledger(done, post),
        rid == pre.next_id,
        post.next_id == (rid + 1) as u64,
        rid < u64::MAX,
        post.question == pre.question,
    ensures
        spec_ids_wf(post),
        spec_records(pre, post, Input::Release { block, pages, after }),
{
    let last = pre.retirements.len() as int;
    assert(post.retirements[last].id == rid);
    assert forall|i: int| 0 <= i < pre.retirements.len() implies post.retirements.contains(
        #[trigger] pre.retirements[i],
    ) by {
        assert(post.retirements[i] == pre.retirements[i]);
    };
    assert forall|k: int| 0 <= k < post.retirements.len() implies {
        ||| pre.retirements.contains(#[trigger] post.retirements[k])
        ||| post.retirements[k].id >= pre.next_id
    } by {
        if k < last {
            assert(post.retirements[k] == pre.retirements[k]);
        }
    };
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        if i < last {
            assert(post.retirements[i] == pre.retirements[i]);
        }
    };
    assert forall|i: int, k: int|
        #![trigger post.retirements[i], post.retirements[k]]
        0 <= i < post.retirements.len() && 0 <= k < post.retirements.len() && i != k implies post.retirements[i].id
        != post.retirements[k].id by {
        if i < last && k < last {
            assert(post.retirements[i] == pre.retirements[i] && post.retirements[k] == pre.retirements[k]);
        } else if i < last {
            assert(post.retirements[i] == pre.retirements[i]);
        } else if k < last {
            assert(post.retirements[k] == pre.retirements[k]);
        }
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(post.flights[j] == pre.flights[j] || marked(pre.flights[j], post.flights[j], block, pages@, after@));
        assert(pre.flights[j].id < pre.next_id);
    };
    assert forall|j: int, k: int|
        #![trigger post.flights[j], post.flights[k]]
        0 <= j < post.flights.len() && 0 <= k < post.flights.len() && j != k implies post.flights[j].id
        != post.flights[k].id && post.flights[j].from != post.flights[k].from by {
        assert(post.flights[j] == pre.flights[j] || marked(pre.flights[j], post.flights[j], block, pages@, after@));
        assert(post.flights[k] == pre.flights[k] || marked(pre.flights[k], post.flights[k], block, pages@, after@));
        assert(pre.flights[j].id != pre.flights[k].id && pre.flights[j].from != pre.flights[k].from);
    };
    assert forall|i: int, j: int|
        #![trigger post.retirements[i], post.flights[j]]
        0 <= i < post.retirements.len() && 0 <= j < post.flights.len() implies post.retirements[i].id
        != post.flights[j].id by {
        assert(post.flights[j] == pre.flights[j] || marked(pre.flights[j], post.flights[j], block, pages@, after@));
        assert(pre.flights[j].id < pre.next_id);
        if i < last {
            assert(post.retirements[i] == pre.retirements[i]);
            assert(pre.retirements[i].id != pre.flights[j].id);
        }
    };
}

/// After a release, a move's source and destination are held for it, a retired range waits for a
/// retirement, and a moving range for its move.
proof fn lemma_release_moves(
    pre: ArenasView,
    done: ArenasView,
    post: ArenasView,
    block: BlockId,
    pages: Seq<Page>,
    after: Seq<Stamp>,
    rid: u64,
)
    requires
        spec_flights_wf(pre),
        spec_holds_wf(pre),
        released(pre, done, block, pages, after, rid),
        same_ledger(done, post),
    ensures
        spec_flights_wf(post),
        spec_holds_wf(post),
{
    let last = pre.retirements.len() as int;
    assert forall|j: int| 0 <= j < post.flights.len() implies {
        &&& (!post.flights[j].external ==> holds(post, (#[trigger] post.flights[j]).from, Hold::Live(post.flights[j].block)))
        &&& (post.flights[j].external ==> external_arena(post, post.flights[j].from.arena))
        &&& match post.flights[j].to {
            Location::Page(q) => holds(post, q, Hold::Moving { move_id: post.flights[j].id }),
            Location::Tier(_) => !post.flights[j].external,
        }
    } by {
        let fl = pre.flights[j];
        assert(post.flights[j] == fl || marked(fl, post.flights[j], block, pages, after));
        assert(post.flights[j].from == fl.from && post.flights[j].block == fl.block && post.flights[j].to == fl.to
            && post.flights[j].id == fl.id && post.flights[j].external == fl.external);
        if !fl.external {
            assert(holds(pre, fl.from, Hold::Live(fl.block)));
            let (a, k) = choose|a: int, k: int|
                #![trigger pre.arenas[a].held[k]]
                at_arena(pre, a, fl.from.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset
                    == fl.from.offset && pre.arenas[a].held[k].bytes == fl.from.bytes && pre.arenas[a].held[k].hold
                    == Hold::Live(fl.block);
            assert(page_of(pre.arenas[a].index, pre.arenas[a].held[k]) == fl.from);
            assert(moving_from(pre, fl.from));
            assert(post.arenas[a].held[k] == pre.arenas[a].held[k] || retired_here(pre, a, k, post.arenas[a].held[k], block, pages, rid));
            assert(post.arenas[a].held[k] == pre.arenas[a].held[k]);
            assert(at_arena(post, a, fl.from.arena));
        } else {
            assert(external_arena(pre, fl.from.arena));
            assert forall|a: int| 0 <= a < post.arenas.len() implies (#[trigger] post.arenas[a]).index != fl.from.arena by {
                assert(pre.arenas[a].index == post.arenas[a].index);
            };
        }
        match fl.to {
            Location::Page(q) => {
                assert(holds(pre, q, Hold::Moving { move_id: fl.id }));
                let (b, m) = choose|b: int, m: int|
                    #![trigger pre.arenas[b].held[m]]
                    at_arena(pre, b, q.arena) && 0 <= m < pre.arenas[b].held.len() && pre.arenas[b].held[m].offset
                        == q.offset && pre.arenas[b].held[m].bytes == q.bytes && pre.arenas[b].held[m].hold
                        == Hold::Moving { move_id: fl.id };
                assert(post.arenas[b].held[m] == pre.arenas[b].held[m] || retired_here(pre, b, m, post.arenas[b].held[m], block, pages, rid));
                assert(post.arenas[b].held[m] == pre.arenas[b].held[m]);
                assert(at_arena(post, b, q.arena));
            },
            Location::Tier(_) => {},
        }
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies match post.arenas[a].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < post.retirements.len() && (#[trigger] post.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|j: int|
            0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = post.arenas[a].held[k];
        if x == pre.arenas[a].held[k] {
            match x.hold {
                Hold::Retired { retirement } => {
                    let i = choose|i: int| 0 <= i < pre.retirements.len() && (#[trigger] pre.retirements[i]).id == retirement;
                    assert(post.retirements[i] == pre.retirements[i]);
                },
                Hold::Moving { move_id } => {
                    let j = choose|j: int|
                        0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == move_id && pre.flights[j].to
                            == Location::Page(page_of(pre.arenas[a].index, pre.arenas[a].held[k]));
                    assert(post.flights[j] == pre.flights[j] || marked(pre.flights[j], post.flights[j], block, pages, after));
                    assert(post.flights[j].id == pre.flights[j].id && post.flights[j].to == pre.flights[j].to);
                },
                Hold::Live(_) => {},
            }
        } else {
            assert(retired_here(pre, a, k, x, block, pages, rid));
            assert(post.retirements[last].id == rid);
        }
    };
}

/// A release that ran to its end is a step of the ledger, and keeps its invariant.
proof fn lemma_release_done(
    pre: ArenasView,
    done: ArenasView,
    post: ArenasView,
    block: BlockId,
    pages: Vec<Page>,
    after: Vec<Stamp>,
    rid: u64,
)
    requires
        spec_inv(pre),
        released(pre, done, block, pages@, after@, rid),
        rid == pre.next_id,
        rid < u64::MAX,
        post == (ArenasView { refusals: post.refusals, outputs: post.outputs, ..done }),
        done.refusals <= post.refusals,
        super::seq_extends(done.outputs, post.outputs),
        forall|k: int| done.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
            Output::Fixed(f) => f.spec_owner() == done.lessee && forall|j: int|
                0 <= j < f.spec_pages().len() ==> stated_fixity(done, #[trigger] f.spec_pages()[j], f.spec_fixed()),
            Output::Refused(r) => r.spec_count() > 0,
            _ => false,
        },
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Release { block, pages, after }),
{
    let input = Input::Release { block, pages, after };
    lemma_release_wf(pre, done, post, block, pages@, after@, rid);
    lemma_release_kept(pre, done, post, block, pages, after, rid);
    lemma_release_ids(pre, done, post, block, pages, after, rid);
    lemma_release_moves(pre, done, post, block, pages@, after@, rid);
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
        pre,
        post,
        input,
        #[trigger] post.outputs[k],
    ) by {
        match post.outputs[k] {
            Output::Fixed(f) => {
                assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                    post,
                    #[trigger] f.spec_pages()[j],
                    f.spec_fixed(),
                ) by {
                    lemma_stated_same(done, post, f.spec_pages()[j], f.spec_fixed());
                };
            },
            Output::Refused(r) => {},
            _ => {},
        }
    };
}

/// The arena at position `b` of `cur` is the one of `pre` without its ranges retired under `due`.
pub open spec fn compacted_arena(pre: ArenasView, cur: ArenasView, b: int, due: Seq<u64>) -> bool {
    &&& cur.arenas[b].index == pre.arenas[b].index
    &&& cur.arenas[b].medium == pre.arenas[b].medium
    &&& cur.arenas[b].bytes == pre.arenas[b].bytes
    &&& cur.arenas[b].owner == pre.arenas[b].owner
    &&& arena_wf(cur.arenas[b].held, cur.arenas[b].bytes)
    &&& forall|x: Held| #[trigger] cur.arenas[b].held.contains(x) <==> (pre.arenas[b].held.contains(x) && !is_due(x.hold, due))
    &&& forall|x: Held|
        #![trigger pre.arenas[b].held.contains(x)]
        pre.arenas[b].held.contains(x) && is_due(x.hold, due) ==> free_in(cur.arenas[b].held, x.offset as int, x.bytes as int)
}

/// `due` numbers exactly the retirements of `pre` whose readers `s0`'s completed words reach, and
/// `s0` is `pre` with the group's completed word raised.
pub open spec fn advanced_due(
    pre: ArenasView,
    s0: ArenasView,
    due: Seq<u64>,
    client: ClientId,
    group: GroupId,
    completed: u64,
) -> bool {
    &&& s0 == (ArenasView { completed: s0.completed, ..pre })
    &&& raised(pre.completed, s0.completed, client, group, completed)
    &&& forall|r: u64| #[trigger] due.contains(r) <==> exists|k: int|
        0 <= k < pre.retirements.len() && (#[trigger] pre.retirements[k]).id == r && all_reached(
            pre.retirements[k].readers@,
            s0.completed,
        )
}

/// Every arena of `s1` is `pre`'s without its ranges retired under `due`.
pub open spec fn advanced_arenas(pre: ArenasView, s1: ArenasView, due: Seq<u64>) -> bool {
    &&& s1.arenas.len() == pre.arenas.len()
    &&& forall|b: int| 0 <= b < pre.arenas.len() ==> compacted_arena(pre, s1, b, due)
}

/// The retirements of `s1` are `pre`'s but those numbered in `due`, under distinct numbers.
pub open spec fn advanced_records(pre: ArenasView, s1: ArenasView, due: Seq<u64>) -> bool {
    &&& forall|x: Retirement| #[trigger] s1.retirements.contains(x) <==> (pre.retirements.contains(x) && !due.contains(x.id))
    &&& forall|m: int, n: int|
        #![trigger s1.retirements[m], s1.retirements[n]]
        0 <= m < s1.retirements.len() && 0 <= n < s1.retirements.len() && m != n ==> s1.retirements[m].id
            != s1.retirements[n].id
}

/// The page is the page of a range of `pre` retired under `due`.
pub open spec fn taken(pre: ArenasView, due: Seq<u64>, p: Page) -> bool {
    exists|b: int, x: Held|
        #![trigger pre.arenas[b].held.contains(x)]
        0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x) && is_due(x.hold, due) && p == page_of(
            pre.arenas[b].index,
            x,
        )
}

/// The outputs of `s1` after `pre`'s are `Deallocate`s of the pages of ranges retired under `due`:
/// any foreign-mover notifications (`mover == Some(m)`) first, followed by the lessee's
/// `Deallocate` (`mover == None`) naming every freed page.
pub open spec fn advanced_outputs(pre: ArenasView, s1: ArenasView, due: Seq<u64>) -> bool {
    &&& super::seq_extends(pre.outputs, s1.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
        Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> taken(pre, due, #[trigger] d.spec_pages()[j]),
        _ => false,
    }
    &&& forall|b: int, x: Held|
        0 <= b < pre.arenas.len() && #[trigger] pre.arenas[b].held.contains(x) && is_due(x.hold, due) ==> deallocated(
            pre,
            s1,
            page_of(pre.arenas[b].index, x),
        )
    &&& forall|b: int, x: Held, ri: int|
        #![trigger pre.arenas[b].held.contains(x), pre.retirements[ri]]
        0 <= b < pre.arenas.len()
            && pre.arenas[b].held.contains(x)
            && is_due(x.hold, due)
            && 0 <= ri < pre.retirements.len()
            && x.hold == (Hold::Retired { retirement: pre.retirements[ri].id })
            && pre.retirements[ri].mover is Some
            && pre.retirements[ri].mover.unwrap() != pre.lessee
            ==> mover_notified_before_reuse(
                pre,
                s1,
                page_of(pre.arenas[b].index, x),
                pre.retirements[ri].mover.unwrap(),
            )
}

/// The ledger `s1` after an `Advance` raised `pre`'s completed words (into `s0`) and returned the
/// ranges of the retirements `due`, those whose readers it reached.
pub open spec fn advanced(
    pre: ArenasView,
    s0: ArenasView,
    s1: ArenasView,
    due: Seq<u64>,
    client: ClientId,
    group: GroupId,
    completed: u64,
) -> bool {
    &&& advanced_due(pre, s0, due, client, group, completed)
    &&& s1 == (ArenasView { arenas: s1.arenas, retirements: s1.retirements, outputs: s1.outputs, ..s0 })
    &&& advanced_arenas(pre, s1, due)
    &&& advanced_records(pre, s1, due)
    &&& advanced_outputs(pre, s1, due)
}

/// The ledger after an `Advance` took the due ranges out of its arenas (`sc`), dropped the due
/// retirements (`sr`), queued foreign-mover `Deallocate`s (`sm`), and queued the lessee's
/// `Deallocate` of all pages it took out, if any (`s1`).
proof fn lemma_advance_freed(
    pre: ArenasView,
    s0: ArenasView,
    sc: ArenasView,
    sr: ArenasView,
    sm: ArenasView,
    s1: ArenasView,
    due: Seq<u64>,
    pages: Seq<Page>,
    client: ClientId,
    group: GroupId,
    completed: u64,
)
    requires
        advanced_due(pre, s0, due, client, group, completed),
        sc == (ArenasView { arenas: sc.arenas, ..s0 }),
        advanced_arenas(s0, sc, due),
        forall|p: Page| #[trigger] pages.contains(p) ==> exists|b: int, x: Held|
            0 <= b < s0.arenas.len() && s0.arenas[b].held.contains(x) && is_due(x.hold, due) && p == page_of(
                s0.arenas[b].index,
                x,
            ),
        forall|b: int, x: Held|
            0 <= b < s0.arenas.len() && s0.arenas[b].held.contains(x) && is_due(x.hold, due) ==> #[trigger] pages.contains(
                page_of(s0.arenas[b].index, x),
            ),
        sr == (ArenasView { retirements: sr.retirements, ..sc }),
        advanced_records(sc, sr, due),
        sm == (ArenasView { outputs: sm.outputs, ..sr }),
        super::seq_extends(sr.outputs, sm.outputs),
        forall|k: int| sr.outputs.len() <= k < sm.outputs.len() ==> match #[trigger] sm.outputs[k] {
            Output::Deallocate(d) => d.spec_mover() is Some
                && forall|j: int| 0 <= j < d.spec_pages().len() ==> taken(pre, due, #[trigger] d.spec_pages()[j]),
            _ => false,
        },
        forall|b: int, x: Held, ri: int|
            #![trigger pre.arenas[b].held.contains(x), pre.retirements[ri]]
            0 <= b < pre.arenas.len()
                && pre.arenas[b].held.contains(x)
                && is_due(x.hold, due)
                && 0 <= ri < pre.retirements.len()
                && x.hold == (Hold::Retired { retirement: pre.retirements[ri].id })
                && pre.retirements[ri].mover is Some
                && pre.retirements[ri].mover.unwrap() != pre.lessee
                ==> exists|k: int|
                    sr.outputs.len() <= k < sm.outputs.len()
                        && match #[trigger] sm.outputs[k] {
                            Output::Deallocate(d) =>
                                d.spec_mover() == pre.retirements[ri].mover
                                    && d.spec_pages().contains(page_of(pre.arenas[b].index, x)),
                            _ => false,
                        },
        s1 == (ArenasView { outputs: s1.outputs, ..sm }),
        pages.len() == 0 ==> s1.outputs == sm.outputs,
        pages.len() > 0 ==> s1.outputs == sm.outputs.push(s1.outputs.last()) && match s1.outputs.last() {
            Output::Deallocate(d) => d.spec_pages() == pages && d.spec_mover() is None,
            _ => false,
        },
    ensures
        advanced(pre, s0, s1, due, client, group, completed),
{
    assert(s0.arenas == pre.arenas);
    assert(sc.retirements == pre.retirements);
    assert(sr.outputs == pre.outputs);
    assert(super::seq_extends(pre.outputs, s1.outputs));
    assert forall|b: int| 0 <= b < pre.arenas.len() implies compacted_arena(pre, s1, b, due) by {
        assert(compacted_arena(s0, sc, b, due));
        assert(s0.arenas[b] == pre.arenas[b]);
        assert(s1.arenas[b] == sc.arenas[b]);
    };
    assert forall|k: int| pre.outputs.len() <= k < s1.outputs.len() implies match #[trigger] s1.outputs[k] {
        Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> taken(pre, due, #[trigger] d.spec_pages()[j]),
        _ => false,
    } by {
        if k < sm.outputs.len() {
            assert(s1.outputs[k] == sm.outputs[k]);
        } else {
            assert(pages.len() > 0);
            assert(k == sm.outputs.len());
            assert(s1.outputs[k] == s1.outputs.last());
            match s1.outputs[k] {
                Output::Deallocate(d) => {
                    assert(d.spec_pages() == pages);
                    assert forall|j: int| 0 <= j < d.spec_pages().len() implies taken(pre, due, #[trigger] d.spec_pages()[j]) by {
                        let p = pages[j];
                        assert(pages.contains(p));
                        let (b, x) = choose|b: int, x: Held|
                            0 <= b < s0.arenas.len() && s0.arenas[b].held.contains(x) && is_due(x.hold, due) && p == page_of(
                                s0.arenas[b].index,
                                x,
                            );
                        assert(pre.arenas[b].held.contains(x));
                        assert(d.spec_pages()[j] == page_of(pre.arenas[b].index, x));
                    };
                },
                _ => {},
            }
        }
    };
    assert forall|b: int, x: Held|
        0 <= b < pre.arenas.len() && #[trigger] pre.arenas[b].held.contains(x) && is_due(x.hold, due) implies deallocated(
        pre,
        s1,
        page_of(pre.arenas[b].index, x),
    ) by {
        assert(s0.arenas[b].held.contains(x));
        assert(pages.contains(page_of(s0.arenas[b].index, x)));
        let k = sm.outputs.len() as int;
        assert(s1.outputs[k] == s1.outputs.last());
    };
    assert forall|b: int, x: Held, ri: int|
        #![trigger pre.arenas[b].held.contains(x), pre.retirements[ri]]
        0 <= b < pre.arenas.len()
            && pre.arenas[b].held.contains(x)
            && is_due(x.hold, due)
            && 0 <= ri < pre.retirements.len()
            && x.hold == (Hold::Retired { retirement: pre.retirements[ri].id })
            && pre.retirements[ri].mover is Some
            && pre.retirements[ri].mover.unwrap() != pre.lessee
        implies mover_notified_before_reuse(
            pre,
            s1,
            page_of(pre.arenas[b].index, x),
            pre.retirements[ri].mover.unwrap(),
        )
    by {
        let k = choose|k: int|
            sr.outputs.len() <= k < sm.outputs.len()
                && match #[trigger] sm.outputs[k] {
                    Output::Deallocate(d) =>
                        d.spec_mover() == pre.retirements[ri].mover
                            && d.spec_pages().contains(page_of(pre.arenas[b].index, x)),
                    _ => false,
                };
        assert(s1.outputs[k] == sm.outputs[k]);
        assert forall|l: int| pre.outputs.len() <= l < k implies match #[trigger] s1.outputs[l] {
            Output::Deallocate(dl) => dl.spec_mover() is Some,
            _ => false,
        } by {
            assert(s1.outputs[l] == sm.outputs[l]);
        };
    };
}

/// Bytes of a range of an arena that keeps I1 are not free in it.
proof fn lemma_held_not_free(s: Seq<Held>, x: Held)
    requires
        ordered(s),
        s.contains(x),
    ensures
        !free_in(s, x.offset as int, x.bytes as int),
{
    let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
    assert(s[i].bytes > 0);
    assert(!apart(s[i], x.offset as int, x.bytes as int));
}

/// I1 after an `Advance`: its arenas keep a subset of their ranges.
proof fn lemma_advance_wf(pre: ArenasView, s1: ArenasView, post: ArenasView, due: Seq<u64>)
    requires
        spec_arenas_wf(pre),
        advanced_arenas(pre, s1, due),
        post.arenas == s1.arenas,
        post.owner == pre.owner,
    ensures
        spec_arenas_wf(post),
{
    assert forall|a: int| 0 <= a < post.arenas.len() implies {
        &&& arena_wf((#[trigger] post.arenas[a]).held, post.arenas[a].bytes)
        &&& post.arenas[a].owner == post.owner
    } by {
        assert(compacted_arena(pre, s1, a, due));
        assert(post.arenas[a] == s1.arenas[a]);
    };
    assert forall|a: int, b: int|
        #![trigger post.arenas[a], post.arenas[b]]
        0 <= a < post.arenas.len() && 0 <= b < post.arenas.len() && a != b implies post.arenas[a].index
        != post.arenas[b].index by {
        assert(compacted_arena(pre, s1, a, due) && compacted_arena(pre, s1, b, due));
        assert(post.arenas[a] == s1.arenas[a] && post.arenas[b] == s1.arenas[b]);
        assert(pre.arenas[a].index != pre.arenas[b].index);
    };
}

/// What an `Advance` does to each range: kept, or retired under a due retirement and returned
/// (I2), and every due one is returned.
proof fn lemma_advance_kept(
    pre: ArenasView,
    s0: ArenasView,
    s1: ArenasView,
    post: ArenasView,
    client: ClientId,
    group: GroupId,
    completed: u64,
    due: Seq<u64>,
)
    requires
        advanced_due(pre, s0, due, client, group, completed),
        advanced_arenas(pre, s1, due),
        advanced_outputs(pre, s1, due),
        post.arenas == s1.arenas,
        post.completed == s0.completed,
        super::seq_extends(s1.outputs, post.outputs),
    ensures
        spec_kept(pre, post, Input::Advance { client, group, completed }),
        spec_fresh(pre, post, Input::Advance { client, group, completed }),
        spec_frees(pre, post, Input::Advance { client, group, completed }),
{
    let input = Input::Advance { client, group, completed };
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        let e = pre.arenas[a].held[i];
        assert(compacted_arena(pre, s1, a, due));
        assert(pre.arenas[a].held.contains(e));
        if is_due(e.hold, due) {
            let r = match e.hold {
                Hold::Retired { retirement } => retirement,
                _ => 0,
            };
            assert(due.contains(r));
            assert(readers_ended(pre, r, post.completed));
            assert(deallocated(pre, s1, page_of(pre.arenas[a].index, e)));
            let k = choose|k: int|
                pre.outputs.len() <= k < s1.outputs.len() && match #[trigger] s1.outputs[k] {
                    Output::Deallocate(d) => d.spec_pages().contains(page_of(pre.arenas[a].index, e)),
                    _ => false,
                };
            assert(post.outputs[k] == s1.outputs[k]);
        } else {
            assert(post.arenas[a].held.contains(e));
        }
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        assert(compacted_arena(pre, s1, a, due));
        assert(post.arenas[a].held.contains(post.arenas[a].held[k]));
        let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == post.arenas[a].held[k];
        assert(pre.arenas[a].held[i].offset == post.arenas[a].held[k].offset);
    };
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies match pre.arenas[a].held[i].hold {
        Hold::Retired { retirement } => readers_ended(pre, retirement, post.completed) ==> free_in(
            post.arenas[a].held,
            pre.arenas[a].held[i].offset as int,
            pre.arenas[a].held[i].bytes as int,
        ),
        _ => true,
    } by {
        let e = pre.arenas[a].held[i];
        assert(compacted_arena(pre, s1, a, due));
        assert(pre.arenas[a].held.contains(e));
        match e.hold {
            Hold::Retired { retirement } => {
                if readers_ended(pre, retirement, post.completed) {
                    let k = choose|k: int|
                        0 <= k < pre.retirements.len() && (#[trigger] pre.retirements[k]).id == retirement && all_reached(
                            pre.retirements[k].readers@,
                            post.completed,
                        );
                    assert(due.contains(retirement));
                }
            },
            _ => {},
        }
    };
    assert forall|a: int, i: int, ri: int|
        #![trigger pre.arenas[a].held[i], pre.retirements[ri]]
        0 <= a < pre.arenas.len()
            && 0 <= i < pre.arenas[a].held.len()
            && 0 <= ri < pre.retirements.len()
            && pre.arenas[a].held[i].hold == (Hold::Retired { retirement: pre.retirements[ri].id })
            && all_reached(pre.retirements[ri].readers@, post.completed)
            && pre.retirements[ri].mover is Some
            && pre.retirements[ri].mover.unwrap() != pre.lessee
        implies mover_notified_before_reuse(
            pre,
            post,
            page_of(pre.arenas[a].index, pre.arenas[a].held[i]),
            pre.retirements[ri].mover.unwrap(),
        )
    by {
        let e = pre.arenas[a].held[i];
        let r = pre.retirements[ri].id;
        assert(pre.arenas[a].held.contains(e));
        assert(all_reached(pre.retirements[ri].readers@, s0.completed));
        assert(due.contains(r));
        assert(is_due(e.hold, due));
        assert(mover_notified_before_reuse(
            pre,
            s1,
            page_of(pre.arenas[a].index, e),
            pre.retirements[ri].mover.unwrap(),
        ));
        let k = choose|k: int|
            pre.outputs.len() <= k < s1.outputs.len()
                && match #[trigger] s1.outputs[k] {
                    Output::Deallocate(d) =>
                        d.spec_mover() == pre.retirements[ri].mover
                            && d.spec_pages().contains(page_of(pre.arenas[a].index, e)),
                    _ => false,
                }
                && forall|l: int|
                    pre.outputs.len() <= l < k ==> match #[trigger] s1.outputs[l] {
                        Output::Deallocate(dl) => dl.spec_mover() is Some,
                        _ => false,
                    };
        assert(post.outputs[k] == s1.outputs[k]);
        assert forall|l: int| pre.outputs.len() <= l < k implies match #[trigger] post.outputs[l] {
            Output::Deallocate(dl) => dl.spec_mover() is Some,
            _ => false,
        } by {
            assert(post.outputs[l] == s1.outputs[l]);
        };
    };
}

/// An `Advance` drops only retirements whose readers it reached, and keeps the numbers apart.
proof fn lemma_advance_records(
    pre: ArenasView,
    s0: ArenasView,
    s1: ArenasView,
    post: ArenasView,
    client: ClientId,
    group: GroupId,
    completed: u64,
    due: Seq<u64>,
)
    requires
        spec_ids_wf(pre),
        advanced_due(pre, s0, due, client, group, completed),
        advanced_records(pre, s1, due),
        post.retirements == s1.retirements,
        post.flights == pre.flights,
        post.completed == s0.completed,
        pre.next_id <= post.next_id,
        question_below(post.question, post.next_id),
    ensures
        spec_ids_wf(post),
        spec_records(pre, post, Input::Advance { client, group, completed }),
{
    assert forall|i: int| 0 <= i < pre.retirements.len() implies {
        ||| post.retirements.contains(#[trigger] pre.retirements[i])
        ||| all_reached(pre.retirements[i].readers@, post.completed)
    } by {
        assert(pre.retirements.contains(pre.retirements[i]));
        if due.contains(pre.retirements[i].id) {
            let k = choose|k: int|
                0 <= k < pre.retirements.len() && (#[trigger] pre.retirements[k]).id == pre.retirements[i].id
                    && all_reached(pre.retirements[k].readers@, s0.completed);
            if k != i {
                assert(pre.retirements[k].id != pre.retirements[i].id);
            }
        }
    };
    assert forall|k: int| 0 <= k < post.retirements.len() implies pre.retirements.contains(
        #[trigger] post.retirements[k],
    ) by {
        assert(post.retirements.contains(post.retirements[k]));
    };
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(post.retirements.contains(post.retirements[i]));
        let k = choose|k: int| 0 <= k < pre.retirements.len() && pre.retirements[k] == post.retirements[i];
        assert(pre.retirements[k].id < pre.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(pre.flights[j].id < pre.next_id);
    };
    assert forall|i: int, j: int|
        #![trigger post.retirements[i], post.flights[j]]
        0 <= i < post.retirements.len() && 0 <= j < post.flights.len() implies post.retirements[i].id
        != post.flights[j].id by {
        assert(post.retirements.contains(post.retirements[i]));
        let k = choose|k: int| 0 <= k < pre.retirements.len() && pre.retirements[k] == post.retirements[i];
        assert(pre.retirements[k].id != pre.flights[j].id);
    };
}

/// After an `Advance`, a move's source and destination are still held for it, a retired range
/// still waits for its retirement, and a moving range for its move.
proof fn lemma_advance_moves(pre: ArenasView, s1: ArenasView, post: ArenasView, due: Seq<u64>)
    requires
        spec_flights_wf(pre),
        spec_holds_wf(pre),
        advanced_arenas(pre, s1, due),
        advanced_records(pre, s1, due),
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        post.flights == pre.flights,
    ensures
        spec_flights_wf(post),
        spec_holds_wf(post),
{
    assert forall|j: int| 0 <= j < post.flights.len() implies {
        &&& (!post.flights[j].external ==> holds(post, (#[trigger] post.flights[j]).from, Hold::Live(post.flights[j].block)))
        &&& (post.flights[j].external ==> external_arena(post, post.flights[j].from.arena))
        &&& match post.flights[j].to {
            Location::Page(q) => holds(post, q, Hold::Moving { move_id: post.flights[j].id }),
            Location::Tier(_) => !post.flights[j].external,
        }
    } by {
        let fl = pre.flights[j];
        if !fl.external {
            assert(holds(pre, fl.from, Hold::Live(fl.block)));
            let (a, k) = choose|a: int, k: int|
                #![trigger pre.arenas[a].held[k]]
                at_arena(pre, a, fl.from.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset
                    == fl.from.offset && pre.arenas[a].held[k].bytes == fl.from.bytes && pre.arenas[a].held[k].hold
                    == Hold::Live(fl.block);
            assert(compacted_arena(pre, s1, a, due));
            assert(pre.arenas[a].held.contains(pre.arenas[a].held[k]));
            assert(post.arenas[a].held.contains(pre.arenas[a].held[k]));
            let m = choose|m: int| 0 <= m < post.arenas[a].held.len() && post.arenas[a].held[m] == pre.arenas[a].held[k];
            assert(at_arena(post, a, fl.from.arena));
            assert(post.arenas[a].held[m].offset == fl.from.offset);
        } else {
            assert(external_arena(pre, fl.from.arena));
            assert forall|a: int| 0 <= a < post.arenas.len() implies (#[trigger] post.arenas[a]).index != fl.from.arena by {
                assert(compacted_arena(pre, s1, a, due));
                assert(pre.arenas[a].index == post.arenas[a].index);
            };
        }
        match fl.to {
            Location::Page(q) => {
                assert(holds(pre, q, Hold::Moving { move_id: fl.id }));
                let (b, n) = choose|b: int, n: int|
                    #![trigger pre.arenas[b].held[n]]
                    at_arena(pre, b, q.arena) && 0 <= n < pre.arenas[b].held.len() && pre.arenas[b].held[n].offset
                        == q.offset && pre.arenas[b].held[n].bytes == q.bytes && pre.arenas[b].held[n].hold
                        == Hold::Moving { move_id: fl.id };
                assert(compacted_arena(pre, s1, b, due));
                assert(pre.arenas[b].held.contains(pre.arenas[b].held[n]));
                assert(post.arenas[b].held.contains(pre.arenas[b].held[n]));
                let o = choose|o: int| 0 <= o < post.arenas[b].held.len() && post.arenas[b].held[o] == pre.arenas[b].held[n];
                assert(at_arena(post, b, q.arena));
                assert(post.arenas[b].held[o].offset == q.offset);
            },
            Location::Tier(_) => {},
        }
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies match post.arenas[a].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < post.retirements.len() && (#[trigger] post.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|j: int|
            0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = post.arenas[a].held[k];
        assert(compacted_arena(pre, s1, a, due));
        assert(post.arenas[a].held.contains(x));
        let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == x;
        match x.hold {
            Hold::Retired { retirement } => {
                let r = choose|r: int| 0 <= r < pre.retirements.len() && (#[trigger] pre.retirements[r]).id == retirement;
                assert(!due.contains(retirement));
                assert(pre.retirements.contains(pre.retirements[r]));
                assert(post.retirements.contains(pre.retirements[r]));
                let m = choose|m: int| 0 <= m < post.retirements.len() && post.retirements[m] == pre.retirements[r];
                assert(post.retirements[m].id == retirement);
            },
            Hold::Moving { move_id } => {
                assert(pre.arenas[a].held[i].hold == Hold::Moving { move_id });
            },
            Hold::Live(_) => {},
        }
    };
}

/// The outputs of an `Advance`: the `Deallocate` of what it returned, then at most one question.
proof fn lemma_advance_emitted(
    pre: ArenasView,
    s1: ArenasView,
    s2: ArenasView,
    post: ArenasView,
    client: ClientId,
    group: GroupId,
    completed: u64,
    due: Seq<u64>,
)
    requires
        spec_arenas_wf(pre),
        advanced_arenas(pre, s1, due),
        advanced_outputs(pre, s1, due),
        pre.next_id <= s1.next_id,
        post.owner == pre.owner,
        !settled(s1) ==> s2 == s1,
        settled(s1) && s1.next_id < u64::MAX ==> asked_allocate(s1, s2, waiting_demands(s1.question), true)
            && s2.pending == s1.pending && s2.pending_publishes == s1.pending_publishes,
        settled(s1) && s1.next_id == u64::MAX ==> exhausted(s1, s2),
        post == s2 || (is_idle(s2.question) && s2.next_id < u64::MAX && asked_migrate(s2, post, Seq::empty(), Seq::empty())),
    ensures
        spec_emitted(pre, post, Input::Advance { client, group, completed }),
{
    let input = Input::Advance { client, group, completed };
    assert(post.arenas == s1.arenas);
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
        pre,
        post,
        input,
        #[trigger] post.outputs[k],
    ) by {
        if k < s1.outputs.len() {
            assert(post.outputs[k] == s1.outputs[k]);
            match s1.outputs[k] {
                Output::Deallocate(d) => {
                    assert forall|j: int| 0 <= j < d.spec_pages().len() implies free_page(post, #[trigger] d.spec_pages()[j])
                        && !free_page(pre, d.spec_pages()[j]) by {
                        let p = d.spec_pages()[j];
                        let (b, x) = choose|b: int, x: Held|
                            0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x) && is_due(x.hold, due) && p
                                == page_of(pre.arenas[b].index, x);
                        assert(compacted_arena(pre, s1, b, due));
                        assert forall|c: int| #[trigger] at_arena(post, c, p.arena) implies free_in(
                            post.arenas[c].held,
                            p.offset as int,
                            p.bytes as int,
                        ) by {
                            assert(at_arena(post, b, p.arena));
                            assert(spec_arenas_wf(post)) by {
                                lemma_advance_wf(pre, s1, post, due);
                            };
                            lemma_arena_unique(post, b, c, p.arena);
                        };
                        assert(arena_wf(pre.arenas[b].held, pre.arenas[b].bytes));
                        lemma_held_not_free(pre.arenas[b].held, x);
                        assert(at_arena(pre, b, p.arena));
                    };
                },
                _ => {},
            }
        } else if settled(s1) && k < s2.outputs.len() {
            if s1.next_id < u64::MAX {
                assert(k == s1.outputs.len());
                assert(s2.outputs[k] == s2.outputs.last());
                assert(post.outputs[k] == s2.outputs[k]);
                if post != s2 {
                    assert(!is_idle(s2.question));
                }
            } else {
                assert(post.outputs[k] == s2.outputs[k]);
                assert(s2.next_id == u64::MAX);
            }
        } else {
            assert(post != s2);
            assert(k == s2.outputs.len());
            assert(post.outputs[k] == post.outputs.last());
        }
    };
}

/// An `Advance` is a step of the ledger, and keeps its invariant.
proof fn lemma_advance_done(
    pre: ArenasView,
    s0: ArenasView,
    s1: ArenasView,
    s2: ArenasView,
    post: ArenasView,
    client: ClientId,
    group: GroupId,
    completed: u64,
    due: Seq<u64>,
)
    requires
        spec_inv(pre),
        advanced(pre, s0, s1, due, client, group, completed),
        !settled(s1) ==> s2 == s1,
        settled(s1) && s1.next_id < u64::MAX ==> asked_allocate(s1, s2, waiting_demands(s1.question), true)
            && s2.pending == s1.pending && s2.pending_publishes == s1.pending_publishes,
        settled(s1) && s1.next_id == u64::MAX ==> exhausted(s1, s2),
        post == s2 || (is_idle(s2.question) && s2.next_id < u64::MAX && asked_migrate(s2, post, Seq::empty(), Seq::empty())),
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Advance { client, group, completed }),
{
    // The questions leave the arenas, the retirements and the moves as `s1` holds them.
    assert(post.arenas == s1.arenas && post.retirements == s1.retirements && post.flights == s1.flights
        && post.completed == s1.completed && post.writers == s1.writers && post.owner == s1.owner);
    assert(super::seq_extends(s1.outputs, post.outputs));
    assert(s1.next_id <= post.next_id);
    assert(s1.flights == pre.flights);
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] post.outputs[i] == pre.outputs[i] by {
        assert(post.outputs[i] == s1.outputs[i]);
    };
    assert forall|a: int| 0 <= a < pre.arenas.len() implies {
        &&& (#[trigger] post.arenas[a]).index == pre.arenas[a].index
        &&& post.arenas[a].medium == pre.arenas[a].medium
        &&& post.arenas[a].bytes == pre.arenas[a].bytes
        &&& post.arenas[a].owner == pre.arenas[a].owner
    } by {
        assert(compacted_arena(pre, s1, a, due));
    };
    assert(post.writers == pre.writers);
    assert(post.completed == s0.completed);
    lemma_advance_wf(pre, s1, post, due);
    lemma_advance_kept(pre, s0, s1, post, client, group, completed, due);
    lemma_advance_records(pre, s0, s1, post, client, group, completed, due);
    lemma_advance_moves(pre, s1, post, due);
    lemma_advance_emitted(pre, s1, s2, post, client, group, completed, due);
}

/// Whether the move's end retires its source: it ended well, or its block was released.
pub open spec fn retires(f: Finished, fl: Flight) -> bool {
    f.spec_ok() || fl.released.is_some()
}

pub open spec fn is_page(l: Location) -> bool {
    match l {
        Location::Page(_) => true,
        Location::Tier(_) => false,
    }
}

pub open spec fn page_in(l: Location) -> Page {
    match l {
        Location::Page(q) => q,
        Location::Tier(_) => Page { arena: 0, offset: 0, bytes: 0 },
    }
}

/// The source's range once the move ended.
pub open spec fn source_after(f: Finished, fl: Flight, src: Held) -> Held {
    Held {
        hold: if retires(f, fl) { Hold::Retired { retirement: fl.id } } else { Hold::Live(fl.block) },
        ..src
    }
}

/// The destination's range once the move ended well.
pub open spec fn destination_after(fl: Flight, dst: Held) -> Held {
    Held {
        hold: if fl.released.is_none() { Hold::Live(fl.block) } else { Hold::Retired { retirement: fl.id } },
        ..dst
    }
}

/// The ranges of the arena at `b` once the move ended: every other range as it was, the source
/// with its new hold, and the destination with its new hold when the move ended well.
pub open spec fn kept_by_end(
    pre: ArenasView,
    b: int,
    x: Held,
    f: Finished,
    fl: Flight,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
) -> bool {
    ||| (pre.arenas[b].held.contains(x) && !(!fl.external && b == sa && x == src) && !(is_page(fl.to) && b == da && x == dst))
    ||| (!fl.external && b == sa && x == source_after(f, fl, src))
    ||| (is_page(fl.to) && b == da && f.spec_ok() && x == destination_after(fl, dst))
}

/// The ledger `s1` once the move `fl` (the `j`-th) ended by `f`: its source at `src` in the arena
/// at `sa` (when internal), its destination, if in an arena, at `dst` in the arena at `da`.
pub open spec fn move_ended(
    pre: ArenasView,
    s1: ArenasView,
    f: Finished,
    fl: Flight,
    j: int,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
) -> bool {
    &&& 0 <= j < pre.flights.len()
    &&& pre.flights[j] == fl
    &&& fl.id == f.spec_id()
    &&& s1 == (ArenasView {
        arenas: s1.arenas,
        retirements: s1.retirements,
        flights: s1.flights,
        outputs: s1.outputs,
        ..pre
    })
    &&& s1.flights == pre.flights.remove(j)
    &&& retires(f, fl) ==> {
        &&& s1.retirements.len() == pre.retirements.len() + 1
        &&& forall|i: int| 0 <= i < pre.retirements.len() ==> #[trigger] s1.retirements[i] == pre.retirements[i]
        &&& s1.retirements.last().id == fl.id
        &&& s1.retirements.last().readers@ == finish_readers(f, fl)
        &&& s1.retirements.last().mover == finish_mover(f, fl)
    }
    &&& !retires(f, fl) ==> s1.retirements == pre.retirements
    &&& s1.arenas.len() == pre.arenas.len()
    &&& forall|b: int| 0 <= b < pre.arenas.len() ==> {
        &&& (#[trigger] s1.arenas[b]).index == pre.arenas[b].index
        &&& s1.arenas[b].medium == pre.arenas[b].medium
        &&& s1.arenas[b].bytes == pre.arenas[b].bytes
        &&& s1.arenas[b].owner == pre.arenas[b].owner
        &&& arena_wf(s1.arenas[b].held, s1.arenas[b].bytes)
    }
    &&& !fl.external ==> {
        &&& at_arena(pre, sa, fl.from.arena)
        &&& pre.arenas[sa].held.contains(src)
        &&& src.offset == fl.from.offset
        &&& src.bytes == fl.from.bytes
        &&& src.hold == Hold::Live(fl.block)
    }
    &&& is_page(fl.to) ==> {
        &&& at_arena(pre, da, page_in(fl.to).arena)
        &&& pre.arenas[da].held.contains(dst)
        &&& dst.offset == page_in(fl.to).offset
        &&& dst.bytes == page_in(fl.to).bytes
        &&& dst.hold == Hold::Moving { move_id: fl.id }
    }
    &&& forall|b: int, x: Held|
        0 <= b < pre.arenas.len() ==> (#[trigger] s1.arenas[b].held.contains(x) <==> kept_by_end(
            pre,
            b,
            x,
            f,
            fl,
            sa,
            src,
            da,
            dst,
        ))
    &&& (is_page(fl.to) && !f.spec_ok()) ==> free_in(s1.arenas[da].held, dst.offset as int, dst.bytes as int)
    &&& super::seq_extends(pre.outputs, s1.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
        Output::Deallocate(d) => is_page(fl.to) && !f.spec_ok() && d.spec_pages() == seq![page_in(fl.to)],
        Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && r.spec_block() == fl.block && r.spec_from()
            == fl.from && r.spec_to() == fl.to,
        Output::ExternalEnded(e) => fl.external && (!f.spec_ok() || fl.released.is_some()) && e.spec_block() == fl.block
            && e.spec_from() == fl.from && e.spec_released() == fl.released.is_some(),
        Output::Fixed(x) => x.spec_owner() == pre.lessee && forall|i: int|
            0 <= i < x.spec_pages().len() ==> stated_fixity(s1, #[trigger] x.spec_pages()[i], x.spec_fixed()),
        _ => false,
    }
    &&& (is_page(fl.to) && !f.spec_ok()) ==> deallocated(pre, s1, page_in(fl.to))
}

/// I1 once a move ended.
proof fn lemma_end_wf(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        spec_arenas_wf(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
        post.owner == pre.owner,
    ensures
        spec_arenas_wf(post),
{
    assert forall|a: int, b: int|
        #![trigger post.arenas[a], post.arenas[b]]
        0 <= a < post.arenas.len() && 0 <= b < post.arenas.len() && a != b implies post.arenas[a].index
        != post.arenas[b].index by {
        assert(pre.arenas[a].index != pre.arenas[b].index);
        assert(post.arenas[a] == s1.arenas[a] && post.arenas[b] == s1.arenas[b]);
    };
    assert forall|a: int| 0 <= a < post.arenas.len() implies {
        &&& arena_wf((#[trigger] post.arenas[a]).held, post.arenas[a].bytes)
        &&& post.arenas[a].owner == post.owner
    } by {
        assert(post.arenas[a] == s1.arenas[a]);
    };
}

/// What a move's end does to each range (I3): its source and destination turn, or the failed
/// destination is freed and deallocated; every other range is kept.
proof fn lemma_end_ranges(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        super::seq_extends(s1.outputs, post.outputs),
    ensures
        spec_kept(pre, post, Input::Finished(f)),
{
    let input = Input::Finished(f);
    let readers = finish_readers(f, fl);
    let mover = finish_mover(f, fl);
    if retires(f, fl) {
        let last = pre.retirements.len() as int;
        assert(post.retirements[last] == s1.retirements.last());
        assert(retired_with(post, fl.id, readers));
        assert(retired_with_mover(post, fl.id, readers, mover));
    }
    // Each range of `pre`.
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        let e = pre.arenas[a].held[i];
        assert(pre.arenas[a].held.contains(e));
        let p = page_of(pre.arenas[a].index, e);
        if !fl.external && e == src && a == sa {
            let x = source_after(f, fl, src);
            assert(s1.arenas[a].held.contains(x) <==> kept_by_end(pre, a, x, f, fl, sa, src, da, dst));
            if retires(f, fl) {
                let k = choose|k: int| 0 <= k < post.arenas[a].held.len() && post.arenas[a].held[k] == x;
                assert(p == fl.from);
                assert(turn_by(post, f, fl, p, e.hold, x.hold));
                assert(turn(pre, post, input, p, e.hold, post.arenas[a].held[k].hold));
            } else {
                assert(x == e);
            }
        } else if is_page(fl.to) && e == dst && a == da {
            if f.spec_ok() {
                let x = destination_after(fl, dst);
                assert(s1.arenas[a].held.contains(x) <==> kept_by_end(pre, a, x, f, fl, sa, src, da, dst));
                let k = choose|k: int| 0 <= k < post.arenas[a].held.len() && post.arenas[a].held[k] == x;
                assert(p == page_in(fl.to));
                assert(fl.to == Location::Page(p));
                assert(turn_by(post, f, fl, p, e.hold, x.hold));
                assert(turn(pre, post, input, p, e.hold, post.arenas[a].held[k].hold));
            } else {
                assert(p == page_in(fl.to));
                assert(free_in(post.arenas[a].held, e.offset as int, e.bytes as int));
                assert(deallocated(pre, s1, p));
                let k = choose|k: int|
                    pre.outputs.len() <= k < s1.outputs.len() && match #[trigger] s1.outputs[k] {
                        Output::Deallocate(d) => d.spec_pages().contains(p),
                        _ => false,
                    };
                assert(post.outputs[k] == s1.outputs[k]);
            }
        } else {
            // Neither the source nor the destination: the arena keeps it.
            assert(kept_by_end(pre, a, e, f, fl, sa, src, da, dst));
            assert(post.arenas[a].held.contains(e));
        }
    };
}

/// A move's end places nothing: every range is at a place held before.
proof fn lemma_end_fresh(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
    ensures
        spec_fresh(pre, post, Input::Finished(f)),
{
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        let x = post.arenas[a].held[k];
        assert(post.arenas[a].held.contains(x));
        assert(kept_by_end(pre, a, x, f, fl, sa, src, da, dst));
        if pre.arenas[a].held.contains(x) {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == x;
            assert(pre.arenas[a].held[i].offset == x.offset);
        } else if !fl.external && a == sa && x == source_after(f, fl, src) {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == src;
            assert(pre.arenas[a].held[i].offset == x.offset);
        } else {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == dst;
            assert(pre.arenas[a].held[i].offset == x.offset);
        }
    };
}

/// I3's musts at a move's end, as `end_ok` states them.
proof fn lemma_end_musts(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        spec_arenas_wf(pre),
        spec_ids_wf(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        post.flights == s1.flights,
    ensures
        spec_ends(pre, post, Input::Finished(f)),
{
    let input = Input::Finished(f);
    let readers = finish_readers(f, fl);
    let mover = finish_mover(f, fl);
    if retires(f, fl) {
        let last = pre.retirements.len() as int;
        assert(post.retirements[last] == s1.retirements.last());
        assert(retired_with(post, fl.id, readers));
        assert(retired_with_mover(post, fl.id, readers, mover));
    }
    // I3's musts.
    assert forall|jj: int| 0 <= jj < pre.flights.len() && (#[trigger] pre.flights[jj]).id == f.spec_id() implies end_ok(
        post,
        f,
        pre.flights[jj],
    ) by {
        if jj != j {
            assert(pre.flights[jj].id != pre.flights[j].id);
        }
        assert forall|k: int| 0 <= k < post.flights.len() implies (#[trigger] post.flights[k]).id != fl.id by {
            let kk = if k < j { k } else { k + 1 };
            assert(post.flights[k] == pre.flights[kk]);
            assert(pre.flights[kk].id != pre.flights[j].id);
        };
        if !fl.external {
            let x = source_after(f, fl, src);
            assert(s1.arenas[sa].held.contains(x) <==> kept_by_end(pre, sa, x, f, fl, sa, src, da, dst));
            let k = choose|k: int| 0 <= k < post.arenas[sa].held.len() && post.arenas[sa].held[k] == x;
            assert(holds(post, fl.from, x.hold));
        }
        if is_page(fl.to) {
            let q = page_in(fl.to);
            assert(fl.to == Location::Page(q));
            if f.spec_ok() {
                let y = destination_after(fl, dst);
                assert(s1.arenas[da].held.contains(y) <==> kept_by_end(pre, da, y, f, fl, sa, src, da, dst));
                let m = choose|m: int| 0 <= m < post.arenas[da].held.len() && post.arenas[da].held[m] == y;
                assert(holds(post, q, y.hold));
            } else {
                assert forall|c: int| #[trigger] at_arena(post, c, q.arena) implies free_in(
                    post.arenas[c].held,
                    q.offset as int,
                    q.bytes as int,
                ) by {
                    assert(at_arena(pre, c, q.arena));
                    lemma_arena_unique(pre, c, da, q.arena);
                };
            }
        }
    };
}

/// The moves once the `j`-th ended: the others, each with its number, below the next number and
/// apart from every other's number and source.
proof fn lemma_end_flight_ids(pre: ArenasView, post: ArenasView, f: Finished, j: int)
    requires
        spec_ids_wf(pre),
        0 <= j < pre.flights.len(),
        pre.flights[j].id == f.spec_id(),
        post.flights == pre.flights.remove(j),
        pre.next_id <= post.next_id,
    ensures
        spec_flights(pre, post, Input::Finished(f)),
        forall|jj: int| 0 <= jj < post.flights.len() ==> (#[trigger] post.flights[jj]).id < post.next_id,
        forall|a: int, b: int|
            #![trigger post.flights[a], post.flights[b]]
            0 <= a < post.flights.len() && 0 <= b < post.flights.len() && a != b ==> post.flights[a].id
                != post.flights[b].id && post.flights[a].from != post.flights[b].from,
{
    // `post.flights[k]` is `pre.flights[k]` before the ended move and `pre.flights[k + 1]` after it.
    assert forall|k: int| 0 <= k < post.flights.len() implies pre.flights.contains(#[trigger] post.flights[k])
        && post.flights[k].id != f.spec_id() by {
        let kk = if k < j { k } else { k + 1 };
        assert(post.flights[k] == pre.flights[kk]);
        assert(pre.flights[kk].id != pre.flights[j].id);
    };
    assert forall|i: int| 0 <= i < pre.flights.len() && (#[trigger] pre.flights[i]).id != f.spec_id() implies post.flights.contains(
        pre.flights[i],
    ) by {
        assert(i != j);
        let k = if i < j { i } else { i - 1 };
        assert(post.flights[k] == pre.flights[i]);
    };
    assert forall|jj: int| 0 <= jj < post.flights.len() implies (#[trigger] post.flights[jj]).id < post.next_id by {
        let kk = if jj < j { jj } else { jj + 1 };
        assert(post.flights[jj] == pre.flights[kk]);
    };
    assert forall|a: int, b: int|
        #![trigger post.flights[a], post.flights[b]]
        0 <= a < post.flights.len() && 0 <= b < post.flights.len() && a != b implies post.flights[a].id
        != post.flights[b].id && post.flights[a].from != post.flights[b].from by {
        let ka = if a < j { a } else { a + 1 };
        let kb = if b < j { b } else { b + 1 };
        assert(post.flights[a] == pre.flights[ka] && post.flights[b] == pre.flights[kb]);
    };
}

/// The retirements once a move ended: those of `pre` as they were, and at most one more, which
/// takes the ended move's number; every number below the next and apart from every other's.
proof fn lemma_end_retirement_ids(pre: ArenasView, post: ArenasView, f: Finished, j: int)
    requires
        spec_ids_wf(pre),
        0 <= j < pre.flights.len(),
        pre.flights[j].id == f.spec_id(),
        post.retirements.len() == pre.retirements.len() || post.retirements.len() == pre.retirements.len() + 1,
        forall|i: int| 0 <= i < pre.retirements.len() ==> #[trigger] post.retirements[i] == pre.retirements[i],
        post.retirements.len() == pre.retirements.len() + 1 ==> post.retirements.last().id == f.spec_id(),
        pre.next_id <= post.next_id,
    ensures
        spec_records(pre, post, Input::Finished(f)),
        forall|i: int| 0 <= i < post.retirements.len() ==> (#[trigger] post.retirements[i]).id < post.next_id,
        forall|i: int, k: int|
            #![trigger post.retirements[i], post.retirements[k]]
            0 <= i < post.retirements.len() && 0 <= k < post.retirements.len() && i != k ==> post.retirements[i].id
                != post.retirements[k].id,
{
    let last = pre.retirements.len() as int;
    // The ended move's number was issued, and no retirement of `pre` has it.
    assert(pre.flights[j].id < pre.next_id);
    assert forall|i: int| 0 <= i < pre.retirements.len() implies post.retirements.contains(#[trigger] pre.retirements[i]) by {
        assert(post.retirements[i] == pre.retirements[i]);
    };
    assert forall|k: int| 0 <= k < post.retirements.len() implies pre.retirements.contains(#[trigger] post.retirements[k])
        || post.retirements[k].id == f.spec_id() by {
        if k < last {
            assert(post.retirements[k] == pre.retirements[k]);
        }
    };
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        if i < last {
            assert(post.retirements[i] == pre.retirements[i]);
        }
    };
    assert forall|i: int, k: int|
        #![trigger post.retirements[i], post.retirements[k]]
        0 <= i < post.retirements.len() && 0 <= k < post.retirements.len() && i != k implies post.retirements[i].id
        != post.retirements[k].id by {
        if i < last && k < last {
            assert(post.retirements[i] == pre.retirements[i] && post.retirements[k] == pre.retirements[k]);
        } else if i < last {
            assert(post.retirements[i] == pre.retirements[i]);
            assert(pre.retirements[i].id != pre.flights[j].id);
        } else if k < last {
            assert(post.retirements[k] == pre.retirements[k]);
            assert(pre.retirements[k].id != pre.flights[j].id);
        }
    };
}

/// Once a move ended, no retirement has the number of a move still in flight: the new retirement
/// takes the ended move's number, which no other move has.
proof fn lemma_end_ids_apart(pre: ArenasView, post: ArenasView, f: Finished, j: int)
    requires
        spec_ids_wf(pre),
        0 <= j < pre.flights.len(),
        pre.flights[j].id == f.spec_id(),
        post.flights == pre.flights.remove(j),
        forall|i: int| 0 <= i < pre.retirements.len() ==> #[trigger] post.retirements[i] == pre.retirements[i],
        post.retirements.len() > pre.retirements.len() ==> post.retirements.len() == pre.retirements.len() + 1
            && post.retirements.last().id == f.spec_id(),
    ensures
        forall|i: int, jj: int|
            #![trigger post.retirements[i], post.flights[jj]]
            0 <= i < post.retirements.len() && 0 <= jj < post.flights.len() ==> post.retirements[i].id
                != post.flights[jj].id,
{
    let last = pre.retirements.len() as int;
    assert forall|i: int, jj: int|
        #![trigger post.retirements[i], post.flights[jj]]
        0 <= i < post.retirements.len() && 0 <= jj < post.flights.len() implies post.retirements[i].id
        != post.flights[jj].id by {
        let kk = if jj < j { jj } else { jj + 1 };
        assert(post.flights[jj] == pre.flights[kk]);
        if i < last {
            assert(post.retirements[i] == pre.retirements[i]);
        } else {
            assert(pre.flights[kk].id != pre.flights[j].id);
        }
    };
}

/// Numbers once a move ended: its retirement takes the move's number. Each family of numbers is
/// its own lemma, stated over the plain facts of `move_ended` it reads, so that no one query
/// carries every quantifier of the ledger.
proof fn lemma_end_ids(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        spec_ids_wf(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.retirements == s1.retirements,
        post.flights == s1.flights,
        pre.next_id <= post.next_id,
        question_below(post.question, post.next_id),
    ensures
        spec_ids_wf(post),
        spec_records(pre, post, Input::Finished(f)),
        spec_flights(pre, post, Input::Finished(f)),
{
    // The retirements `move_ended` states: those of `pre`, and the move's when it retires.
    assert(forall|i: int| 0 <= i < pre.retirements.len() ==> #[trigger] post.retirements[i] == pre.retirements[i]);
    if retires(f, fl) {
        assert(post.retirements.last().id == f.spec_id());
    }
    lemma_end_flight_ids(pre, post, f, j);
    lemma_end_retirement_ids(pre, post, f, j);
    lemma_end_ids_apart(pre, post, f, j);
}

/// Once a move ended, every other move's source and destination are held for it.
proof fn lemma_end_flights(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        spec_ids_wf(pre),
        spec_flights_wf(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
        post.flights == s1.flights,
    ensures
        spec_flights_wf(post),
{
    assert forall|jj: int| 0 <= jj < post.flights.len() implies {
        &&& (!post.flights[jj].external ==> holds(post, (#[trigger] post.flights[jj]).from, Hold::Live(post.flights[jj].block)))
        &&& (post.flights[jj].external ==> external_arena(post, post.flights[jj].from.arena))
        &&& match post.flights[jj].to {
            Location::Page(q) => holds(post, q, Hold::Moving { move_id: post.flights[jj].id }),
            Location::Tier(_) => !post.flights[jj].external,
        }
    } by {
        let kk = if jj < j { jj } else { jj + 1 };
        let g = pre.flights[kk];
        assert(post.flights[jj] == g);
        assert(kk != j);
        assert(g.id != fl.id && g.from != fl.from);
        if !g.external {
            assert(holds(pre, g.from, Hold::Live(g.block)));
            let (a, k) = choose|a: int, k: int|
                #![trigger pre.arenas[a].held[k]]
                at_arena(pre, a, g.from.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset
                    == g.from.offset && pre.arenas[a].held[k].bytes == g.from.bytes && pre.arenas[a].held[k].hold
                    == Hold::Live(g.block);
            let e = pre.arenas[a].held[k];
            assert(pre.arenas[a].held.contains(e));
            // `e` is neither the ended move's source (another page) nor its destination (moving).
            if !fl.external && e == src && a == sa {
                assert(page_of(pre.arenas[a].index, e) == g.from);
                assert(fl.from == g.from);
            }
            if !fl.external && a == sa && e == src {
                assert(false);
            }
            assert(kept_by_end(pre, a, e, f, fl, sa, src, da, dst));
            assert(post.arenas[a].held.contains(e));
            let m = choose|m: int| 0 <= m < post.arenas[a].held.len() && post.arenas[a].held[m] == e;
            assert(at_arena(post, a, g.from.arena));
        } else {
            assert(external_arena(pre, g.from.arena));
            assert forall|a: int| 0 <= a < post.arenas.len() implies (#[trigger] post.arenas[a]).index != g.from.arena by {
                assert(pre.arenas[a].index == post.arenas[a].index);
            };
        }
        match g.to {
            Location::Page(q) => {
                assert(holds(pre, q, Hold::Moving { move_id: g.id }));
                let (b, n) = choose|b: int, n: int|
                    #![trigger pre.arenas[b].held[n]]
                    at_arena(pre, b, q.arena) && 0 <= n < pre.arenas[b].held.len() && pre.arenas[b].held[n].offset
                        == q.offset && pre.arenas[b].held[n].bytes == q.bytes && pre.arenas[b].held[n].hold
                        == Hold::Moving { move_id: g.id };
                let d = pre.arenas[b].held[n];
                assert(pre.arenas[b].held.contains(d));
                assert(kept_by_end(pre, b, d, f, fl, sa, src, da, dst));
                assert(post.arenas[b].held.contains(d));
                let o = choose|o: int| 0 <= o < post.arenas[b].held.len() && post.arenas[b].held[o] == d;
                assert(at_arena(post, b, q.arena));
            },
            Location::Tier(_) => {},
        }
    };
}

/// Once a move ended, a retired range waits for a retirement, and a moving range for its move.
proof fn lemma_end_holds(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        spec_arenas_wf(pre),
        spec_holds_wf(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        post.flights == s1.flights,
    ensures
        spec_holds_wf(post),
{
    let last = pre.retirements.len() as int;
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies match post.arenas[a].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < post.retirements.len() && (#[trigger] post.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|jj: int|
            0 <= jj < post.flights.len() && (#[trigger] post.flights[jj]).id == move_id && post.flights[jj].to
                == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = post.arenas[a].held[k];
        assert(post.arenas[a].held.contains(x));
        assert(kept_by_end(pre, a, x, f, fl, sa, src, da, dst));
        if pre.arenas[a].held.contains(x) && !(!fl.external && a == sa && x == src) && !(is_page(fl.to) && a == da && x == dst) {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == x;
            match x.hold {
                Hold::Retired { retirement } => {
                    let r = choose|r: int| 0 <= r < pre.retirements.len() && (#[trigger] pre.retirements[r]).id == retirement;
                    assert(post.retirements[r] == pre.retirements[r]);
                },
                Hold::Moving { move_id } => {
                    let g = choose|g: int|
                        0 <= g < pre.flights.len() && (#[trigger] pre.flights[g]).id == move_id && pre.flights[g].to
                            == Location::Page(page_of(pre.arenas[a].index, pre.arenas[a].held[i]));
                    if g == j {
                        // The ended move's destination is `dst`, at its own place.
                        assert(is_page(fl.to));
                        assert(page_in(fl.to) == page_of(pre.arenas[a].index, x));
                        assert(at_arena(pre, a, page_in(fl.to).arena));
                        lemma_arena_unique(pre, a, da, page_in(fl.to).arena);
                        let n = choose|n: int| 0 <= n < pre.arenas[da].held.len() && pre.arenas[da].held[n] == dst;
                        lemma_ordered_unique(pre.arenas[da].held, i, n);
                        assert(false);
                    }
                    let kk = if g < j { g } else { g - 1 };
                    assert(post.flights[kk] == pre.flights[g]);
                },
                Hold::Live(_) => {},
            }
        } else if !fl.external && a == sa && x == source_after(f, fl, src) {
            if retires(f, fl) {
                assert(post.retirements[last].id == fl.id);
            }
        } else {
            if fl.released.is_some() {
                assert(post.retirements[last].id == fl.id);
            }
        }
    };
}

/// The outputs of a move's end: the `Deallocate` of a failed move's destination, the `Repointed`
/// of a move that ended well, then at most one question.
proof fn lemma_end_emitted(
    pre: ArenasView,
    s1: ArenasView,
    s2: ArenasView,
    s3: ArenasView,
    post: ArenasView,
    f: Finished,
    fl: Flight,
    j: int,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
)
    requires
        spec_inv(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        s2 == (ArenasView { question: s2.question, ..s1 }),
        is_idle(s2.question) == is_idle(s1.question),
        s3 == s2,
        !settled(s3) ==> post == s3,
        settled(s3) && s3.next_id < u64::MAX ==> asked_allocate(s3, post, waiting_demands(s3.question), true)
            && post.pending == s3.pending && post.pending_publishes == s3.pending_publishes,
        settled(s3) && s3.next_id == u64::MAX ==> exhausted(s3, post),
    ensures
        spec_emitted(pre, post, Input::Finished(f)),
{
    let input = Input::Finished(f);
    assert(post.arenas == s1.arenas);
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
        pre,
        post,
        input,
        #[trigger] post.outputs[k],
    ) by {
        if k < s1.outputs.len() {
            assert(post.outputs[k] == s1.outputs[k]);
            match s1.outputs[k] {
                Output::Deallocate(d) => {
                    let q = page_in(fl.to);
                    assert(d.spec_pages() == seq![q]);
                    assert forall|i: int| 0 <= i < d.spec_pages().len() implies free_page(post, #[trigger] d.spec_pages()[i])
                        && (is_answered(input) || !free_page(pre, d.spec_pages()[i])) by {
                        assert(d.spec_pages()[i] == q);
                        assert forall|c: int| #[trigger] at_arena(post, c, q.arena) implies free_in(
                            post.arenas[c].held,
                            q.offset as int,
                            q.bytes as int,
                        ) by {
                            assert(at_arena(pre, c, q.arena));
                            lemma_arena_unique(pre, c, da, q.arena);
                        };
                        assert(arena_wf(pre.arenas[da].held, pre.arenas[da].bytes));
                        lemma_held_not_free(pre.arenas[da].held, dst);
                        assert(at_arena(pre, da, q.arena));
                    };
                },
                Output::Repointed(r) => {
                    assert(pre.flights[j].id == f.spec_id());
                },
                Output::ExternalEnded(_) => {
                    assert(pre.flights[j].id == f.spec_id());
                },
                Output::Fixed(x) => {
                    assert forall|i: int| 0 <= i < x.spec_pages().len() implies stated_fixity(
                        post,
                        #[trigger] x.spec_pages()[i],
                        x.spec_fixed(),
                    ) by {
                        lemma_stated_same(s1, post, x.spec_pages()[i], x.spec_fixed());
                    };
                },
                _ => {},
            }
        } else if settled(s3) && s3.next_id < u64::MAX {
            assert(k == s3.outputs.len());
            assert(post.outputs[k] == post.outputs.last());
        } else {
            assert(post.next_id == u64::MAX);
        }
    };
}

/// A move's end is a step of the ledger, and keeps its invariant.
proof fn lemma_end_done(
    pre: ArenasView,
    s1: ArenasView,
    s2: ArenasView,
    post: ArenasView,
    f: Finished,
    fl: Flight,
    j: int,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
)
    requires
        spec_inv(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        s2 == (ArenasView { question: s2.question, ..s1 }),
        is_idle(s2.question) == is_idle(s1.question),
        question_below(s2.question, s2.next_id),
        !settled(s2) ==> post == s2,
        settled(s2) && s2.next_id < u64::MAX ==> asked_allocate(s2, post, waiting_demands(s2.question), true)
            && post.pending == s2.pending && post.pending_publishes == s2.pending_publishes,
        settled(s2) && s2.next_id == u64::MAX ==> exhausted(s2, post),
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Finished(f)),
{
    assert(post.arenas == s1.arenas && post.retirements == s1.retirements && post.flights == s1.flights
        && post.completed == pre.completed && post.writers == pre.writers && post.owner == pre.owner);
    assert(super::seq_extends(s1.outputs, post.outputs));
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] post.outputs[i] == pre.outputs[i] by {
        assert(post.outputs[i] == s1.outputs[i]);
    };
    assert(question_below(post.question, post.next_id));
    lemma_end_wf(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_ranges(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_fresh(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_musts(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_ids(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_flights(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_holds(pre, s1, post, f, fl, j, sa, src, da, dst);
    lemma_end_emitted(pre, s1, s2, s2, post, f, fl, j, sa, src, da, dst);
    assert(!unasked(pre, Input::Finished(f)));
}

/// The ledger after the steps of a move's end: the move gone (`v0`), its source's new hold and
/// retirement (`v1`), its destination's new hold or its removal (`v2`), and its outputs (`s1`).
proof fn lemma_end_state(
    pre: ArenasView,
    v0: ArenasView,
    v1: ArenasView,
    v2: ArenasView,
    s1: ArenasView,
    f: Finished,
    fl: Flight,
    j: int,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
    dealloc: Seq<Page>,
)
    requires
        spec_inv(pre),
        0 <= j < pre.flights.len(),
        pre.flights[j] == fl,
        fl.id == f.spec_id(),
        v0 == (ArenasView { flights: pre.flights.remove(j), ..pre }),
        !fl.external ==> {
            &&& at_arena(pre, sa, fl.from.arena)
            &&& pre.arenas[sa].held.contains(src)
            &&& src.offset == fl.from.offset
            &&& src.bytes == fl.from.bytes
            &&& src.hold == Hold::Live(fl.block)
        },
        // The source.
        v1 == (ArenasView { arenas: v1.arenas, retirements: v1.retirements, ..v0 }),
        retires(f, fl) ==> {
            &&& v1.retirements.len() == v0.retirements.len() + 1
            &&& forall|i: int| 0 <= i < v0.retirements.len() ==> #[trigger] v1.retirements[i] == v0.retirements[i]
            &&& v1.retirements.last().id == fl.id
            &&& v1.retirements.last().readers@ == finish_readers(f, fl)
            &&& v1.retirements.last().mover == finish_mover(f, fl)
        },
        !retires(f, fl) ==> v1 == v0,
        fl.external ==> v1.arenas == pre.arenas,
        !fl.external ==> {
            &&& v1.arenas.len() == pre.arenas.len()
            &&& forall|b: int| 0 <= b < pre.arenas.len() && b != sa ==> #[trigger] v1.arenas[b] == pre.arenas[b]
            &&& v1.arenas[sa].index == pre.arenas[sa].index
            &&& v1.arenas[sa].medium == pre.arenas[sa].medium
            &&& v1.arenas[sa].bytes == pre.arenas[sa].bytes
            &&& v1.arenas[sa].owner == pre.arenas[sa].owner
            &&& arena_wf(v1.arenas[sa].held, v1.arenas[sa].bytes)
            &&& forall|x: Held| #[trigger] v1.arenas[sa].held.contains(x) <==> ((pre.arenas[sa].held.contains(x) && x != src) || x
                == source_after(f, fl, src))
        },
        // The destination.
        is_page(fl.to) ==> {
            &&& at_arena(pre, da, page_in(fl.to).arena)
            &&& pre.arenas[da].held.contains(dst)
            &&& v1.arenas[da].held.contains(dst)
            &&& dst.offset == page_in(fl.to).offset
            &&& dst.bytes == page_in(fl.to).bytes
            &&& dst.hold == Hold::Moving { move_id: fl.id }
        },
        v2 == (ArenasView { arenas: v2.arenas, ..v1 }),
        !is_page(fl.to) ==> v2.arenas == v1.arenas,
        is_page(fl.to) ==> {
            &&& v2.arenas.len() == v1.arenas.len()
            &&& forall|b: int| 0 <= b < pre.arenas.len() && b != da ==> #[trigger] v2.arenas[b] == v1.arenas[b]
            &&& v2.arenas[da].index == v1.arenas[da].index
            &&& v2.arenas[da].medium == v1.arenas[da].medium
            &&& v2.arenas[da].bytes == v1.arenas[da].bytes
            &&& v2.arenas[da].owner == v1.arenas[da].owner
            &&& arena_wf(v2.arenas[da].held, v2.arenas[da].bytes)
            &&& f.spec_ok() ==> forall|x: Held| #[trigger] v2.arenas[da].held.contains(x) <==> ((v1.arenas[da].held.contains(x)
                && x != dst) || x == destination_after(fl, dst))
            &&& !f.spec_ok() ==> forall|x: Held| #[trigger] v2.arenas[da].held.contains(x) <==> (v1.arenas[da].held.contains(x)
                && x != dst)
            &&& !f.spec_ok() ==> free_in(v2.arenas[da].held, dst.offset as int, dst.bytes as int)
        },
        // The outputs.
        dealloc == (if is_page(fl.to) && !f.spec_ok() { seq![page_in(fl.to)] } else { Seq::<Page>::empty() }),
        s1 == (ArenasView { outputs: s1.outputs, ..v2 }),
        super::seq_extends(v2.outputs, s1.outputs),
        forall|k: int| v2.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
            Output::Deallocate(d) => d.spec_pages() == dealloc && dealloc.len() > 0,
            Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && r.spec_block() == fl.block && r.spec_from()
                == fl.from && r.spec_to() == fl.to,
            Output::ExternalEnded(e) => fl.external && (!f.spec_ok() || fl.released.is_some()) && e.spec_block() == fl.block
                && e.spec_from() == fl.from && e.spec_released() == fl.released.is_some(),
            _ => false,
        },
        dealloc.len() > 0 ==> (v2.outputs.len() < s1.outputs.len() && match s1.outputs[v2.outputs.len() as int] {
            Output::Deallocate(d) => d.spec_pages() == dealloc,
            _ => false,
        }),
    ensures
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
{
    assert(s1.flights == pre.flights.remove(j));
    assert(s1.arenas == v2.arenas);
    assert(s1.retirements == v1.retirements);
    assert(v0.retirements == pre.retirements);
    // Every arena keeps I1, and its number and size.
    assert forall|b: int| 0 <= b < pre.arenas.len() implies {
        &&& (#[trigger] s1.arenas[b]).index == pre.arenas[b].index
        &&& s1.arenas[b].medium == pre.arenas[b].medium
        &&& s1.arenas[b].bytes == pre.arenas[b].bytes
        &&& s1.arenas[b].owner == pre.arenas[b].owner
        &&& arena_wf(s1.arenas[b].held, s1.arenas[b].bytes)
    } by {
        assert(arena_wf(pre.arenas[b].held, pre.arenas[b].bytes));
        if fl.external || b != sa {
            assert(v1.arenas[b] == pre.arenas[b]);
        }
        if is_page(fl.to) && b != da {
            assert(v2.arenas[b] == v1.arenas[b]);
        }
    };
    // Every range, as `kept_by_end` states it.
    assert forall|b: int, x: Held| 0 <= b < pre.arenas.len() implies (#[trigger] s1.arenas[b].held.contains(x) <==> kept_by_end(
        pre,
        b,
        x,
        f,
        fl,
        sa,
        src,
        da,
        dst,
    )) by {
        let sa_ = source_after(f, fl, src);
        // The source's new range is not the destination: their holds differ.
        assert(fl.external || sa_ != dst || !is_page(fl.to));
        // `v1`'s arena `b` against `pre`'s.
        let in1 = v1.arenas[b].held.contains(x);
        if !fl.external && b == sa {
            assert(in1 <==> ((pre.arenas[sa].held.contains(x) && x != src) || x == sa_));
        } else {
            assert(v1.arenas[b] == pre.arenas[b]);
        }
        if is_page(fl.to) {
            if b == da {
                if f.spec_ok() {
                    assert(s1.arenas[b].held.contains(x) <==> ((in1 && x != dst) || x == destination_after(fl, dst)));
                } else {
                    assert(s1.arenas[b].held.contains(x) <==> (in1 && x != dst));
                }
                if !fl.external && b == sa {
                    // One arena holds both: the source's new range is kept with the destination's.
                    if x == sa_ {
                        assert(x != dst);
                    }
                } else {
                    // The destination is not the source's range of another arena.
                    assert(in1 <==> pre.arenas[b].held.contains(x));
                }
            } else {
                assert(v2.arenas[b] == v1.arenas[b]);
            }
        } else {
            assert(v2.arenas == v1.arenas);
        }
        if !fl.external && b == sa && x == sa_ && !retires(f, fl) {
            assert(sa_ == src);
        }
    };
    // The outputs.
    if is_page(fl.to) && !f.spec_ok() {
        let k = v2.outputs.len() as int;
        assert(v2.outputs == pre.outputs);
        match s1.outputs[k] {
            Output::Deallocate(d) => {
                assert(d.spec_pages() == seq![page_in(fl.to)]);
                assert(d.spec_pages()[0] == page_in(fl.to));
                assert(d.spec_pages().contains(page_in(fl.to)));
            },
            _ => {},
        }
        assert(deallocated(pre, s1, page_in(fl.to)));
    }
    assert(v2.outputs == pre.outputs);
    assert forall|k: int| pre.outputs.len() <= k < s1.outputs.len() implies match #[trigger] s1.outputs[k] {
        Output::Deallocate(d) => is_page(fl.to) && !f.spec_ok() && d.spec_pages() == seq![page_in(fl.to)],
        Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && r.spec_block() == fl.block && r.spec_from()
            == fl.from && r.spec_to() == fl.to,
        Output::ExternalEnded(e) => fl.external && (!f.spec_ok() || fl.released.is_some()) && e.spec_block() == fl.block
            && e.spec_from() == fl.from && e.spec_released() == fl.released.is_some(),
        _ => false,
    } by {
        match s1.outputs[k] {
            Output::Deallocate(d) => {
                assert(d.spec_pages() == dealloc && dealloc.len() > 0);
            },
            _ => {},
        }
    };
}

/// An answer or a report the ledger did not ask for, refused: the step of `ignored`.
proof fn lemma_ignored(pre: ArenasView, post: ArenasView, input: Input)
    requires
        spec_inv(pre),
        unasked(pre, input),
        post == (ArenasView { refusals: spec_inc(pre.refusals), outputs: pre.outputs.push(Output::spec_refused(1)), ..pre }),
    ensures
        spec_inv(post),
        spec_take(pre, post, input),
{
    lemma_held_unchanged(pre, post, input);
    lemma_records_same(pre, post, input);
    lemma_inv_kept(pre, post);
    assert(post.arenas == pre.arenas);
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
        pre,
        post,
        input,
        #[trigger] post.outputs[k],
    ) by {
        assert(k == pre.outputs.len());
        assert(post.outputs[k] == Output::spec_refused(1));
    };
    match input {
        Input::Finished(f) => {
            assert forall|j: int| 0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id() implies end_ok(
                post,
                f,
                pre.flights[j],
            ) by {
                assert(false);
            };
        },
        Input::Answered(ans) => {},
        _ => {},
    }
}

/// The ledger's invariant but its question's: what holds while an answer is taken apart.
pub open spec fn spec_ledger_wf(v: ArenasView) -> bool {
    &&& spec_arenas_wf(v)
    &&& spec_ids_wf(v)
    &&& spec_flights_wf(v)
    &&& spec_holds_wf(v)
}

/// A move's output, as `emitted_one` states it of the ledger `v` after the step.
pub open spec fn move_out(pre: ArenasView, v: ArenasView, m: Move) -> bool {
    &&& pre.next_id <= m.spec_id()
    &&& m.spec_after() == v.writers
    &&& exists|j: int|
        0 <= j < v.flights.len() && (#[trigger] v.flights[j]).id == m.spec_id() && v.flights[j].block == m.spec_block()
            && v.flights[j].from == m.spec_page() && v.flights[j].to == m.spec_to() && v.flights[j].released.is_none()
            && v.flights[j].owner == m.spec_owner() && m.spec_owner() == pre.lessee
            && (!v.flights[j].external ==> holds(v, m.spec_page(), Hold::Live(m.spec_block())))
    &&& match m.spec_to() {
        Location::Page(q) => holds(v, q, Hold::Moving { move_id: m.spec_id() }),
        Location::Tier(_) => true,
    }
}

/// The ledger `cur` partway through the moves answering the question of `pre`: the question
/// taken out, and moves added, each with its new destination range, its flight and its output.
pub open spec fn migrating(pre: ArenasView, cur: ArenasView) -> bool {
    &&& cur == (ArenasView {
        arenas: cur.arenas,
        flights: cur.flights,
        outputs: cur.outputs,
        next_id: cur.next_id,
        question: Question::Idle,
        ..pre
    })
    &&& pre.next_id <= cur.next_id
    &&& spec_ledger_wf(cur)
    &&& cur.arenas.len() == pre.arenas.len()
    &&& forall|b: int| 0 <= b < pre.arenas.len() ==> {
        &&& (#[trigger] cur.arenas[b]).index == pre.arenas[b].index
        &&& cur.arenas[b].medium == pre.arenas[b].medium
        &&& cur.arenas[b].bytes == pre.arenas[b].bytes
        &&& cur.arenas[b].owner == pre.arenas[b].owner
    }
    &&& forall|b: int, x: Held| 0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x) ==> #[trigger] cur.arenas[b].held.contains(x)
    &&& forall|b: int, k: int|
        #![trigger cur.arenas[b].held[k]]
        0 <= b < cur.arenas.len() && 0 <= k < cur.arenas[b].held.len() && !starts_in(
            pre.arenas[b].held,
            cur.arenas[b].held[k].offset,
        ) ==> {
            &&& free_in(pre.arenas[b].held, cur.arenas[b].held[k].offset as int, cur.arenas[b].held[k].bytes as int)
            &&& match cur.arenas[b].held[k].hold {
                Hold::Moving { move_id } => move_id >= pre.next_id && exists|j: int|
                    0 <= j < cur.flights.len() && (#[trigger] cur.flights[j]).id == move_id && cur.flights[j].to
                        == Location::Page(page_of(pre.arenas[b].index, cur.arenas[b].held[k])),
                _ => false,
            }
        }
    &&& cur.flights.len() >= pre.flights.len()
    &&& forall|j: int| 0 <= j < pre.flights.len() ==> #[trigger] cur.flights[j] == pre.flights[j]
    &&& forall|j: int|
        pre.flights.len() <= j < cur.flights.len() ==> (#[trigger] cur.flights[j]).id >= pre.next_id
            && cur.flights[j].released.is_none() && !fixed(pre, cur.flights[j].block)
            && cur.flights[j].owner == pre.lessee
    &&& super::seq_extends(pre.outputs, cur.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < cur.outputs.len() ==> match #[trigger] cur.outputs[k] {
        Output::Move(m) => move_out(pre, cur, m),
        _ => false,
    }
}

/// Holds grow with the ranges an arena holds.
proof fn lemma_holds_grow(v: ArenasView, w: ArenasView, p: Page, h: Hold)
    requires
        holds(v, p, h),
        w.arenas.len() == v.arenas.len(),
        forall|b: int| 0 <= b < v.arenas.len() ==> (#[trigger] w.arenas[b]).index == v.arenas[b].index,
        forall|b: int, x: Held| 0 <= b < v.arenas.len() && v.arenas[b].held.contains(x) ==> #[trigger] w.arenas[b].held.contains(x),
    ensures
        holds(w, p, h),
{
    let (a, k) = choose|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
            && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == h;
    assert(v.arenas[a].held.contains(v.arenas[a].held[k]));
    assert(w.arenas[a].held.contains(v.arenas[a].held[k]));
    let m = choose|m: int| 0 <= m < w.arenas[a].held.len() && w.arenas[a].held[m] == v.arenas[a].held[k];
    assert(at_arena(w, a, p.arena));
}

/// The range a move holds at its destination in an arena.
pub open spec fn moving_range(to: Location, align: u64, fid: u64) -> Held {
    Held { offset: page_in(to).offset, bytes: page_in(to).bytes, align, hold: Hold::Moving { move_id: fid } }
}

/// `c1` is `c0` with one more move under the number `fid`: from the live page `page` of `block`
/// (or an external source page outside `c0`'s arenas when `external`) to `to`, its destination
/// range inserted when `to` is in an arena (at position `qa`), its flight and its output added.
pub open spec fn move_step(
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
) -> bool {
    &&& fid == c0.next_id
    &&& fid < u64::MAX
    &&& (!external ==> holds(c0, page, Hold::Live(block)))
    &&& (external ==> external_arena(c0, page.arena) && is_page(to))
    &&& !fixed(c0, block)
    &&& !moving_from(c0, page)
    &&& align > 0
    &&& is_page(to) ==> {
        &&& at_arena(c0, qa, page_in(to).arena)
        &&& page_in(to).bytes == page.bytes
        &&& page_in(to).bytes > 0
        &&& within(moving_range(to, align, fid), c0.arenas[qa].bytes)
        &&& free_in(c0.arenas[qa].held, page_in(to).offset as int, page_in(to).bytes as int)
    }
    &&& c1 == (ArenasView {
        arenas: c1.arenas,
        flights: c0.flights.push(c1.flights.last()),
        outputs: c0.outputs.push(c1.outputs.last()),
        next_id: (fid + 1) as u64,
        ..c0
    })
    &&& c1.flights.last() == (Flight { id: fid, block, from: page, to, align, released: None, owner: c0.lessee, external })
    &&& match c1.outputs.last() {
        Output::Move(m) => m.spec_id() == fid && m.spec_block() == block && m.spec_page() == page && m.spec_to() == to
            && m.spec_after() == c0.writers && m.spec_owner() == c0.lessee,
        _ => false,
    }
    &&& c1.arenas.len() == c0.arenas.len()
    &&& !is_page(to) ==> c1.arenas == c0.arenas
    &&& is_page(to) ==> {
        &&& forall|b: int| 0 <= b < c0.arenas.len() && b != qa ==> #[trigger] c1.arenas[b] == c0.arenas[b]
        &&& c1.arenas[qa].index == c0.arenas[qa].index
        &&& c1.arenas[qa].medium == c0.arenas[qa].medium
        &&& c1.arenas[qa].bytes == c0.arenas[qa].bytes
        &&& c1.arenas[qa].owner == c0.arenas[qa].owner
        &&& ordered(c1.arenas[qa].held)
        &&& forall|x: Held| #[trigger] c1.arenas[qa].held.contains(x) <==> (c0.arenas[qa].held.contains(x) || x
            == moving_range(to, align, fid))
    }
}

/// Every range of `c0` is held in `c1` at the same arena: holds grow.
pub open spec fn grows(c0: ArenasView, c1: ArenasView) -> bool {
    &&& c1.arenas.len() == c0.arenas.len()
    &&& forall|b: int| 0 <= b < c0.arenas.len() ==> (#[trigger] c1.arenas[b]).index == c0.arenas[b].index
    &&& forall|b: int, x: Held| 0 <= b < c0.arenas.len() && c0.arenas[b].held.contains(x) ==> #[trigger] c1.arenas[b].held.contains(x)
}

/// A move's step keeps I1 and grows the ranges, adding its destination range.
proof fn lemma_move_arenas(
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
)
    requires
        spec_arenas_wf(c0),
        move_step(c0, c1, page, to, block, align, qa, fid, external),
    ensures
        spec_arenas_wf(c1),
        grows(c0, c1),
        forall|b: int, x: Held| #![trigger c1.arenas[b].held.contains(x)]
            0 <= b < c1.arenas.len() && c1.arenas[b].held.contains(x) ==> c0.arenas[b].held.contains(x) || (is_page(to)
                && b == qa && x == moving_range(to, align, fid)),
        is_page(to) ==> holds(c1, page_in(to), Hold::Moving { move_id: fid }),
{
    let n = moving_range(to, align, fid);
    assert forall|b: int, x: Held| 0 <= b < c0.arenas.len() && c0.arenas[b].held.contains(x) implies #[trigger] c1.arenas[b].held.contains(x) by {
        if is_page(to) && b != qa {
            assert(c1.arenas[b] == c0.arenas[b]);
        }
    };
    assert forall|b: int| 0 <= b < c0.arenas.len() implies (#[trigger] c1.arenas[b]).index == c0.arenas[b].index by {
        if is_page(to) && b != qa {
            assert(c1.arenas[b] == c0.arenas[b]);
        }
    };
    assert forall|b: int, x: Held|
        #![trigger c1.arenas[b].held.contains(x)]
        0 <= b < c1.arenas.len() && c1.arenas[b].held.contains(x) implies c0.arenas[b].held.contains(x) || (is_page(to)
        && b == qa && x == n) by {
        if is_page(to) && b != qa {
            assert(c1.arenas[b] == c0.arenas[b]);
        }
    };
    assert forall|b: int| 0 <= b < c1.arenas.len() implies {
        &&& arena_wf((#[trigger] c1.arenas[b]).held, c1.arenas[b].bytes)
        &&& c1.arenas[b].owner == c1.owner
    } by {
        assert(arena_wf(c0.arenas[b].held, c0.arenas[b].bytes));
        if is_page(to) {
            if b == qa {
                assert forall|y: Held| c1.arenas[b].held.contains(y) implies c0.arenas[b].held.contains(y) || seq![n].contains(y) by {
                    if y == n {
                        assert(seq![n][0] == n);
                    }
                };
                assert(bounded(seq![n], c0.arenas[b].bytes)) by {
                    assert forall|i: int| 0 <= i < seq![n].len() implies within(#[trigger] seq![n][i], c0.arenas[b].bytes) by {
                        assert(seq![n][i] == n);
                    };
                };
                lemma_bounded_cover(c1.arenas[b].held, c0.arenas[b].held, seq![n], c0.arenas[b].bytes);
            } else {
                assert(c1.arenas[b] == c0.arenas[b]);
            }
        }
    };
    assert forall|a: int, b: int|
        #![trigger c1.arenas[a], c1.arenas[b]]
        0 <= a < c1.arenas.len() && 0 <= b < c1.arenas.len() && a != b implies c1.arenas[a].index != c1.arenas[b].index by {
        assert(c0.arenas[a].index != c0.arenas[b].index);
    };
    if is_page(to) {
        let q = page_in(to);
        assert(c1.arenas[qa].held.contains(n));
        let m = choose|m: int| 0 <= m < c1.arenas[qa].held.len() && c1.arenas[qa].held[m] == n;
        assert(at_arena(c1, qa, q.arena));
    }
}

/// A move's step issues its number once.
proof fn lemma_move_ids(
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
)
    requires
        spec_ids_wf(c0),
        move_step(c0, c1, page, to, block, align, qa, fid, external),
    ensures
        spec_ids_wf(c1),
{
    let last = c0.flights.len() as int;
    assert(c1.flights[last] == c1.flights.last());
    assert forall|i: int| 0 <= i < c1.retirements.len() implies (#[trigger] c1.retirements[i]).id < c1.next_id by {
        assert(c0.retirements[i].id < c0.next_id);
    };
    assert forall|j: int| 0 <= j < c1.flights.len() implies (#[trigger] c1.flights[j]).id < c1.next_id by {
        if j < last {
            assert(c0.flights[j].id < c0.next_id);
        }
    };
    assert forall|j: int, k: int|
        #![trigger c1.flights[j], c1.flights[k]]
        0 <= j < c1.flights.len() && 0 <= k < c1.flights.len() && j != k implies c1.flights[j].id != c1.flights[k].id
        && c1.flights[j].from != c1.flights[k].from by {
        if j < last && k < last {
            assert(c0.flights[j].id != c0.flights[k].id && c0.flights[j].from != c0.flights[k].from);
        } else if j < last {
            assert(c0.flights[j].id < c0.next_id);
            assert(c0.flights[j].from != page);
        } else {
            assert(c0.flights[k].id < c0.next_id);
            assert(c0.flights[k].from != page);
        }
    };
    assert forall|i: int, j: int|
        #![trigger c1.retirements[i], c1.flights[j]]
        0 <= i < c1.retirements.len() && 0 <= j < c1.flights.len() implies c1.retirements[i].id != c1.flights[j].id by {
        if j < last {
            assert(c0.retirements[i].id != c0.flights[j].id);
        } else {
            assert(c0.retirements[i].id < c0.next_id);
        }
    };
}

/// After a move's step, every move's source and destination are held for it.
proof fn lemma_move_flights(
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
)
    requires
        spec_flights_wf(c0),
        move_step(c0, c1, page, to, block, align, qa, fid, external),
        grows(c0, c1),
        is_page(to) ==> holds(c1, page_in(to), Hold::Moving { move_id: fid }),
    ensures
        spec_flights_wf(c1),
{
    let last = c0.flights.len() as int;
    assert(c1.flights[last] == c1.flights.last());
    assert forall|j: int| 0 <= j < c1.flights.len() implies {
        &&& (!c1.flights[j].external ==> holds(c1, (#[trigger] c1.flights[j]).from, Hold::Live(c1.flights[j].block)))
        &&& (c1.flights[j].external ==> external_arena(c1, c1.flights[j].from.arena))
        &&& match c1.flights[j].to {
            Location::Page(q) => holds(c1, q, Hold::Moving { move_id: c1.flights[j].id }),
            Location::Tier(_) => !c1.flights[j].external,
        }
    } by {
        if j < last {
            let g = c0.flights[j];
            assert(c1.flights[j] == g);
            if !g.external {
                lemma_holds_grow(c0, c1, g.from, Hold::Live(g.block));
            } else {
                assert(external_arena(c0, g.from.arena));
                assert forall|a: int| 0 <= a < c1.arenas.len() implies (#[trigger] c1.arenas[a]).index != g.from.arena by {
                    assert(c0.arenas[a].index == c1.arenas[a].index);
                };
            }
            match g.to {
                Location::Page(q) => {
                    lemma_holds_grow(c0, c1, q, Hold::Moving { move_id: g.id });
                },
                Location::Tier(_) => {},
            }
        } else {
            if !external {
                lemma_holds_grow(c0, c1, page, Hold::Live(block));
            } else {
                assert(external_arena(c0, page.arena));
                assert forall|a: int| 0 <= a < c1.arenas.len() implies (#[trigger] c1.arenas[a]).index != page.arena by {
                    assert(c0.arenas[a].index == c1.arenas[a].index);
                };
            }
        }
    };
}

/// After a move's step, a retired range waits for a retirement and a moving range for its move.
proof fn lemma_move_holds(
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
)
    requires
        spec_holds_wf(c0),
        move_step(c0, c1, page, to, block, align, qa, fid, external),
        forall|b: int, x: Held| #![trigger c1.arenas[b].held.contains(x)]
            0 <= b < c1.arenas.len() && c1.arenas[b].held.contains(x) ==> c0.arenas[b].held.contains(x) || (is_page(to)
                && b == qa && x == moving_range(to, align, fid)),
        grows(c0, c1),
    ensures
        spec_holds_wf(c1),
{
    let last = c0.flights.len() as int;
    assert(c1.flights[last] == c1.flights.last());
    assert forall|b: int, k: int|
        #![trigger c1.arenas[b].held[k]]
        0 <= b < c1.arenas.len() && 0 <= k < c1.arenas[b].held.len() implies match c1.arenas[b].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < c1.retirements.len() && (#[trigger] c1.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|j: int|
            0 <= j < c1.flights.len() && (#[trigger] c1.flights[j]).id == move_id && c1.flights[j].to
                == Location::Page(page_of(c1.arenas[b].index, c1.arenas[b].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = c1.arenas[b].held[k];
        assert(c1.arenas[b].held.contains(x));
        if is_page(to) && b == qa && x == moving_range(to, align, fid) {
            assert(c1.arenas[b].index == page_in(to).arena);
            assert(page_of(c1.arenas[b].index, x) == page_in(to));
            assert(to == Location::Page(page_in(to)));
            assert(c1.flights[last].to == Location::Page(page_of(c1.arenas[b].index, x)));
        } else {
            assert(c0.arenas[b].held.contains(x));
            let i = choose|i: int| 0 <= i < c0.arenas[b].held.len() && c0.arenas[b].held[i] == x;
            match x.hold {
                Hold::Retired { retirement } => {
                    let r = choose|r: int| 0 <= r < c0.retirements.len() && (#[trigger] c0.retirements[r]).id == retirement;
                    assert(c1.retirements[r] == c0.retirements[r]);
                },
                Hold::Moving { move_id } => {
                    let j = choose|j: int|
                        0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).id == move_id && c0.flights[j].to
                            == Location::Page(page_of(c0.arenas[b].index, c0.arenas[b].held[i]));
                    assert(c1.flights[j] == c0.flights[j]);
                },
                _ => {},
            }
        }
    };
}

/// A move's step keeps what the answer's progress states against `pre`.
proof fn lemma_move_progress(
    pre: ArenasView,
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
)
    requires
        migrating(pre, c0),
        move_step(c0, c1, page, to, block, align, qa, fid, external),
        grows(c0, c1),
        forall|b: int, x: Held| #![trigger c1.arenas[b].held.contains(x)]
            0 <= b < c1.arenas.len() && c1.arenas[b].held.contains(x) ==> c0.arenas[b].held.contains(x) || (is_page(to)
                && b == qa && x == moving_range(to, align, fid)),
        is_page(to) ==> holds(c1, page_in(to), Hold::Moving { move_id: fid }),
    ensures
        forall|b: int, x: Held| 0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x) ==> #[trigger] c1.arenas[b].held.contains(x),
        forall|b: int, k: int|
            #![trigger c1.arenas[b].held[k]]
            0 <= b < c1.arenas.len() && 0 <= k < c1.arenas[b].held.len() && !starts_in(
                pre.arenas[b].held,
                c1.arenas[b].held[k].offset,
            ) ==> {
                &&& free_in(pre.arenas[b].held, c1.arenas[b].held[k].offset as int, c1.arenas[b].held[k].bytes as int)
                &&& match c1.arenas[b].held[k].hold {
                    Hold::Moving { move_id } => move_id >= pre.next_id && exists|j: int|
                        0 <= j < c1.flights.len() && (#[trigger] c1.flights[j]).id == move_id && c1.flights[j].to
                            == Location::Page(page_of(pre.arenas[b].index, c1.arenas[b].held[k])),
                    _ => false,
                }
            },
        forall|j: int| 0 <= j < pre.flights.len() ==> #[trigger] c1.flights[j] == pre.flights[j],
        forall|j: int|
            pre.flights.len() <= j < c1.flights.len() ==> (#[trigger] c1.flights[j]).id >= pre.next_id
                && c1.flights[j].released.is_none(),
        super::seq_extends(pre.outputs, c1.outputs),
        forall|k: int| pre.outputs.len() <= k < c1.outputs.len() ==> match #[trigger] c1.outputs[k] {
            Output::Move(m) => move_out(pre, c1, m),
            _ => false,
        },
{
    // The arenas' and the holds' parts of the ledger's invariant (`migrating` states it of `c0`)
    // and the order of an arena's ranges are read by none of these facts: hidden, they are not
    // instantiated over every pair of ranges the proof names. The moves' and the numbers' parts
    // stay, for the moves the outputs name.
    hide(spec_arenas_wf);
    hide(spec_holds_wf);
    hide(ordered);
    let n = moving_range(to, align, fid);
    let last = c0.flights.len() as int;
    assert(c1.flights[last] == c1.flights.last());
    assert forall|b: int, x: Held| 0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x) implies #[trigger] c1.arenas[b].held.contains(x) by {
        assert(c0.arenas[b].held.contains(x));
    };
    assert forall|b: int, k: int|
        #![trigger c1.arenas[b].held[k]]
        0 <= b < c1.arenas.len() && 0 <= k < c1.arenas[b].held.len() && !starts_in(pre.arenas[b].held, c1.arenas[b].held[k].offset)
        implies {
        &&& free_in(pre.arenas[b].held, c1.arenas[b].held[k].offset as int, c1.arenas[b].held[k].bytes as int)
        &&& match c1.arenas[b].held[k].hold {
            Hold::Moving { move_id } => move_id >= pre.next_id && exists|j: int|
                0 <= j < c1.flights.len() && (#[trigger] c1.flights[j]).id == move_id && c1.flights[j].to
                    == Location::Page(page_of(pre.arenas[b].index, c1.arenas[b].held[k])),
            _ => false,
        }
    } by {
        let x = c1.arenas[b].held[k];
        assert(c1.arenas[b].held.contains(x));
        if is_page(to) && b == qa && x == n {
            // `n` is free in `c0`, which holds every range of `pre`.
            assert forall|i: int| 0 <= i < pre.arenas[b].held.len() implies apart(#[trigger] pre.arenas[b].held[i], n.offset as int, n.bytes as int) by {
                assert(pre.arenas[b].held.contains(pre.arenas[b].held[i]));
                assert(c0.arenas[b].held.contains(pre.arenas[b].held[i]));
                let m = choose|m: int| 0 <= m < c0.arenas[b].held.len() && c0.arenas[b].held[m] == pre.arenas[b].held[i];
                assert(apart(c0.arenas[b].held[m], n.offset as int, n.bytes as int));
            };
            assert(c1.flights[last].to == Location::Page(page_of(pre.arenas[b].index, x)));
        } else {
            assert(c0.arenas[b].held.contains(x));
            let i = choose|i: int| 0 <= i < c0.arenas[b].held.len() && c0.arenas[b].held[i] == x;
            match x.hold {
                Hold::Moving { move_id } => {
                    let j = choose|j: int|
                        0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).id == move_id && c0.flights[j].to
                            == Location::Page(page_of(pre.arenas[b].index, c0.arenas[b].held[i]));
                    assert(c1.flights[j] == c0.flights[j]);
                },
                _ => {},
            }
        }
    };
    assert forall|j: int| 0 <= j < pre.flights.len() implies #[trigger] c1.flights[j] == pre.flights[j] by {
        assert(c1.flights[j] == c0.flights[j]);
    };
    assert forall|j: int| pre.flights.len() <= j < c1.flights.len() implies (#[trigger] c1.flights[j]).id >= pre.next_id
        && c1.flights[j].released.is_none() by {
        if j < last {
            assert(c1.flights[j] == c0.flights[j]);
        }
    };
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] c1.outputs[i] == pre.outputs[i] by {
        assert(c1.outputs[i] == c0.outputs[i]);
    };
    assert forall|k: int| pre.outputs.len() <= k < c1.outputs.len() implies match #[trigger] c1.outputs[k] {
        Output::Move(m) => move_out(pre, c1, m),
        _ => false,
    } by {
        if k < c0.outputs.len() {
            assert(c1.outputs[k] == c0.outputs[k]);
            match c0.outputs[k] {
                Output::Move(m) => {
                    assert(move_out(pre, c0, m));
                    match m.spec_to() {
                        Location::Page(q) => {
                            lemma_holds_grow(c0, c1, q, Hold::Moving { move_id: m.spec_id() });
                        },
                        Location::Tier(_) => {},
                    }
                    let j = choose|j: int|
                        0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).id == m.spec_id() && c0.flights[j].block
                            == m.spec_block() && c0.flights[j].from == m.spec_page() && c0.flights[j].to == m.spec_to()
                            && c0.flights[j].released.is_none() && c0.flights[j].owner == m.spec_owner()
                            && (!c0.flights[j].external ==> holds(c0, m.spec_page(), Hold::Live(m.spec_block())));
                    assert(c1.flights[j] == c0.flights[j]);
                    if !c0.flights[j].external {
                        lemma_holds_grow(c0, c1, m.spec_page(), Hold::Live(m.spec_block()));
                    }
                },
                _ => {},
            }
        } else {
            assert(c1.outputs[k] == c1.outputs.last());
            assert(c1.flights[last].id == fid);
            if !external {
                lemma_holds_grow(c0, c1, page, Hold::Live(block));
            }
        }
    };
}

/// One accepted move keeps the progress of the answer: its destination range inserted, its flight
/// and its output added under the number `fid`.
proof fn lemma_move_started(
    pre: ArenasView,
    c0: ArenasView,
    c1: ArenasView,
    page: Page,
    to: Location,
    block: BlockId,
    align: u64,
    qa: int,
    fid: u64,
    external: bool,
)
    requires
        migrating(pre, c0),
        move_step(c0, c1, page, to, block, align, qa, fid, external),
    ensures
        migrating(pre, c1),
{
    lemma_move_arenas(c0, c1, page, to, block, align, qa, fid, external);
    lemma_move_ids(c0, c1, page, to, block, align, qa, fid, external);
    lemma_move_flights(c0, c1, page, to, block, align, qa, fid, external);
    lemma_move_holds(c0, c1, page, to, block, align, qa, fid, external);
    lemma_move_progress(pre, c0, c1, page, to, block, align, qa, fid, external);
    assert forall|b: int| 0 <= b < pre.arenas.len() implies {
        &&& (#[trigger] c1.arenas[b]).index == pre.arenas[b].index
        &&& c1.arenas[b].medium == pre.arenas[b].medium
        &&& c1.arenas[b].bytes == pre.arenas[b].bytes
        &&& c1.arenas[b].owner == pre.arenas[b].owner
    } by {
        if is_page(to) && b != qa {
            assert(c1.arenas[b] == c0.arenas[b]);
        }
    };
}

/// The moves of an answered `migrate` question are a step of the ledger, and keep its invariant.
proof fn lemma_migrated_done(pre: ArenasView, c: ArenasView, s1: ArenasView, post: ArenasView, mig: Migrated, retry: Seq<Demand>)
    requires
        spec_inv(pre),
        match pre.question {
            Question::Migrate { id, retry: r, .. } => id == mig.spec_id() && r@ == retry,
            _ => false,
        },
        migrating(pre, c),
        s1 == (ArenasView { refusals: s1.refusals, outputs: s1.outputs, ..c }),
        c.refusals <= s1.refusals,
        super::seq_extends(c.outputs, s1.outputs),
        forall|k: int| c.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
            Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
            Output::Refused(r) => r.spec_count() > 0,
            _ => false,
        },
        // The question, closed or turned into the episode's wait.
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        post.flights == s1.flights,
        post.completed == s1.completed,
        post.writers == s1.writers,
        post.owner == s1.owner,
        post.lessee == s1.lessee,
        post.names == s1.names,
        post.lessee_open == s1.lessee_open,
        s1.refusals <= post.refusals,
        s1.next_id <= post.next_id,
        super::seq_extends(s1.outputs, post.outputs),
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
        forall|k: int| s1.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, Input::Migrated(mig), #[trigger] post.outputs[k]),
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Migrated(mig)),
{
    let input = Input::Migrated(mig);
    assert(post.arenas == c.arenas && post.flights == c.flights && post.retirements == pre.retirements);
    assert(spec_ledger_wf(c));
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] post.outputs[i] == pre.outputs[i] by {
        assert(post.outputs[i] == s1.outputs[i]);
        assert(s1.outputs[i] == c.outputs[i]);
    };
    // Numbers below the next one.
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(c.retirements[i].id < c.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(c.flights[j].id < c.next_id);
    };
    lemma_records_same(pre, post, input);
    // Every range kept.
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(pre.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    // Ranges placed: moving destinations of new moves.
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() && !starts_in(pre.arenas[a].held, post.arenas[a].held[k].offset)
        implies fresh_one(pre, post, input, a, post.arenas[a].held[k]) by {
        assert(c.arenas[a].held[k] == post.arenas[a].held[k]);
    };
    // The flights the moves added.
    assert forall|i: int| 0 <= i < pre.flights.len() implies post.flights.contains(#[trigger] pre.flights[i]) by {
        assert(post.flights[i] == pre.flights[i]);
    };
    assert forall|k: int| 0 <= k < post.flights.len() implies pre.flights.contains(#[trigger] post.flights[k]) || (
    post.flights[k].id >= pre.next_id && post.flights[k].released.is_none() && !fixed(pre, post.flights[k].block)
        && post.flights[k].owner == pre.lessee) by {
        if k < pre.flights.len() {
            assert(post.flights[k] == pre.flights[k]);
        }
    };
    // Outputs.
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
        if k < c.outputs.len() {
            assert(post.outputs[k] == c.outputs[k]);
            match c.outputs[k] {
                Output::Move(m) => {
                    assert(move_out(pre, c, m));
                },
                _ => {},
            }
        } else if k < s1.outputs.len() {
            assert(post.outputs[k] == s1.outputs[k]);
            match s1.outputs[k] {
                Output::Fixed(f) => {
                    assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                        post,
                        #[trigger] f.spec_pages()[j],
                        f.spec_fixed(),
                    ) by {
                        lemma_stated_same(c, post, f.spec_pages()[j], f.spec_fixed());
                    };
                },
                _ => {},
            }
        }
    };
}

/// The moves of an answered `publish` question are a step of the ledger, and keep its invariant.
#[verifier::spinoff_prover]
proof fn lemma_answered_publish_done(
    pre: ArenasView,
    c: ArenasView,
    s1: ArenasView,
    post: ArenasView,
    ans: Answered,
    demands: Seq<Demand>,
    refused: u64,
)
    requires
        spec_inv(pre),
        match pre.question {
            Question::Publish { id, demands: ds } => id == ans.spec_id() && ds@ == demands,
            _ => false,
        },
        migrating(pre, c),
        s1 == (ArenasView { refusals: s1.refusals, outputs: s1.outputs, ..c }),
        c.refusals <= s1.refusals,
        (exists|i: int| 0 <= i < demands.len() && i < ans.spec_offsets().len()
            && breaks(pre, #[trigger] demands[i], ans.spec_offsets()[i]))
            ==> refused > 0,
        refused > 0 ==> (s1.refusals > pre.refusals || pre.refusals == u64::MAX),
        super::seq_extends(c.outputs, s1.outputs),
        forall|k: int| c.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
            Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
            Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
            Output::Unpublished(_) => true,
            Output::Refused(r) => r.spec_count() > 0,
            _ => false,
        },
        // The question, closed.
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        post.flights == s1.flights,
        post.completed == s1.completed,
        post.writers == s1.writers,
        post.owner == s1.owner,
        post.lessee == s1.lessee,
        post.names == s1.names,
        post.lessee_open == s1.lessee_open,
        s1.refusals <= post.refusals,
        s1.next_id <= post.next_id,
        super::seq_extends(s1.outputs, post.outputs),
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
        forall|k: int| s1.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, Input::Answered(ans), #[trigger] post.outputs[k]),
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Answered(ans)),
{
    let input = Input::Answered(ans);
    assert(post.arenas == c.arenas && post.flights == c.flights && post.retirements == pre.retirements);
    assert(spec_ledger_wf(c));
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] post.outputs[i] == pre.outputs[i] by {
        assert(post.outputs[i] == s1.outputs[i]);
        assert(s1.outputs[i] == c.outputs[i]);
    };
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(c.retirements[i].id < c.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(c.flights[j].id < c.next_id);
    };
    lemma_records_same(pre, post, input);
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(pre.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() && !starts_in(pre.arenas[a].held, post.arenas[a].held[k].offset)
        implies fresh_one(pre, post, input, a, post.arenas[a].held[k]) by {
        assert(c.arenas[a].held[k] == post.arenas[a].held[k]);
    };
    assert forall|i: int| 0 <= i < pre.flights.len() implies post.flights.contains(#[trigger] pre.flights[i]) by {
        assert(post.flights[i] == pre.flights[i]);
    };
    assert forall|k: int| 0 <= k < post.flights.len() implies pre.flights.contains(#[trigger] post.flights[k]) || (
    post.flights[k].id >= pre.next_id && post.flights[k].released.is_none() && !fixed(pre, post.flights[k].block)
        && post.flights[k].owner == pre.lessee) by {
        if k < pre.flights.len() {
            assert(post.flights[k] == pre.flights[k]);
        }
    };
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
        if k < c.outputs.len() {
            assert(post.outputs[k] == c.outputs[k]);
            match c.outputs[k] {
                Output::Move(m) => {
                    assert(move_out(pre, c, m));
                },
                _ => {},
            }
        } else if k < s1.outputs.len() {
            assert(post.outputs[k] == s1.outputs[k]);
            match s1.outputs[k] {
                Output::Fixed(f) => {
                    assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                        post,
                        #[trigger] f.spec_pages()[j],
                        f.spec_fixed(),
                    ) by {
                        lemma_stated_same(c, post, f.spec_pages()[j], f.spec_fixed());
                    };
                },
                Output::Deallocate(d) => {
                    assert forall|j: int| 0 <= j < d.spec_pages().len() implies free_page(post, #[trigger] d.spec_pages()[j]) by {
                        let p = d.spec_pages()[j];
                        assert(free_page(c, p));
                        assert forall|a: int| #[trigger] at_arena(post, a, p.arena) implies free_in(
                            post.arenas[a].held,
                            p.offset as int,
                            p.bytes as int,
                        ) by {
                            assert(at_arena(c, a, p.arena));
                        };
                    };
                },
                _ => {},
            }
        }
    };
}

/// The range `x` of the arena at position `p` is a live page of a demand of `demands`.
pub open spec fn of_demand(v: ArenasView, p: int, x: Held, demands: Seq<Demand>) -> bool {
    exists|d: int|
        0 <= d < demands.len() && x.hold == Hold::Live((#[trigger] demands[d]).block) && demands[d].arena
            == v.arenas[p].index && demands[d].bytes == x.bytes && demands[d].align == x.align
}

/// What an answer has staged so far, per arena: the ranges it accepted (`temp`) and those of
/// blocks it could not place whole (`undone`), each ordered and inside the arena, apart from each
/// other and from what the arena holds; every accepted range a live page of a demand.
pub open spec fn staged(v: ArenasView, temp: Seq<Vec<Held>>, undone: Seq<Vec<Held>>, demands: Seq<Demand>) -> bool {
    &&& temp.len() == v.arenas.len()
    &&& undone.len() == v.arenas.len()
    &&& forall|p: int|
        #![trigger temp[p]@]
        #![trigger undone[p]@]
        0 <= p < v.arenas.len() ==> {
        &&& ordered(temp[p]@)
        &&& ordered(undone[p]@)
        &&& bounded(temp[p]@, v.arenas[p].bytes)
        &&& bounded(undone[p]@, v.arenas[p].bytes)
        &&& apart_all(v.arenas[p].held, temp[p]@)
        &&& apart_all(v.arenas[p].held, undone[p]@)
        &&& apart_all(temp[p]@, undone[p]@)
    }
    &&& forall|p: int, x: Held| 0 <= p < v.arenas.len() && (#[trigger] temp[p]@.contains(x)) ==> of_demand(v, p, x, demands)
}

/// The page is held in `temp` as a live page of `block`.
pub open spec fn staged_page(v: ArenasView, temp: Seq<Vec<Held>>, page: Page, block: BlockId) -> bool {
    exists|p: int, x: Held|
        #![trigger temp[p]@.contains(x)]
        0 <= p < temp.len() && at_arena(v, p, page.arena) && temp[p]@.contains(x) && x.offset == page.offset && x.bytes
            == page.bytes && x.hold == Hold::Live(block)
}

/// Every page of every `Place` the answer made so far is staged.
pub open spec fn placed_staged(v: ArenasView, temp: Seq<Vec<Held>>, placed: Seq<Place>) -> bool {
    forall|q: int, j: int|
        0 <= q < placed.len() && 0 <= j < placed[q].spec_pages().len() ==> staged_page(
            v,
            temp,
            #[trigger] placed[q].spec_pages()[j],
            placed[q].spec_block(),
        )
}

/// A candidate range of the run of `block`: at position `p`, inside its arena at its alignment,
/// free in what the arena holds and in what the answer staged, a live page of a demand.
pub open spec fn candidate_ok(
    v: ArenasView,
    temp: Seq<Vec<Held>>,
    undone: Seq<Vec<Held>>,
    demands: Seq<Demand>,
    block: BlockId,
    c: (usize, Held),
) -> bool {
    let (p, e) = c;
    &&& p < v.arenas.len()
    &&& e.bytes > 0
    &&& within(e, v.arenas[p as int].bytes)
    &&& free_in(v.arenas[p as int].held, e.offset as int, e.bytes as int)
    &&& free_in(temp[p as int]@, e.offset as int, e.bytes as int)
    &&& free_in(undone[p as int]@, e.offset as int, e.bytes as int)
    &&& e.hold == Hold::Live(block)
    &&& of_demand(v, p as int, e, demands)
}

/// The candidates of a run, each ok and apart from the others in its arena.
pub open spec fn run_ok(
    v: ArenasView,
    temp: Seq<Vec<Held>>,
    undone: Seq<Vec<Held>>,
    demands: Seq<Demand>,
    block: BlockId,
    run: Seq<(usize, Held)>,
) -> bool {
    &&& forall|j: int| 0 <= j < run.len() ==> candidate_ok(v, temp, undone, demands, block, #[trigger] run[j])
    &&& forall|j: int, k: int|
        #![trigger run[j], run[k]]
        0 <= j < run.len() && 0 <= k < run.len() && j != k && run[j].0 == run[k].0 ==> apart(
            run[j].1,
            run[k].1.offset as int,
            run[k].1.bytes as int,
        )
}

/// Some offset of the first `n` demands breaks I1 against what the arenas hold.
pub open spec fn some_broken(v: ArenasView, demands: Seq<Demand>, offsets: Seq<Option<u64>>, n: int) -> bool {
    exists|i: int| 0 <= i < n && i < demands.len() && i < offsets.len() && breaks(v, #[trigger] demands[i], offsets[i])
}

/// The page is the page of a range the answer undid.
pub open spec fn undone_page(v: ArenasView, undone: Seq<Vec<Held>>, page: Page) -> bool {
    exists|p: int, x: Held|
        #![trigger undone[p]@.contains(x)]
        0 <= p < undone.len() && p < v.arenas.len() && undone[p]@.contains(x) && page == page_of(v.arenas[p].index, x)
}

/// Staging a run's candidates into `target` (the accepted or the undone ranges) adds exactly them.
pub open spec fn staged_run(t0: Seq<Vec<Held>>, t1: Seq<Vec<Held>>, run: Seq<(usize, Held)>) -> bool {
    &&& t1.len() == t0.len()
    &&& forall|p: int| 0 <= p < t1.len() ==> ordered(#[trigger] t1[p]@)
    &&& forall|p: int, x: Held|
        0 <= p < t1.len() ==> (#[trigger] t1[p]@.contains(x) <==> (t0[p]@.contains(x) || exists|j: int|
            0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x))
}

/// Staging a run into the accepted ranges keeps what the answer staged, and stages its pages.
proof fn lemma_stage_accepted(
    v: ArenasView,
    temp0: Seq<Vec<Held>>,
    temp1: Seq<Vec<Held>>,
    undone: Seq<Vec<Held>>,
    demands: Seq<Demand>,
    block: BlockId,
    run: Seq<(usize, Held)>,
    placed: Seq<Place>,
)
    requires
        staged(v, temp0, undone, demands),
        run_ok(v, temp0, undone, demands, block, run),
        staged_run(temp0, temp1, run),
        placed_staged(v, temp0, placed),
    ensures
        staged(v, temp1, undone, demands),
        placed_staged(v, temp1, placed),
        forall|j: int| 0 <= j < run.len() ==> staged_page(v, temp1, page_of(v.arenas[run[j].0 as int].index, #[trigger] run[j].1), block),
{
    assert forall|p: int| 0 <= p < v.arenas.len() implies {
        &&& ordered(#[trigger] temp1[p]@)
        &&& ordered(undone[p]@)
        &&& bounded(temp1[p]@, v.arenas[p].bytes)
        &&& bounded(undone[p]@, v.arenas[p].bytes)
        &&& apart_all(v.arenas[p].held, temp1[p]@)
        &&& apart_all(v.arenas[p].held, undone[p]@)
        &&& apart_all(temp1[p]@, undone[p]@)
    } by {
        assert(ordered(temp0[p]@));
        assert forall|i: int| 0 <= i < temp1[p]@.len() implies within(#[trigger] temp1[p]@[i], v.arenas[p].bytes) by {
            let x = temp1[p]@[i];
            assert(temp1[p]@.contains(x));
            if temp0[p]@.contains(x) {
                let k = choose|k: int| 0 <= k < temp0[p]@.len() && temp0[p]@[k] == x;
                assert(within(temp0[p]@[k], v.arenas[p].bytes));
            } else {
                let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
                assert(candidate_ok(v, temp0, undone, demands, block, run[j]));
            }
        };
        assert forall|a: int, b: int|
            #![trigger v.arenas[p].held[a], temp1[p]@[b]]
            0 <= a < v.arenas[p].held.len() && 0 <= b < temp1[p]@.len() implies apart(
            v.arenas[p].held[a],
            temp1[p]@[b].offset as int,
            temp1[p]@[b].bytes as int,
        ) by {
            let x = temp1[p]@[b];
            assert(temp1[p]@.contains(x));
            if temp0[p]@.contains(x) {
                let k = choose|k: int| 0 <= k < temp0[p]@.len() && temp0[p]@[k] == x;
                assert(apart(v.arenas[p].held[a], temp0[p]@[k].offset as int, temp0[p]@[k].bytes as int));
            } else {
                let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
                assert(candidate_ok(v, temp0, undone, demands, block, run[j]));
                assert(apart(v.arenas[p].held[a], x.offset as int, x.bytes as int));
            }
        };
        assert forall|a: int, b: int|
            #![trigger temp1[p]@[a], undone[p]@[b]]
            0 <= a < temp1[p]@.len() && 0 <= b < undone[p]@.len() implies apart(
            temp1[p]@[a],
            undone[p]@[b].offset as int,
            undone[p]@[b].bytes as int,
        ) by {
            let x = temp1[p]@[a];
            assert(temp1[p]@.contains(x));
            if temp0[p]@.contains(x) {
                let k = choose|k: int| 0 <= k < temp0[p]@.len() && temp0[p]@[k] == x;
                assert(apart(temp0[p]@[k], undone[p]@[b].offset as int, undone[p]@[b].bytes as int));
            } else {
                let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
                assert(candidate_ok(v, temp0, undone, demands, block, run[j]));
                assert(apart(undone[p]@[b], x.offset as int, x.bytes as int));
            }
        };
    };
    assert forall|p: int, x: Held| 0 <= p < v.arenas.len() && (#[trigger] temp1[p]@.contains(x)) implies of_demand(v, p, x, demands) by {
        if !temp0[p]@.contains(x) {
            let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
            assert(candidate_ok(v, temp0, undone, demands, block, run[j]));
        }
    };
    assert forall|q: int, j: int|
        0 <= q < placed.len() && 0 <= j < placed[q].spec_pages().len() implies staged_page(
        v,
        temp1,
        #[trigger] placed[q].spec_pages()[j],
        placed[q].spec_block(),
    ) by {
        let page = placed[q].spec_pages()[j];
        let (p, x) = choose|p: int, x: Held|
            #![trigger temp0[p]@.contains(x)]
            0 <= p < temp0.len() && at_arena(v, p, page.arena) && temp0[p]@.contains(x) && x.offset == page.offset
                && x.bytes == page.bytes && x.hold == Hold::Live(placed[q].spec_block());
        assert(temp1[p]@.contains(x));
    };
    assert forall|j: int| 0 <= j < run.len() implies staged_page(v, temp1, page_of(v.arenas[run[j].0 as int].index, #[trigger] run[j].1), block) by {
        let p = run[j].0 as int;
        assert(candidate_ok(v, temp0, undone, demands, block, run[j]));
        assert(temp1[p]@.contains(run[j].1));
        assert(at_arena(v, p, page_of(v.arenas[p].index, run[j].1).arena));
    };
}

/// Staging a run into the undone ranges keeps what the answer staged.
proof fn lemma_stage_undone(
    v: ArenasView,
    temp: Seq<Vec<Held>>,
    undone0: Seq<Vec<Held>>,
    undone1: Seq<Vec<Held>>,
    demands: Seq<Demand>,
    block: BlockId,
    run: Seq<(usize, Held)>,
)
    requires
        staged(v, temp, undone0, demands),
        run_ok(v, temp, undone0, demands, block, run),
        staged_run(undone0, undone1, run),
    ensures
        staged(v, temp, undone1, demands),
{
    assert forall|p: int| 0 <= p < v.arenas.len() implies {
        &&& ordered(#[trigger] temp[p]@)
        &&& ordered(undone1[p]@)
        &&& bounded(temp[p]@, v.arenas[p].bytes)
        &&& bounded(undone1[p]@, v.arenas[p].bytes)
        &&& apart_all(v.arenas[p].held, temp[p]@)
        &&& apart_all(v.arenas[p].held, undone1[p]@)
        &&& apart_all(temp[p]@, undone1[p]@)
    } by {
        assert(ordered(temp[p]@));
        assert forall|i: int| 0 <= i < undone1[p]@.len() implies within(#[trigger] undone1[p]@[i], v.arenas[p].bytes) by {
            let x = undone1[p]@[i];
            assert(undone1[p]@.contains(x));
            if undone0[p]@.contains(x) {
                let k = choose|k: int| 0 <= k < undone0[p]@.len() && undone0[p]@[k] == x;
                assert(within(undone0[p]@[k], v.arenas[p].bytes));
            } else {
                let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
                assert(candidate_ok(v, temp, undone0, demands, block, run[j]));
            }
        };
        assert forall|a: int, b: int|
            #![trigger v.arenas[p].held[a], undone1[p]@[b]]
            0 <= a < v.arenas[p].held.len() && 0 <= b < undone1[p]@.len() implies apart(
            v.arenas[p].held[a],
            undone1[p]@[b].offset as int,
            undone1[p]@[b].bytes as int,
        ) by {
            let x = undone1[p]@[b];
            assert(undone1[p]@.contains(x));
            if undone0[p]@.contains(x) {
                let k = choose|k: int| 0 <= k < undone0[p]@.len() && undone0[p]@[k] == x;
                assert(apart(v.arenas[p].held[a], undone0[p]@[k].offset as int, undone0[p]@[k].bytes as int));
            } else {
                let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
                assert(candidate_ok(v, temp, undone0, demands, block, run[j]));
                assert(apart(v.arenas[p].held[a], x.offset as int, x.bytes as int));
            }
        };
        assert forall|a: int, b: int|
            #![trigger temp[p]@[a], undone1[p]@[b]]
            0 <= a < temp[p]@.len() && 0 <= b < undone1[p]@.len() implies apart(
            temp[p]@[a],
            undone1[p]@[b].offset as int,
            undone1[p]@[b].bytes as int,
        ) by {
            let x = undone1[p]@[b];
            assert(undone1[p]@.contains(x));
            if undone0[p]@.contains(x) {
                let k = choose|k: int| 0 <= k < undone0[p]@.len() && undone0[p]@[k] == x;
                assert(apart(temp[p]@[a], undone0[p]@[k].offset as int, undone0[p]@[k].bytes as int));
            } else {
                let j = choose|j: int| 0 <= j < run.len() && run[j].0 == p && (#[trigger] run[j]).1 == x;
                assert(candidate_ok(v, temp, undone0, demands, block, run[j]));
                assert(apart(temp[p]@[a], x.offset as int, x.bytes as int));
            }
        };
    };
}

/// The ledger `m` once the answer's accepted ranges are merged into the arenas of `pre`.
pub open spec fn merged(pre: ArenasView, m: ArenasView, temp: Seq<Vec<Held>>) -> bool {
    &&& m.arenas.len() == pre.arenas.len()
    &&& forall|b: int| 0 <= b < pre.arenas.len() ==> {
        &&& (#[trigger] m.arenas[b]).index == pre.arenas[b].index
        &&& m.arenas[b].medium == pre.arenas[b].medium
        &&& m.arenas[b].bytes == pre.arenas[b].bytes
        &&& m.arenas[b].owner == pre.arenas[b].owner
        &&& arena_wf(m.arenas[b].held, m.arenas[b].bytes)
    }
    &&& forall|b: int, x: Held|
        0 <= b < pre.arenas.len() ==> (#[trigger] m.arenas[b].held.contains(x) <==> (pre.arenas[b].held.contains(x)
            || temp[b]@.contains(x)))
}

/// A page staged for a block is live for it once the answer's ranges are merged.
proof fn lemma_staged_holds(pre: ArenasView, m: ArenasView, temp: Seq<Vec<Held>>, page: Page, block: BlockId)
    requires
        merged(pre, m, temp),
        staged_page(pre, temp, page, block),
    ensures
        holds(m, page, Hold::Live(block)),
{
    let (p, x) = choose|p: int, x: Held|
        #![trigger temp[p]@.contains(x)]
        0 <= p < temp.len() && at_arena(pre, p, page.arena) && temp[p]@.contains(x) && x.offset == page.offset
            && x.bytes == page.bytes && x.hold == Hold::Live(block);
    assert(m.arenas[p].held.contains(x));
    let n = choose|n: int| 0 <= n < m.arenas[p].held.len() && m.arenas[p].held[n] == x;
    assert(at_arena(m, p, page.arena));
}

/// An answered `allocate` question is a step of the ledger, and keeps its invariant.
proof fn lemma_answered_done(
    pre: ArenasView,
    m: ArenasView,
    o: ArenasView,
    post: ArenasView,
    ans: Answered,
    demands: Seq<Demand>,
    second: bool,
    temp: Seq<Vec<Held>>,
    undone: Seq<Vec<Held>>,
    refused: u64,
)
    requires
        spec_inv(pre),
        match pre.question {
            Question::Allocate { id, demands: d, second: s } => id == ans.spec_id() && d@ == demands && s == second,
            _ => false,
        },
        staged(pre, temp, undone, demands),
        some_broken(pre, demands, ans.spec_offsets(), demands.len() as int) ==> refused > 0,
        m == (ArenasView { arenas: m.arenas, question: Question::Idle, ..pre }),
        merged(pre, m, temp),
        o == (ArenasView { refusals: o.refusals, outputs: o.outputs, ..m }),
        refused > 0 ==> (o.refusals > pre.refusals || pre.refusals == u64::MAX),
        pre.refusals <= o.refusals,
        super::seq_extends(m.outputs, o.outputs),
        forall|k: int| m.outputs.len() <= k < o.outputs.len() ==> match #[trigger] o.outputs[k] {
            Output::Place(pl) => forall|j: int| 0 <= j < pl.spec_pages().len() ==> staged_page(pre, temp, #[trigger] pl.spec_pages()[j], pl.spec_block()),
            Output::Fixed(f) => f.spec_owner() == m.lessee && forall|j: int|
                0 <= j < f.spec_pages().len() ==> stated_fixity(m, #[trigger] f.spec_pages()[j], f.spec_fixed()),
            Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> undone_page(pre, undone, #[trigger] d.spec_pages()[j]),
            Output::Refused(r) => r.spec_count() > 0,
            _ => false,
        },
        // The question: closed, or the episode goes on with `migrate`, or it ends short.
        post.arenas == o.arenas,
        post.retirements == o.retirements,
        post.flights == o.flights,
        post.completed == o.completed,
        post.writers == o.writers,
        post.owner == o.owner,
        post.lessee == o.lessee,
        post.names == o.names,
        post.lessee_open == o.lessee_open,
        o.refusals <= post.refusals,
        o.next_id <= post.next_id,
        super::seq_extends(o.outputs, post.outputs),
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
        forall|k: int| o.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, Input::Answered(ans), #[trigger] post.outputs[k]),
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Answered(ans)),
{
    let input = Input::Answered(ans);
    assert(post.retirements == pre.retirements && post.flights == pre.flights);
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] post.outputs[i] == pre.outputs[i] by {
        assert(post.outputs[i] == o.outputs[i]);
        assert(o.outputs[i] == m.outputs[i]);
    };
    assert forall|b: int| 0 <= b < pre.arenas.len() implies {
        &&& (#[trigger] post.arenas[b]).index == pre.arenas[b].index
        &&& post.arenas[b].medium == pre.arenas[b].medium
        &&& post.arenas[b].bytes == pre.arenas[b].bytes
        &&& post.arenas[b].owner == pre.arenas[b].owner
    } by {
        assert(post.arenas[b] == m.arenas[b]);
    };
    // I1.
    assert forall|a: int| 0 <= a < post.arenas.len() implies {
        &&& arena_wf((#[trigger] post.arenas[a]).held, post.arenas[a].bytes)
        &&& post.arenas[a].owner == post.owner
    } by {
        assert(post.arenas[a] == m.arenas[a]);
    };
    assert forall|a: int, b: int|
        #![trigger post.arenas[a], post.arenas[b]]
        0 <= a < post.arenas.len() && 0 <= b < post.arenas.len() && a != b implies post.arenas[a].index
        != post.arenas[b].index by {
        assert(pre.arenas[a].index != pre.arenas[b].index);
    };
    // Every range kept; every placed range a live page of an asked demand, in free bytes.
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(pre, post, input, a, pre.arenas[a].held[i]) by {
        assert(pre.arenas[a].held.contains(pre.arenas[a].held[i]));
        assert(m.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() && !starts_in(pre.arenas[a].held, post.arenas[a].held[k].offset)
        implies fresh_one(pre, post, input, a, post.arenas[a].held[k]) by {
        let x = post.arenas[a].held[k];
        assert(m.arenas[a].held.contains(x));
        if pre.arenas[a].held.contains(x) {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == x;
            assert(pre.arenas[a].held[i].offset == x.offset);
        }
        assert(temp[a]@.contains(x));
        let t = choose|t: int| 0 <= t < temp[a]@.len() && temp[a]@[t] == x;
        assert forall|i: int| 0 <= i < pre.arenas[a].held.len() implies apart(#[trigger] pre.arenas[a].held[i], x.offset as int, x.bytes as int) by {
            assert(apart(pre.arenas[a].held[i], temp[a]@[t].offset as int, temp[a]@[t].bytes as int));
        };
        assert(of_demand(pre, a, x, demands));
    };
    // The invariant.
    assert forall|p: Page, h: Hold| holds(pre, p, h) implies #[trigger] holds(post, p, h) by {
        let (a, k) = choose|a: int, k: int|
            #![trigger pre.arenas[a].held[k]]
            at_arena(pre, a, p.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset == p.offset
                && pre.arenas[a].held[k].bytes == p.bytes && pre.arenas[a].held[k].hold == h;
        assert(pre.arenas[a].held.contains(pre.arenas[a].held[k]));
        assert(post.arenas[a].held.contains(pre.arenas[a].held[k]));
        let n = choose|n: int| 0 <= n < post.arenas[a].held.len() && post.arenas[a].held[n] == pre.arenas[a].held[k];
        assert(at_arena(post, a, p.arena));
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies {
        &&& (!post.flights[j].external ==> holds(post, (#[trigger] post.flights[j]).from, Hold::Live(post.flights[j].block)))
        &&& (post.flights[j].external ==> external_arena(post, post.flights[j].from.arena))
        &&& match post.flights[j].to {
            Location::Page(q) => holds(post, q, Hold::Moving { move_id: post.flights[j].id }),
            Location::Tier(_) => !post.flights[j].external,
        }
    } by {
        if !pre.flights[j].external {
            assert(holds(pre, pre.flights[j].from, Hold::Live(pre.flights[j].block)));
        } else {
            assert(external_arena(pre, pre.flights[j].from.arena));
            assert forall|a: int| 0 <= a < post.arenas.len() implies (#[trigger] post.arenas[a]).index != pre.flights[j].from.arena by {
                assert(pre.arenas[a].index == post.arenas[a].index);
            };
        }
        match pre.flights[j].to {
            Location::Page(q) => {
                assert(holds(pre, q, Hold::Moving { move_id: pre.flights[j].id }));
            },
            Location::Tier(_) => {},
        }
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies match post.arenas[a].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < post.retirements.len() && (#[trigger] post.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|j: int|
            0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = post.arenas[a].held[k];
        assert(m.arenas[a].held.contains(x));
        if pre.arenas[a].held.contains(x) {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == x;
            assert(pre.arenas[a].held[i] == x);
        } else {
            assert(temp[a]@.contains(x));
            assert(of_demand(pre, a, x, demands));
        }
    };
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(pre.retirements[i].id < pre.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(pre.flights[j].id < pre.next_id);
    };
    lemma_records_same(pre, post, input);
    // The outputs.
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
        if k < o.outputs.len() {
            assert(post.outputs[k] == o.outputs[k]);
            match o.outputs[k] {
                Output::Place(pl) => {
                    assert forall|j: int| 0 <= j < pl.spec_pages().len() implies holds(post, #[trigger] pl.spec_pages()[j], Hold::Live(pl.spec_block())) by {
                        let page = pl.spec_pages()[j];
                        assert(staged_page(pre, temp, page, pl.spec_block()));
                        let (p, x) = choose|p: int, x: Held|
                            #![trigger temp[p]@.contains(x)]
                            0 <= p < temp.len() && at_arena(pre, p, page.arena) && temp[p]@.contains(x) && x.offset
                                == page.offset && x.bytes == page.bytes && x.hold == Hold::Live(pl.spec_block());
                        assert(post.arenas[p].held.contains(x));
                        let n = choose|n: int| 0 <= n < post.arenas[p].held.len() && post.arenas[p].held[n] == x;
                        assert(at_arena(post, p, page.arena));
                    };
                },
                Output::Fixed(f) => {
                    assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                        post,
                        #[trigger] f.spec_pages()[j],
                        f.spec_fixed(),
                    ) by {
                        lemma_stated_same(m, post, f.spec_pages()[j], f.spec_fixed());
                    };
                },
                Output::Deallocate(d) => {
                    assert forall|j: int| 0 <= j < d.spec_pages().len() implies free_page(post, #[trigger] d.spec_pages()[j]) by {
                        let page = d.spec_pages()[j];
                        assert(undone_page(pre, undone, page));
                        let (p, x) = choose|p: int, x: Held|
                            #![trigger undone[p]@.contains(x)]
                            0 <= p < undone.len() && p < pre.arenas.len() && undone[p]@.contains(x) && page == page_of(pre.arenas[p].index, x);
                        let u = choose|u: int| 0 <= u < undone[p]@.len() && undone[p]@[u] == x;
                        assert forall|c: int| #[trigger] at_arena(post, c, page.arena) implies free_in(
                            post.arenas[c].held,
                            page.offset as int,
                            page.bytes as int,
                        ) by {
                            assert(at_arena(pre, c, page.arena));
                            assert(at_arena(pre, p, page.arena));
                            lemma_arena_unique(pre, c, p, page.arena);
                            assert(ordered(undone[p]@));
                            assert(apart_all(pre.arenas[p].held, undone[p]@));
                            assert(apart_all(temp[p]@, undone[p]@));
                            assert forall|i: int| 0 <= i < post.arenas[c].held.len() implies apart(#[trigger] post.arenas[c].held[i], page.offset as int, page.bytes as int) by {
                                let y = post.arenas[c].held[i];
                                assert(m.arenas[c].held.contains(y));
                                if pre.arenas[c].held.contains(y) {
                                    let r = choose|r: int| 0 <= r < pre.arenas[c].held.len() && pre.arenas[c].held[r] == y;
                                    assert(apart(pre.arenas[c].held[r], undone[p]@[u].offset as int, undone[p]@[u].bytes as int));
                                } else {
                                    let r = choose|r: int| 0 <= r < temp[c]@.len() && temp[c]@[r] == y;
                                    assert(apart(temp[c]@[r], undone[p]@[u].offset as int, undone[p]@[u].bytes as int));
                                }
                            };
                        };
                    };
                },
                _ => {},
            }
        }
    };
    // Counted refusals.
    if some_broken(pre, demands, ans.spec_offsets(), demands.len() as int) {
        assert(refused > 0);
    }
}

// ---------------------------------------------------------------------------------------------
// Names: the queue pairs whose tables name a block, and the fixity they make
// ---------------------------------------------------------------------------------------------

/// Names kept keep a fixed block fixed while the lessee stays.
proof fn lemma_fixed_kept(pre: Map<BlockId, Vec<QueueId>>, post: Map<BlockId, Vec<QueueId>>, lessee: QueueId, b: BlockId)
    requires
        names_kept(pre, post),
        fixed_by(pre, lessee, b),
    ensures
        fixed_by(post, lessee, b),
{
    let q = choose|q: QueueId| #[trigger] names_has(pre, b, q) && fixes(q, lessee);
    assert(names_has(post, b, q));
}

/// A move's end that also states the fixity of live pages is still a move's end.
proof fn lemma_end_fixed(
    pre: ArenasView,
    s1: ArenasView,
    s2: ArenasView,
    f: Finished,
    fl: Flight,
    j: int,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
)
    requires
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        fixity_stated(s1, s2, s1),
        s2 == (ArenasView { outputs: s2.outputs, ..s1 }),
    ensures
        move_ended(pre, s2, f, fl, j, sa, src, da, dst),
{
    assert forall|k: int| pre.outputs.len() <= k < s2.outputs.len() implies match #[trigger] s2.outputs[k] {
        Output::Deallocate(d) => is_page(fl.to) && !f.spec_ok() && d.spec_pages() == seq![page_in(fl.to)],
        Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && r.spec_block() == fl.block && r.spec_from()
            == fl.from && r.spec_to() == fl.to,
        Output::ExternalEnded(e) => fl.external && (!f.spec_ok() || fl.released.is_some()) && e.spec_block() == fl.block
            && e.spec_from() == fl.from && e.spec_released() == fl.released.is_some(),
        Output::Fixed(x) => x.spec_owner() == pre.lessee && forall|i: int|
            0 <= i < x.spec_pages().len() ==> stated_fixity(s2, #[trigger] x.spec_pages()[i], x.spec_fixed()),
        _ => false,
    } by {
        if k < s1.outputs.len() {
            assert(s2.outputs[k] == s1.outputs[k]);
        }
        match s2.outputs[k] {
            Output::Fixed(x) => {
                assert forall|i: int| 0 <= i < x.spec_pages().len() implies stated_fixity(
                    s2,
                    #[trigger] x.spec_pages()[i],
                    x.spec_fixed(),
                ) by {
                    lemma_stated_same(s1, s2, x.spec_pages()[i], x.spec_fixed());
                };
            },
            _ => {},
        }
    };
    assert(super::seq_extends(pre.outputs, s2.outputs));
    if is_page(fl.to) && !f.spec_ok() {
        assert(deallocated(pre, s2, page_in(fl.to))) by {
            assert(deallocated(pre, s1, page_in(fl.to)));
            let k = choose|k: int| pre.outputs.len() <= k < s1.outputs.len() && match #[trigger] s1.outputs[k] {
                Output::Deallocate(d) => d.spec_pages().contains(page_in(fl.to)),
                _ => false,
            };
            assert(s2.outputs[k] == s1.outputs[k]);
        };
    }
}

/// The fixity stated of a page holds of every ledger with the same arenas, names, lessee and
/// flights.
proof fn lemma_stated_same(v: ArenasView, w: ArenasView, p: Page, fixed: bool)
    requires
        stated_fixity(v, p, fixed),
        w.arenas == v.arenas,
        w.names == v.names,
        w.lessee == v.lessee,
        w.flights == v.flights,
    ensures
        stated_fixity(w, p, fixed),
{
    if fixed {
        if exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p)) {
            let b = choose|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p));
            let (a, k) = choose|a: int, k: int|
                #![trigger v.arenas[a].held[k]]
                at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                    && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
            assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
            assert(at_arena(w, a, p.arena));
            assert(holds(w, p, Hold::Live(b)));
            if moving_from(v, p) {
                let j = choose|j: int| 0 <= j < v.flights.len() && (#[trigger] v.flights[j]).from == p;
                assert(w.flights[j] == v.flights[j]);
                assert(moving_from(w, p));
            }
        } else if exists|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r }) {
            let r = choose|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r });
            let (a, k) = choose|a: int, k: int|
                #![trigger v.arenas[a].held[k]]
                at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                    && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Retired { retirement: r };
            assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
            assert(at_arena(w, a, p.arena));
            assert(holds(w, p, Hold::Retired { retirement: r }));
        } else {
            let m = choose|m: u64| #[trigger] holds(v, p, Hold::Moving { move_id: m });
            let (a, k) = choose|a: int, k: int|
                #![trigger v.arenas[a].held[k]]
                at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                    && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Moving { move_id: m };
            assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
            assert(at_arena(w, a, p.arena));
            assert(holds(w, p, Hold::Moving { move_id: m }));
        }
    } else {
        let b = choose|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && !fixed_by(v.names, v.lessee, b) && !moving_from(v, p);
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
        assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
        assert(at_arena(w, a, p.arena));
        assert(holds(w, p, Hold::Live(b)));
        if moving_from(w, p) {
            let j = choose|j: int| 0 <= j < w.flights.len() && (#[trigger] w.flights[j]).from == p;
            assert(v.flights[j] == w.flights[j]);
            assert(moving_from(v, p));
        }
    }
}

/// Adding a flight and inserting a `Hold::Moving` destination preserves `stated_fixity(v, p, true)`.
proof fn lemma_stated_fixed_preserved_by_move(v: ArenasView, w: ArenasView, p: Page)
    requires
        stated_fixity(v, p, true),
        w.arenas.len() == v.arenas.len(),
        w.names == v.names,
        w.lessee == v.lessee,
        forall|a: int| 0 <= a < v.arenas.len() ==> (#[trigger] w.arenas[a]).index == v.arenas[a].index,
        forall|a: int, x: Held| 0 <= a < v.arenas.len() && v.arenas[a].held.contains(x) ==> #[trigger] w.arenas[a].held.contains(x),
        forall|j: int| 0 <= j < v.flights.len() ==> w.flights.contains(#[trigger] v.flights[j]),
    ensures
        stated_fixity(w, p, true),
{
    if exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p)) {
        let b = choose|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p));
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
        let x = v.arenas[a].held[k];
        assert(v.arenas[a].held.contains(x));
        assert(w.arenas[a].held.contains(x));
        let kk = choose|kk: int| 0 <= kk < w.arenas[a].held.len() && w.arenas[a].held[kk] == x;
        assert(at_arena(w, a, p.arena));
        assert(w.arenas[a].held[kk] == x);
        assert(holds(w, p, Hold::Live(b)));
        if moving_from(v, p) {
            let j = choose|j: int| 0 <= j < v.flights.len() && (#[trigger] v.flights[j]).from == p;
            assert(w.flights.contains(v.flights[j]));
            let jj = choose|jj: int| 0 <= jj < w.flights.len() && w.flights[jj] == v.flights[j];
            assert(w.flights[jj].from == p);
            assert(moving_from(w, p));
        }
    } else if exists|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r }) {
        let r = choose|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r });
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Retired { retirement: r };
        let x = v.arenas[a].held[k];
        assert(v.arenas[a].held.contains(x));
        assert(w.arenas[a].held.contains(x));
        let kk = choose|kk: int| 0 <= kk < w.arenas[a].held.len() && w.arenas[a].held[kk] == x;
        assert(at_arena(w, a, p.arena));
        assert(w.arenas[a].held[kk] == x);
        assert(holds(w, p, Hold::Retired { retirement: r }));
    } else {
        let m = choose|m: u64| #[trigger] holds(v, p, Hold::Moving { move_id: m });
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Moving { move_id: m };
        let x = v.arenas[a].held[k];
        assert(v.arenas[a].held.contains(x));
        assert(w.arenas[a].held.contains(x));
        let kk = choose|kk: int| 0 <= kk < w.arenas[a].held.len() && w.arenas[a].held[kk] == x;
        assert(at_arena(w, a, p.arena));
        assert(w.arenas[a].held[kk] == x);
        assert(holds(w, p, Hold::Moving { move_id: m }));
    }
}

/// Two ledgers with the same names name the same blocks.
proof fn lemma_named_same(v: ArenasView, w: ArenasView)
    requires
        v.names == w.names,
    ensures
        forall|b: BlockId, q: QueueId|
            #![trigger named(v, b, q)]
            #![trigger named(w, b, q)]
            named(v, b, q) == named(w, b, q),
{
}

/// A page live for block `b` makes `b` a live block.
proof fn lemma_holds_live(v: ArenasView, p: Page, b: BlockId)
    requires
        holds(v, p, Hold::Live(b)),
    ensures
        live_block(v, b),
{
    let (a, k) = choose|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
            && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
    assert(v.arenas[a].held[k].hold == Hold::Live(b));
}

/// Every output `v` queued after those of `v0` states the fixity of live pages, as `emitted_one`
/// states it of a ledger with the arenas, names and lessee of `s`.
pub open spec fn fixity_stated(v0: ArenasView, v: ArenasView, s: ArenasView) -> bool {
    &&& super::seq_extends(v0.outputs, v.outputs)
    &&& forall|k: int| v0.outputs.len() <= k < v.outputs.len() ==> match #[trigger] v.outputs[k] {
        Output::Fixed(f) => f.spec_owner() == s.lessee && forall|j: int|
            0 <= j < f.spec_pages().len() ==> stated_fixity(s, #[trigger] f.spec_pages()[j], f.spec_fixed()),
        _ => false,
    }
}

/// Statements of fixity queued one after another.
proof fn lemma_fixity_chain(v0: ArenasView, v1: ArenasView, v2: ArenasView, s: ArenasView)
    requires
        fixity_stated(v0, v1, s),
        fixity_stated(v1, v2, s),
    ensures
        fixity_stated(v0, v2, s),
{
    assert forall|k: int| v0.outputs.len() <= k < v2.outputs.len() implies match #[trigger] v2.outputs[k] {
        Output::Fixed(f) => f.spec_owner() == s.lessee && forall|j: int|
            0 <= j < f.spec_pages().len() ==> stated_fixity(s, #[trigger] f.spec_pages()[j], f.spec_fixed()),
        _ => false,
    } by {
        if k < v1.outputs.len() {
            assert(v2.outputs[k] == v1.outputs[k]);
        }
    };
}

/// The statements of fixity queued in `v` after `v0` are outputs of a step to `post`, whose
/// arenas, names and lessee are those of `s`, as `emitted_one` states them.
proof fn lemma_fixity_emitted(v0: ArenasView, v: ArenasView, s: ArenasView, pre: ArenasView, post: ArenasView, input: Input)
    requires
        fixity_stated(v0, v, s),
        super::seq_extends(v.outputs, post.outputs),
        post.arenas == s.arenas,
        post.names == s.names,
        post.lessee == s.lessee,
        post.flights == s.flights,
    ensures
        forall|k: int| v0.outputs.len() <= k < v.outputs.len() ==> emitted_one(pre, post, input, #[trigger] post.outputs[k]),
{
    assert forall|k: int| v0.outputs.len() <= k < v.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
        assert(post.outputs[k] == v.outputs[k]);
        match v.outputs[k] {
            Output::Fixed(f) => {
                assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                    post,
                    #[trigger] f.spec_pages()[j],
                    f.spec_fixed(),
                ) by {
                    lemma_stated_same(s, post, f.spec_pages()[j], f.spec_fixed());
                };
            },
            _ => {},
        }
    };
}

/// Some entry of `pages` is of block `b`.
pub open spec fn lists_block(pages: Seq<(BlockId, Page)>, b: BlockId) -> bool {
    exists|i: int| 0 <= i < pages.len() && (#[trigger] pages[i]).0 == b
}

/// Whether `queues` holds `queue`.
fn contains_queue(queues: &Vec<QueueId>, queue: QueueId) -> (yes: bool)
    ensures
        yes == queues@.contains(queue),
{
    let mut i: usize = 0;
    while i < queues.len()
        invariant
            0 <= i <= queues@.len(),
            forall|j: int| 0 <= j < i ==> queues@[j] != queue,
        decreases queues@.len() - i,
    {
        let q = queues[i];
        if q.0 == queue.0 && q.1 == queue.1 {
            proof {
                assert(queues@[i as int] == queue);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether a queue pair whose name fixes block `b` while `lessee` holds the lease names it in
/// `names` ([`fixed_by`]): O(1) for the block, then the few queue pairs that name it.
fn fixed_in(names: &DenseMap<BlockId, Vec<QueueId>>, lessee: QueueId, b: BlockId) -> (yes: bool)
    requires
        names.wf(),
    ensures
        yes == fixed_by(names.map_view(), lessee, b),
{
    match names.get(&b) {
        None => false,
        Some(queues) => {
            let mut i: usize = 0;
            while i < queues.len()
                invariant
                    0 <= i <= queues@.len(),
                    names.wf(),
                    names.dom_spec().contains(b),
                    *queues == names.map_view()[b],
                    forall|j: int| 0 <= j < i ==> !fixes(queues@[j], lessee),
                decreases queues@.len() - i,
            {
                let q = queues[i];
                if q.0 != lessee.0 || q.1 != lessee.1 {
                    proof {
                        assert(queues@[i as int] == q);
                        assert(queues@.contains(q));
                        assert(names.map_view()[b]@.contains(q));
                        assert(names_has(names.map_view(), b, q));
                    }
                    return true;
                }
                i = i + 1;
            }
            proof {
                assert forall|q: QueueId| #[trigger] names_has(names.map_view(), b, q) implies !fixes(q, lessee) by {
                    let j = choose|j: int| 0 <= j < queues@.len() && queues@[j] == q;
                };
            }
            false
        },
    }
}

/// Names block `block` for queue pair `queue` in `names`, unless it already does.
fn name_block(names: &mut DenseMap<BlockId, Vec<QueueId>>, block: BlockId, queue: QueueId)
    requires
        old(names).wf(),
    ensures
        final(names).wf(),
        forall|b: BlockId, q: QueueId| #[trigger] names_has(final(names).map_view(), b, q) <==> (names_has(
            old(names).map_view(),
            b,
            q,
        ) || (b == block && q == queue)),
{
    let ghost m0 = names.map_view();
    let mut queues = match names.remove(&block) {
        Some(queues) => queues,
        None => Vec::new(),
    };
    let ghost m1 = names.map_view();
    proof {
        assert(m1 == m0.remove(block));
        assert forall|q: QueueId| queues@.contains(q) <==> names_has(m0, block, q) by {};
    }
    let had = contains_queue(&queues, queue);
    let ghost q0 = queues@;
    if !had {
        queues.push(queue);
    }
    let ghost listed = queues@;
    proof {
        assert forall|q: QueueId| listed.contains(q) <==> (names_has(m0, block, q) || q == queue) by {
            if had {
                assert(listed == q0);
                assert(q0.contains(queue));
            } else {
                assert(listed == q0.push(queue));
                if listed.contains(q) {
                    let j = choose|j: int| 0 <= j < listed.len() && listed[j] == q;
                    if j < q0.len() {
                        assert(q0[j] == q);
                        assert(q0.contains(q));
                    }
                }
                if q0.contains(q) {
                    let j = choose|j: int| 0 <= j < q0.len() && q0[j] == q;
                    assert(listed[j] == q);
                }
                if q == queue {
                    assert(listed[q0.len() as int] == queue);
                }
            }
        };
    }
    let _ = names.insert(block, queues);
    proof {
        let m = names.map_view();
        assert(m == m1.insert(block, m[block]));
        assert(m[block]@ == listed);
        assert forall|b: BlockId, q: QueueId| #[trigger] names_has(m, b, q) <==> (names_has(m0, b, q) || (b == block
            && q == queue)) by {
            if b != block {
                assert(m.dom().contains(b) == m0.dom().contains(b));
                if m0.dom().contains(b) {
                    assert(m[b] == m0[b]);
                }
            }
        };
    }
}

/// Removes `queue`'s name on `block` from `names`.
fn unname_block(names: &mut DenseMap<BlockId, Vec<QueueId>>, block: BlockId, queue: QueueId)
    requires
        old(names).wf(),
    ensures
        final(names).wf(),
        forall|b: BlockId, q: QueueId| #[trigger] names_has(final(names).map_view(), b, q) <==> (names_has(
            old(names).map_view(),
            b,
            q,
        ) && !(b == block && q == queue)),
{
    let ghost m0 = names.map_view();
    let queues = match names.remove(&block) {
        Some(queues) => queues,
        None => {
            proof {
                assert(!m0.dom().contains(block));
            }
            return;
        },
    };
    let ghost m1 = names.map_view();
    proof {
        assert(m1 == m0.remove(block));
        assert forall|q: QueueId| queues@.contains(q) <==> names_has(m0, block, q) by {};
    }
    let mut left: Vec<QueueId> = Vec::new();
    let mut k: usize = 0;
    while k < queues.len()
        invariant
            0 <= k <= queues@.len(),
            forall|q: QueueId| left@.contains(q) <==> (exists|j: int| 0 <= j < k && queues@[j] == q) && q != queue,
        decreases queues@.len() - k,
    {
        let q = queues[k];
        let ghost before = left@;
        if q.0 != queue.0 || q.1 != queue.1 {
            left.push(q);
        }
        proof {
            assert forall|x: QueueId| left@.contains(x) <==> (exists|j: int| 0 <= j < k + 1 && queues@[j] == x) && x != queue by {
                if left@.contains(x) && !before.contains(x) {
                    let j = choose|j: int| 0 <= j < left@.len() && left@[j] == x;
                    assert(j == before.len());
                    assert(queues@[k as int] == x);
                }
                if before.contains(x) {
                    let j = choose|j: int| 0 <= j < before.len() && before[j] == x;
                    assert(left@[j] == x);
                }
                if (exists|j: int| 0 <= j < k + 1 && queues@[j] == x) && x != queue {
                    let j = choose|j: int| 0 <= j < k + 1 && queues@[j] == x;
                    if j == k {
                        assert(left@[left@.len() - 1] == x);
                    } else {
                        assert(before.contains(x));
                        let m = choose|m: int| 0 <= m < before.len() && before[m] == x;
                        assert(left@[m] == x);
                    }
                }
            };
        }
        k = k + 1;
    }
    let ghost listed = left@;
    proof {
        assert forall|q: QueueId| listed.contains(q) <==> (names_has(m0, block, q) && q != queue) by {
            if queues@.contains(q) {
                let j = choose|j: int| 0 <= j < queues@.len() && queues@[j] == q;
            }
        };
    }
    if left.len() > 0 {
        let _ = names.insert(block, left);
    }
    proof {
        let m = names.map_view();
        assert forall|b: BlockId, q: QueueId| #[trigger] names_has(m, b, q) <==> (names_has(m0, b, q) && !(b == block
            && q == queue)) by {
            if b != block {
                assert(m.dom().contains(b) == m0.dom().contains(b));
                if m0.dom().contains(b) {
                    assert(m[b] == m0[b]);
                }
            } else {
                if listed.len() > 0 {
                    assert(m == m1.insert(block, m[block]));
                    assert(m[block]@ == listed);
                } else {
                    assert(m == m1);
                    assert(!m.dom().contains(block));
                    if names_has(m0, block, q) && q != queue {
                        assert(listed.contains(q));
                    }
                }
            }
        };
    }
}

/// The names of `names` but those of the queue pairs of `client` ([`survives_close`]).
fn names_without(names: &DenseMap<BlockId, Vec<QueueId>>, client: ClientId) -> (kept: DenseMap<BlockId, Vec<QueueId>>)
    requires
        names.wf(),
    ensures
        kept.wf(),
        forall|b: BlockId, q: QueueId| #[trigger] names_has(kept.map_view(), b, q) <==> (names_has(names.map_view(), b, q)
            && survives_close(q, client)),
{
    let mut kept: DenseMap<BlockId, Vec<QueueId>> = DenseMap::new();
    proof {
        names.lemma_wf_facts();
    }
    let mut i: usize = 0;
    while i < names.len()
        invariant
            names.wf(),
            kept.wf(),
            0 <= i <= names.keys_spec().len(),
            names.vals_spec().len() == names.keys_spec().len(),
            forall|x: int, y: int|
                0 <= x < names.keys_spec().len() && 0 <= y < names.keys_spec().len() && x != y ==> names.keys_spec()[x]
                    != names.keys_spec()[y],
            forall|b: BlockId, q: QueueId| #[trigger] names_has(kept.map_view(), b, q) ==> names_has(names.map_view(), b, q)
                && q.0 != client,
            forall|j: int, q: QueueId|
                #![trigger names.vals_spec()[j]@.contains(q)]
                0 <= j < i && names.vals_spec()[j]@.contains(q) && q.0 != client ==> names_has(
                    kept.map_view(),
                    names.keys_spec()[j],
                    q,
                ),
            forall|b: BlockId| #[trigger] kept.map_view().dom().contains(b) ==> exists|j: int|
                0 <= j < i && names.keys_spec()[j] == b,
        decreases names.keys_spec().len() - i,
    {
        let b = *names.key_at(i);
        let queues = names.val_at(i);
        proof {
            names.lemma_map_view_at(i as int);
        }
        let mut left: Vec<QueueId> = Vec::new();
        let mut k: usize = 0;
        while k < queues.len()
            invariant
                0 <= k <= queues@.len(),
                forall|q: QueueId| left@.contains(q) <==> (exists|j: int| 0 <= j < k && queues@[j] == q) && q.0 != client,
            decreases queues@.len() - k,
        {
            let q = queues[k];
            let ghost before = left@;
            let keep = q.0 != client;
            if keep {
                left.push(q);
            }
            proof {
                assert forall|x: QueueId| left@.contains(x) <==> (exists|j: int| 0 <= j < k + 1 && queues@[j] == x) && x.0 != client by {
                    if left@.contains(x) && !before.contains(x) {
                        let j = choose|j: int| 0 <= j < left@.len() && left@[j] == x;
                        assert(j == before.len());
                        assert(queues@[k as int] == x);
                    }
                    if before.contains(x) {
                        let j = choose|j: int| 0 <= j < before.len() && before[j] == x;
                        assert(left@[j] == x);
                    }
                    if (exists|j: int| 0 <= j < k + 1 && queues@[j] == x) && x.0 != client {
                        let j = choose|j: int| 0 <= j < k + 1 && queues@[j] == x;
                        if j == k {
                            assert(left@[left@.len() - 1] == x);
                        } else {
                            assert(before.contains(x));
                            let m = choose|m: int| 0 <= m < before.len() && before[m] == x;
                            assert(left@[m] == x);
                        }
                    }
                };
            }
            k = k + 1;
        }
        proof {
            assert forall|q: QueueId| left@.contains(q) <==> (queues@.contains(q) && q.0 != client) by {
                if queues@.contains(q) {
                    let j = choose|j: int| 0 <= j < queues@.len() && queues@[j] == q;
                }
            };
            assert(names.map_view()[b] == *queues);
            assert(names.map_view().dom().contains(b));
            assert forall|q: QueueId| left@.contains(q) implies names_has(names.map_view(), b, q) && q.0 != client by {};
        }
        if left.len() > 0 {
            let ghost before = kept.map_view();
            let ghost listed = left@;
            let _ = kept.insert(b, left);
            proof {
                let m = kept.map_view();
                assert(m == before.insert(b, m[b]));
                assert(m[b]@ == listed);
                assert forall|c: BlockId, q: QueueId| #[trigger] names_has(m, c, q) implies names_has(names.map_view(), c, q)
                    && q.0 != client by {
                    if c != b {
                        assert(names_has(before, c, q));
                    }
                };
                assert(!before.dom().contains(b)) by {
                    if before.dom().contains(b) {
                        let j = choose|j: int| 0 <= j < i && names.keys_spec()[j] == b;
                        assert(names.keys_spec()[j] == names.keys_spec()[i as int]);
                    }
                };
            }
        } else {
            proof {
                assert forall|q: QueueId| !(queues@.contains(q) && q.0 != client) by {
                    if queues@.contains(q) && q.0 != client {
                        assert(left@.contains(q));
                    }
                };
            }
        }
        i = i + 1;
    }
    proof {
        assert forall|b: BlockId, q: QueueId| names_has(names.map_view(), b, q) && q.0 != client implies #[trigger] names_has(
            kept.map_view(),
            b,
            q,
        ) by {
            assert(names.dom_spec().contains(b));
            let j = choose|j: int| 0 <= j < names.keys_spec().len() && names.keys_spec()[j] == b;
            names.lemma_map_view_at(j);
            assert(names.vals_spec()[j]@.contains(q));
        };
    }
    kept
}

impl Arenas {
    /// Whether block `b` is fixed: a queue pair other than the lessee names it ([`fixed`]).
    fn is_fixed(&self, b: BlockId) -> (yes: bool)
        requires
            self.names.wf(),
        ensures
            yes == fixed(self.view(), b),
    {
        fixed_in(&self.names, self.lessee, b)
    }

    /// Every live range of the arenas, as its block and its page.
    fn live_pages(&self) -> (pages: Vec<(BlockId, Page)>)
        requires
            spec_arenas_wf(self.view()),
        ensures
            forall|i: int| 0 <= i < pages@.len() ==> holds(self.view(), (#[trigger] pages@[i]).1, Hold::Live(pages@[i].0)),
            forall|b: BlockId| #[trigger] live_block(self.view(), b) ==> lists_block(pages@, b),
    {
        let ghost v = self.view();
        let mut pages: Vec<(BlockId, Page)> = Vec::new();
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                v == self.view(),
                spec_arenas_wf(v),
                v.arenas.len() == self.arenas@.len(),
                forall|i: int| 0 <= i < pages@.len() ==> holds(v, (#[trigger] pages@[i]).1, Hold::Live(pages@[i].0)),
                forall|x: int, k: int|
                    #![trigger v.arenas[x].held[k]]
                    0 <= x < a && 0 <= k < v.arenas[x].held.len() ==> match v.arenas[x].held[k].hold {
                        Hold::Live(b) => lists_block(pages@, b),
                        _ => true,
                    },
            decreases self.arenas@.len() - a,
        {
            proof {
                assert(self.arenas@[a as int].view() == v.arenas[a as int]);
                assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
            }
            let index = self.arenas[a].index;
            let held = self.arenas[a].held.to_vec();
            let mut k: usize = 0;
            while k < held.len()
                invariant
                    0 <= a < self.arenas@.len(),
                    0 <= k <= held@.len(),
                    v == self.view(),
                    v.arenas.len() == self.arenas@.len(),
                    v.arenas[a as int].held == held@,
                    v.arenas[a as int].index == index,
                    forall|i: int| 0 <= i < pages@.len() ==> holds(v, (#[trigger] pages@[i]).1, Hold::Live(pages@[i].0)),
                    forall|x: int, j: int|
                        #![trigger v.arenas[x].held[j]]
                        0 <= x < a && 0 <= j < v.arenas[x].held.len() ==> match v.arenas[x].held[j].hold {
                            Hold::Live(b) => lists_block(pages@, b),
                            _ => true,
                        },
                    forall|j: int|
                        0 <= j < k ==> match (#[trigger] v.arenas[a as int].held[j]).hold {
                            Hold::Live(b) => lists_block(pages@, b),
                            _ => true,
                        },
                decreases held@.len() - k,
            {
                let ghost before = pages@;
                if let Hold::Live(b) = held[k].hold {
                    let page = page_of_exec(index, held[k]);
                    pages.push((b, page));
                    proof {
                        assert(v.arenas[a as int].held[k as int] == held@[k as int]);
                        assert(at_arena(v, a as int, page.arena));
                        assert(holds(v, page, Hold::Live(b)));
                        assert(pages@[before.len() as int] == (b, page));
                        assert forall|i: int| 0 <= i < pages@.len() implies holds(v, (#[trigger] pages@[i]).1, Hold::Live(pages@[i].0)) by {
                            if i < before.len() {
                                assert(pages@[i] == before[i]);
                            }
                        };
                        assert forall|c: BlockId| lists_block(before, c) implies lists_block(pages@, c) by {
                            let i = choose|i: int| 0 <= i < before.len() && (#[trigger] before[i]).0 == c;
                            assert(pages@[i] == before[i]);
                        };
                        assert(lists_block(pages@, b));
                    }
                }
                k = k + 1;
            }
            a = a + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] live_block(v, b) implies lists_block(pages@, b) by {
                let (x, k) = choose|x: int, k: int|
                    #![trigger v.arenas[x].held[k]]
                    0 <= x < v.arenas.len() && 0 <= k < v.arenas[x].held.len() && v.arenas[x].held[k].hold == Hold::Live(b);
            };
        }
        pages
    }

    /// The live pages of `blocks`, each fixed.
    fn pages_of(&self, blocks: &Vec<BlockId>) -> (pages: Vec<Page>)
        requires
            spec_arenas_wf(self.view()),
            forall|k: int| 0 <= k < blocks@.len() ==> fixed(self.view(), #[trigger] blocks@[k]),
        ensures
            forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(self.view(), #[trigger] pages@[j], true),
    {
        let live = self.live_pages();
        let mut pages: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                forall|n: int| 0 <= n < live@.len() ==> holds(self.view(), (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
                forall|k: int| 0 <= k < blocks@.len() ==> fixed(self.view(), #[trigger] blocks@[k]),
                forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(self.view(), #[trigger] pages@[j], true),
            decreases live@.len() - i,
        {
            let (b, page) = live[i];
            if contains_block(blocks, b) {
                let ghost before = pages@;
                pages.push(page);
                proof {
                    let k = choose|k: int| 0 <= k < blocks@.len() && blocks@[k] == b;
                    assert(fixed(self.view(), blocks@[k]));
                    assert(holds(self.view(), live@[i as int].1, Hold::Live(live@[i as int].0)));
                    assert(stated_fixity(self.view(), page, true));
                    assert forall|j: int| 0 <= j < pages@.len() implies stated_fixity(self.view(), #[trigger] pages@[j], true) by {
                        if j < before.len() {
                            assert(pages@[j] == before[j]);
                        }
                    };
                }
            }
            i = i + 1;
        }
        pages
    }

    /// Every non-live range (`Hold::Retired` or `Hold::Moving`) of the arenas: each is fixed.
    #[allow(unused_variables)]
    fn non_live_pages(&self) -> (pages: Vec<Page>)
        requires
            spec_arenas_wf(self.view()),
        ensures
            forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(self.view(), #[trigger] pages@[j], true),
    {
        let ghost v = self.view();
        let mut pages: Vec<Page> = Vec::new();
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                v == self.view(),
                spec_arenas_wf(v),
                v.arenas.len() == self.arenas@.len(),
                forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(v, #[trigger] pages@[j], true),
            decreases self.arenas@.len() - a,
        {
            proof {
                assert(self.arenas@[a as int].view() == v.arenas[a as int]);
                assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
            }
            let index = self.arenas[a].index;
            let held = self.arenas[a].held.to_vec();
            let mut k: usize = 0;
            while k < held.len()
                invariant
                    0 <= a < self.arenas@.len(),
                    0 <= k <= held@.len(),
                    v == self.view(),
                    v.arenas.len() == self.arenas@.len(),
                    v.arenas[a as int].held == held@,
                    v.arenas[a as int].index == index,
                    forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(v, #[trigger] pages@[j], true),
                decreases held@.len() - k,
            {
                let ghost before = pages@;
                match held[k].hold {
                    Hold::Retired { retirement } => {
                        let page = page_of_exec(index, held[k]);
                        pages.push(page);
                        proof {
                            assert(v.arenas[a as int].held[k as int] == held@[k as int]);
                            assert(at_arena(v, a as int, page.arena));
                            assert(holds(v, page, Hold::Retired { retirement }));
                            assert(stated_fixity(v, page, true));
                            assert forall|j: int| 0 <= j < pages@.len() implies stated_fixity(v, #[trigger] pages@[j], true) by {
                                if j < before.len() {
                                    assert(pages@[j] == before[j]);
                                }
                            };
                        }
                    },
                    Hold::Moving { move_id } => {
                        let page = page_of_exec(index, held[k]);
                        pages.push(page);
                        proof {
                            assert(v.arenas[a as int].held[k as int] == held@[k as int]);
                            assert(at_arena(v, a as int, page.arena));
                            assert(holds(v, page, Hold::Moving { move_id }));
                            assert(stated_fixity(v, page, true));
                            assert forall|j: int| 0 <= j < pages@.len() implies stated_fixity(v, #[trigger] pages@[j], true) by {
                                if j < before.len() {
                                    assert(pages@[j] == before[j]);
                                }
                            };
                        }
                    },
                    Hold::Live(_) => {},
                }
                k = k + 1;
            }
            a = a + 1;
        }
        pages
    }

    /// Appends `extra` (every page stated fixed) to `fixed_pages`.
    fn append_fixed_pages(fixed_pages: &mut Vec<Page>, extra: &Vec<Page>, Ghost(v): Ghost<ArenasView>)
        requires
            forall|j: int| 0 <= j < old(fixed_pages)@.len() ==> stated_fixity(v, #[trigger] old(fixed_pages)@[j], true),
            forall|j: int| 0 <= j < extra@.len() ==> stated_fixity(v, #[trigger] extra@[j], true),
        ensures
            forall|j: int| 0 <= j < final(fixed_pages)@.len() ==> stated_fixity(v, #[trigger] final(fixed_pages)@[j], true),
    {
        let mut i: usize = 0;
        while i < extra.len()
            invariant
                0 <= i <= extra@.len(),
                forall|j: int| 0 <= j < fixed_pages@.len() ==> stated_fixity(v, #[trigger] fixed_pages@[j], true),
                forall|j: int| 0 <= j < extra@.len() ==> stated_fixity(v, #[trigger] extra@[j], true),
            decreases extra@.len() - i,
        {
            let p = extra[i];
            let ghost before = fixed_pages@;
            fixed_pages.push(p);
            proof {
                assert(stated_fixity(v, extra@[i as int], true));
                assert forall|j: int| 0 <= j < fixed_pages@.len() implies stated_fixity(v, #[trigger] fixed_pages@[j], true) by {
                    if j < before.len() {
                        assert(fixed_pages@[j] == before[j]);
                    }
                };
            }
            i = i + 1;
        }
    }

    /// The live pages of `live` split by fixity (names or moving source): the fixed, then the
    /// movable.
    fn fixity_of(&self, live: &Vec<(BlockId, Page)>) -> (split: (Vec<Page>, Vec<Page>))
        requires
            self.names.wf(),
            forall|n: int| 0 <= n < live@.len() ==> holds(self.view(), (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
        ensures
            forall|j: int| 0 <= j < split.0@.len() ==> stated_fixity(self.view(), #[trigger] split.0@[j], true),
            forall|j: int| 0 <= j < split.1@.len() ==> stated_fixity(self.view(), #[trigger] split.1@[j], false),
    {
        let mut fixed_pages: Vec<Page> = Vec::new();
        let mut movable: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                self.names.wf(),
                forall|n: int| 0 <= n < live@.len() ==> holds(self.view(), (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
                forall|j: int| 0 <= j < fixed_pages@.len() ==> stated_fixity(self.view(), #[trigger] fixed_pages@[j], true),
                forall|j: int| 0 <= j < movable@.len() ==> stated_fixity(self.view(), #[trigger] movable@[j], false),
            decreases live@.len() - i,
        {
            let (b, page) = live[i];
            let moving = self.flight_from(page).is_some();
            let fixed = self.is_fixed(b) || moving;
            proof {
                assert(holds(self.view(), live@[i as int].1, Hold::Live(live@[i as int].0)));
                assert(stated_fixity(self.view(), page, fixed));
            }
            if fixed {
                let ghost before = fixed_pages@;
                fixed_pages.push(page);
                proof {
                    assert forall|j: int| 0 <= j < fixed_pages@.len() implies stated_fixity(self.view(), #[trigger] fixed_pages@[j], true) by {
                        if j < before.len() {
                            assert(fixed_pages@[j] == before[j]);
                        }
                    };
                }
            } else {
                let ghost before = movable@;
                movable.push(page);
                proof {
                    assert forall|j: int| 0 <= j < movable@.len() implies stated_fixity(self.view(), #[trigger] movable@[j], false) by {
                        if j < before.len() {
                            assert(movable@[j] == before[j]);
                        }
                    };
                }
            }
            i = i + 1;
        }
        (fixed_pages, movable)
    }

    /// States `pages` fixed, or movable again, to the lessee's allocator, when there are any.
    fn state_fixity(&mut self, pages: Vec<Page>, fixed: bool, Ghost(s): Ghost<ArenasView>)
        requires
            old(self).outputs.wf(),
            s.lessee == old(self).lessee,
            forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(s, #[trigger] pages@[j], fixed),
        ensures
            final(self).outputs.wf(),
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).view() == (ArenasView { outputs: final(self).view().outputs, ..old(self).view() }),
            fixity_stated(old(self).view(), final(self).view(), s),
    {
        if pages.len() > 0 {
            self.outputs.push_back(Output::Fixed(Fixed { owner: self.lessee, pages, fixed }));
        }
    }

    /// Notes `blocks` late-fixed while a `migrate` question is open: its answer was given without
    /// their fixity, so a move of one of them is dropped without a refusal ([`Arenas::migrated`]).
    fn note_late(&mut self, blocks: &Vec<BlockId>)
        ensures
            final(self).view() == old(self).view(),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
    {
        let migrating = match self.question {
            Question::Migrate { .. } => true,
            _ => false,
        };
        if !migrating {
            return;
        }
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                0 <= i <= blocks@.len(),
                self.view() == old(self).view(),
                self.outputs == old(self).outputs,
                self.pending == old(self).pending,
                self.pending_publishes == old(self).pending_publishes,
                self.names == old(self).names,
            decreases blocks@.len() - i,
        {
            if !contains_block(&self.late, blocks[i]) {
                self.late.push(blocks[i]);
            }
            i = i + 1;
        }
    }
    /// Notes `pages` late-retired while a `migrate` question is open: its answer was given without
    /// knowing they left `Hold::Live`, so a move from one of them is dropped without a refusal
    /// ([`Arenas::migrated`]).
    fn note_late_retired(&mut self, pages: &Vec<Page>)
        ensures
            final(self).view() == old(self).view(),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
    {
        let migrating = match self.question {
            Question::Migrate { .. } => true,
            _ => false,
        };
        if !migrating {
            return;
        }
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                self.view() == old(self).view(),
                self.outputs == old(self).outputs,
                self.pending == old(self).pending,
                self.pending_publishes == old(self).pending_publishes,
                self.names == old(self).names,
            decreases pages@.len() - i,
        {
            if !contains_page(&self.late_retired, pages[i]) {
                self.late_retired.push(pages[i]);
            }
            i = i + 1;
        }
    }
}

impl Arenas {
    /// Asks `migrate(unplaced)` under the next number, to ask `allocate(retry)` again once its
    /// moves are done, and reports `retry` short once numbers ran out.
    fn ask_migrate(&mut self, unplaced: Vec<Demand>, retry: Vec<Demand>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            old(self).next_id < u64::MAX ==> asked_migrate(old(self).view(), final(self).view(), unplaced@, retry@),
            old(self).next_id == u64::MAX ==> exhausted(old(self).view(), final(self).view()),
    {
        if self.next_id == u64::MAX {
            self.shorten(retry);
            return;
        }
        let id = self.next_id;
        self.question = Question::Migrate { id, unplaced: copy_demands(&unplaced), retry };
        self.next_id = id + 1;
        self.outputs.push_back(Output::Migrate(Migrate { id, owner: self.lessee, unplaced }));
    }

    /// Closes the open question, and asks for the demands that waited first, if any: active step
    /// demands take priority over queued publish relocations on the normal hot path.
    fn finish_question(&mut self)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            old(self).view().pending.len() == 0 && old(self).view().pending_publishes.len() == 0 ==> final(self).view() == (ArenasView {
                question: Question::Idle,
                ..old(self).view()
            }),
            old(self).view().pending.len() > 0 && old(self).next_id < u64::MAX ==> {
                &&& asked_allocate(old(self).view(), final(self).view(), old(self).view().pending[0]@, false)
                &&& final(self).view().pending == old(self).view().pending.subrange(
                    1,
                    old(self).view().pending.len() as int,
                )
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes
            },
            old(self).view().pending.len() > 0 && old(self).next_id == u64::MAX ==> exhausted(
                old(self).view(),
                final(self).view(),
            ),
            old(self).view().pending.len() == 0 && old(self).view().pending_publishes.len() > 0 && old(self).next_id < u64::MAX ==> {
                &&& asked_publish(old(self).view(), final(self).view(), old(self).view().pending_publishes[0]@)
                &&& final(self).view().pending == old(self).view().pending
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes.subrange(
                    1,
                    old(self).view().pending_publishes.len() as int,
                )
            },
            old(self).view().pending.len() == 0 && old(self).view().pending_publishes.len() > 0 && old(self).next_id == u64::MAX ==> exhausted(
                old(self).view(),
                final(self).view(),
            ),
    {
        let ghost pre = self.view();
        self.question = Question::Idle;
        if let Some(demands) = self.pending.pop_front() {
            let ghost mid = self.view();
            self.ask(demands, false);
            proof {
                assert(mid.pending_publishes =~= pre.pending_publishes);
                assert(mid == (ArenasView {
                    question: Question::Idle,
                    pending: pre.pending.subrange(1, pre.pending.len() as int),
                    ..pre
                }));
            }
        } else if let Some(demands) = self.pending_publishes.pop_front() {
            let ghost mid = self.view();
            self.ask_publish(demands);
            proof {
                assert(mid.pending =~= pre.pending);
                assert(mid == (ArenasView {
                    question: Question::Idle,
                    pending_publishes: pre.pending_publishes.subrange(1, pre.pending_publishes.len() as int),
                    ..pre
                }));
            }
        } else {
            proof {
                assert(self.view().pending =~= pre.pending);
                assert(self.view().pending_publishes =~= pre.pending_publishes);
            }
        }
    }

    /// Closes an allocation question that ended in `Output::Shortage`, draining queued publish
    /// relocations ahead of waiting step demands so committed blocks free `MutableArena` instead
    /// of starving behind retrying `Grow` allocations.
    fn finish_question_prefer_publish(&mut self)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            old(self).view().pending.len() == 0 && old(self).view().pending_publishes.len() == 0 ==> final(self).view() == (ArenasView {
                question: Question::Idle,
                ..old(self).view()
            }),
            old(self).view().pending_publishes.len() > 0 && old(self).next_id < u64::MAX ==> {
                &&& asked_publish(old(self).view(), final(self).view(), old(self).view().pending_publishes[0]@)
                &&& final(self).view().pending == old(self).view().pending
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes.subrange(
                    1,
                    old(self).view().pending_publishes.len() as int,
                )
            },
            old(self).view().pending_publishes.len() > 0 && old(self).next_id == u64::MAX ==> exhausted(
                old(self).view(),
                final(self).view(),
            ),
            old(self).view().pending_publishes.len() == 0 && old(self).view().pending.len() > 0 && old(self).next_id < u64::MAX ==> {
                &&& asked_allocate(old(self).view(), final(self).view(), old(self).view().pending[0]@, false)
                &&& final(self).view().pending == old(self).view().pending.subrange(
                    1,
                    old(self).view().pending.len() as int,
                )
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes
            },
            old(self).view().pending_publishes.len() == 0 && old(self).view().pending.len() > 0 && old(self).next_id == u64::MAX ==> exhausted(
                old(self).view(),
                final(self).view(),
            ),
    {
        let ghost pre = self.view();
        self.question = Question::Idle;
        if let Some(demands) = self.pending_publishes.pop_front() {
            let ghost mid = self.view();
            self.ask_publish(demands);
            proof {
                assert(mid.pending =~= pre.pending);
                assert(mid == (ArenasView {
                    question: Question::Idle,
                    pending_publishes: pre.pending_publishes.subrange(1, pre.pending_publishes.len() as int),
                    ..pre
                }));
            }
        } else if let Some(demands) = self.pending.pop_front() {
            let ghost mid = self.view();
            self.ask(demands, false);
            proof {
                assert(mid.pending_publishes =~= pre.pending_publishes);
                assert(mid == (ArenasView {
                    question: Question::Idle,
                    pending: pre.pending.subrange(1, pre.pending.len() as int),
                    ..pre
                }));
            }
        } else {
            proof {
                assert(self.view().pending =~= pre.pending);
                assert(self.view().pending_publishes =~= pre.pending_publishes);
            }
        }
    }

    /// Whether no retirement numbered in `ids` is left.
    fn none_retired(&self, ids: &Vec<u64>) -> (none: bool)
        ensures
            none == forall|k: int, i: int|
                0 <= k < ids@.len() && 0 <= i < self.retirements@.len() ==> (#[trigger] self.retirements@[i]).id
                    != #[trigger] ids@[k],
    {
        let mut k: usize = 0;
        while k < ids.len()
            invariant
                0 <= k <= ids@.len(),
                forall|kk: int, i: int|
                    0 <= kk < k && 0 <= i < self.retirements@.len() ==> (#[trigger] self.retirements@[i]).id
                        != #[trigger] ids@[kk],
            decreases ids@.len() - k,
        {
            let mut i: usize = 0;
            while i < self.retirements.len()
                invariant
                    0 <= k < ids@.len(),
                    0 <= i <= self.retirements@.len(),
                    forall|kk: int, ii: int|
                        0 <= kk < k && 0 <= ii < self.retirements@.len() ==> (#[trigger] self.retirements@[ii]).id
                            != #[trigger] ids@[kk],
                    forall|ii: int| 0 <= ii < i ==> (#[trigger] self.retirements@[ii]).id != ids@[k as int],
                decreases self.retirements@.len() - i,
            {
                if self.retirements[i].id == ids[k] {
                    return false;
                }
                i = i + 1;
            }
            k = k + 1;
        }
        true
    }

    /// Asks `allocate` again for the demands of a shortage episode that waits for nothing more.
    fn check_waiting(&mut self)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            !settled(old(self).view()) ==> final(self).view() == old(self).view(),
            settled(old(self).view()) && old(self).next_id < u64::MAX ==> asked_allocate(
                old(self).view(),
                final(self).view(),
                waiting_demands(old(self).view().question),
                true,
            ) && final(self).view().pending == old(self).view().pending
                && final(self).view().pending_publishes == old(self).view().pending_publishes,
            settled(old(self).view()) && old(self).next_id == u64::MAX ==> exhausted(old(self).view(), final(self).view()),
    {
        let ghost pre = self.view();
        let ready = match &self.question {
            Question::Waiting { flights, retirements, .. } => flights.len() == 0 && self.none_retired(retirements),
            _ => false,
        };
        if !ready {
            return;
        }
        let mut question = Question::Idle;
        core::mem::swap(&mut self.question, &mut question);
        if let Question::Waiting { retry, .. } = question {
            let ghost mid = self.view();
            self.ask(retry, true);
            proof {
                assert(mid == (ArenasView { question: Question::Idle, ..pre }));
            }
        }
    }

    /// The move in flight from `p`, if any.
    fn flight_from(&self, p: Page) -> (res: Option<usize>)
        ensures
            match res {
                Some(j) => j < self.flights@.len() && self.flights@[j as int].from == p,
                None => !moving_from(self.view(), p),
            },
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                0 <= j <= self.flights@.len(),
                forall|k: int| 0 <= k < j ==> (#[trigger] self.flights@[k]).from != p,
            decreases self.flights@.len() - j,
        {
            if page_eq(self.flights[j].from, p) {
                return Some(j);
            }
            j = j + 1;
        }
        None
    }

    /// The move in flight numbered `id`, if any.
    fn flight_index(&self, id: u64) -> (res: Option<usize>)
        ensures
            match res {
                Some(j) => j < self.flights@.len() && self.flights@[j as int].id == id,
                None => forall|k: int| 0 <= k < self.flights@.len() ==> (#[trigger] self.flights@[k]).id != id,
            },
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                0 <= j <= self.flights@.len(),
                forall|k: int| 0 <= k < j ==> (#[trigger] self.flights@[k]).id != id,
            decreases self.flights@.len() - j,
        {
            if self.flights[j].id == id {
                return Some(j);
            }
            j = j + 1;
        }
        None
    }

    /// A step of queue pair `queue`'s groups: its batch stamp writes the owner's pages; its demands
    /// are asked now, or once the open question closes. A step of a session that does not hold the
    /// lease (the previous lessee draining its requests, or a session that maps the arena) is
    /// placed by the lessee's allocator, but `queue`'s tables name its pages: `queue` names the
    /// blocks of its demands, and the live pages of a block that becomes fixed are stated fixed
    /// before the question asks for its demands.
    fn step(&mut self, stamp: Stamp, queue: QueueId, demands: Vec<Demand>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Step { stamp, queue, demands }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Step { stamp, queue, demands };
        // The blocks this step fixes that were movable before it.
        let mut newly: Vec<BlockId> = Vec::new();
        if stamp.0 != self.lessee.0 {
            let mut d: usize = 0;
            while d < demands.len()
                invariant
                    0 <= d <= demands@.len(),
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.names.wf(),
                    self.view() == (ArenasView { names: self.view().names, ..pre }),
                    names_kept(pre.names, self.view().names),
                    forall|i: int| 0 <= i < d ==> named(self.view(), #[trigger] demands@[i].block, queue),
                    forall|b: BlockId, q: QueueId| #[trigger] named(self.view(), b, q) ==> named(pre, b, q) || (q == queue
                        && exists|i: int| 0 <= i < d && (#[trigger] demands@[i]).block == b),
                    forall|k: int| 0 <= k < newly@.len() ==> fixed(self.view(), #[trigger] newly@[k]),
                decreases demands@.len() - d,
            {
                let ghost before = self.view();
                let block = demands[d].block;
                let was = self.is_fixed(block);
                name_block(&mut self.names, block, queue);
                proof {
                    let cur = self.view();
                    assert(names_kept(before.names, cur.names));
                    assert forall|k: int| 0 <= k < newly@.len() implies fixed(cur, #[trigger] newly@[k]) by {
                        lemma_fixed_kept(before.names, cur.names, pre.lessee, newly@[k]);
                    };
                    assert forall|i: int| 0 <= i < d + 1 implies named(cur, #[trigger] demands@[i].block, queue) by {
                        if i < d {
                            assert(named(before, demands@[i].block, queue));
                        }
                    };
                    assert forall|b: BlockId, q: QueueId| #[trigger] named(cur, b, q) implies named(pre, b, q) || (q == queue
                        && exists|i: int| 0 <= i < d + 1 && (#[trigger] demands@[i]).block == b) by {
                        if !named(before, b, q) {
                            assert(b == block && q == queue);
                            assert(demands@[d as int].block == b);
                        }
                    };
                }
                if !was && self.is_fixed(block) {
                    let ghost before_newly = newly@;
                    newly.push(block);
                    proof {
                        assert forall|k: int| 0 <= k < newly@.len() implies fixed(self.view(), #[trigger] newly@[k]) by {
                            if k < newly@.len() - 1 {
                                assert(newly@[k] == before_newly[k]);
                            }
                        };
                    }
                }
                d = d + 1;
            }
        }
        let ghost named_view = self.view();
        proof {
            reveal(step_named);
            assert(step_named(pre, named_view, stamp, queue, demands@));
        }
        // The live pages of the blocks the step fixed, stated before any question that follows.
        if newly.len() > 0 {
            let pages = self.pages_of(&newly);
            let any = pages.len() > 0;
            self.state_fixity(pages, true, Ghost(named_view));
            if any {
                self.note_late(&newly);
            }
        }
        let ghost stated = self.view();
        proof {
            if newly@.len() == 0 {
                assert(stated == named_view);
            }
            assert(fixity_stated(named_view, stated, named_view));
        }
        raise(&mut self.writers, stamp.0, stamp.1, stamp.2);
        let ghost mid = self.view();
        if demands.len() > 0 {
            let idle = match self.question {
                Question::Idle => true,
                _ => false,
            };
            if idle {
                self.ask(demands, false);
            } else {
                self.pending.push_back(demands);
            }
        }
        proof {
            let post = self.view();
            assert(post.arenas == pre.arenas);
            assert(post.names == named_view.names);
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            assert(step_named(pre, post, stamp, queue, demands@)) by {
                reveal(step_named);
                lemma_named_same(named_view, post);
            };
            assert(super::seq_extends(stated.outputs, post.outputs));
            lemma_fixity_emitted(named_view, stated, named_view, pre, post, input);
            assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
                pre,
                post,
                input,
                #[trigger] post.outputs[k],
            ) by {
                if k < stated.outputs.len() {
                } else if mid.next_id == u64::MAX {
                    assert(post.next_id == u64::MAX);
                } else {
                    assert(k == stated.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
        }
    }

    /// The block gives up `pages`: each that is its live page is retired under `after`, or, while
    /// it moves, waits for its move's end marked with `after`; any other is refused.
    fn release(&mut self, block: BlockId, pages: Vec<Page>, after: Vec<Stamp>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Release { block, pages, after }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Release { block, pages, after };
        if self.next_id == u64::MAX {
            // Numbers ran out: the pages stay live, and the release is refused.
            if pages.len() > 0 {
                self.refuse(pages.len() as u64);
            }
            proof {
                let post = self.view();
                assert(post.arenas == pre.arenas);
                lemma_held_unchanged(pre, post, input);
                lemma_records_same(pre, post, input);
                lemma_inv_kept(pre, post);
            }
            return;
        }
        let rid = self.next_id;
        let readers = copy_stamps(&after);
        self.retirements.push(Retirement { id: rid, readers, mover: None });
        self.next_id = rid + 1;
        let mut retired_pages: Vec<Page> = Vec::new();
        let mut refused: u64 = 0;
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                pre == old(self).view(),
                spec_inv(pre),
                rid == pre.next_id,
                rid < u64::MAX,
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                released(pre, self.view(), block, pages@, after@, rid),
                forall|j: int| 0 <= j < retired_pages@.len() ==> holds(self.view(), #[trigger] retired_pages@[j], Hold::Retired { retirement: rid }),
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let mut ok = false;
            let ghost cur = self.view();
            if let Some(a) = position(&self.arenas, p.arena) {
                proof {
                    // Releasing changes holds alone: the ranges keep their places, and I1.
                    assert(self.arenas@[a as int].view() == cur.arenas[a as int]);
                    lemma_same_places(pre.arenas[a as int].held, cur.arenas[a as int].held, pre.arenas[a as int].bytes);
                }
                let found = self.arenas[a].held.find(p.offset);
                let ghost k = extents::place(cur.arenas[a as int].held, p.offset);
                if let Some(e) = found {
                    if e.bytes == p.bytes && hold_is_live(e.hold, block) {
                        proof {
                            assert(cur.arenas[a as int].held[k] == e);
                            // A live range is still the one the arena held before the step.
                            assert(cur.arenas[a as int].held[k] == pre.arenas[a as int].held[k]);
                            assert(p == page_of(pre.arenas[a as int].index, e));
                        }
                        match self.flight_from(p) {
                            Some(j) => {
                                if self.flights[j].released.is_none() {
                                    proof {
                                        let fl = pre.flights[j as int];
                                        assert(cur.flights[j as int] == fl);
                                        // The move's block is the block whose live page `p` is.
                                        assert(spec_flights_wf(pre));
                                        assert(!fl.external) by {
                                            if fl.external {
                                                assert(external_arena(pre, p.arena));
                                                assert(pre.arenas[a as int].index == p.arena);
                                            }
                                        };
                                        assert(holds(pre, fl.from, Hold::Live(fl.block)));
                                        lemma_holds_at(pre, fl.from, Hold::Live(fl.block), a as int, k);
                                        assert(pages@[i as int] == p);
                                    }
                                    self.flights[j].released = Some(copy_stamps(&after));
                                    ok = true;
                                    proof {
                                        lemma_released_mark(pre, cur, self.view(), block, pages@, after@, rid, j as int);
                                        assert forall|m: int| 0 <= m < retired_pages@.len() implies holds(self.view(), #[trigger] retired_pages@[m], Hold::Retired { retirement: rid }) by {
                                            assert(self.view().arenas == cur.arenas);
                                            let q = retired_pages@[m];
                                            assert(holds(cur, q, Hold::Retired { retirement: rid }));
                                            let (qa, qk) = choose|qa: int, qk: int|
                                                #![trigger cur.arenas[qa].held[qk]]
                                                at_arena(cur, qa, q.arena) && 0 <= qk < cur.arenas[qa].held.len()
                                                    && cur.arenas[qa].held[qk].offset == q.offset
                                                    && cur.arenas[qa].held[qk].bytes == q.bytes
                                                    && cur.arenas[qa].held[qk].hold == Hold::Retired { retirement: rid };
                                            assert(self.view().arenas[qa].held[qk] == cur.arenas[qa].held[qk]);
                                            assert(at_arena(self.view(), qa, q.arena));
                                        };
                                    }
                                }
                            },
                            None => {
                                self.arenas[a].held.set_hold(p.offset, Ghost(k), Hold::Retired { retirement: rid });
                                let ghost before_ret = retired_pages@;
                                retired_pages.push(p);
                                ok = true;
                                proof {
                                    assert(pages@[i as int] == p);
                                    // Marking keeps every move's source: none moves from `p`.
                                    if moving_from(pre, p) {
                                        let jj = choose|jj: int| 0 <= jj < pre.flights.len() && (#[trigger] pre.flights[jj]).from == p;
                                        assert(cur.flights[jj] == pre.flights[jj] || marked(pre.flights[jj], cur.flights[jj], block, pages@, after@));
                                        assert(cur.flights[jj].from == p);
                                        assert(moving_from(cur, p));
                                    }
                                    assert(!moving_from(pre, p));
                                    let nxt = self.view();
                                    lemma_released_set(pre, cur, nxt, block, pages@, after@, rid, a as int, k);
                                    assert(at_arena(nxt, a as int, p.arena));
                                    assert(nxt.arenas[a as int].held[k].offset == p.offset);
                                    assert(nxt.arenas[a as int].held[k].bytes == p.bytes);
                                    assert(nxt.arenas[a as int].held[k].hold == Hold::Retired { retirement: rid });
                                    assert(holds(nxt, p, Hold::Retired { retirement: rid }));
                                    assert forall|m: int| 0 <= m < retired_pages@.len() implies holds(nxt, #[trigger] retired_pages@[m], Hold::Retired { retirement: rid }) by {
                                        if m < before_ret.len() {
                                            let q = before_ret[m];
                                            assert(retired_pages@[m] == q);
                                            assert(holds(cur, q, Hold::Retired { retirement: rid }));
                                            let (qa, qk) = choose|qa: int, qk: int|
                                                #![trigger cur.arenas[qa].held[qk]]
                                                at_arena(cur, qa, q.arena) && 0 <= qk < cur.arenas[qa].held.len()
                                                    && cur.arenas[qa].held[qk].offset == q.offset
                                                    && cur.arenas[qa].held[qk].bytes == q.bytes
                                                    && cur.arenas[qa].held[qk].hold == Hold::Retired { retirement: rid };
                                            // `cur.arenas[a].held[k]` was `Hold::Live(block)`, so `(qa, qk) != (a, k)`.
                                            assert(!(qa == a as int && qk == k));
                                            assert(nxt.arenas[qa].held[qk] == cur.arenas[qa].held[qk]);
                                            assert(at_arena(nxt, qa, q.arena));
                                        }
                                    };
                                }
                            },
                        }
                    }
                }
            } else if let Some(j) = self.flight_from(p) {
                if self.flights[j].external && self.flights[j].block == block && self.flights[j].released.is_none() {
                    proof {
                        assert(cur.flights[j as int] == pre.flights[j as int]);
                        assert(pages@[i as int] == p);
                    }
                    self.flights[j].released = Some(copy_stamps(&after));
                    ok = true;
                    proof {
                        lemma_released_mark(pre, cur, self.view(), block, pages@, after@, rid, j as int);
                        assert forall|m: int| 0 <= m < retired_pages@.len() implies holds(self.view(), #[trigger] retired_pages@[m], Hold::Retired { retirement: rid }) by {
                            assert(self.view().arenas == cur.arenas);
                            let q = retired_pages@[m];
                            assert(holds(cur, q, Hold::Retired { retirement: rid }));
                            let (qa, qk) = choose|qa: int, qk: int|
                                #![trigger cur.arenas[qa].held[qk]]
                                at_arena(cur, qa, q.arena) && 0 <= qk < cur.arenas[qa].held.len()
                                    && cur.arenas[qa].held[qk].offset == q.offset
                                    && cur.arenas[qa].held[qk].bytes == q.bytes
                                    && cur.arenas[qa].held[qk].hold == Hold::Retired { retirement: rid };
                            assert(self.view().arenas[qa].held[qk] == cur.arenas[qa].held[qk]);
                            assert(at_arena(self.view(), qa, q.arena));
                        };
                    }
                }
            }
            if !ok {
                refused = if refused < u64::MAX { refused + 1 } else { refused };
            }
            i = i + 1;
        }
        let ghost done = self.view();
        self.note_late_retired(&retired_pages);
        proof {
            assert forall|j: int| 0 <= j < retired_pages@.len() implies stated_fixity(done, #[trigger] retired_pages@[j], true) by {
                assert(holds(done, retired_pages@[j], Hold::Retired { retirement: rid }));
            };
        }
        self.state_fixity(retired_pages, true, Ghost(done));
        let ghost fixed_view = self.view();
        if refused > 0 {
            self.refuse(refused);
        }
        proof {
            let post = self.view();
            assert forall|k: int| done.outputs.len() <= k < post.outputs.len() implies match #[trigger] post.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == done.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(done, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < fixed_view.outputs.len() {
                    assert(post.outputs[k] == fixed_view.outputs[k]);
                }
            };
            lemma_release_done(pre, done, post, block, pages, after, rid);
        }
    }

    /// The numbers of the retirements whose readers all ended.
    fn due_retirements(&self) -> (due: Vec<u64>)
        ensures
            forall|r: u64| #[trigger] due@.contains(r) <==> exists|k: int|
                0 <= k < self.view().retirements.len() && (#[trigger] self.view().retirements[k]).id == r && all_reached(
                    self.view().retirements[k].readers@,
                    self.view().completed,
                ),
    {
        let mut due: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.retirements.len()
            invariant
                0 <= i <= self.retirements@.len(),
                forall|r: u64| #[trigger] due@.contains(r) <==> exists|k: int|
                    0 <= k < i && (#[trigger] self.retirements@[k]).id == r && all_reached(
                        self.retirements@[k].readers@,
                        self.completed@,
                    ),
            decreases self.retirements@.len() - i,
        {
            let ghost before = due@;
            if all_reached_exec(&self.retirements[i].readers, &self.completed) {
                due.push(self.retirements[i].id);
            }
            proof {
                assert forall|r: u64| #[trigger] due@.contains(r) <==> exists|k: int|
                    0 <= k < i + 1 && (#[trigger] self.retirements@[k]).id == r && all_reached(
                        self.retirements@[k].readers@,
                        self.completed@,
                    ) by {
                    if due@.len() > before.len() {
                        vstd::seq_lib::lemma_seq_contains_after_push(before, self.retirements@[i as int].id, r);
                    }
                    if due@.contains(r) && !before.contains(r) {
                        assert(self.retirements@[i as int].id == r);
                    }
                };
            }
            i = i + 1;
        }
        due
    }

    /// Takes the ranges retired under `due` out of every arena; returns their pages.
    fn compact_all(&mut self, due: &Vec<u64>) -> (freed: Vec<Page>)
        requires
            spec_arenas_wf(old(self).view()),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).view() == (ArenasView { arenas: final(self).view().arenas, ..old(self).view() }),
            advanced_arenas(old(self).view(), final(self).view(), due@),
            forall|p: Page| #[trigger] freed@.contains(p) ==> exists|b: int, x: Held|
                0 <= b < old(self).view().arenas.len() && old(self).view().arenas[b].held.contains(x) && is_due(
                    x.hold,
                    due@,
                ) && p == page_of(old(self).view().arenas[b].index, x),
            forall|b: int, x: Held|
                0 <= b < old(self).view().arenas.len() && old(self).view().arenas[b].held.contains(x) && is_due(x.hold, due@)
                    ==> #[trigger] freed@.contains(page_of(old(self).view().arenas[b].index, x)),
    {
        let ghost pre = self.view();
        let mut freed: Vec<Page> = Vec::new();
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                pre == old(self).view(),
                spec_arenas_wf(pre),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.view() == (ArenasView { arenas: self.view().arenas, ..pre }),
                self.view().arenas.len() == pre.arenas.len(),
                forall|b: int| a <= b < pre.arenas.len() ==> #[trigger] self.view().arenas[b] == pre.arenas[b],
                forall|b: int| 0 <= b < a ==> compacted_arena(pre, self.view(), b, due@),
                forall|p: Page| #[trigger] freed@.contains(p) ==> exists|b: int, x: Held|
                    0 <= b < a && pre.arenas[b].held.contains(x) && is_due(x.hold, due@) && p == page_of(
                        pre.arenas[b].index,
                        x,
                    ),
                forall|b: int, x: Held|
                    0 <= b < a && pre.arenas[b].held.contains(x) && is_due(x.hold, due@) ==> #[trigger] freed@.contains(
                        page_of(pre.arenas[b].index, x),
                    ),
            decreases self.arenas@.len() - a,
        {
            let ghost cur = self.view();
            let ghost before = freed@;
            proof {
                assert(cur.arenas[a as int] == pre.arenas[a as int]);
                assert(arena_wf(pre.arenas[a as int].held, pre.arenas[a as int].bytes));
            }
            let index = self.arenas[a].index;
            self.arenas[a].held.compact(due, index, &mut freed);
            let ghost kept = self.arenas@[a as int].held@;
            proof {
                lemma_bounded_cover(kept, pre.arenas[a as int].held, pre.arenas[a as int].held, pre.arenas[a as int].bytes);
            }
            proof {
                let next = self.view();
                assert(next.arenas[a as int].held == kept);
                assert(compacted_arena(pre, next, a as int, due@));
                assert forall|b: int| a + 1 <= b < pre.arenas.len() implies #[trigger] next.arenas[b] == pre.arenas[b] by {
                    assert(next.arenas[b] == cur.arenas[b]);
                };
                assert forall|b: int| 0 <= b < a + 1 implies compacted_arena(pre, next, b, due@) by {
                    if b < a {
                        assert(next.arenas[b] == cur.arenas[b]);
                        assert(compacted_arena(pre, cur, b, due@));
                    } else {
                        assert(b == a as int);
                    }
                };
                assert forall|p: Page| #[trigger] freed@.contains(p) implies exists|b: int, x: Held|
                    0 <= b < a + 1 && pre.arenas[b].held.contains(x) && is_due(x.hold, due@) && p == page_of(
                        pre.arenas[b].index,
                        x,
                    ) by {
                    if before.contains(p) {
                        let (b, x) = choose|b: int, x: Held|
                            0 <= b < a && pre.arenas[b].held.contains(x) && is_due(x.hold, due@) && p == page_of(
                                pre.arenas[b].index,
                                x,
                            );
                        assert(0 <= b < a + 1 && pre.arenas[b].held.contains(x));
                    } else {
                        let x = choose|x: Held| pre.arenas[a as int].held.contains(x) && is_due(x.hold, due@) && p == page_of(index, x);
                        assert(pre.arenas[a as int].held.contains(x) && p == page_of(pre.arenas[a as int].index, x));
                    }
                };
            }
            a = a + 1;
        }
        freed
    }

    /// Drops the retirements numbered in `due`; the others stay, in order.
    fn drop_retirements(&mut self, due: &Vec<u64>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            forall|m: int, n: int|
                #![trigger old(self).view().retirements[m], old(self).view().retirements[n]]
                0 <= m < old(self).view().retirements.len() && 0 <= n < old(self).view().retirements.len() && m != n
                    ==> old(self).view().retirements[m].id != old(self).view().retirements[n].id,
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).view() == (ArenasView { retirements: final(self).view().retirements, ..old(self).view() }),
            advanced_records(old(self).view(), final(self).view(), due@),
    {
        let ghost pre = self.view();
        let mut rest: Vec<Retirement> = Vec::new();
        core::mem::swap(&mut self.retirements, &mut rest);
        let ghost records = rest@;
        vec_reverse(&mut rest);
        while rest.len() > 0
            invariant
                records == pre.retirements,
                pre == old(self).view(),
                forall|m: int, n: int|
                    #![trigger records[m], records[n]]
                    0 <= m < records.len() && 0 <= n < records.len() && m != n ==> records[m].id != records[n].id,
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.view() == (ArenasView { retirements: self.view().retirements, ..pre }),
                rest@.len() <= records.len(),
                forall|j: int|
                    0 <= j < rest@.len() ==> (#[trigger] rest@[j]) == records[records.len() - 1 - j],
                forall|x: Retirement| #[trigger] self.retirements@.contains(x) <==> records.subrange(
                    0,
                    records.len() - rest@.len(),
                ).contains(x) && !due@.contains(x.id),
                forall|m: int, n: int|
                    #![trigger self.retirements@[m], self.retirements@[n]]
                    0 <= m < self.retirements@.len() && 0 <= n < self.retirements@.len() && m != n ==> self.retirements@[m].id
                        != self.retirements@[n].id,
            decreases rest@.len(),
        {
            let ghost consumed = records.len() - rest@.len();
            let ghost kept = self.retirements@;
            if let Some(r) = rest.pop() {
                proof {
                    assert(r == records[consumed]);
                    assert(records.subrange(0, consumed + 1) =~= records.subrange(0, consumed).push(r));
                }
                if !contains_id(due, r.id) {
                    proof {
                        assert forall|m: int| 0 <= m < kept.len() implies (#[trigger] kept[m]).id != r.id by {
                            assert(kept.contains(kept[m]));
                            let j = choose|j: int| 0 <= j < consumed && records.subrange(0, consumed)[j] == kept[m];
                            assert(records.subrange(0, consumed)[j] == records[j]);
                        };
                    }
                    self.retirements.push(r);
                    proof {
                        assert forall|x: Retirement| #[trigger] self.retirements@.contains(x) <==> records.subrange(
                            0,
                            consumed + 1,
                        ).contains(x) && !due@.contains(x.id) by {
                            vstd::seq_lib::lemma_seq_contains_after_push(kept, records[consumed], x);
                            vstd::seq_lib::lemma_seq_contains_after_push(records.subrange(0, consumed), records[consumed], x);
                        };
                    }
                } else {
                    proof {
                        assert forall|x: Retirement| #[trigger] self.retirements@.contains(x) <==> records.subrange(
                            0,
                            consumed + 1,
                        ).contains(x) && !due@.contains(x.id) by {
                            vstd::seq_lib::lemma_seq_contains_after_push(records.subrange(0, consumed), records[consumed], x);
                        };
                    }
                }
            }
        }
        proof {
            assert(records.subrange(0, records.len() as int) =~= records);
        }
    }

    /// Collects, for each distinct foreign previous mover `m != self.lessee` whose retirement is in
    /// `due`, the pages retired under that mover's due retirements. Zero arena scans when no due
    /// retirement names a foreign mover (the steady-state hot path).
    fn collect_due_mover_pages(&self, due: &Vec<u64>) -> (groups: Vec<(QueueId, Vec<Page>)>)
        requires
            spec_arenas_wf(self.view()),
            forall|m: int, n: int|
                #![trigger self.view().retirements[m], self.view().retirements[n]]
                0 <= m < self.view().retirements.len() && 0 <= n < self.view().retirements.len() && m != n
                    ==> self.view().retirements[m].id != self.view().retirements[n].id,
        ensures
            forall|g: int| 0 <= g < groups@.len() ==> {
                let (m, ps) = #[trigger] groups@[g];
                &&& m != self.view().lessee
                &&& ps@.len() > 0
                &&& forall|j: int| 0 <= j < ps@.len() ==> taken(self.view(), due@, #[trigger] ps@[j])
            },
            forall|b: int, x: Held, ri: int|
                #![trigger self.view().arenas[b].held.contains(x), self.view().retirements[ri]]
                0 <= b < self.view().arenas.len()
                    && self.view().arenas[b].held.contains(x)
                    && is_due(x.hold, due@)
                    && 0 <= ri < self.view().retirements.len()
                    && x.hold == (Hold::Retired { retirement: self.view().retirements[ri].id })
                    && self.view().retirements[ri].mover is Some
                    && self.view().retirements[ri].mover.unwrap() != self.view().lessee
                    ==> exists|g: int|
                        0 <= g < groups@.len()
                            && (#[trigger] groups@[g]).0 == self.view().retirements[ri].mover.unwrap()
                            && groups@[g].1@.contains(page_of(self.view().arenas[b].index, x)),
    {
        let ghost v = self.view();
        let mut movers: Vec<QueueId> = Vec::new();
        let mut ri: usize = 0;
        while ri < self.retirements.len()
            invariant
                0 <= ri <= self.retirements@.len(),
                v == self.view(),
                forall|k: int| 0 <= k < movers@.len() ==> (#[trigger] movers@[k]) != v.lessee,
                forall|k: int| 0 <= k < ri
                    && contains_id_spec(due@, (#[trigger] v.retirements[k]).id)
                    && v.retirements[k].mover is Some
                    && v.retirements[k].mover.unwrap() != v.lessee
                    ==> movers@.contains(v.retirements[k].mover.unwrap()),
            decreases self.retirements@.len() - ri,
        {
            let r = &self.retirements[ri];
            if let Some(m) = r.mover {
                if (m.0 != self.lessee.0 || m.1 != self.lessee.1) && contains_id(due, r.id) {
                    if !contains_queue(&movers, m) {
                        let ghost pre_m = movers@;
                        movers.push(m);
                        proof {
                            assert forall|k: int| 0 <= k < ri + 1
                                && contains_id_spec(due@, (#[trigger] v.retirements[k]).id)
                                && v.retirements[k].mover is Some
                                && v.retirements[k].mover.unwrap() != v.lessee
                                implies movers@.contains(v.retirements[k].mover.unwrap())
                            by {
                                if k < ri {
                                    vstd::seq_lib::lemma_seq_contains_after_push(pre_m, m, v.retirements[k].mover.unwrap());
                                } else {
                                    assert(movers@[pre_m.len() as int] == m);
                                }
                            };
                        }
                    }
                }
            }
            ri = ri + 1;
        }
        let mut groups: Vec<(QueueId, Vec<Page>)> = Vec::new();
        if movers.len() == 0 {
            proof {
                assert forall|b: int, x: Held, r_idx: int|
                    #![trigger v.arenas[b].held.contains(x), v.retirements[r_idx]]
                    0 <= b < v.arenas.len()
                        && v.arenas[b].held.contains(x)
                        && is_due(x.hold, due@)
                        && 0 <= r_idx < v.retirements.len()
                        && x.hold == (Hold::Retired { retirement: v.retirements[r_idx].id })
                        && v.retirements[r_idx].mover is Some
                        && v.retirements[r_idx].mover.unwrap() != v.lessee
                    implies exists|g: int|
                        0 <= g < groups@.len()
                            && (#[trigger] groups@[g]).0 == v.retirements[r_idx].mover.unwrap()
                            && groups@[g].1@.contains(page_of(v.arenas[b].index, x))
                by {
                    assert(contains_id_spec(due@, v.retirements[r_idx].id));
                    assert(movers@.contains(v.retirements[r_idx].mover.unwrap()));
                };
            }
            return groups;
        }
        let mut mi: usize = 0;
        while mi < movers.len()
            invariant
                0 <= mi <= movers@.len(),
                v == self.view(),
                spec_arenas_wf(v),
                forall|k: int| 0 <= k < movers@.len() ==> (#[trigger] movers@[k]) != v.lessee,
                forall|k: int| 0 <= k < v.retirements.len()
                    && contains_id_spec(due@, (#[trigger] v.retirements[k]).id)
                    && v.retirements[k].mover is Some
                    && v.retirements[k].mover.unwrap() != v.lessee
                    ==> movers@.contains(v.retirements[k].mover.unwrap()),
                forall|g: int| 0 <= g < groups@.len() ==> {
                    let (m, ps) = #[trigger] groups@[g];
                    &&& m != v.lessee
                    &&& ps@.len() > 0
                    &&& forall|j: int| 0 <= j < ps@.len() ==> taken(v, due@, #[trigger] ps@[j])
                },
                forall|b: int, x: Held, r_idx: int|
                    #![trigger v.arenas[b].held.contains(x), v.retirements[r_idx]]
                    0 <= b < v.arenas.len()
                        && v.arenas[b].held.contains(x)
                        && is_due(x.hold, due@)
                        && 0 <= r_idx < v.retirements.len()
                        && x.hold == (Hold::Retired { retirement: v.retirements[r_idx].id })
                        && v.retirements[r_idx].mover is Some
                        && movers@.subrange(0, mi as int).contains(v.retirements[r_idx].mover.unwrap())
                        ==> exists|g: int|
                            0 <= g < groups@.len()
                                && (#[trigger] groups@[g]).0 == v.retirements[r_idx].mover.unwrap()
                                && groups@[g].1@.contains(page_of(v.arenas[b].index, x)),
            decreases movers@.len() - mi,
        {
            let m = movers[mi];
            let mut sub_due: Vec<u64> = Vec::new();
            let mut k: usize = 0;
            while k < self.retirements.len()
                invariant
                    0 <= k <= self.retirements@.len(),
                    v == self.view(),
                    forall|r: u64| #[trigger] sub_due@.contains(r) ==> due@.contains(r),
                    forall|j: int| 0 <= j < k
                        && contains_id_spec(due@, (#[trigger] v.retirements[j]).id)
                        && v.retirements[j].mover == Some(m)
                        ==> sub_due@.contains(v.retirements[j].id),
                decreases self.retirements@.len() - k,
            {
                let r = &self.retirements[k];
                if let Some(rm) = r.mover {
                    if rm.0 == m.0 && rm.1 == m.1 && contains_id(due, r.id) {
                        let ghost pre_sd = sub_due@;
                        sub_due.push(r.id);
                        proof {
                            assert forall|x: u64| #[trigger] sub_due@.contains(x) implies due@.contains(x) by {
                                vstd::seq_lib::lemma_seq_contains_after_push(pre_sd, r.id, x);
                            };
                            assert forall|j: int| 0 <= j < k + 1
                                && contains_id_spec(due@, (#[trigger] v.retirements[j]).id)
                                && v.retirements[j].mover == Some(m)
                                implies sub_due@.contains(v.retirements[j].id)
                            by {
                                if j < k {
                                    vstd::seq_lib::lemma_seq_contains_after_push(pre_sd, r.id, v.retirements[j].id);
                                } else {
                                    assert(sub_due@[pre_sd.len() as int] == r.id);
                                }
                            };
                        }
                    }
                }
                k = k + 1;
            }
            let mut pages: Vec<Page> = Vec::new();
            let mut a: usize = 0;
            while a < self.arenas.len()
                invariant
                    0 <= a <= self.arenas@.len(),
                    v == self.view(),
                    spec_arenas_wf(v),
                    forall|r: u64| #[trigger] sub_due@.contains(r) ==> due@.contains(r),
                    forall|j: int| 0 <= j < pages@.len() ==> taken(v, due@, #[trigger] pages@[j]),
                    forall|b: int, x: Held|
                        0 <= b < a && #[trigger] v.arenas[b].held.contains(x) && is_due(x.hold, sub_due@)
                            ==> pages@.contains(page_of(v.arenas[b].index, x)),
                decreases self.arenas@.len() - a,
            {
                proof {
                    assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
                }
                let index = self.arenas[a].index;
                let held = self.arenas[a].held.to_vec();
                let mut hi: usize = 0;
                while hi < held.len()
                    invariant
                        0 <= a < v.arenas.len(),
                        0 <= hi <= held@.len(),
                        held@ == v.arenas[a as int].held,
                        index == v.arenas[a as int].index,
                        v == self.view(),
                        forall|r: u64| #[trigger] sub_due@.contains(r) ==> due@.contains(r),
                        forall|j: int| 0 <= j < pages@.len() ==> taken(v, due@, #[trigger] pages@[j]),
                        forall|b: int, x: Held|
                            0 <= b < a && #[trigger] v.arenas[b].held.contains(x) && is_due(x.hold, sub_due@)
                                ==> pages@.contains(page_of(v.arenas[b].index, x)),
                        forall|j: int| 0 <= j < hi && is_due((#[trigger] held@[j]).hold, sub_due@)
                            ==> pages@.contains(page_of(index, held@[j])),
                    decreases held@.len() - hi,
                {
                    let e = held[hi];
                    let matched = match e.hold {
                        Hold::Retired { retirement } => contains_id(&sub_due, retirement),
                        _ => false,
                    };
                    if matched {
                        let p = page_of_exec(index, e);
                        let ghost pre_p = pages@;
                        pages.push(p);
                        proof {
                            assert(v.arenas[a as int].held[hi as int] == e);
                            assert(v.arenas[a as int].held.contains(e));
                            assert(is_due(e.hold, due@));
                            assert(taken(v, due@, p));
                            assert forall|b: int, x: Held|
                                0 <= b < a && #[trigger] v.arenas[b].held.contains(x) && is_due(x.hold, sub_due@)
                                implies pages@.contains(page_of(v.arenas[b].index, x))
                            by {
                                vstd::seq_lib::lemma_seq_contains_after_push(pre_p, p, page_of(v.arenas[b].index, x));
                            };
                            assert forall|j: int| 0 <= j < hi + 1 && is_due((#[trigger] held@[j]).hold, sub_due@)
                                implies pages@.contains(page_of(index, held@[j]))
                            by {
                                if j < hi {
                                    vstd::seq_lib::lemma_seq_contains_after_push(pre_p, p, page_of(index, held@[j]));
                                } else {
                                    assert(pages@[pre_p.len() as int] == p);
                                }
                            };
                        }
                    }
                    hi = hi + 1;
                }
                proof {
                    assert forall|b: int, x: Held|
                        0 <= b < a + 1 && #[trigger] v.arenas[b].held.contains(x) && is_due(x.hold, sub_due@)
                        implies pages@.contains(page_of(v.arenas[b].index, x))
                    by {
                        if b == a as int {
                            let j = choose|j: int| 0 <= j < held@.len() && held@[j] == x;
                            assert(is_due(held@[j].hold, sub_due@));
                        }
                    };
                }
                a = a + 1;
            }
            let ghost pre_g = groups@;
            if pages.len() > 0 {
                groups.push((m, pages));
            }
            proof {
                assert(movers@.subrange(0, mi as int + 1) =~= movers@.subrange(0, mi as int).push(m));
                assert forall|b: int, x: Held, r_idx: int|
                    #![trigger v.arenas[b].held.contains(x), v.retirements[r_idx]]
                    0 <= b < v.arenas.len()
                        && v.arenas[b].held.contains(x)
                        && is_due(x.hold, due@)
                        && 0 <= r_idx < v.retirements.len()
                        && x.hold == (Hold::Retired { retirement: v.retirements[r_idx].id })
                        && v.retirements[r_idx].mover is Some
                        && movers@.subrange(0, mi as int + 1).contains(v.retirements[r_idx].mover.unwrap())
                    implies exists|g: int|
                        0 <= g < groups@.len()
                            && (#[trigger] groups@[g]).0 == v.retirements[r_idx].mover.unwrap()
                            && groups@[g].1@.contains(page_of(v.arenas[b].index, x))
                by {
                    vstd::seq_lib::lemma_seq_contains_after_push(
                        movers@.subrange(0, mi as int),
                        m,
                        v.retirements[r_idx].mover.unwrap(),
                    );
                    if movers@.subrange(0, mi as int).contains(v.retirements[r_idx].mover.unwrap()) {
                        let g = choose|g: int|
                            0 <= g < pre_g.len()
                                && (#[trigger] pre_g[g]).0 == v.retirements[r_idx].mover.unwrap()
                                && pre_g[g].1@.contains(page_of(v.arenas[b].index, x));
                        assert(groups@[g] == pre_g[g]);
                    } else {
                        assert(v.retirements[r_idx].mover == Some(m));
                        assert(contains_id_spec(due@, v.retirements[r_idx].id));
                        assert(sub_due@.contains(v.retirements[r_idx].id));
                        assert(is_due(x.hold, sub_due@));
                        assert(pages@.contains(page_of(v.arenas[b].index, x)));
                        assert(pages@.len() > 0);
                        let g = pre_g.len() as int;
                        assert(groups@[g].0 == m);
                        assert(groups@[g].1@ == pages@);
                    }
                };
            }
            mi = mi + 1;
        }
        proof {
            assert(movers@.subrange(0, movers@.len() as int) =~= movers@);
        }
        groups
    }

    /// A group's workers ended its batches up to `completed`. Every retirement whose readers are
    /// now all reached returns its ranges, which the allocator learns; a shortage episode that
    /// waits for nothing more asks again; and when a step of the lessee's session ended and no
    /// question is open, the allocator is asked for the moves it wants (`migrate(&[])`).
    fn advance(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Advance { client, group, completed }),
    {
        let ghost pre = self.view();
        let grew = raise(&mut self.completed, client, group, completed);
        let ghost s0 = self.view();
        let due = self.due_retirements();
        proof {
            assert(s0 == (ArenasView { completed: s0.completed, ..pre }));
            assert(s0.retirements == pre.retirements);
            assert forall|r: u64| #[trigger] due@.contains(r) <==> exists|k: int|
                0 <= k < pre.retirements.len() && (#[trigger] pre.retirements[k]).id == r && all_reached(
                    pre.retirements[k].readers@,
                    s0.completed,
                ) by {
                if due@.contains(r) {
                    let k = choose|k: int|
                        0 <= k < s0.retirements.len() && (#[trigger] s0.retirements[k]).id == r && all_reached(
                            s0.retirements[k].readers@,
                            s0.completed,
                        );
                    assert(pre.retirements[k] == s0.retirements[k]);
                }
                if exists|k: int|
                    0 <= k < pre.retirements.len() && (#[trigger] pre.retirements[k]).id == r && all_reached(
                        pre.retirements[k].readers@,
                        s0.completed,
                    ) {
                    let k = choose|k: int|
                        0 <= k < pre.retirements.len() && (#[trigger] pre.retirements[k]).id == r && all_reached(
                            pre.retirements[k].readers@,
                            s0.completed,
                        );
                    assert(s0.retirements[k] == pre.retirements[k]);
                }
            };
            assert(advanced_due(pre, s0, due@, client, group, completed));
        }
        if due.len() > 0 {
            let mut mover_groups = self.collect_due_mover_pages(&due);
            let ghost mg = mover_groups@;
            vec_reverse(&mut mover_groups);
            let freed = self.compact_all(&due);
            let ghost sc = self.view();
            self.drop_retirements(&due);
            let ghost sr = self.view();
            while mover_groups.len() > 0
                invariant
                    mover_groups@.len() <= mg.len(),
                    forall|j: int|
                        0 <= j < mover_groups@.len() ==> (#[trigger] mover_groups@[j]) == mg[mg.len() - 1 - j],
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.names.wf(),
                    self.view() == (ArenasView { outputs: self.view().outputs, ..sr }),
                    super::seq_extends(sr.outputs, self.view().outputs),
                    self.view().outputs.len() == sr.outputs.len() + (mg.len() - mover_groups@.len()),
                    forall|g: int| 0 <= g < mg.len() ==> {
                        let (m, ps) = #[trigger] mg[g];
                        &&& m != pre.lessee
                        &&& ps@.len() > 0
                        &&& forall|j: int| 0 <= j < ps@.len() ==> taken(pre, due@, #[trigger] ps@[j])
                    },
                    forall|g: int| 0 <= g < mg.len() - mover_groups@.len() ==> match #[trigger] self.view().outputs[sr.outputs.len() + g] {
                        Output::Deallocate(d) => d.spec_mover() == Some(mg[g].0) && d.spec_pages() == mg[g].1@,
                        _ => false,
                    },
                    forall|k: int| sr.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                        Output::Deallocate(d) => d.spec_mover() is Some
                            && forall|j: int| 0 <= j < d.spec_pages().len() ==> taken(pre, due@, #[trigger] d.spec_pages()[j]),
                        _ => false,
                    },
                decreases mover_groups@.len(),
            {
                let ghost mi = (mg.len() - mover_groups@.len()) as int;
                if let Some((m, mpages)) = mover_groups.pop() {
                    let ghost pre_out = self.view().outputs;
                    self.outputs.push_back(Output::Deallocate(Deallocate {
                        owner: self.lessee,
                        mover: Some(m),
                        pages: mpages,
                    }));
                    proof {
                        assert(m == mg[mi].0 && mpages == mg[mi].1);
                        assert forall|g: int| 0 <= g < mi + 1 implies match #[trigger] self.view().outputs[sr.outputs.len() + g] {
                            Output::Deallocate(d) => d.spec_mover() == Some(mg[g].0) && d.spec_pages() == mg[g].1@,
                            _ => false,
                        } by {
                            if g < mi {
                                assert(self.view().outputs[sr.outputs.len() + g] == pre_out[sr.outputs.len() + g]);
                            } else {
                                assert(self.view().outputs[sr.outputs.len() + g] == self.view().outputs.last());
                            }
                        };
                    }
                }
            }
            let ghost sm = self.view();
            let ghost pages = freed@;
            if freed.len() > 0 {
                self.outputs.push_back(Output::Deallocate(Deallocate {
                    owner: self.lessee,
                    mover: None,
                    pages: freed,
                }));
            }
            proof {
                assert forall|b: int, x: Held, ri: int|
                    #![trigger pre.arenas[b].held.contains(x), pre.retirements[ri]]
                    0 <= b < pre.arenas.len()
                        && pre.arenas[b].held.contains(x)
                        && is_due(x.hold, due@)
                        && 0 <= ri < pre.retirements.len()
                        && x.hold == (Hold::Retired { retirement: pre.retirements[ri].id })
                        && pre.retirements[ri].mover is Some
                        && pre.retirements[ri].mover.unwrap() != pre.lessee
                    implies exists|k: int|
                        sr.outputs.len() <= k < sm.outputs.len()
                            && match #[trigger] sm.outputs[k] {
                                Output::Deallocate(d) =>
                                    d.spec_mover() == pre.retirements[ri].mover
                                        && d.spec_pages().contains(page_of(pre.arenas[b].index, x)),
                                _ => false,
                            }
                by {
                    assert(s0.arenas == pre.arenas && s0.retirements == pre.retirements && s0.lessee == pre.lessee);
                    let g = choose|g: int|
                        0 <= g < mg.len()
                            && (#[trigger] mg[g]).0 == pre.retirements[ri].mover.unwrap()
                            && mg[g].1@.contains(page_of(pre.arenas[b].index, x));
                    let k = sr.outputs.len() + g;
                    assert(sr.outputs.len() <= k < sm.outputs.len());
                    assert(match sm.outputs[k] {
                        Output::Deallocate(d) => d.spec_mover() == Some(mg[g].0) && d.spec_pages() == mg[g].1@,
                        _ => false,
                    });
                };
                lemma_advance_freed(pre, s0, sc, sr, sm, self.view(), due@, pages, client, group, completed);
            }
        } else {
            proof {
                let s1 = self.view();
                assert forall|b: int| 0 <= b < pre.arenas.len() implies compacted_arena(pre, s1, b, due@) by {
                    assert(s1.arenas[b] == pre.arenas[b]);
                    assert forall|x: Held| #[trigger] s1.arenas[b].held.contains(x) <==> (pre.arenas[b].held.contains(x)
                        && !is_due(x.hold, due@)) by {
                        if is_due(x.hold, due@) {
                            assert(due@.len() == 0);
                        }
                    };
                };
                assert forall|x: Retirement| #[trigger] s1.retirements.contains(x) <==> (pre.retirements.contains(x)
                    && !due@.contains(x.id)) by {};
            }
        }
        let ghost s1 = self.view();
        proof {
            assert(advanced(pre, s0, s1, due@, client, group, completed));
        }
        self.check_waiting();
        let ghost s2 = self.view();
        let idle = match self.question {
            Question::Idle => true,
            _ => false,
        };
        // A word of 0 the table did not hold is read, not a batch's end: no step of the lessee's
        // session ended for it.
        if grew && completed > 0 && client == self.lessee.0 && idle && self.next_id < u64::MAX {
            self.ask_migrate(Vec::new(), Vec::new());
        }
        proof {
            lemma_advance_done(pre, s0, s1, s2, self.view(), client, group, completed, due@);
        }
    }

    /// Flushes any retirements whose readers are already reached by `self.completed` without
    /// modifying `completed` or opening a step-end `Migrate` question, returning freed pages to
    /// their allocators and resuming any settled shortage episode (`S9-006`).
    pub(crate) fn flush_retired(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view().owner == old(self).view().owner,
            final(self).view().lessee == old(self).view().lessee,
            final(self).view().arenas.len() == old(self).view().arenas.len(),
    {
        if self.retirements.len() == 0 {
            return;
        }
        let ghost pre = self.view();
        let due = self.due_retirements();
        if due.len() == 0 {
            return;
        }
        let mut mover_groups = self.collect_due_mover_pages(&due);
        vec_reverse(&mut mover_groups);
        let freed = self.compact_all(&due);
        let ghost sc = self.view();
        self.drop_retirements(&due);
        let ghost sr = self.view();
        while mover_groups.len() > 0
            invariant
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.view() == (ArenasView { outputs: self.view().outputs, ..sr }),
                super::seq_extends(sr.outputs, self.view().outputs),
            decreases mover_groups@.len(),
        {
            if let Some((m, mpages)) = mover_groups.pop() {
                self.outputs.push_back(Output::Deallocate(Deallocate {
                    owner: self.lessee,
                    mover: Some(m),
                    pages: mpages,
                }));
            }
        }
        if freed.len() > 0 {
            self.outputs.push_back(Output::Deallocate(Deallocate {
                owner: self.lessee,
                mover: None,
                pages: freed,
            }));
        }
        let ghost s1 = self.view();
        self.check_waiting();
        proof {
            let post = self.view();
            assert(s1.arenas == sc.arenas);
            assert(advanced_arenas(pre, sc, due@));
            assert(advanced_arenas(pre, s1, due@)) by {
                assert forall|b: int| 0 <= b < pre.arenas.len() implies compacted_arena(pre, s1, b, due@) by {
                    assert(compacted_arena(pre, sc, b, due@));
                    assert(s1.arenas[b] == sc.arenas[b]);
                };
            };
            assert(advanced_records(pre, s1, due@));
            assert(post.arenas == s1.arenas);
            assert(post.retirements == s1.retirements);
            assert(post.flights == pre.flights);
            assert(post.owner == pre.owner);
            assert(post.lessee == pre.lessee);
            lemma_advance_wf(pre, s1, post, due@);
            lemma_advance_moves(pre, s1, post, due@);
            assert(spec_ids_wf(post)) by {
                assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
                    assert(post.retirements.contains(post.retirements[i]));
                    let k = choose|k: int| 0 <= k < pre.retirements.len() && pre.retirements[k] == post.retirements[i];
                    assert(pre.retirements[k].id < pre.next_id);
                };
                assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
                    assert(pre.flights[j].id < pre.next_id);
                };
                assert forall|i: int, j: int|
                    #![trigger post.retirements[i], post.flights[j]]
                    0 <= i < post.retirements.len() && 0 <= j < post.flights.len()
                    implies post.retirements[i].id != post.flights[j].id
                by {
                    assert(post.retirements.contains(post.retirements[i]));
                    let k = choose|k: int| 0 <= k < pre.retirements.len() && pre.retirements[k] == post.retirements[i];
                    assert(pre.retirements[k].id != pre.flights[j].id);
                };
            };
        }
    }

    /// The move `id` of a shortage episode ended: the episode no longer waits for it, and waits for
    /// the retirement of its source when the move retired it.
    fn note_moved(&mut self, id: u64, retired: bool)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).view() == (ArenasView { question: final(self).view().question, ..old(self).view() }),
            is_idle(final(self).view().question) == is_idle(old(self).view().question),
            question_below(old(self).view().question, old(self).view().next_id) ==> question_below(
                final(self).view().question,
                final(self).view().next_id,
            ),
    {
        let mut question = Question::Idle;
        core::mem::swap(&mut self.question, &mut question);
        let question = match question {
            Question::Waiting { retry, flights, retirements } => {
                let mut flights = flights;
                let mut retirements = retirements;
                if remove_id(&mut flights, id) && retired {
                    retirements.push(id);
                }
                Question::Waiting { retry, flights, retirements }
            },
            other => other,
        };
        self.question = question;
    }

    /// The position of the range the arenas hold at the page `p` as `hold`.
    fn locate(&self, p: Page, Ghost(hold): Ghost<Hold>) -> (a: usize)
        requires
            spec_arenas_wf(self.view()),
            holds(self.view(), p, hold),
        ensures
            at_arena(self.view(), a as int, p.arena),
            0 <= extents::place(self.view().arenas[a as int].held, p.offset) < self.view().arenas[a as int].held.len(),
            self.view().arenas[a as int].held[extents::place(self.view().arenas[a as int].held, p.offset)].offset == p.offset,
            self.view().arenas[a as int].held[extents::place(self.view().arenas[a as int].held, p.offset)].bytes == p.bytes,
            self.view().arenas[a as int].held[extents::place(self.view().arenas[a as int].held, p.offset)].hold == hold,
    {
        let ghost v = self.view();
        let ghost w = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == hold;
        let a = match position(&self.arenas, p.arena) {
            Some(a) => a,
            None => {
                proof {
                    assert(self.arenas@[w.0].view() == v.arenas[w.0]);
                    assert(false);
                }
                return 0;
            },
        };
        proof {
            assert(self.arenas@[a as int].view() == v.arenas[a as int]);
            lemma_arena_unique(v, w.0, a as int, p.arena);
            assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
        }
        proof {
            extents::lemma_place(v.arenas[a as int].held, w.1);
        }
        a
    }

    /// The places of a move's source (when internal), and of its destination when in an arena,
    /// which the invariant holds for a move in flight.
    fn end_places(&self, fl: &Flight) -> (res: (usize, usize))
        requires
            spec_arenas_wf(self.view()),
            !fl.external ==> holds(self.view(), fl.from, Hold::Live(fl.block)),
            is_page(fl.to) ==> holds(self.view(), page_in(fl.to), Hold::Moving { move_id: fl.id }),
        ensures
            !fl.external ==> {
                &&& at_arena(self.view(), res.0 as int, fl.from.arena)
                &&& 0 <= extents::place(self.view().arenas[res.0 as int].held, fl.from.offset) < self.view().arenas[res.0 as int].held.len()
                &&& self.view().arenas[res.0 as int].held[extents::place(self.view().arenas[res.0 as int].held, fl.from.offset)].offset == fl.from.offset
                &&& self.view().arenas[res.0 as int].held[extents::place(self.view().arenas[res.0 as int].held, fl.from.offset)].bytes == fl.from.bytes
                &&& self.view().arenas[res.0 as int].held[extents::place(self.view().arenas[res.0 as int].held, fl.from.offset)].hold == Hold::Live(fl.block)
            },
            is_page(fl.to) ==> {
                &&& at_arena(self.view(), res.1 as int, page_in(fl.to).arena)
                &&& 0 <= extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset) < self.view().arenas[res.1 as int].held.len()
                &&& self.view().arenas[res.1 as int].held[extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset)].offset == page_in(fl.to).offset
                &&& self.view().arenas[res.1 as int].held[extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset)].bytes == page_in(fl.to).bytes
                &&& self.view().arenas[res.1 as int].held[extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset)].hold == Hold::Moving { move_id: fl.id }
            },
            !is_page(fl.to) ==> res.1 == res.0,
    {
        let sa = if fl.external { 0 } else { self.locate(fl.from, Ghost(Hold::Live(fl.block))) };
        match fl.to {
            Location::Page(q) => {
                let da = self.locate(q, Ghost(Hold::Moving { move_id: fl.id }));
                (sa, da)
            },
            Location::Tier(_) => (sa, sa),
        }
    }

    /// The source of the move `fl` at its end by `fin`, the `sk`-th range `src` of the arena at
    /// `sa` (when `!fl.external`). When the end retires it, a retirement under the move's number
    /// waits for the batches that read it (`after`, and those of a release of the block while it
    /// moved) and an internal source range takes it; otherwise the ledger is left as it was.
    fn end_source(&mut self, fin: &Finished, fl: &Flight, sa: usize, Ghost(sk): Ghost<int>, Ghost(src): Ghost<Held>)
        requires
            !fl.external ==> {
                &&& 0 <= sa < old(self).view().arenas.len()
                &&& arena_wf(old(self).view().arenas[sa as int].held, old(self).view().arenas[sa as int].bytes)
                &&& 0 <= sk < old(self).view().arenas[sa as int].held.len()
                &&& old(self).view().arenas[sa as int].held[sk] == src
                &&& src.offset == fl.from.offset
                &&& src.hold == Hold::Live(fl.block)
            },
            fl.id == fin.spec_id(),
        ensures
            final(self).names == old(self).names,
            final(self).view() == (ArenasView {
                arenas: final(self).view().arenas,
                retirements: final(self).view().retirements,
                ..old(self).view()
            }),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            retires(*fin, *fl) ==> {
                &&& final(self).view().retirements.len() == old(self).view().retirements.len() + 1
                &&& forall|i: int|
                    0 <= i < old(self).view().retirements.len() ==> #[trigger] final(self).view().retirements[i]
                        == old(self).view().retirements[i]
                &&& final(self).view().retirements.last().id == fl.id
                &&& final(self).view().retirements.last().readers@ == finish_readers(*fin, *fl)
                &&& final(self).view().retirements.last().mover == finish_mover(*fin, *fl)
            },
            !retires(*fin, *fl) ==> final(self).view() == old(self).view(),
            fl.external ==> final(self).view().arenas == old(self).view().arenas,
            !fl.external ==> {
                &&& final(self).view().arenas.len() == old(self).view().arenas.len()
                &&& forall|b: int|
                    0 <= b < old(self).view().arenas.len() && b != sa ==> #[trigger] final(self).view().arenas[b]
                        == old(self).view().arenas[b]
                &&& final(self).view().arenas[sa as int].index == old(self).view().arenas[sa as int].index
                &&& final(self).view().arenas[sa as int].medium == old(self).view().arenas[sa as int].medium
                &&& final(self).view().arenas[sa as int].bytes == old(self).view().arenas[sa as int].bytes
                &&& final(self).view().arenas[sa as int].owner == old(self).view().arenas[sa as int].owner
                &&& arena_wf(final(self).view().arenas[sa as int].held, final(self).view().arenas[sa as int].bytes)
                // Every other range of the source's arena stays at its place.
                &&& final(self).view().arenas[sa as int].held.len() == old(self).view().arenas[sa as int].held.len()
                &&& forall|k: int|
                    0 <= k < old(self).view().arenas[sa as int].held.len() && k != sk ==> #[trigger] final(self).view().arenas[sa
                        as int].held[k] == old(self).view().arenas[sa as int].held[k]
                &&& forall|x: Held|
                    #[trigger] final(self).view().arenas[sa as int].held.contains(x) <==> ((old(self).view().arenas[sa as int].held.contains(x)
                        && x != src) || x == source_after(*fin, *fl, src))
            },
    {
        if fin.ok || fl.released.is_some() {
            let mut readers = copy_stamps(&fin.after);
            if let Some(rs) = &fl.released {
                append_stamps(&mut readers, rs);
            }
            let mover = if fin.ok { Some(fl.owner) } else { None };
            self.retirements.push(Retirement { id: fl.id, readers, mover });
            if !fl.external {
                self.arenas[sa].held.set_hold(fl.from.offset, Ghost(sk), Hold::Retired { retirement: fl.id });
            }
        } else {
            proof {
                if !fl.external {
                    // The source keeps its hold: it is its own range after the end.
                    assert(source_after(*fin, *fl, src) == src);
                }
            }
        }
    }

    /// The destination of the move `fl` at its end by `fin`, when in an arena the `dk`-th range
    /// `dst` of the arena at `da`. When the move ended well the range becomes the block's page, or
    /// a range retired under the move's number when the block was released meanwhile; when it
    /// failed the range is taken out, and its page is returned to be deallocated. A destination in
    /// a tier changes nothing. Only the destination's arena changes.
    fn end_destination(&mut self, fin: &Finished, fl: &Flight, da: usize, Ghost(dk): Ghost<int>, Ghost(dst): Ghost<Held>) -> (pages: Vec<Page>)
        requires
            is_page(fl.to) ==> {
                &&& 0 <= da < old(self).view().arenas.len()
                &&& arena_wf(old(self).view().arenas[da as int].held, old(self).view().arenas[da as int].bytes)
                &&& 0 <= dk < old(self).view().arenas[da as int].held.len()
                &&& old(self).view().arenas[da as int].held[dk] == dst
                &&& dst.offset == page_in(fl.to).offset
            },
        ensures
            final(self).names == old(self).names,
            final(self).view() == (ArenasView { arenas: final(self).view().arenas, ..old(self).view() }),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            pages@ == (if is_page(fl.to) && !fin.spec_ok() { seq![page_in(fl.to)] } else { Seq::<Page>::empty() }),
            !is_page(fl.to) ==> final(self).view().arenas == old(self).view().arenas,
            is_page(fl.to) ==> {
                &&& final(self).view().arenas.len() == old(self).view().arenas.len()
                &&& forall|b: int|
                    0 <= b < old(self).view().arenas.len() && b != da ==> #[trigger] final(self).view().arenas[b]
                        == old(self).view().arenas[b]
                &&& final(self).view().arenas[da as int].index == old(self).view().arenas[da as int].index
                &&& final(self).view().arenas[da as int].medium == old(self).view().arenas[da as int].medium
                &&& final(self).view().arenas[da as int].bytes == old(self).view().arenas[da as int].bytes
                &&& final(self).view().arenas[da as int].owner == old(self).view().arenas[da as int].owner
                &&& arena_wf(final(self).view().arenas[da as int].held, final(self).view().arenas[da as int].bytes)
                &&& fin.spec_ok() ==> forall|x: Held|
                    #[trigger] final(self).view().arenas[da as int].held.contains(x) <==> ((old(self).view().arenas[da
                        as int].held.contains(x) && x != dst) || x == destination_after(*fl, dst))
                &&& !fin.spec_ok() ==> forall|x: Held|
                    #[trigger] final(self).view().arenas[da as int].held.contains(x) <==> (old(self).view().arenas[da
                        as int].held.contains(x) && x != dst)
                &&& !fin.spec_ok() ==> free_in(final(self).view().arenas[da as int].held, dst.offset as int, dst.bytes as int)
            },
    {
        let mut pages: Vec<Page> = Vec::new();
        match fl.to {
            Location::Page(q) => {
                if !fin.ok {
                    self.arenas[da].held.remove(q.offset, Ghost(dk));
                    pages.push(q);
                } else if fl.released.is_none() {
                    self.arenas[da].held.set_hold(q.offset, Ghost(dk), Hold::Live(fl.block));
                } else {
                    self.arenas[da].held.set_hold(q.offset, Ghost(dk), Hold::Retired { retirement: fl.id });
                }
            },
            Location::Tier(_) => {},
        }
        proof {
            if is_page(fl.to) && !fin.spec_ok() {
                assert(pages@ =~= seq![page_in(fl.to)]);
            } else {
                assert(pages@ =~= Seq::<Page>::empty());
            }
        }
        pages
    }

    /// The outputs of the move `fl`'s end by `fin`: the deallocation of `pages`, the failed
    /// destination's page if any, the repointing of the block's tables when the move ended well
    /// and its block was not released, or `ExternalEnded` for an external move that failed or was
    /// released in flight. Only the outputs change.
    fn end_outputs(&mut self, fin: &Finished, fl: &Flight, pages: Vec<Page>)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).view() == (ArenasView { outputs: final(self).view().outputs, ..old(self).view() }),
            final(self).outputs.wf(),
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            super::seq_extends(old(self).view().outputs, final(self).view().outputs),
            forall|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len()
                    ==> match #[trigger] final(self).view().outputs[k] {
                    Output::Deallocate(d) => d.spec_pages() == pages@ && pages@.len() > 0,
                    Output::Repointed(r) => fin.spec_ok() && fl.released.is_none() && r.spec_block() == fl.block
                        && r.spec_from() == fl.from && r.spec_to() == fl.to,
                    Output::ExternalEnded(e) => fl.external && (!fin.spec_ok() || fl.released.is_some())
                        && e.spec_block() == fl.block && e.spec_from() == fl.from
                        && e.spec_released() == fl.released.is_some(),
                    _ => false,
                },
            pages@.len() > 0 ==> match final(self).view().outputs[old(self).view().outputs.len() as int] {
                Output::Deallocate(d) => d.spec_pages() == pages@,
                _ => false,
            } && old(self).view().outputs.len() < final(self).view().outputs.len(),
    {
        if pages.len() > 0 {
            self.outputs.push_back(Output::Deallocate(Deallocate { owner: self.lessee, mover: None, pages }));
        }
        if fin.ok && fl.released.is_none() {
            let after = copy_stamps(&fin.after);
            self.outputs.push_back(Output::Repointed(Repointed { block: fl.block, from: fl.from, to: fl.to, after }));
        } else if fl.external {
            let mut after = copy_stamps(&fin.after);
            if let Some(rs) = &fl.released {
                append_stamps(&mut after, rs);
            }
            self.outputs.push_back(Output::ExternalEnded(ExternalEnded {
                block: fl.block,
                from: fl.from,
                released: fl.released.is_some(),
                after,
            }));
        }
    }

    /// A move ended: `ok` when its copy and the workers' repointing of its block's tables
    /// succeeded, `after` the stamps of the last batches that read the page at its old place.
    ///
    /// When it ended well, the destination becomes the block's page and the source is retired
    /// under `after`; when it failed, the destination is free again and the source stays the
    /// block's page. A move whose block was released meanwhile retires both under `after` and the
    /// release's stamps (I3). The source, the destination and the outputs each change in a step of
    /// their own (`end_source`, `end_destination`, `end_outputs`), whose postconditions are the
    /// facts `lemma_end_state` reads.
    fn finished(&mut self, fin: Finished)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Finished(fin)),
    {
        // Every arena's ranges are ordered (I1) and a range is found at the place of its offset:
        // facts the steps and lemmas below read whole, so this body only passes them on. Hidden,
        // they are not instantiated over every pair of the ranges of the four ledgers it names.
        hide(ordered);
        hide(extents::place);
        let ghost pre = self.view();
        let ghost input = Input::Finished(fin);
        let j = match self.flight_index(fin.id) {
            Some(j) => j,
            None => {
                self.refuse(1);
                proof {
                    lemma_ignored(pre, self.view(), input);
                }
                return;
            },
        };
        let fl = self.flights.remove(j);
        let ghost v0 = self.view();
        proof {
            assert(fl == pre.flights[j as int]);
            if !fl.external {
                assert(holds(pre, fl.from, Hold::Live(fl.block)));
            }
            assert(v0.arenas == pre.arenas);
            lemma_same_arenas(pre, v0);
        }
        let retire = fin.ok || fl.released.is_some();
        // The source and the destination, located before anything changes.
        proof {
            match fl.to {
                Location::Page(q) => {
                    assert(holds(pre, q, Hold::Moving { move_id: fl.id }));
                },
                Location::Tier(_) => {},
            }
        }
        let (sa, da) = self.end_places(&fl);
        let ghost sk = if !fl.external { extents::place(v0.arenas[sa as int].held, fl.from.offset) } else { 0 };
        let ghost dk = match fl.to {
            Location::Page(q) => extents::place(v0.arenas[da as int].held, q.offset),
            Location::Tier(_) => sk,
        };
        let ghost src = if !fl.external {
            self.arenas@[sa as int].held@[sk]
        } else {
            Held { offset: 0, bytes: 0, align: 0, hold: Hold::Live(fl.block) }
        };
        let ghost dst = if is_page(fl.to) { self.arenas@[da as int].held@[dk] } else { src };
        proof {
            if !fl.external {
                assert(pre.arenas[sa as int].held[sk] == src);
                assert(pre.arenas[sa as int].held.contains(src));
                assert(arena_wf(v0.arenas[sa as int].held, v0.arenas[sa as int].bytes));
            }
            if is_page(fl.to) {
                assert(pre.arenas[da as int].held[dk] == dst);
                assert(pre.arenas[da as int].held.contains(dst));
                assert(arena_wf(v0.arenas[da as int].held, v0.arenas[da as int].bytes));
            }
        }
        self.end_source(&fin, &fl, sa, Ghost(sk), Ghost(src));
        let ghost v1 = self.view();
        proof {
            if is_page(fl.to) {
                if !fl.external {
                    // The destination is not the source: their holds differ, so it keeps its place.
                    assert(src.hold != dst.hold);
                    if da == sa {
                        assert(dk != sk);
                    }
                }
                assert(v1.arenas[da as int].held[dk] == dst);
                assert(v1.arenas[da as int].held.contains(dst));
            }
        }
        let pages = self.end_destination(&fin, &fl, da, Ghost(dk), Ghost(dst));
        let ghost v2 = self.view();
        let ghost dealloc = pages@;
        self.end_outputs(&fin, &fl, pages);
        let ghost s0 = self.view();
        proof {
            lemma_end_state(pre, v0, v1, v2, s0, fin, fl, j as int, sa as int, src, da as int, dst, dealloc);
        }
        // Fixity transitions at a move's end:
        // - If `fin.ok && fl.released.is_none()` and `fl.to == Page(q)`: `q` left `Hold::Moving`
        //   for `Hold::Live(fl.block)`; state `fixed: true` if its block is named fixed (noting
        //   late fixity), or `fixed: false` if movable again.
        // - If `!fin.ok && fl.released.is_none()` and `!fl.external`: `fl.from` left `moving_from`
        //   while remaining `Hold::Live(fl.block)`; state `fixed: false` if movable again.
        // - Whenever a page transitions to `Hold::Retired`, record it in `late_retired` if a
        //   `migrate` question is open.
        if retire {
            let mut late_pages: Vec<Page> = Vec::new();
            if !fl.external {
                late_pages.push(fl.from);
            }
            if fl.released.is_some() {
                if let Location::Page(q) = fl.to {
                    late_pages.push(q);
                }
            }
            if late_pages.len() > 0 {
                self.note_late_retired(&late_pages);
            }
        }
        if fin.ok && fl.released.is_none() {
            if let Location::Page(q) = fl.to {
                if self.holds_at(q, Hold::Live(fl.block)) {
                    if self.is_fixed(fl.block) {
                        let mut pages: Vec<Page> = Vec::new();
                        pages.push(q);
                        proof {
                            assert(pages@[0] == q);
                            assert(stated_fixity(s0, q, true));
                        }
                        self.state_fixity(pages, true, Ghost(s0));
                        let mut blocks: Vec<BlockId> = Vec::new();
                        blocks.push(fl.block);
                        self.note_late(&blocks);
                    } else if self.flight_from(q).is_none() {
                        let mut pages: Vec<Page> = Vec::new();
                        pages.push(q);
                        proof {
                            assert(pages@[0] == q);
                            assert(stated_fixity(s0, q, false));
                        }
                        self.state_fixity(pages, false, Ghost(s0));
                    }
                }
            }
        } else if !fin.ok && fl.released.is_none() && !fl.external {
            if !self.is_fixed(fl.block) && self.holds_at(fl.from, Hold::Live(fl.block)) && self.flight_from(fl.from).is_none() {
                let mut pages: Vec<Page> = Vec::new();
                pages.push(fl.from);
                proof {
                    assert(pages@[0] == fl.from);
                    assert(stated_fixity(s0, fl.from, false));
                }
                self.state_fixity(pages, false, Ghost(s0));
            }
        }
        let ghost s1 = self.view();
        proof {
            if s1 != s0 {
                assert(fixity_stated(s0, s1, s0));
            } else {
                assert(fixity_stated(s0, s1, s0));
            }
            lemma_end_fixed(pre, s0, s1, fin, fl, j as int, sa as int, src, da as int, dst);
        }
        self.note_moved(fl.id, retire);
        let ghost s2 = self.view();
        self.check_waiting();
        proof {
            lemma_end_done(pre, s1, s2, self.view(), fin, fl, j as int, sa as int, src, da as int, dst);
        }
    }

    /// Checks a move the allocator answered: from a live page that is not moving, to a tier, or
    /// to free bytes of an arena at the page's alignment. Returns the page's block, its alignment
    /// and the destination's arena, or `None` for a move the ledger refuses. Whether the block is
    /// fixed is the caller's to check ([`Arenas::migrated`]).
    fn check_move(&self, page: Page, to: Location) -> (res: Option<(BlockId, u64, usize)>)
        requires
            spec_arenas_wf(self.view()),
        ensures
            match res {
                Some((block, align, qa)) => {
                    &&& holds(self.view(), page, Hold::Live(block))
                    &&& !moving_from(self.view(), page)
                    &&& align > 0
                    &&& is_page(to) ==> {
                        &&& at_arena(self.view(), qa as int, page_in(to).arena)
                        &&& page_in(to).bytes == page.bytes
                        &&& page_in(to).bytes > 0
                        &&& within(
                            Held {
                                offset: page_in(to).offset,
                                bytes: page_in(to).bytes,
                                align,
                                hold: Hold::Moving { move_id: self.view().next_id },
                            },
                            self.view().arenas[qa as int].bytes,
                        )
                        &&& free_in(self.view().arenas[qa as int].held, page_in(to).offset as int, page_in(to).bytes as int)
                    }
                },
                None => true,
            },
    {
        let ghost v = self.view();
        let a = match position(&self.arenas, page.arena) {
            Some(a) => a,
            None => return None,
        };
        proof {
            assert(self.arenas@[a as int].view() == v.arenas[a as int]);
            assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
        }
        let found = self.arenas[a].held.find(page.offset);
        let ghost k = extents::place(v.arenas[a as int].held, page.offset);
        let e = match found {
            Some(e) => e,
            None => return None,
        };
        if e.bytes != page.bytes {
            return None;
        }
        let block = match e.hold {
            Hold::Live(b) => b,
            _ => return None,
        };
        if self.flight_from(page).is_some() {
            return None;
        }
        proof {
            assert(v.arenas[a as int].held[k] == e);
            assert(at_arena(v, a as int, page.arena));
            assert(holds(v, page, Hold::Live(block)));
            assert(within(e, v.arenas[a as int].bytes));
        }
        match to {
            Location::Tier(_) => Some((block, e.align, 0)),
            Location::Page(q) => {
                let qa = match position(&self.arenas, q.arena) {
                    Some(qa) => qa,
                    None => return None,
                };
                proof {
                    assert(self.arenas@[qa as int].view() == v.arenas[qa as int]);
                    assert(arena_wf(v.arenas[qa as int].held, v.arenas[qa as int].bytes));
                }
                let bytes = self.arenas[qa].bytes;
                if q.bytes != page.bytes || q.bytes > bytes || q.offset > bytes - q.bytes || q.offset % e.align != 0 {
                    return None;
                }
                if !self.arenas[qa].held.fits(q.offset, q.bytes) {
                    return None;
                }
                Some((block, e.align, qa))
            },
        }
    }

    /// The moves the allocator answered to `migrate`: each one the ledger accepts holds its
    /// destination for it and leaves as a `Move`; the others are refused. With pages unplaced, the
    /// shortage episode waits for the moves to end and their sources to return before it asks
    /// `allocate` again; otherwise the question closes.
    fn migrated(&mut self, mig: Migrated)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Migrated(mig)),
    {
        let ghost pre = self.view();
        let ghost input = Input::Migrated(mig);
        let asked = match &self.question {
            Question::Migrate { id, .. } => *id == mig.id,
            _ => false,
        };
        if !asked {
            self.refuse(1);
            proof {
                lemma_ignored(pre, self.view(), input);
            }
            return;
        }
        let mut question = Question::Idle;
        core::mem::swap(&mut self.question, &mut question);
        let retry = match question {
            Question::Migrate { retry, .. } => retry,
            _ => Vec::new(),
        };
        let ghost u = retry@;
        proof {
            let c = self.view();
            assert(c.arenas == pre.arenas);
            lemma_ledger_kept(pre, c);
            assert(spec_ledger_wf(c));
            assert forall|b: int, k: int|
                #![trigger c.arenas[b].held[k]]
                0 <= b < c.arenas.len() && 0 <= k < c.arenas[b].held.len() implies starts_in(
                pre.arenas[b].held,
                c.arenas[b].held[k].offset,
            ) by {
                assert(pre.arenas[b].held[k] == c.arenas[b].held[k]);
            };
            assert forall|b: int, x: Held| 0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x) implies #[trigger] c.arenas[b].held.contains(x) by {};
            assert(migrating(pre, c));
        }
        // The blocks whose fixity was stated and pages retired after the question was asked: the
        // allocator answered without them.
        let mut late: Vec<BlockId> = Vec::new();
        core::mem::swap(&mut late, &mut self.late);
        let mut late_retired: Vec<Page> = Vec::new();
        core::mem::swap(&mut late_retired, &mut self.late_retired);
        let mut accepted: Vec<u64> = Vec::new();
        let mut move_fixed: Vec<Page> = Vec::new();
        let mut refused: u64 = 0;
        let mut i: usize = 0;
        while i < mig.moves.len()
            invariant
                0 <= i <= mig.moves@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                migrating(pre, self.view()),
                forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(self.view(), #[trigger] move_fixed@[j], true),
            decreases mig.moves@.len() - i,
        {
            let (page, to) = mig.moves[i];
            let ghost c0 = self.view();
            // A move needs a number: once they ran out, every move is refused.
            let checked = if self.next_id < u64::MAX { self.check_move(page, to) } else { None };
            // A block another queue pair names is fixed: no move of it starts. A move of a block
            // stated fixed or a page retired after the question was asked is dropped without a
            // refusal: the allocator could not know, and its destination returns to it as a
            // refused move's does, when the next question finds that the move did not start.
            let checked = match checked {
                Some((block, align, qa)) => {
                    if self.is_fixed(block) {
                        if !contains_block(&late, block) {
                            refused = if refused < u64::MAX { refused + 1 } else { refused };
                        }
                        None
                    } else {
                        Some((block, align, qa))
                    }
                },
                None => {
                    if !contains_page(&late_retired, page) {
                        refused = if refused < u64::MAX { refused + 1 } else { refused };
                    }
                    None
                },
            };
            match checked {
                Some((block, align, qa)) => {
                    let fid = self.next_id;
                    match to {
                        Location::Page(q) => {
                            self.arenas[qa].held.insert(
                                Held { offset: q.offset, bytes: q.bytes, align, hold: Hold::Moving { move_id: fid } },
                            );
                        },
                        Location::Tier(_) => {},
                    }
                    self.next_id = fid + 1;
                    // The lessee's workers carry the move out: its token is held for them, and its
                    // end comes back by its number whoever holds the lease by then.
                    let owner = self.lessee;
                    self.flights.push(Flight { id: fid, block, from: page, to, align, released: None, owner, external: false });
                    let after = copy_stamps(&self.writers);
                    self.outputs.push_back(Output::Move(Move { id: fid, owner, block, page, to, after }));
                    accepted.push(fid);
                    let ghost c1 = self.view();
                    let ghost mf0 = move_fixed@;
                    move_fixed.push(page);
                    if let Location::Page(q) = to {
                        move_fixed.push(q);
                    }
                    proof {
                        lemma_move_started(pre, c0, c1, page, to, block, align, qa as int, fid, false);
                        assert(c1.flights.last().from == page);
                        assert(moving_from(c1, page));
                        assert(holds(c1, page, Hold::Live(block)));
                        assert(stated_fixity(c1, page, true));
                        if let Location::Page(q) = to {
                            assert(holds(c1, q, Hold::Moving { move_id: fid }));
                            assert(stated_fixity(c1, q, true));
                        }
                        assert forall|k: int| 0 <= k < move_fixed@.len() implies stated_fixity(c1, #[trigger] move_fixed@[k], true) by {
                            if k < mf0.len() {
                                assert(move_fixed@[k] == mf0[k]);
                                assert(stated_fixity(c0, mf0[k], true));
                                assert forall|a: int, x: Held| 0 <= a < c0.arenas.len() && c0.arenas[a].held.contains(x) implies #[trigger] c1.arenas[a].held.contains(x) by {};
                                assert forall|f: int| 0 <= f < c0.flights.len() implies c1.flights.contains(#[trigger] c0.flights[f]) by {
                                    assert(c1.flights[f] == c0.flights[f]);
                                };
                                lemma_stated_fixed_preserved_by_move(c0, c1, mf0[k]);
                            }
                        };
                    }
                },
                None => {},
            }
            i = i + 1;
        }
        let ghost c = self.view();
        self.state_fixity(move_fixed, true, Ghost(c));
        let ghost cf = self.view();
        if refused > 0 {
            self.refuse(refused);
        }
        let ghost s1 = self.view();
        proof {
            assert forall|k: int| c.outputs.len() <= k < s1.outputs.len() implies match #[trigger] s1.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cf.outputs.len() {
                    assert(s1.outputs[k] == cf.outputs[k]);
                }
            };
        }
        if retry.len() == 0 {
            self.finish_question_prefer_publish();
        } else {
            self.question = Question::Waiting { retry, flights: accepted, retirements: Vec::new() };
            let ghost s2 = self.view();
            self.check_waiting();
            proof {
                assert(!is_idle(s2.question));
                assert(question_below(s2.question, s2.next_id));
            }
        }
        proof {
            let post = self.view();
            assert(s1.question == Question::Idle);
            assert forall|k: int| s1.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                if post.next_id != u64::MAX {
                    assert(k == s1.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
            lemma_migrated_done(pre, c, s1, post, mig, u);
        }
    }

    /// Checks the offset `o` the allocator chose for the `i`-th demand against I1: inside its
    /// arena at its alignment, apart from every range the arena holds, from every range the
    /// answer staged, and from the run's other candidates. The candidate, or `None` to refuse.
    fn candidate(
        &self,
        temp: &Vec<Vec<Held>>,
        undone: &Vec<Vec<Held>>,
        run: &Vec<(usize, Held)>,
        demands: &Vec<Demand>,
        i: usize,
        o: u64,
    ) -> (res: Option<(usize, Held)>)
        requires
            spec_arenas_wf(self.view()),
            staged(self.view(), temp@, undone@, demands@),
            i < demands@.len(),
        ensures
            match res {
                Some(c) => {
                    &&& candidate_ok(self.view(), temp@, undone@, demands@, demands@[i as int].block, c)
                    &&& c.1.offset == o
                    &&& forall|j: int| 0 <= j < run@.len() && (#[trigger] run@[j]).0 == c.0 ==> apart(run@[j].1, c.1.offset as int, c.1.bytes as int)
                },
                None => true,
            },
            breaks(self.view(), demands@[i as int], Some(o)) ==> res.is_none(),
    {
        let ghost v = self.view();
        let d = demands[i];
        let p = match position(&self.arenas, d.arena) {
            Some(p) => p,
            None => return None,
        };
        proof {
            assert(self.arenas@[p as int].view() == v.arenas[p as int]);
            assert(arena_wf(v.arenas[p as int].held, v.arenas[p as int].bytes));
            assert(ordered(temp@[p as int]@) && ordered(undone@[p as int]@));
        }
        let bytes = self.arenas[p].bytes;
        if d.bytes == 0 || d.align == 0 || d.bytes > bytes || o > bytes - d.bytes || o % d.align != 0 {
            return None;
        }
        if !self.arenas[p].held.fits(o, d.bytes) || !fits(&temp[p], o, d.bytes) || !fits(&undone[p], o, d.bytes) {
            return None;
        }
        if !run_apart(run, p, o, d.bytes) {
            return None;
        }
        let e = Held { offset: o, bytes: d.bytes, align: d.align, hold: Hold::Live(d.block) };
        proof {
            assert(of_demand(v, p as int, e, demands@));
            assert(within(e, v.arenas[p as int].bytes));
            assert(at_arena(v, p as int, d.arena));
            assert(free_in(v.arenas[p as int].held, o as int, d.bytes as int));
            assert(!breaks(v, d, Some(o)));
        }
        Some((p, e))
    }

    /// Takes the allocator's offsets for `demands` apart, a run of one block's demands at a
    /// time: a run whose every offset is a candidate is staged as accepted and makes a `Place`; a
    /// run with an offset missing or refused is staged as undone and, when one of its demands is
    /// required, is retried: its demands without a candidate are unplaced (what `migrate` is
    /// asked to make room for) and all its demands are asked of `allocate` again. Returns the
    /// accepted and undone ranges per arena, the `Place`s, the unplaced demands, the retried
    /// demands and the count of refused offsets.
    fn take_answer(&self, demands: &Vec<Demand>, offsets: &Vec<Option<u64>>) -> (res: (
        Vec<Vec<Held>>,
        Vec<Vec<Held>>,
        Vec<Place>,
        Vec<Demand>,
        Vec<Demand>,
        u64,
    ))
        requires
            spec_arenas_wf(self.view()),
        ensures
            staged(self.view(), res.0@, res.1@, demands@),
            placed_staged(self.view(), res.0@, res.2@),
            some_broken(self.view(), demands@, offsets@, demands@.len() as int) ==> res.5 > 0,
    {
        let ghost v = self.view();
        let mut temp: Vec<Vec<Held>> = Vec::new();
        let mut undone: Vec<Vec<Held>> = Vec::new();
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                v == self.view(),
                temp@.len() == a,
                undone@.len() == a,
                forall|p: int| 0 <= p < a ==> (#[trigger] temp@[p])@.len() == 0 && undone@[p]@.len() == 0,
            decreases self.arenas@.len() - a,
        {
            temp.push(Vec::new());
            undone.push(Vec::new());
            a = a + 1;
        }
        proof {
            assert forall|p: int| 0 <= p < v.arenas.len() implies {
                &&& ordered(#[trigger] temp@[p]@)
                &&& ordered(undone@[p]@)
                &&& bounded(temp@[p]@, v.arenas[p].bytes)
                &&& bounded(undone@[p]@, v.arenas[p].bytes)
                &&& apart_all(v.arenas[p].held, temp@[p]@)
                &&& apart_all(v.arenas[p].held, undone@[p]@)
                &&& apart_all(temp@[p]@, undone@[p]@)
            } by {
                assert(temp@[p]@.len() == 0 && undone@[p]@.len() == 0);
            };
            assert forall|p: int, x: Held| 0 <= p < v.arenas.len() && (#[trigger] temp@[p]@.contains(x)) implies of_demand(v, p, x, demands@) by {
                assert(temp@[p]@.len() == 0);
            };
        }
        let mut placed: Vec<Place> = Vec::new();
        let mut unplaced: Vec<Demand> = Vec::new();
        let mut retry: Vec<Demand> = Vec::new();
        let mut refused: u64 = 0;
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                0 <= i <= demands@.len(),
                v == self.view(),
                spec_arenas_wf(v),
                staged(v, temp@, undone@, demands@),
                placed_staged(v, temp@, placed@),
                some_broken(v, demands@, offsets@, i as int) ==> refused > 0,
            decreases demands@.len() - i,
        {
            let start = i;
            let block = demands[i].block;
            let mut run: Vec<(usize, Held)> = Vec::new();
            // The block's demands that found no candidate: what it lacks room for.
            let mut failing: Vec<Demand> = Vec::new();
            let mut whole = true;
            let mut required = false;
            while i < demands.len() && demands[i].block == block
                invariant
                    start <= i <= demands@.len(),
                    v == self.view(),
                    spec_arenas_wf(v),
                    staged(v, temp@, undone@, demands@),
                    placed_staged(v, temp@, placed@),
                    run_ok(v, temp@, undone@, demands@, block, run@),
                    some_broken(v, demands@, offsets@, i as int) ==> refused > 0,
                decreases demands@.len() - i,
            {
                if !demands[i].optional {
                    required = true;
                }
                let offset = if i < offsets.len() { offsets[i] } else { None };
                let ghost run0 = run@;
                match offset {
                    None => {
                        whole = false;
                        failing.push(demands[i]);
                    },
                    Some(o) => {
                        match self.candidate(&temp, &undone, &run, demands, i, o) {
                            Some(c) => {
                                run.push(c);
                                proof {
                                    assert(demands@[i as int].block == block);
                                    assert forall|j: int, k: int|
                                        #![trigger run@[j], run@[k]]
                                        0 <= j < run@.len() && 0 <= k < run@.len() && j != k && run@[j].0 == run@[k].0
                                        implies apart(run@[j].1, run@[k].1.offset as int, run@[k].1.bytes as int) by {
                                        if j == run0.len() {
                                            assert(candidate_ok(v, temp@, undone@, demands@, block, run@[k]));
                                            assert(apart(run@[k].1, run@[j].1.offset as int, run@[j].1.bytes as int));
                                        } else if k == run0.len() {
                                            assert(run@[j] == run0[j]);
                                        } else {
                                            assert(run@[j] == run0[j] && run@[k] == run0[k]);
                                        }
                                    };
                                    assert forall|j: int| 0 <= j < run@.len() implies candidate_ok(v, temp@, undone@, demands@, block, #[trigger] run@[j]) by {
                                        if j < run0.len() {
                                            assert(run@[j] == run0[j]);
                                        }
                                    };
                                }
                            },
                            None => {
                                whole = false;
                                failing.push(demands[i]);
                                refused = if refused < u64::MAX { refused + 1 } else { refused };
                            },
                        }
                    },
                }
                proof {
                    if some_broken(v, demands@, offsets@, i as int + 1) {
                        let b = choose|b: int|
                            0 <= b < i + 1 && b < demands@.len() && b < offsets@.len() && breaks(v, #[trigger] demands@[b], offsets@[b]);
                        if b < i {
                            assert(some_broken(v, demands@, offsets@, i as int));
                        }
                    }
                }
                i = i + 1;
            }
            let ghost temp0 = temp@;
            let ghost undone0 = undone@;
            if whole {
                stage(&mut temp, &run);
                proof {
                    lemma_stage_accepted(v, temp0, temp@, undone@, demands@, block, run@, placed@);
                }
                let mut pages: Vec<Page> = Vec::new();
                let mut k: usize = 0;
                while k < run.len()
                    invariant
                        0 <= k <= run@.len(),
                        v == self.view(),
                        pages@.len() == k,
                        forall|j: int| 0 <= j < run@.len() ==> (#[trigger] run@[j]).0 < v.arenas.len(),
                        forall|j: int| 0 <= j < k ==> #[trigger] pages@[j] == page_of(v.arenas[run@[j].0 as int].index, run@[j].1),
                    decreases run@.len() - k,
                {
                    let (p, e) = run[k];
                    pages.push(page_of_exec(self.arenas[p].index, e));
                    proof {
                        assert(self.arenas@[p as int].view() == v.arenas[p as int]);
                    }
                    k = k + 1;
                }
                let ghost placed0 = placed@;
                placed.push(Place { block, pages });
                proof {
                    assert forall|q: int, j: int|
                        0 <= q < placed@.len() && 0 <= j < placed@[q].spec_pages().len() implies staged_page(
                        v,
                        temp@,
                        #[trigger] placed@[q].spec_pages()[j],
                        placed@[q].spec_block(),
                    ) by {
                        if q < placed0.len() {
                            assert(placed@[q] == placed0[q]);
                        } else {
                            assert(placed@[q].spec_pages()[j] == page_of(v.arenas[run@[j].0 as int].index, run@[j].1));
                        }
                    };
                }
            } else {
                stage(&mut undone, &run);
                proof {
                    lemma_stage_undone(v, temp@, undone0, undone@, demands@, block, run@);
                }
                if required {
                    let mut f: usize = 0;
                    while f < failing.len()
                        invariant
                            0 <= f <= failing@.len(),
                        decreases failing@.len() - f,
                    {
                        unplaced.push(failing[f]);
                        f = f + 1;
                    }
                    let mut k: usize = start;
                    while k < i
                        invariant
                            start <= k <= i <= demands@.len(),
                        decreases i - k,
                    {
                        retry.push(demands[k]);
                        k = k + 1;
                    }
                }
            }
        }
        // Offsets past the demands answer nothing asked: each one given is refused.
        let mut x: usize = demands.len();
        while x < offsets.len()
            invariant
                some_broken(v, demands@, offsets@, demands@.len() as int) ==> refused > 0,
            decreases offsets@.len() - x,
        {
            if offsets[x].is_some() {
                refused = if refused < u64::MAX { refused + 1 } else { refused };
            }
            x = x + 1;
        }
        (temp, undone, placed, unplaced, retry, refused)
    }

    /// The allocator's offsets for an `allocate` question. Each offset is checked against I1; a
    /// block whose every page found a place is placed (`Place`), the others' pages are undone
    /// (`Deallocate`). Required pages left without a place make the episode ask
    /// `migrate(unplaced)` after a first question, and end in `Shortage` after a second.
    #[verifier::spinoff_prover]
    fn answered(&mut self, ans: Answered)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Answered(ans)),
    {
        let ghost pre = self.view();
        let ghost input = Input::Answered(ans);
        let is_publish = match &self.question {
            Question::Publish { id, .. } => *id == ans.id,
            _ => false,
        };
        if is_publish {
            let mut question = Question::Idle;
            core::mem::swap(&mut self.question, &mut question);
            let demands = match question {
                Question::Publish { demands, .. } => demands,
                _ => Vec::new(),
            };
            self.answered_publish(ans, demands, Ghost(pre));
            return;
        }
        let asked = match &self.question {
            Question::Allocate { id, .. } => *id == ans.id,
            _ => false,
        };
        if !asked {
            self.refuse(1);
            proof {
                lemma_ignored(pre, self.view(), input);
            }
            return;
        }
        let (temp, undone, placed, unplaced, retry, refused) = match &self.question {
            Question::Allocate { demands, .. } => self.take_answer(demands, &ans.offsets),
            _ => (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0),
        };
        let ghost demands = match pre.question {
            Question::Allocate { demands, .. } => demands@,
            _ => Seq::empty(),
        };
        let mut question = Question::Idle;
        core::mem::swap(&mut self.question, &mut question);
        let second = match question {
            Question::Allocate { second, .. } => second,
            _ => false,
        };
        // The accepted ranges join their arenas.
        let mut p: usize = 0;
        while p < self.arenas.len()
            invariant
                0 <= p <= self.arenas@.len(),
                spec_inv(pre),
                staged(pre, temp@, undone@, demands),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.view() == (ArenasView { arenas: self.view().arenas, question: Question::Idle, ..pre }),
                self.view().arenas.len() == pre.arenas.len(),
                forall|b: int| p <= b < pre.arenas.len() ==> #[trigger] self.view().arenas[b] == pre.arenas[b],
                forall|b: int| 0 <= b < pre.arenas.len() ==> {
                    &&& (#[trigger] self.view().arenas[b]).index == pre.arenas[b].index
                    &&& self.view().arenas[b].medium == pre.arenas[b].medium
                    &&& self.view().arenas[b].bytes == pre.arenas[b].bytes
                    &&& self.view().arenas[b].owner == pre.arenas[b].owner
                },
                forall|b: int| 0 <= b < p ==> arena_wf((#[trigger] self.view().arenas[b]).held, pre.arenas[b].bytes),
                forall|b: int, x: Held|
                    0 <= b < p ==> (#[trigger] self.view().arenas[b].held.contains(x) <==> (pre.arenas[b].held.contains(x)
                        || temp@[b]@.contains(x))),
            decreases self.arenas@.len() - p,
        {
            let ghost cur = self.view();
            proof {
                assert(cur.arenas[p as int] == pre.arenas[p as int]);
                assert(arena_wf(pre.arenas[p as int].held, pre.arenas[p as int].bytes));
            }
            let ghost h0 = self.arenas@[p as int].held@;
            proof {
                assert(self.arenas@[p as int].view() == cur.arenas[p as int]);
                assert(h0 == pre.arenas[p as int].held);
            }
            let ghost tp = temp@[p as int]@;
            self.arenas[p].held.merge(&temp[p]);
            let ghost mv = self.arenas@[p as int].held@;
            proof {
                assert(tp == temp@[p as int]@);
                assert forall|x: Held| #[trigger] mv.contains(x) <==> (h0.contains(x) || temp@[p as int]@.contains(x)) by {};
                lemma_bounded_cover(mv, pre.arenas[p as int].held, temp@[p as int]@, pre.arenas[p as int].bytes);
            }
            proof {
                let next = self.view();
                assert(next.arenas[p as int].held == mv);
                assert forall|x: Held| #[trigger] next.arenas[p as int].held.contains(x) <==> (pre.arenas[p as int].held.contains(x)
                    || temp@[p as int]@.contains(x)) by {};
                assert forall|b: int| 0 <= b < pre.arenas.len() && b != p implies #[trigger] next.arenas[b] == cur.arenas[b] by {};
            }
            p = p + 1;
        }
        let ghost m = self.view();
        proof {
            assert(merged(pre, m, temp@));
        }
        // The outputs: the blocks placed, the fixity of the pages placed for fixed blocks, the
        // pages undone, the offsets refused.
        let mut rest = placed;
        let ghost all = rest@;
        vec_reverse(&mut rest);
        let mut fixed_pages: Vec<Page> = Vec::new();
        while rest.len() > 0
            invariant
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.view() == (ArenasView { outputs: self.view().outputs, ..m }),
                merged(pre, m, temp@),
                super::seq_extends(m.outputs, self.view().outputs),
                placed_staged(pre, temp@, all),
                rest@.len() <= all.len(),
                forall|j: int|
                    0 <= j < rest@.len() ==> (#[trigger] rest@[j]) == all[all.len() - 1 - j],
                forall|k: int| m.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                    Output::Place(pl) => forall|j: int| 0 <= j < pl.spec_pages().len() ==> staged_page(pre, temp@, #[trigger] pl.spec_pages()[j], pl.spec_block()),
                    _ => false,
                },
                forall|j: int| 0 <= j < fixed_pages@.len() ==> stated_fixity(m, #[trigger] fixed_pages@[j], true),
            decreases rest@.len(),
        {
            let ghost q = all.len() - rest@.len();
            let pl = match rest.pop() {
                Some(pl) => pl,
                None => break,
            };
            proof {
                assert(pl == all[q]);
            }
            // A placed block another queue pair names is fixed from its first page.
            if self.is_fixed(pl.block) {
                let mut j: usize = 0;
                while j < pl.pages.len()
                    invariant
                        0 <= j <= pl.pages@.len(),
                        pl == all[q],
                        0 <= q < all.len(),
                        placed_staged(pre, temp@, all),
                        merged(pre, m, temp@),
                        fixed(m, pl.spec_block()),
                        forall|i: int| 0 <= i < fixed_pages@.len() ==> stated_fixity(m, #[trigger] fixed_pages@[i], true),
                    decreases pl.pages@.len() - j,
                {
                    let page = pl.pages[j];
                    let ghost before = fixed_pages@;
                    proof {
                        assert(pl.spec_pages()[j as int] == page);
                        assert(staged_page(pre, temp@, all[q].spec_pages()[j as int], all[q].spec_block()));
                        lemma_staged_holds(pre, m, temp@, page, pl.spec_block());
                        assert(stated_fixity(m, page, true));
                    }
                    fixed_pages.push(page);
                    proof {
                        assert forall|i: int| 0 <= i < fixed_pages@.len() implies stated_fixity(m, #[trigger] fixed_pages@[i], true) by {
                            if i < before.len() {
                                assert(fixed_pages@[i] == before[i]);
                            }
                        };
                    }
                    j = j + 1;
                }
            }
            self.outputs.push_back(Output::Place(pl));
        }
        let ghost op = self.view();
        self.state_fixity(fixed_pages, true, Ghost(m));
        let ghost ob = self.view();
        proof {
            assert forall|k: int| m.outputs.len() <= k < ob.outputs.len() implies match #[trigger] ob.outputs[k] {
                Output::Place(pl) => forall|j: int| 0 <= j < pl.spec_pages().len() ==> staged_page(pre, temp@, #[trigger] pl.spec_pages()[j], pl.spec_block()),
                Output::Fixed(f) => f.spec_owner() == m.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(m, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                _ => false,
            } by {
                if k < op.outputs.len() {
                    assert(ob.outputs[k] == op.outputs[k]);
                }
            };
        }
        let mut pages: Vec<Page> = Vec::new();
        let mut b: usize = 0;
        while b < undone.len()
            invariant
                0 <= b <= undone@.len(),
                undone@.len() == m.arenas.len(),
                self.view() == ob,
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.arenas@.len() == m.arenas.len(),
                forall|a: int| 0 <= a < m.arenas.len() ==> (#[trigger] self.arenas@[a]).view() == m.arenas[a],
                m.arenas.len() == pre.arenas.len(),
                forall|a: int| 0 <= a < pre.arenas.len() ==> (#[trigger] m.arenas[a]).index == pre.arenas[a].index,
                forall|j: int| 0 <= j < pages@.len() ==> undone_page(pre, undone@, #[trigger] pages@[j]),
            decreases undone@.len() - b,
        {
            let mut k: usize = 0;
            while k < undone[b].len()
                invariant
                    0 <= b < undone@.len(),
                    0 <= k <= undone@[b as int]@.len(),
                    undone@.len() == m.arenas.len(),
                    self.arenas@.len() == m.arenas.len(),
                    forall|a: int| 0 <= a < m.arenas.len() ==> (#[trigger] self.arenas@[a]).view() == m.arenas[a],
                    m.arenas.len() == pre.arenas.len(),
                    forall|a: int| 0 <= a < pre.arenas.len() ==> (#[trigger] m.arenas[a]).index == pre.arenas[a].index,
                    forall|j: int| 0 <= j < pages@.len() ==> undone_page(pre, undone@, #[trigger] pages@[j]),
                decreases undone@[b as int]@.len() - k,
            {
                let x = undone[b][k];
                let page = page_of_exec(self.arenas[b].index, x);
                proof {
                    assert(self.arenas@[b as int].view() == m.arenas[b as int]);
                    assert(undone@[b as int]@.contains(x));
                    assert(undone_page(pre, undone@, page));
                }
                pages.push(page);
                k = k + 1;
            }
            b = b + 1;
        }
        let ghost o0 = self.view();
        proof {
            assert(o0 == ob);
        }
        let ghost dealloc = pages@;
        if pages.len() > 0 {
            self.outputs.push_back(Output::Deallocate(Deallocate { owner: self.lessee, mover: None, pages }));
        }
        if refused > 0 {
            self.refuse(refused);
        }
        let ghost o = self.view();
        proof {
            assert forall|k: int| m.outputs.len() <= k < o.outputs.len() implies match #[trigger] o.outputs[k] {
                Output::Place(pl) => forall|j: int| 0 <= j < pl.spec_pages().len() ==> staged_page(pre, temp@, #[trigger] pl.spec_pages()[j], pl.spec_block()),
                Output::Fixed(f) => f.spec_owner() == m.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(m, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> undone_page(pre, undone@, #[trigger] d.spec_pages()[j]),
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < o0.outputs.len() {
                    assert(o.outputs[k] == o0.outputs[k]);
                }
            };
        }
        // The question: closed, the episode's `migrate`, or its end short.
        if retry.len() == 0 {
            self.finish_question();
        } else if !second {
            self.ask_migrate(unplaced, retry);
        } else {
            self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: retry }));
            let ghost o1 = self.view();
            self.finish_question_prefer_publish();
            proof {
                assert(o1.outputs.last() == self.view().outputs[o.outputs.len() as int]);
            }
        }
        proof {
            let post = self.view();
            assert forall|k: int| o.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                if post.next_id != u64::MAX {
                    if k == o.outputs.len() + 1 {
                        assert(post.outputs[k] == post.outputs.last());
                    }
                }
            };
            lemma_answered_done(pre, m, o, post, ans, demands, second, temp@, undone@, refused);
        }
    }

    /// Checks whether `o` satisfies I1 for `d` against the arenas currently held.
    fn check_demand_offset(&self, d: Demand, o: u64) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            ok ==> !breaks(self.view(), d, Some(o)),
    {
        let ghost v = self.view();
        let p = match position(&self.arenas, d.arena) {
            Some(p) => p,
            None => return false,
        };
        proof {
            assert(self.arenas@[p as int].view() == v.arenas[p as int]);
            assert(arena_wf(v.arenas[p as int].held, v.arenas[p as int].bytes));
        }
        let bytes = self.arenas[p].bytes;
        if d.bytes == 0 || d.align == 0 || d.bytes > bytes || o > bytes - d.bytes || o % d.align != 0 {
            return false;
        }
        if !self.arenas[p].held.fits(o, d.bytes) {
            return false;
        }
        proof {
            let e = Held { offset: o, bytes: d.bytes, align: d.align, hold: Hold::Live(d.block) };
            assert(at_arena(v, p as int, d.arena));
            assert(within(e, v.arenas[p as int].bytes));
            assert(free_in(v.arenas[p as int].held, o as int, d.bytes as int));
        }
        true
    }

    /// Whether page `p` does not intersect any range currently held in its arena.
    fn page_is_free(&self, p: Page) -> (yes: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            yes ==> free_page(self.view(), p),
    {
        let ghost v = self.view();
        let a = match position(&self.arenas, p.arena) {
            Some(a) => a,
            None => {
                proof {
                    assert forall|c: int| #[trigger] at_arena(v, c, p.arena) implies free_in(
                        v.arenas[c].held,
                        p.offset as int,
                        p.bytes as int,
                    ) by {
                        assert(self.arenas@[c].view() == v.arenas[c]);
                    };
                }
                return true;
            },
        };
        proof {
            assert(self.arenas@[a as int].view() == v.arenas[a as int]);
            assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
        }
        if p.bytes == 0 {
            return false;
        }
        let ok = self.arenas[a].held.fits(p.offset, p.bytes);
        if ok {
            proof {
                assert forall|c: int| #[trigger] at_arena(v, c, p.arena) implies free_in(
                    v.arenas[c].held,
                    p.offset as int,
                    p.bytes as int,
                ) by {
                    assert(at_arena(v, a as int, p.arena));
                    lemma_arena_unique(v, c, a as int, p.arena);
                };
            }
        }
        ok
    }

    /// Queues publish relocation demands: asked immediately if idle, otherwise behind active step
    /// demands.
    #[verifier::spinoff_prover]
    fn publish(&mut self, demands: Vec<Demand>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Publish { demands }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Publish { demands };
        if demands.len() > 0 {
            let idle = match self.question {
                Question::Idle => true,
                _ => false,
            };
            if idle {
                self.ask_publish(demands);
            } else {
                self.pending_publishes.push_back(demands);
            }
        }
        proof {
            let post = self.view();
            assert(post.arenas == pre.arenas);
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
                pre,
                post,
                input,
                #[trigger] post.outputs[k],
            ) by {
                if pre.next_id == u64::MAX {
                    assert(post.next_id == u64::MAX);
                } else {
                    assert(k == pre.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
        }
    }

    /// Checks a cross-ledger publish move: `src` lies outside this ledger's arenas and is not
    /// already moving in it, while `dst` at `(d.arena, o, d.bytes)` lies inside an arena of this
    /// ledger at alignment `d.align` and is free.
    fn check_external_publish(&self, src: Page, d: Demand, o: u64) -> (res: Option<usize>)
        requires
            spec_arenas_wf(self.view()),
        ensures
            match res {
                Some(qa) => {
                    &&& external_arena(self.view(), src.arena)
                    &&& !moving_from(self.view(), src)
                    &&& d.align > 0
                    &&& src.bytes == d.bytes
                    &&& d.bytes > 0
                    &&& at_arena(self.view(), qa as int, d.arena)
                    &&& within(
                        Held {
                            offset: o,
                            bytes: d.bytes,
                            align: d.align,
                            hold: Hold::Moving { move_id: self.view().next_id },
                        },
                        self.view().arenas[qa as int].bytes,
                    )
                    &&& free_in(self.view().arenas[qa as int].held, o as int, d.bytes as int)
                },
                None => true,
            },
    {
        let ghost v = self.view();
        if position(&self.arenas, src.arena).is_some() {
            return None;
        }
        if self.flight_from(src).is_some() {
            return None;
        }
        if d.align == 0 || d.bytes == 0 || src.bytes != d.bytes {
            return None;
        }
        let qa = match position(&self.arenas, d.arena) {
            Some(qa) => qa,
            None => return None,
        };
        proof {
            assert(self.arenas@[qa as int].view() == v.arenas[qa as int]);
            assert(arena_wf(v.arenas[qa as int].held, v.arenas[qa as int].bytes));
            assert forall|a: int| 0 <= a < v.arenas.len() implies (#[trigger] v.arenas[a]).index != src.arena by {
                assert(self.arenas@[a].view() == v.arenas[a]);
            };
        }
        let bytes = self.arenas[qa].bytes;
        if d.bytes > bytes || o > bytes - d.bytes || o % d.align != 0 {
            return None;
        }
        if !self.arenas[qa].held.fits(o, d.bytes) {
            return None;
        }
        Some(qa)
    }

    /// Starts a verified local or cross-ledger publish move flight from `src` to `dst` in arena
    /// slot `qa`, appending the fixed pages to `move_fixed`.
    fn start_publish_move(
        &mut self,
        src: Page,
        dst: Page,
        block: BlockId,
        align: u64,
        qa: usize,
        external: bool,
        move_fixed: &mut Vec<Page>,
        Ghost(pre): Ghost<ArenasView>,
    )
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            migrating(pre, old(self).view()),
            old(self).next_id < u64::MAX,
            !fixed(old(self).view(), block),
            !moving_from(old(self).view(), src),
            !external ==> holds(old(self).view(), src, Hold::Live(block)),
            external ==> external_arena(old(self).view(), src.arena),
            align > 0,
            src.bytes == dst.bytes,
            dst.bytes > 0,
            at_arena(old(self).view(), qa as int, dst.arena),
            within(
                Held {
                    offset: dst.offset,
                    bytes: dst.bytes,
                    align,
                    hold: Hold::Moving { move_id: old(self).view().next_id },
                },
                old(self).view().arenas[qa as int].bytes,
            ),
            free_in(old(self).view().arenas[qa as int].held, dst.offset as int, dst.bytes as int),
            forall|j: int| 0 <= j < old(move_fixed)@.len() ==> stated_fixity(old(self).view(), #[trigger] old(move_fixed)@[j], true),
        ensures
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).names.wf(),
            migrating(pre, final(self).view()),
            forall|j: int| 0 <= j < final(move_fixed)@.len() ==> stated_fixity(final(self).view(), #[trigger] final(move_fixed)@[j], true),
    {
        let ghost c0 = self.view();
        let to = Location::Page(dst);
        let fid = self.next_id;
        self.arenas[qa].held.insert(
            Held { offset: dst.offset, bytes: dst.bytes, align, hold: Hold::Moving { move_id: fid } },
        );
        self.next_id = fid + 1;
        let owner = self.lessee;
        self.flights.push(Flight { id: fid, block, from: src, to, align, released: None, owner, external });
        let after = copy_stamps(&self.writers);
        self.outputs.push_back(Output::Move(Move { id: fid, owner, block, page: src, to, after }));
        let ghost c1 = self.view();
        let ghost mf0 = move_fixed@;
        if !external {
            move_fixed.push(src);
        }
        move_fixed.push(dst);
        proof {
            lemma_move_started(pre, c0, c1, src, to, block, align, qa as int, fid, external);
            if !external {
                assert(c1.flights.last().from == src);
                assert(moving_from(c1, src));
                assert(holds(c1, src, Hold::Live(block)));
                assert(stated_fixity(c1, src, true));
            }
            assert(holds(c1, dst, Hold::Moving { move_id: fid }));
            assert(stated_fixity(c1, dst, true));
            assert forall|k: int| 0 <= k < move_fixed@.len() implies stated_fixity(c1, #[trigger] move_fixed@[k], true) by {
                if k < mf0.len() {
                    assert(move_fixed@[k] == mf0[k]);
                    assert(stated_fixity(c0, mf0[k], true));
                    assert forall|a: int, x: Held| 0 <= a < c0.arenas.len() && c0.arenas[a].held.contains(x) implies #[trigger] c1.arenas[a].held.contains(x) by {};
                    assert forall|f: int| 0 <= f < c0.flights.len() implies c1.flights.contains(#[trigger] c0.flights[f]) by {
                        assert(c1.flights[f] == c0.flights[f]);
                    };
                    lemma_stated_fixed_preserved_by_move(c0, c1, mf0[k]);
                }
            };
        }
    }

    /// Shows that a demand offset accepted on `c0` also does not break `pre` while `migrating(pre, c0)`.
    proof fn lemma_demand_offset_no_break(pre: ArenasView, c0: ArenasView, d: Demand, o: u64)
        requires
            migrating(pre, c0),
            !breaks(c0, d, Some(o)),
        ensures
            !breaks(pre, d, Some(o)),
    {
        let a = choose|a: int| {
            &&& #[trigger] at_arena(c0, a, d.arena)
            &&& d.bytes > 0
            &&& within(
                Held { offset: o, bytes: d.bytes, align: d.align, hold: Hold::Live(d.block) },
                c0.arenas[a].bytes,
            )
            &&& free_in(c0.arenas[a].held, o as int, d.bytes as int)
        };
        assert(at_arena(pre, a, d.arena));
        assert(pre.arenas[a].bytes == c0.arenas[a].bytes);
        assert forall|m: int| 0 <= m < pre.arenas[a].held.len() implies apart(
            #[trigger] pre.arenas[a].held[m],
            o as int,
            d.bytes as int,
        ) by {
            assert(pre.arenas[a].held.contains(pre.arenas[a].held[m]));
            assert(c0.arenas[a].held.contains(pre.arenas[a].held[m]));
            let r = choose|r: int|
                0 <= r < c0.arenas[a].held.len() && c0.arenas[a].held[r] == pre.arenas[a].held[m];
            assert(apart(c0.arenas[a].held[r], o as int, d.bytes as int));
        };
    }

    /// Appends the post-migration fixity, unstarted deallocation, unpublished, and refusal outputs
    /// for `finish_answered_publish` without mutating any arena or flight state.
    fn emit_publish_outputs(
        &mut self,
        move_fixed: Vec<Page>,
        dealloc_pages: Vec<Page>,
        unplaced: Vec<Demand>,
        refused: u64,
    )
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            spec_arenas_wf(old(self).view()),
            forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(old(self).view(), #[trigger] move_fixed@[j], true),
            forall|j: int| 0 <= j < dealloc_pages@.len() ==> free_page(old(self).view(), #[trigger] dealloc_pages@[j]),
        ensures
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).names.wf(),
            final(self).view() == (ArenasView {
                outputs: final(self).view().outputs,
                refusals: final(self).view().refusals,
                ..old(self).view()
            }),
            old(self).view().refusals <= final(self).view().refusals,
            refused > 0 ==> (final(self).view().refusals > old(self).view().refusals || old(self).view().refusals == u64::MAX),
            refused == 0 ==> final(self).view().refusals == old(self).view().refusals,
            old(self).view().outputs.len() <= final(self).view().outputs.len(),
            old(self).view().outputs =~= final(self).view().outputs.subrange(0, old(self).view().outputs.len() as int),
            forall|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len() ==> match #[trigger] final(self).view().outputs[k] {
                    Output::Fixed(f) => f.spec_owner() == old(self).view().lessee && forall|j: int|
                        0 <= j < f.spec_pages().len() ==> stated_fixity(old(self).view(), #[trigger] f.spec_pages()[j], f.spec_fixed()),
                    Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(old(self).view(), #[trigger] d.spec_pages()[j]),
                    Output::Unpublished(_) => true,
                    Output::Refused(r) => r.spec_count() > 0,
                    _ => false,
                },
            refused > 0 ==> exists|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len()
                    && (#[trigger] final(self).view().outputs[k]) is Refused,
    {
        let ghost c = self.view();
        self.state_fixity(move_fixed, true, Ghost(c));
        let ghost cf = self.view();
        if dealloc_pages.len() > 0 {
            self.outputs.push_back(Output::Deallocate(Deallocate { owner: self.lessee, mover: None, pages: dealloc_pages }));
        }
        let ghost cd = self.view();
        proof {
            assert(c.outputs =~= cd.outputs.subrange(0, c.outputs.len() as int));
            assert forall|k: int| c.outputs.len() <= k < cd.outputs.len() implies match #[trigger] cd.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
                Output::Unpublished(_) => true,
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cf.outputs.len() {
                    assert(cd.outputs[k] == cf.outputs[k]);
                }
            };
        }
        if unplaced.len() > 0 {
            self.outputs.push_back(Output::Unpublished(Unpublished { demands: unplaced }));
        }
        let ghost cu = self.view();
        proof {
            assert(c.outputs =~= cu.outputs.subrange(0, c.outputs.len() as int));
            assert forall|k: int| c.outputs.len() <= k < cu.outputs.len() implies match #[trigger] cu.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
                Output::Unpublished(_) => true,
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cd.outputs.len() {
                    assert(cu.outputs[k] == cd.outputs[k]);
                }
            };
        }
        if refused > 0 {
            self.refuse(refused);
        }
        let ghost s1 = self.view();
        proof {
            assert(c.outputs =~= s1.outputs.subrange(0, c.outputs.len() as int));
            assert forall|k: int| c.outputs.len() <= k < s1.outputs.len() implies match #[trigger] s1.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
                Output::Unpublished(_) => true,
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cu.outputs.len() {
                    assert(s1.outputs[k] == cu.outputs[k]);
                }
            };
            if refused > 0 {
                let last = (s1.outputs.len() - 1) as int;
                assert(c.outputs.len() <= last < s1.outputs.len());
                assert(s1.outputs[last] is Refused);
            }
        }
    }

    /// Emits fixity, unstarted deallocations, unpublished demands, refusals, and the next queued
    /// question after `answered_publish` has started every eligible move flight.
    #[verifier::spinoff_prover]
    fn finish_answered_publish(
        &mut self,
        Ghost(ans): Ghost<Answered>,
        Ghost(demands): Ghost<Seq<Demand>>,
        move_fixed: Vec<Page>,
        candidates_dealloc: Vec<Page>,
        unplaced: Vec<Demand>,
        refused: u64,
        Ghost(pre): Ghost<ArenasView>,
    )
        requires
            spec_inv(pre),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            match pre.question {
                Question::Publish { id, demands: ds } => id == ans.spec_id() && ds@ == demands,
                _ => false,
            },
            migrating(pre, old(self).view()),
            forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(old(self).view(), #[trigger] move_fixed@[j], true),
            forall|k: int|
                0 <= k < demands.len() && k < ans.offsets@.len()
                    && breaks(pre, #[trigger] demands[k], ans.offsets@[k]) ==> refused > 0,
        ensures
            final(self).wf(),
            spec_take(pre, final(self).view(), Input::Answered(ans)),
    {
        let ghost c = self.view();
        let mut dealloc_pages: Vec<Page> = Vec::new();
        let mut ci: usize = 0;
        while ci < candidates_dealloc.len()
            invariant
                0 <= ci <= candidates_dealloc@.len(),
                self.view() == c,
                spec_arenas_wf(c),
                forall|j: int| 0 <= j < dealloc_pages@.len() ==> free_page(c, #[trigger] dealloc_pages@[j]),
            decreases candidates_dealloc@.len() - ci,
        {
            let p = candidates_dealloc[ci];
            if self.page_is_free(p) {
                dealloc_pages.push(p);
            }
            ci = ci + 1;
        }
        let had_unstarted = candidates_dealloc.len() > 0;
        self.emit_publish_outputs(move_fixed, dealloc_pages, unplaced, refused);
        let ghost s1 = self.view();
        if had_unstarted {
            // A publish demand whose source moved during compaction could not start: drain the
            // refreshed publish right behind it before a retrying `Step` triggers another move.
            self.finish_question_prefer_publish();
        } else {
            self.finish_question();
        }
        proof {
            let post = self.view();
            let input = Input::Answered(ans);
            assert forall|k: int| s1.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                if post.next_id != u64::MAX {
                    assert(k == s1.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
            lemma_answered_publish_done(pre, c, s1, post, ans, demands, refused);
        }
    }

    /// Processes the allocator's offsets for an open `Question::Publish`: each valid offset whose
    /// source page is still live (or external to this ledger for cross-ledger publish), movable,
    /// and belongs to the demand's block starts a `Move` flight; offsets whose source was released
    /// or fixed are returned via `Deallocate`; `None` demands leave their sources live and emit
    /// `Unpublished`.
    #[verifier::spinoff_prover]
    fn answered_publish(&mut self, ans: Answered, demands: Vec<Demand>, Ghost(pre): Ghost<ArenasView>)
        requires
            spec_inv(pre),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            match pre.question {
                Question::Publish { id, demands: ds } => id == ans.spec_id() && ds@ == demands@,
                _ => false,
            },
            old(self).view() == (ArenasView { question: Question::Idle, ..pre }),
        ensures
            final(self).wf(),
            spec_take(pre, final(self).view(), Input::Answered(ans)),
    {
        proof {
            let c = self.view();
            assert(c.arenas == pre.arenas);
            lemma_ledger_kept(pre, c);
            assert(spec_ledger_wf(c));
            assert forall|b: int, k: int|
                #![trigger c.arenas[b].held[k]]
                0 <= b < c.arenas.len() && 0 <= k < c.arenas[b].held.len() implies starts_in(
                pre.arenas[b].held,
                c.arenas[b].held[k].offset,
            ) by {
                assert(pre.arenas[b].held[k] == c.arenas[b].held[k]);
            };
            assert forall|b: int, x: Held| 0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x)
                implies #[trigger] c.arenas[b].held.contains(x) by {};
            assert(migrating(pre, c));
        }
        let mut refused: u64 = 0;
        let mut move_fixed: Vec<Page> = Vec::new();
        let mut candidates_dealloc: Vec<Page> = Vec::new();
        let mut unplaced: Vec<Demand> = Vec::new();
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                0 <= i <= demands@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                migrating(pre, self.view()),
                forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(self.view(), #[trigger] move_fixed@[j], true),
                forall|k: int| 0 <= k < i && k < ans.offsets@.len()
                    && breaks(pre, #[trigger] demands@[k], ans.offsets@[k]) ==> refused > 0,
            decreases demands@.len() - i,
        {
            let d = demands[i];
            let opt_o = if i < ans.offsets.len() { ans.offsets[i] } else { None };
            match opt_o {
                None => {
                    unplaced.push(d);
                },
                Some(o) => {
                    let ghost c0 = self.view();
                    let ok_i1 = self.check_demand_offset(d, o);
                    proof {
                        if ok_i1 {
                            Self::lemma_demand_offset_no_break(pre, c0, d, o);
                        }
                    }
                    if !ok_i1 {
                        refused = if refused < u64::MAX { refused + 1 } else { refused };
                    } else {
                        let dst = Page { arena: d.arena, offset: o, bytes: d.bytes };
                        let to = Location::Page(dst);
                        let mut started = false;
                        if let Some(Location::Page(src)) = d.copy_of {
                            if self.next_id < u64::MAX {
                                if let Some((block, align, qa)) = self.check_move(src, to) {
                                    if block == d.block && !self.is_fixed(block) {
                                        self.start_publish_move(
                                            src,
                                            dst,
                                            block,
                                            align,
                                            qa,
                                            false,
                                            &mut move_fixed,
                                            Ghost(pre),
                                        );
                                        started = true;
                                    }
                                } else if let Some(qa) = self.check_external_publish(src, d, o) {
                                    if !self.is_fixed(d.block) {
                                        self.start_publish_move(
                                            src,
                                            dst,
                                            d.block,
                                            d.align,
                                            qa,
                                            true,
                                            &mut move_fixed,
                                            Ghost(pre),
                                        );
                                        started = true;
                                    }
                                }
                            }
                        }
                        if !started {
                            candidates_dealloc.push(dst);
                            if let Some(Location::Page(src)) = d.copy_of {
                                if position(&self.arenas, src.arena).is_none()
                                    && self.flight_from(src).is_none()
                                {
                                    unplaced.push(d);
                                }
                            }
                        }
                    }
                },
            }
            i = i + 1;
        }
        let mut x: usize = demands.len();
        while x < ans.offsets.len()
            invariant
                forall|k: int| 0 <= k < demands@.len() && k < ans.offsets@.len()
                    && breaks(pre, #[trigger] demands@[k], ans.offsets@[k]) ==> refused > 0,
            decreases ans.offsets@.len() - x,
        {
            if ans.offsets[x].is_some() {
                refused = if refused < u64::MAX { refused + 1 } else { refused };
            }
            x = x + 1;
        }
        self.finish_answered_publish(
            Ghost(ans),
            Ghost(demands@),
            move_fixed,
            candidates_dealloc,
            unplaced,
            refused,
            Ghost(pre),
        );
    }

    /// The arena numbered `arena` takes `bytes`, unless a range it holds reaches past them.
    fn resize(&mut self, arena: u32, bytes: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Resize { arena, bytes }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Resize { arena, bytes };
        let found = position(&self.arenas, arena);
        if let Some(p) = found {
            proof {
                let h = pre.arenas[p as int].held;
                assert(arena_wf(h, pre.arenas[p as int].bytes));
                assert forall|i: int| 0 <= i < h.len() implies held_end(#[trigger] h[i]) <= u64::MAX as int by {
                    assert(within(h[i], pre.arenas[p as int].bytes));
                };
            }
            let end = self.arenas[p].held.end();
            if end <= bytes {
                self.arenas[p].bytes = bytes;
            }
            proof {
                let h = pre.arenas[p as int].held;
                if !(end <= bytes) {
                    // The last range reaches past the new end.
                    assert(self.arenas@[p as int].view().held == h);
                    assert(h.len() > 0);
                    assert(held_end(h[h.len() - 1]) > bytes as int);
                    assert(!within_end(h, bytes));
                }
            }
        }
        proof {
            let post = self.view();
            assert forall|a: int| 0 <= a < pre.arenas.len() implies {
                &&& (#[trigger] post.arenas[a]).held == pre.arenas[a].held
                &&& post.arenas[a].index == pre.arenas[a].index
                &&& post.arenas[a].bytes == if pre.arenas[a].index == arena && within_end(pre.arenas[a].held, bytes) {
                    bytes
                } else {
                    pre.arenas[a].bytes
                }
            } by {
                match found {
                    Some(p) => {
                        if pre.arenas[a].index == arena {
                            lemma_arena_unique(pre, a, p as int, arena);
                        }
                    },
                    None => {},
                }
            };
            assert forall|a: int| 0 <= a < post.arenas.len() implies {
                &&& arena_wf((#[trigger] post.arenas[a]).held, post.arenas[a].bytes)
                &&& post.arenas[a].owner == post.owner
            } by {
                assert(arena_wf(pre.arenas[a].held, pre.arenas[a].bytes));
                let h = pre.arenas[a].held;
                assert forall|i: int| 0 <= i < h.len() implies within(#[trigger] h[i], post.arenas[a].bytes) by {
                    assert(within(h[i], pre.arenas[a].bytes));
                };
            };
            assert(spec_arenas_wf(post));
            lemma_same_held(pre, post, input);
            lemma_records_same(pre, post, input);
            assert(spec_flights_wf(post));
            assert(spec_holds_wf(post)) by {
                assert forall|a: int, k: int|
                    #![trigger post.arenas[a].held[k]]
                    0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies match post.arenas[a].held[k].hold {
                        Hold::Retired { retirement } => exists|i: int|
                            0 <= i < post.retirements.len() && (#[trigger] post.retirements[i]).id == retirement,
                        Hold::Moving { move_id } => exists|j: int|
                            0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                                == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
                        Hold::Live(_) => true,
                    } by {
                    assert(pre.arenas[a].held[k] == post.arenas[a].held[k]);
                };
            };
        }
    }

    /// `Lease`: the queue pair `lessee` holds the lease from now on. A lease to the lessee changes
    /// nothing. Otherwise the open question and every demand waiting behind it end short (the
    /// previous lessee's allocator may still answer, but its answer names no question open and is
    /// refused), and the next question states every place held to the new lessee's allocator.
    /// While the previous lessee's session is open, its tables name the pages of every block live
    /// now, and it names those blocks from now on: only the tables of the queue pair whose workers
    /// carry a move out are repointed at its end. The new lessee's allocator is then told the
    /// fixity of every live page, fixed and movable, since its view of fixity dates from its last
    /// lease, if any.
    fn lease(&mut self, lessee: QueueId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Lease { lessee }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Lease { lessee };
        if lessee.0 == self.lessee.0 && lessee.1 == self.lessee.1 {
            proof {
                assert(lessee == pre.lessee);
                lemma_held_unchanged(pre, self.view(), input);
                lemma_records_same(pre, self.view(), input);
            }
            return;
        }
        let live = self.live_pages();
        let mut question = Question::Idle;
        core::mem::swap(&mut self.question, &mut question);
        let withdrawn = match question {
            Question::Allocate { demands, .. } => demands,
            Question::Migrate { retry, .. } => retry,
            Question::Waiting { retry, .. } => retry,
            Question::Publish { demands, .. } => {
                if demands.len() > 0 {
                    self.outputs.push_back(Output::Unpublished(Unpublished { demands }));
                }
                Vec::new()
            },
            Question::Idle => Vec::new(),
        };
        if withdrawn.len() > 0 {
            self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: withdrawn }));
        }
        let ghost s0 = self.view();
        proof {
            assert(s0 == (ArenasView { question: Question::Idle, outputs: s0.outputs, ..pre }));
            assert forall|k: int| pre.outputs.len() <= k < s0.outputs.len() implies match #[trigger] s0.outputs[k] {
                Output::Shortage(_) => true,
                Output::Unpublished(_) => true,
                _ => false,
            } by {};
        }
        while !self.pending.is_empty()
            invariant
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.view() == (ArenasView {
                    question: Question::Idle,
                    pending: self.view().pending,
                    outputs: self.view().outputs,
                    ..pre
                }),
                super::seq_extends(pre.outputs, self.view().outputs),
                forall|k: int| pre.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                    Output::Shortage(_) => true,
                    Output::Unpublished(_) => true,
                    _ => false,
                },
            decreases self.pending.view().len(),
        {
            if let Some(waiting) = self.pending.pop_front() {
                self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: waiting }));
            }
        }
        let ghost s0b = self.view();
        while !self.pending_publishes.is_empty()
            invariant
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.view() == (ArenasView {
                    pending_publishes: self.view().pending_publishes,
                    outputs: self.view().outputs,
                    ..s0b
                }),
                super::seq_extends(pre.outputs, self.view().outputs),
                forall|k: int| pre.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                    Output::Shortage(_) => true,
                    Output::Unpublished(_) => true,
                    _ => false,
                },
            decreases self.pending_publishes.view().len(),
        {
            if let Some(waiting) = self.pending_publishes.pop_front() {
                if waiting.len() > 0 {
                    self.outputs.push_back(Output::Unpublished(Unpublished { demands: waiting }));
                }
            }
        }
        let ghost s1 = self.view();
        // The previous lessee names every block live now, and every block with a move in flight,
        // while its session is open.
        if self.lessee_open {
            let previous = self.lessee;
            let mut i: usize = 0;
            while i < live.len()
                invariant
                    0 <= i <= live@.len(),
                    previous == pre.lessee,
                    self.names.wf(),
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.view() == (ArenasView { names: self.view().names, ..s1 }),
                    names_kept(pre.names, self.view().names),
                    forall|n: int| 0 <= n < live@.len() ==> holds(pre, (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
                    forall|n: int| 0 <= n < i ==> named(self.view(), (#[trigger] live@[n]).0, previous),
                    forall|b: BlockId, q: QueueId| #[trigger] named(self.view(), b, q) ==> named(pre, b, q) || (q == previous
                        && live_block(pre, b)),
                decreases live@.len() - i,
            {
                let ghost m0 = self.view();
                let b = live[i].0;
                name_block(&mut self.names, b, previous);
                proof {
                    let m1 = self.view();
                    lemma_holds_live(pre, live@[i as int].1, b);
                    assert forall|n: int| 0 <= n < i + 1 implies named(m1, (#[trigger] live@[n]).0, previous) by {
                        if n < i {
                            assert(named(m0, live@[n].0, previous));
                        }
                    };
                    assert forall|c: BlockId, q: QueueId| #[trigger] named(m1, c, q) implies named(pre, c, q) || (q == previous
                        && live_block(pre, c)) by {
                        if !(c == b && q == previous) {
                            assert(named(m0, c, q));
                        }
                    };
                }
                i = i + 1;
            }
            let mut f: usize = 0;
            while f < self.flights.len()
                invariant
                    0 <= f <= self.flights@.len(),
                    self.flights@ == pre.flights,
                    previous == pre.lessee,
                    self.names.wf(),
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.view() == (ArenasView { names: self.view().names, ..s1 }),
                    names_kept(pre.names, self.view().names),
                    forall|n: int| 0 <= n < live@.len() ==> named(self.view(), (#[trigger] live@[n]).0, previous),
                    forall|j: int| 0 <= j < f ==> named(self.view(), (#[trigger] pre.flights[j]).block, previous),
                    forall|b: BlockId, q: QueueId| #[trigger] named(self.view(), b, q) ==> named(pre, b, q) || (q == previous
                        && (live_block(pre, b) || exists|j: int| 0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).block == b)),
                decreases self.flights@.len() - f,
            {
                let ghost m0 = self.view();
                let b = self.flights[f].block;
                name_block(&mut self.names, b, previous);
                proof {
                    let m1 = self.view();
                    assert(pre.flights[f as int].block == b);
                    assert forall|n: int| 0 <= n < live@.len() implies named(m1, (#[trigger] live@[n]).0, previous) by {
                        assert(named(m0, live@[n].0, previous));
                    };
                    assert forall|j: int| 0 <= j < f + 1 implies named(m1, (#[trigger] pre.flights[j]).block, previous) by {
                        if j < f {
                            assert(named(m0, pre.flights[j].block, previous));
                        }
                    };
                    assert forall|c: BlockId, q: QueueId| #[trigger] named(m1, c, q) implies named(pre, c, q) || (q == previous
                        && (live_block(pre, c) || exists|j: int| 0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).block == c)) by {
                        if !(c == b && q == previous) {
                            assert(named(m0, c, q));
                        } else {
                            assert(pre.flights[f as int].block == c);
                        }
                    };
                }
                f = f + 1;
            }
        }
        let ghost s2 = self.view();
        self.lessee = lessee;
        self.lessee_open = true;
        self.fresh = true;
        // A question asked from now on is the new lessee's: no move is late for it.
        self.late = Vec::new();
        self.late_retired = Vec::new();
        let ghost s3 = self.view();
        proof {
            assert forall|n: int| 0 <= n < live@.len() implies holds(s3, (#[trigger] live@[n]).1, Hold::Live(live@[n].0)) by {
                assert(holds(pre, live@[n].1, Hold::Live(live@[n].0)));
                assert(s3.arenas == pre.arenas);
            };
        }
        let (mut fixed_pages, movable) = self.fixity_of(&live);
        let non_live = self.non_live_pages();
        Self::append_fixed_pages(&mut fixed_pages, &non_live, Ghost(s3));
        self.state_fixity(fixed_pages, true, Ghost(s3));
        let ghost s4 = self.view();
        self.state_fixity(movable, false, Ghost(s3));
        proof {
            let post = self.view();
            lemma_fixity_chain(s3, s4, post, s3);
            assert(post.pending =~= Seq::<Vec<Demand>>::empty());
            assert(post.pending_publishes =~= Seq::<Vec<Demand>>::empty());
            assert(post.arenas == pre.arenas);
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            reveal(lease_named);
            if !pre.lessee_open {
                assert(s2 == s1);
            }
            assert(lease_named(pre, post)) by {
                assert(post.names == s2.names);
                lemma_named_same(s2, post);
                lemma_named_same(s1, pre);
                assert forall|b: BlockId| pre.lessee_open && #[trigger] live_block(pre, b) implies named(post, b, pre.lessee) by {
                    let n = choose|n: int| 0 <= n < live@.len() && (#[trigger] live@[n]).0 == b;
                    assert(named(s2, live@[n].0, pre.lessee));
                };
                assert forall|j: int| pre.lessee_open && 0 <= j < pre.flights.len() implies named(post, (#[trigger] pre.flights[j]).block, pre.lessee) by {
                    assert(named(s2, pre.flights[j].block, pre.lessee));
                };
            };
            assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies match #[trigger] post.outputs[k] {
                Output::Shortage(_) => true,
                Output::Unpublished(_) => true,
                Output::Fixed(_) => true,
                _ => false,
            } by {
                if k < s3.outputs.len() {
                    assert(post.outputs[k] == s3.outputs[k]);
                    assert(s3.outputs[k] == s1.outputs[k]);
                }
            };
            assert(spec_leased(pre, post, input));
            lemma_fixity_emitted(s3, post, s3, pre, post, input);
            assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                if k < s3.outputs.len() {
                    assert(post.outputs[k] == s3.outputs[k]);
                    assert(s3.outputs[k] == s1.outputs[k]);
                }
            };
        }
    }

    /// `Pin`: queue pair `queue`'s tables name the pages of `block` from now on. Unless `queue`
    /// holds the lease, it names the block, which is fixed from now on: the lessee's allocator
    /// moves none of its pages, since only the lessee's workers repoint tables at a move's end. A
    /// block fixed by this pin has its live pages stated fixed to the lessee's allocator. Nothing
    /// else changes.
    fn pin(&mut self, queue: QueueId, block: BlockId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Pin { queue, block }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Pin { queue, block };
        let lessee = queue.0 == self.lessee.0 && queue.1 == self.lessee.1;
        if !lessee {
            let was = self.is_fixed(block);
            name_block(&mut self.names, block, queue);
            let ghost named_view = self.view();
            proof {
                assert(queue != pre.lessee);
                assert(names_has(named_view.names, block, queue));
                assert(fixed(named_view, block));
            }
            if !was {
                let mut blocks: Vec<BlockId> = Vec::new();
                blocks.push(block);
                proof {
                    assert(blocks@[0] == block);
                }
                let pages = self.pages_of(&blocks);
                let any = pages.len() > 0;
                self.state_fixity(pages, true, Ghost(named_view));
                if any {
                    self.note_late(&blocks);
                }
            }
            proof {
                let post = self.view();
                if was {
                    assert(post == named_view);
                }
                assert(fixity_stated(named_view, post, named_view));
                lemma_fixity_emitted(named_view, post, named_view, pre, post, input);
            }
        }
        proof {
            let post = self.view();
            assert(lessee <==> queue == pre.lessee);
            reveal(pin_named);
            assert(pin_named(pre, post, queue, block)) by {
                assert forall|b: BlockId, q: QueueId| #[trigger] names_has(pre.names, b, q) implies names_has(post.names, b, q) by {};
            };
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
        }
    }

    /// `PinPages`: like `pin`, but probes only the caller-supplied `pages` in O(pages.len() * log N)
    /// to emit `Output::Fixed` instead of scanning every live extent across all arenas.
    fn pin_pages(&mut self, queue: QueueId, block: BlockId, pages: Vec<Page>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::PinPages { queue, block, pages }),
    {
        let ghost pre = self.view();
        let ghost input = Input::PinPages { queue, block, pages };
        let lessee = queue.0 == self.lessee.0 && queue.1 == self.lessee.1;
        if !lessee {
            let was = self.is_fixed(block);
            name_block(&mut self.names, block, queue);
            let ghost named_view = self.view();
            proof {
                assert(queue != pre.lessee);
                assert(names_has(named_view.names, block, queue));
                assert(fixed(named_view, block));
            }
            if !was {
                let mut fixed_pages: Vec<Page> = Vec::new();
                let mut i: usize = 0;
                while i < pages.len()
                    invariant
                        0 <= i <= pages@.len(),
                        self.view() == named_view,
                        spec_arenas_wf(named_view),
                        fixed(named_view, block),
                        forall|j: int| 0 <= j < fixed_pages@.len() ==> stated_fixity(named_view, #[trigger] fixed_pages@[j], true),
                    decreases pages@.len() - i,
                {
                    let p = pages[i];
                    if self.holds_at(p, Hold::Live(block)) {
                        let ghost before = fixed_pages@;
                        proof {
                            assert(stated_fixity(named_view, p, true));
                        }
                        fixed_pages.push(p);
                        proof {
                            assert forall|j: int| 0 <= j < fixed_pages@.len() implies stated_fixity(named_view, #[trigger] fixed_pages@[j], true) by {
                                if j < before.len() {
                                    assert(fixed_pages@[j] == before[j]);
                                }
                            };
                        }
                    }
                    i = i + 1;
                }
                let any = fixed_pages.len() > 0;
                self.state_fixity(fixed_pages, true, Ghost(named_view));
                if any {
                    let mut blocks: Vec<BlockId> = Vec::new();
                    blocks.push(block);
                    self.note_late(&blocks);
                }
            }
            proof {
                let post = self.view();
                if was {
                    assert(post == named_view);
                }
                assert(fixity_stated(named_view, post, named_view));
                lemma_fixity_emitted(named_view, post, named_view, pre, post, input);
            }
        }
        proof {
            let post = self.view();
            assert(lessee <==> queue == pre.lessee);
            reveal(pin_named);
            assert(pin_named(pre, post, queue, block)) by {
                assert forall|b: BlockId, q: QueueId| #[trigger] names_has(pre.names, b, q) implies names_has(post.names, b, q) by {};
            };
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
        }
    }

    /// `Unpin`: removes `queue`'s name from `block`; if `block` was fixed
    /// and is no longer fixed, probes `pages` in O(pages.len() * log N) and states every live
    /// non-moving page among them movable again.
    fn unpin(&mut self, queue: QueueId, block: BlockId, pages: Vec<Page>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Unpin { queue, block, pages }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Unpin { queue, block, pages };
        let was = self.is_fixed(block);
        unname_block(&mut self.names, block, queue);
        let ghost s1 = self.view();
        if was && !self.is_fixed(block) {
            let mut movable: Vec<Page> = Vec::new();
            let mut i: usize = 0;
            while i < pages.len()
                invariant
                    0 <= i <= pages@.len(),
                    self.names.wf(),
                    self.view() == s1,
                    spec_arenas_wf(s1),
                    !fixed(s1, block),
                    forall|j: int| 0 <= j < movable@.len() ==> stated_fixity(s1, #[trigger] movable@[j], false),
                decreases pages@.len() - i,
            {
                let p = pages[i];
                if self.holds_at(p, Hold::Live(block)) && self.flight_from(p).is_none() {
                    let ghost before = movable@;
                    proof {
                        assert(stated_fixity(s1, p, false));
                    }
                    movable.push(p);
                    proof {
                        assert forall|j: int| 0 <= j < movable@.len() implies stated_fixity(s1, #[trigger] movable@[j], false) by {
                            if j < before.len() {
                                assert(movable@[j] == before[j]);
                            }
                        };
                    }
                }
                i = i + 1;
            }
            self.state_fixity(movable, false, Ghost(s1));
        }
        proof {
            let post = self.view();
            reveal(unpin_named);
            assert(unpin_named(pre, post, queue, block));
            if !(was && !fixed(s1, block)) {
                assert(post == s1);
            }
            assert(fixity_stated(s1, post, s1));
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            lemma_fixity_emitted(s1, post, s1, pre, post, input);
        }
    }

    /// `Close`: the session of `client` is closed, and no table of its queue pairs names a page any
    /// more: its names are gone, and a block no other queue pair than the lessee names is movable
    /// again, which the lessee's allocator is told of its live pages. When `client` holds the
    /// lease, its session is closed from now on, so a lease passing from it names nothing.
    fn close(&mut self, client: ClientId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Close { client }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Close { client };
        let live = self.live_pages();
        let mut names = names_without(&self.names, client);
        core::mem::swap(&mut self.names, &mut names);
        let open = self.lessee_open && client != self.lessee.0;
        self.lessee_open = open;
        let ghost s1 = self.view();
        proof {
            assert forall|n: int| 0 <= n < live@.len() implies holds(s1, (#[trigger] live@[n]).1, Hold::Live(live@[n].0)) by {
                assert(holds(pre, live@[n].1, Hold::Live(live@[n].0)));
                assert(s1.arenas == pre.arenas);
            };
        }
        // The live pages of the blocks only the closed session fixed.
        let mut movable: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                names.wf(),
                self.names.wf(),
                self.view() == s1,
                forall|n: int| 0 <= n < live@.len() ==> holds(s1, (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
                forall|j: int| 0 <= j < movable@.len() ==> stated_fixity(s1, #[trigger] movable@[j], false),
            decreases live@.len() - i,
        {
            let (b, page) = live[i];
            if fixed_in(&names, self.lessee, b) && !self.is_fixed(b) && self.flight_from(page).is_none() {
                let ghost before = movable@;
                proof {
                    assert(holds(s1, live@[i as int].1, Hold::Live(live@[i as int].0)));
                    assert(stated_fixity(s1, page, false));
                }
                movable.push(page);
                proof {
                    assert forall|j: int| 0 <= j < movable@.len() implies stated_fixity(s1, #[trigger] movable@[j], false) by {
                        if j < before.len() {
                            assert(movable@[j] == before[j]);
                        }
                    };
                }
            }
            i = i + 1;
        }
        self.state_fixity(movable, false, Ghost(s1));
        proof {
            let post = self.view();
            reveal(close_named);
            assert(close_named(pre, post, client));
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            lemma_fixity_emitted(s1, post, s1, pre, post, input);
        }
    }

    /// Whether a page of `block` is in a move that the workers of a queue pair other than
    /// `queue` carry out: their tables alone are repointed at its end, so `queue`'s tables may
    /// not name the page meanwhile.
    pub fn isolated(&self, block: BlockId, queue: QueueId) -> (yes: bool)
        ensures
            yes == exists|j: int|
                0 <= j < self.view().flights.len() && (#[trigger] self.view().flights[j]).block == block
                    && self.view().flights[j].owner != queue,
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                0 <= j <= self.flights@.len(),
                forall|i: int| 0 <= i < j ==> !((#[trigger] self.flights@[i]).block == block && self.flights@[i].owner != queue),
            decreases self.flights@.len() - j,
        {
            let owner = self.flights[j].owner;
            if self.flights[j].block == block && (owner.0 != queue.0 || owner.1 != queue.1) {
                return true;
            }
            j = j + 1;
        }
        false
    }

    /// Whether this ledger currently holds any pending retirements.
    pub(crate) fn has_retirements(&self) -> (yes: bool)
        ensures
            yes <==> self.view().retirements.len() > 0,
    {
        self.retirements.len() > 0
    }

    /// The index of this ledger's first arena, if it has any: identifies the ledger's arena set
    /// for multi-ledger upcall routing on a single queue pair.
    pub fn first_arena(&self) -> (res: Option<u32>)
        ensures
            match res {
                Some(a) => self.view().arenas.len() > 0 && self.view().arenas[0].index == a,
                None => self.view().arenas.len() == 0,
            },
    {
        if self.arenas.len() > 0 {
            Some(self.arenas[0].index)
        } else {
            None
        }
    }

    /// Whether any move in flight in this ledger starts from `page`.
    pub fn has_flight_from(&self, page: Page) -> (yes: bool)
        ensures
            yes == moving_from(self.view(), page),
    {
        self.flight_from(page).is_some()
    }

    /// Whether this ledger still tracks any in-flight external move or open/pending publish demand
    /// referencing `block` with a non-cancelled source page.
    pub fn has_external_publish_for(&self, block: BlockId) -> bool
        requires
            self.wf(),
    {
        let mut f: usize = 0;
        while f < self.flights.len()
            invariant
                0 <= f <= self.flights@.len(),
            decreases self.flights@.len() - f,
        {
            if self.flights[f].external && self.flights[f].block == block {
                return true;
            }
            f = f + 1;
        }
        if let Question::Publish { demands, .. } = &self.question {
            let mut i: usize = 0;
            while i < demands.len()
                invariant
                    0 <= i <= demands@.len(),
                decreases demands@.len() - i,
            {
                if demands[i].block == block && demands[i].copy_of.is_some() {
                    return true;
                }
                i = i + 1;
            }
        }
        let n = self.pending_publishes.len();
        let mut p: usize = 0;
        while p < n
            invariant
                self.pending_publishes.wf(),
                0 <= p <= n,
                n == self.pending_publishes.view().len(),
            decreases n - p,
        {
            if let Some(batch) = self.pending_publishes.get(p) {
                let mut i: usize = 0;
                while i < batch.len()
                    invariant
                        0 <= i <= batch@.len(),
                    decreases batch@.len() - i,
                {
                    if batch[i].block == block && batch[i].copy_of.is_some() {
                        return true;
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        false
    }

    /// Whether this ledger still tracks any in-flight external move or open/pending publish demand
    /// whose source is `page`.
    pub fn has_external_publish_for_page(&self, page: Page) -> bool
        requires
            self.wf(),
    {
        let mut f: usize = 0;
        while f < self.flights.len()
            invariant
                0 <= f <= self.flights@.len(),
            decreases self.flights@.len() - f,
        {
            if self.flights[f].external && page_eq(self.flights[f].from, page) {
                return true;
            }
            f = f + 1;
        }
        if let Question::Publish { demands, .. } = &self.question {
            let mut i: usize = 0;
            while i < demands.len()
                invariant
                    0 <= i <= demands@.len(),
                decreases demands@.len() - i,
            {
                if let Some(Location::Page(src)) = demands[i].copy_of {
                    if page_eq(src, page) {
                        return true;
                    }
                }
                i = i + 1;
            }
        }
        let n = self.pending_publishes.len();
        let mut p: usize = 0;
        while p < n
            invariant
                self.pending_publishes.wf(),
                0 <= p <= n,
                n == self.pending_publishes.view().len(),
            decreases n - p,
        {
            if let Some(batch) = self.pending_publishes.get(p) {
                let mut i: usize = 0;
                while i < batch.len()
                    invariant
                        0 <= i <= batch@.len(),
                    decreases batch@.len() - i,
                {
                    if let Some(Location::Page(src)) = batch[i].copy_of {
                        if page_eq(src, page) {
                            return true;
                        }
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        false
    }

    /// Whether this ledger still tracks any in-flight move or open/pending publish demand whose
    /// source is `page`.
    pub fn has_publish_from_page(&self, page: Page) -> bool
        requires
            self.wf(),
    {
        if self.has_flight_from(page) {
            return true;
        }
        if let Question::Publish { demands, .. } = &self.question {
            let mut i: usize = 0;
            while i < demands.len()
                invariant
                    0 <= i <= demands@.len(),
                decreases demands@.len() - i,
            {
                if let Some(Location::Page(src)) = demands[i].copy_of {
                    if page_eq(src, page) {
                        return true;
                    }
                }
                i = i + 1;
            }
        }
        let n = self.pending_publishes.len();
        let mut p: usize = 0;
        while p < n
            invariant
                self.pending_publishes.wf(),
                0 <= p <= n,
                n == self.pending_publishes.view().len(),
            decreases n - p,
        {
            if let Some(batch) = self.pending_publishes.get(p) {
                let mut i: usize = 0;
                while i < batch.len()
                    invariant
                        0 <= i <= batch@.len(),
                    decreases batch@.len() - i,
                {
                    if let Some(Location::Page(src)) = batch[i].copy_of {
                        if page_eq(src, page) {
                            return true;
                        }
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        false
    }

    /// Clears `copy_of` on any open or pending `Publish` demand whose source is `page`, so an
    /// unstarted cross-ledger publish cannot launch from a source page that its owning ledger is
    /// releasing.
    pub fn cancel_external_publish(&mut self, page: Page)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view().owner == old(self).view().owner,
            final(self).view().lessee == old(self).view().lessee,
            final(self).view().arenas == old(self).view().arenas,
            final(self).view().flights == old(self).view().flights,
            final(self).view().retirements == old(self).view().retirements,
    {
        let ghost pre = self.view();
        let mut q = Question::Idle;
        core::mem::swap(&mut self.question, &mut q);
        let q = match q {
            Question::Publish { id, mut demands } => {
                let mut i: usize = 0;
                while i < demands.len()
                    invariant
                        0 <= i <= demands@.len(),
                    decreases demands@.len() - i,
                {
                    if let Some(Location::Page(src)) = demands[i].copy_of {
                        if page_eq(src, page) {
                            let d = demands[i];
                            demands.set(i, Demand { copy_of: None, ..d });
                        }
                    }
                    i = i + 1;
                }
                Question::Publish { id, demands }
            },
            other => other,
        };
        self.question = q;
        let n = self.pending_publishes.len();
        let mut rebuilt: FifoQueue<Vec<Demand>> = FifoQueue::new();
        let mut k: usize = 0;
        while k < n
            invariant
                0 <= k <= n,
                n == pre.pending_publishes.len(),
                self.pending_publishes.wf(),
                self.pending_publishes.view().len() == n - k,
                rebuilt.wf(),
                rebuilt.view().len() == k,
            decreases n - k,
        {
            if let Some(mut batch) = self.pending_publishes.pop_front() {
                let mut j: usize = 0;
                while j < batch.len()
                    invariant
                        0 <= j <= batch@.len(),
                    decreases batch@.len() - j,
                {
                    if let Some(Location::Page(src)) = batch[j].copy_of {
                        if page_eq(src, page) {
                            let d = batch[j];
                            batch.set(j, Demand { copy_of: None, ..d });
                        }
                    }
                    j = j + 1;
                }
                rebuilt.push_back(batch);
            }
            k = k + 1;
        }
        self.pending_publishes = rebuilt;
        proof {
            let post = self.view();
            assert(post.arenas == pre.arenas);
            assert(post.retirements == pre.retirements);
            assert(post.flights == pre.flights);
            assert(post.next_id == pre.next_id);
            assert(is_idle(post.question) == is_idle(pre.question));
            assert(question_below(post.question, post.next_id));
            assert(post.pending_publishes.len() == pre.pending_publishes.len());
            lemma_inv_kept(pre, post);
        }
    }

    /// A new allocator instance answers from now on: the next question carries every held place.
    fn instance(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Instance),
    {
        let ghost pre = self.view();
        self.fresh = true;
        proof {
            let post = self.view();
            lemma_held_unchanged(pre, post, Input::Instance);
            lemma_records_same(pre, post, Input::Instance);
            lemma_inv_kept(pre, post);
        }
    }
}

impl Machine for Arenas {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    /// The step relation over the abstraction [`ArenasView`], outputs included: [`spec_take`].
    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        spec_take(pre.view(), post.view(), input)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Step { stamp, queue, demands } => self.step(stamp, queue, demands),
            Input::Answered(answer) => self.answered(answer),
            Input::Migrated(moves) => self.migrated(moves),
            Input::Finished(end) => self.finished(end),
            Input::Release { block, pages, after } => self.release(block, pages, after),
            Input::Advance { client, group, completed } => self.advance(client, group, completed),
            Input::Instance => self.instance(),
            Input::Lease { lessee } => self.lease(lessee),
            Input::Pin { queue, block } => self.pin(queue, block),
            Input::PinPages { queue, block, pages } => self.pin_pages(queue, block, pages),
            Input::Unpin { queue, block, pages } => self.unpin(queue, block, pages),
            Input::Close { client } => self.close(client),
            Input::Resize { arena, bytes } => self.resize(arena, bytes),
            Input::Publish { demands } => self.publish(demands),
        }
    }

    fn next(&mut self) -> Option<Output> {
        let ghost pre = self.view();
        let output = self.outputs.pop_front();
        proof {
            lemma_inv_kept(pre, self.view());
        }
        output
    }
}


// ---------------------------------------------------------------------------------------------
// The ledger as an image states it
// ---------------------------------------------------------------------------------------------

/// One arena of a ledger as an image states it: its number, medium and bytes, and the ranges it
/// holds, in order of offset.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ArenaSnapshot {
    pub index: u32,
    pub medium: Medium,
    pub bytes: u64,
    pub held: Vec<Held>,
}

/// A ledger as an image states it ([`Arenas::stated`], [`Arenas::restore`]): every field but its
/// outputs, which a composing pool takes as they leave, so that an image is made with none
/// queued.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct LedgerSnapshot {
    pub owner: QueueId,
    /// Disambiguates multiple ledgers created by the same queue pair (0 = shared/default,
    /// 1 = epoch-private dual mutable).
    pub tag: u8,
    pub lessee: QueueId,
    /// Every name: a block and a queue pair whose tables name its pages.
    pub names: Vec<(BlockId, QueueId)>,
    pub lessee_open: bool,
    /// The blocks stated fixed while the open `migrate` question waits for its answer.
    pub late: Vec<BlockId>,
    /// The pages retired while the open `migrate` question waits for its answer.
    pub late_retired: Vec<Page>,
    pub arenas: Vec<ArenaSnapshot>,
    pub completed: Vec<Stamp>,
    pub writers: Vec<Stamp>,
    pub retirements: Vec<Retirement>,
    pub flights: Vec<Flight>,
    pub question: Question,
    pub pending: Vec<Vec<Demand>>,
    pub pending_publishes: Vec<Vec<Demand>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
}

/// A question as a ledger's state compares it: each list by its values.
pub ghost enum QuestionState {
    Idle,
    Allocate { id: u64, demands: Seq<Demand>, second: bool },
    Migrate { id: u64, unplaced: Seq<Demand>, retry: Seq<Demand> },
    Waiting { retry: Seq<Demand>, flights: Seq<u64>, retirements: Seq<u64> },
    Publish { id: u64, demands: Seq<Demand> },
}

/// What an image keeps of a ledger, each list by its values: every field of its abstraction but
/// the outputs, and each arena without its owner, which is the ledger's.
pub ghost struct LedgerState {
    pub owner: QueueId,
    pub lessee: QueueId,
    pub names: ISet<(BlockId, QueueId)>,
    pub lessee_open: bool,
    pub arenas: Seq<(u32, Medium, u64, Seq<Held>)>,
    pub completed: Seq<Stamp>,
    pub writers: Seq<Stamp>,
    pub retirements: Seq<(u64, Seq<Stamp>, Option<QueueId>)>,
    pub flights: Seq<(u64, BlockId, Page, Location, u64, Option<Seq<Stamp>>, QueueId, bool)>,
    pub question: QuestionState,
    pub pending: Seq<Seq<Demand>>,
    pub pending_publishes: Seq<Seq<Demand>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
}

pub open spec fn question_state(q: Question) -> QuestionState {
    match q {
        Question::Idle => QuestionState::Idle,
        Question::Allocate { id, demands, second } => QuestionState::Allocate { id, demands: demands@, second },
        Question::Migrate { id, unplaced, retry } => QuestionState::Migrate { id, unplaced: unplaced@, retry: retry@ },
        Question::Waiting { retry, flights, retirements } => QuestionState::Waiting {
            retry: retry@,
            flights: flights@,
            retirements: retirements@,
        },
        Question::Publish { id, demands } => QuestionState::Publish { id, demands: demands@ },
    }
}

pub open spec fn retirement_state(r: Retirement) -> (u64, Seq<Stamp>, Option<QueueId>) {
    (r.id, r.readers@, r.mover)
}

pub open spec fn released_state(r: Option<Vec<Stamp>>) -> Option<Seq<Stamp>> {
    match r {
        Some(v) => Some(v@),
        None => None,
    }
}

pub open spec fn flight_state(f: Flight) -> (u64, BlockId, Page, Location, u64, Option<Seq<Stamp>>, QueueId, bool) {
    (f.id, f.block, f.from, f.to, f.align, released_state(f.released), f.owner, f.external)
}

pub open spec fn arena_state(a: ArenaView) -> (u32, Medium, u64, Seq<Held>) {
    (a.index, a.medium, a.bytes, a.held)
}

pub open spec fn arena_snapshot_state(a: ArenaSnapshot) -> (u32, Medium, u64, Seq<Held>) {
    (a.index, a.medium, a.bytes, a.held@)
}

pub open spec fn demands_state(d: Vec<Demand>) -> Seq<Demand> {
    d@
}

/// The names of a ledger as pairs of a block and a queue pair that names it.
pub open spec fn names_state(names: Map<BlockId, Vec<QueueId>>) -> ISet<(BlockId, QueueId)> {
    ISet::new(|e: (BlockId, QueueId)| names_has(names, e.0, e.1))
}

/// The state of a ledger's abstraction.
pub open spec fn ledger_state(v: ArenasView) -> LedgerState {
    LedgerState {
        owner: v.owner,
        lessee: v.lessee,
        names: names_state(v.names),
        lessee_open: v.lessee_open,
        arenas: v.arenas.map_values(|a: ArenaView| arena_state(a)),
        completed: v.completed,
        writers: v.writers,
        retirements: v.retirements.map_values(|r: Retirement| retirement_state(r)),
        flights: v.flights.map_values(|f: Flight| flight_state(f)),
        question: question_state(v.question),
        pending: v.pending.map_values(|d: Vec<Demand>| demands_state(d)),
        pending_publishes: v.pending_publishes.map_values(|d: Vec<Demand>| demands_state(d)),
        fresh: v.fresh,
        next_id: v.next_id,
        refusals: v.refusals,
    }
}

impl LedgerSnapshot {
    /// The ledger's state the snapshot states.
    pub open spec fn state(&self) -> LedgerState {
        LedgerState {
            owner: self.owner,
            lessee: self.lessee,
            names: ISet::new(|e: (BlockId, QueueId)| self.names@.contains(e)),
            lessee_open: self.lessee_open,
            arenas: self.arenas@.map_values(|a: ArenaSnapshot| arena_snapshot_state(a)),
            completed: self.completed@,
            writers: self.writers@,
            retirements: self.retirements@.map_values(|r: Retirement| retirement_state(r)),
            flights: self.flights@.map_values(|f: Flight| flight_state(f)),
            question: question_state(self.question),
            pending: self.pending@.map_values(|d: Vec<Demand>| demands_state(d)),
            pending_publishes: self.pending_publishes@.map_values(|d: Vec<Demand>| demands_state(d)),
            fresh: self.fresh,
            next_id: self.next_id,
            refusals: self.refusals,
        }
    }
}

/// Whether the ranges `s` hold I1 in an arena of `bytes`: each is not empty, lies inside the
/// arena at a multiple of its alignment, and starts at or after the end of the one before.
fn held_wf(s: &Vec<Held>, bytes: u64) -> (ok: bool)
    ensures
        ok ==> arena_wf(s@, bytes),
{
    let mut end: u64 = 0;
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            end <= bytes,
            forall|j: int| 0 <= j < i ==> {
                &&& (#[trigger] s@[j]).bytes > 0
                &&& within(s@[j], bytes)
                &&& held_end(s@[j]) <= end as int
            },
            forall|j: int, k: int| #![trigger s@[j], s@[k]] 0 <= j < k < i ==> held_end(s@[j]) <= s@[k].offset as int,
        decreases s@.len() - i,
    {
        let h = s[i];
        if h.bytes == 0 || h.align == 0 || h.offset < end || h.bytes > bytes || h.offset > bytes - h.bytes
            || h.offset % h.align != 0 {
            return false;
        }
        end = h.offset + h.bytes;
        i = i + 1;
    }
    true
}

fn copy_ids(s: &Vec<u64>) -> (t: Vec<u64>)
    ensures
        t@ == s@,
{
    let mut t: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, s@.len() as int) =~= s@);
    }
    t
}

fn copy_question(q: &Question) -> (r: Question)
    ensures
        question_state(r) == question_state(*q),
{
    match q {
        Question::Idle => Question::Idle,
        Question::Allocate { id, demands, second } => Question::Allocate {
            id: *id,
            demands: copy_demands(demands),
            second: *second,
        },
        Question::Migrate { id, unplaced, retry } => Question::Migrate {
            id: *id,
            unplaced: copy_demands(unplaced),
            retry: copy_demands(retry),
        },
        Question::Waiting { retry, flights, retirements } => Question::Waiting {
            retry: copy_demands(retry),
            flights: copy_ids(flights),
            retirements: copy_ids(retirements),
        },
        Question::Publish { id, demands } => Question::Publish {
            id: *id,
            demands: copy_demands(demands),
        },
    }
}

fn copy_flight(f: &Flight) -> (g: Flight)
    ensures
        flight_state(g) == flight_state(*f),
{
    let released = match &f.released {
        Some(readers) => Some(copy_stamps(readers)),
        None => None,
    };
    Flight { id: f.id, block: f.block, from: f.from, to: f.to, align: f.align, released, owner: f.owner, external: f.external }
}

fn location_eq(l: Location, m: Location) -> (yes: bool)
    ensures
        yes == (l == m),
{
    match (l, m) {
        (Location::Page(p), Location::Page(q)) => page_eq(p, q),
        (Location::Tier(a), Location::Tier(b)) => a == b,
        _ => false,
    }
}

fn hold_eq(h: Hold, k: Hold) -> (yes: bool)
    ensures
        yes == (h == k),
{
    match (h, k) {
        (Hold::Live(a), Hold::Live(b)) => a == b,
        (Hold::Retired { retirement: a }, Hold::Retired { retirement: b }) => a == b,
        (Hold::Moving { move_id: a }, Hold::Moving { move_id: b }) => a == b,
        _ => false,
    }
}

/// What the range `k` of arena `a` waits for exists: a retirement for a retired range, a move in
/// flight to it for a moving one ([`spec_holds_wf`]).
pub open spec fn hold_known(v: ArenasView, a: int, k: int) -> bool {
    match v.arenas[a].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|j: int|
            0 <= j < v.flights.len() && (#[trigger] v.flights[j]).id == move_id && v.flights[j].to
                == Location::Page(page_of(v.arenas[a].index, v.arenas[a].held[k])),
        Hold::Live(_) => true,
    }
}

impl Arenas {
    /// The ledger an image states, `None` unless it holds the ledger's invariant: every arena's
    /// ranges apart, inside it and aligned, the arenas under distinct numbers, every number
    /// issued once and below the next, every move's source live for its block and its destination
    /// held for it, every retired range waiting for a retirement and every moving range the
    /// destination of a move, and no demand waiting while no question is open. Its outputs are
    /// none.
    pub fn restore(image: &LedgerSnapshot) -> (res: Option<Arenas>)
        ensures
            match res {
                Some(m) => m.wf() && ledger_state(m.view()) == image.state(),
                None => true,
            },
    {
        let owner = image.owner;
        let mut arenas: Vec<ArenaState> = Vec::new();
        let mut a: usize = 0;
        while a < image.arenas.len()
            invariant
                0 <= a <= image.arenas@.len(),
                arenas@.len() == a,
                forall|x: int| 0 <= x < a ==> {
                    &&& (#[trigger] arenas@[x]).owner == owner
                    &&& arena_wf(arenas@[x].held@, arenas@[x].bytes)
                    &&& arena_state(arenas@[x].view()) == arena_snapshot_state(image.arenas@[x])
                },
                forall|x: int, y: int|
                    #![trigger arenas@[x], arenas@[y]]
                    0 <= x < arenas@.len() && 0 <= y < arenas@.len() && x != y ==> arenas@[x].index != arenas@[y].index,
            decreases image.arenas@.len() - a,
        {
            let stated = &image.arenas[a];
            if !held_wf(&stated.held, stated.bytes) {
                return None;
            }
            if position(&arenas, stated.index).is_some() {
                return None;
            }
            arenas.push(ArenaState {
                index: stated.index,
                medium: stated.medium,
                bytes: stated.bytes,
                owner,
                held: Extents::from_vec(&stated.held),
            });
            a = a + 1;
        }

        let mut retirements: Vec<Retirement> = Vec::new();
        let mut r: usize = 0;
        while r < image.retirements.len()
            invariant
                0 <= r <= image.retirements@.len(),
                retirements@.len() == r,
                forall|x: int| 0 <= x < r ==> retirement_state(#[trigger] retirements@[x]) == retirement_state(image.retirements@[x]),
            decreases image.retirements@.len() - r,
        {
            let readers = copy_stamps(&image.retirements[r].readers);
            retirements.push(Retirement { id: image.retirements[r].id, readers, mover: image.retirements[r].mover });
            r = r + 1;
        }

        let mut flights: Vec<Flight> = Vec::new();
        let mut f: usize = 0;
        while f < image.flights.len()
            invariant
                0 <= f <= image.flights@.len(),
                flights@.len() == f,
                forall|x: int| 0 <= x < f ==> flight_state(#[trigger] flights@[x]) == flight_state(image.flights@[x]),
            decreases image.flights@.len() - f,
        {
            flights.push(copy_flight(&image.flights[f]));
            f = f + 1;
        }

        let mut pending: FifoQueue<Vec<Demand>> = FifoQueue::new();
        let mut p: usize = 0;
        while p < image.pending.len()
            invariant
                0 <= p <= image.pending@.len(),
                pending.wf(),
                pending.view().len() == p,
                forall|x: int| 0 <= x < p ==> demands_state(#[trigger] pending.view()[x]) == demands_state(image.pending@[x]),
            decreases image.pending@.len() - p,
        {
            let ghost before = pending.view();
            pending.push_back(copy_demands(&image.pending[p]));
            proof {
                assert forall|x: int| 0 <= x < p + 1 implies demands_state(#[trigger] pending.view()[x]) == demands_state(image.pending@[x]) by {
                    if x < p {
                        assert(pending.view()[x] == before[x]);
                    }
                };
            }
            p = p + 1;
        }

        let mut pending_publishes: FifoQueue<Vec<Demand>> = FifoQueue::new();
        let mut pp: usize = 0;
        while pp < image.pending_publishes.len()
            invariant
                0 <= pp <= image.pending_publishes@.len(),
                pending_publishes.wf(),
                pending_publishes.view().len() == pp,
                forall|x: int| 0 <= x < pp ==> demands_state(#[trigger] pending_publishes.view()[x]) == demands_state(image.pending_publishes@[x]),
            decreases image.pending_publishes@.len() - pp,
        {
            let ghost before = pending_publishes.view();
            pending_publishes.push_back(copy_demands(&image.pending_publishes[pp]));
            proof {
                assert forall|x: int| 0 <= x < pp + 1 implies demands_state(#[trigger] pending_publishes.view()[x]) == demands_state(image.pending_publishes@[x]) by {
                    if x < pp {
                        assert(pending_publishes.view()[x] == before[x]);
                    }
                };
            }
            pp = pp + 1;
        }

        // The names, one pair at a time.
        let mut names: DenseMap<BlockId, Vec<QueueId>> = DenseMap::new();
        let mut n: usize = 0;
        while n < image.names.len()
            invariant
                0 <= n <= image.names@.len(),
                names.wf(),
                forall|b: BlockId, q: QueueId| #[trigger] names_has(names.map_view(), b, q) <==> image.names@.subrange(
                    0,
                    n as int,
                ).contains((b, q)),
            decreases image.names@.len() - n,
        {
            let (b, q) = image.names[n];
            name_block(&mut names, b, q);
            proof {
                let next = image.names@.subrange(0, n as int + 1);
                assert(next =~= image.names@.subrange(0, n as int).push((b, q)));
                assert forall|c: BlockId, r: QueueId| #[trigger] names_has(names.map_view(), c, r) <==> next.contains((c, r)) by {
                    if next.contains((c, r)) && (c, r) != (b, q) {
                        let j = choose|j: int| 0 <= j < next.len() && next[j] == (c, r);
                        assert(image.names@.subrange(0, n as int)[j] == (c, r));
                    }
                    if image.names@.subrange(0, n as int).contains((c, r)) {
                        let j = choose|j: int| 0 <= j < n && image.names@.subrange(0, n as int)[j] == (c, r);
                        assert(next[j] == (c, r));
                    }
                    if (c, r) == (b, q) {
                        assert(next[n as int] == (b, q));
                    }
                };
            }
            n = n + 1;
        }
        proof {
            assert(image.names@.subrange(0, image.names@.len() as int) =~= image.names@);
        }

        let question = copy_question(&image.question);
        let idle = match question {
            Question::Idle => true,
            _ => false,
        };
        if idle && (image.pending.len() > 0 || image.pending_publishes.len() > 0) {
            return None;
        }

        let m = Arenas {
            owner,
            lessee: image.lessee,
            names,
            lessee_open: image.lessee_open,
            late: copy_blocks(&image.late),
            late_retired: copy_pages(&image.late_retired),
            arenas,
            completed: copy_stamps(&image.completed),
            writers: copy_stamps(&image.writers),
            retirements,
            flights,
            question,
            pending,
            pending_publishes,
            fresh: image.fresh,
            next_id: image.next_id,
            refusals: image.refusals,
            outputs: FifoQueue::new(),
        };
        proof {
            let v = m.view();
            assert forall|x: int| 0 <= x < v.arenas.len() implies {
                &&& arena_wf((#[trigger] v.arenas[x]).held, v.arenas[x].bytes)
                &&& v.arenas[x].owner == v.owner
            } by {
                assert(v.arenas[x] == m.arenas@[x].view());
            };
            assert forall|x: int, y: int|
                #![trigger v.arenas[x], v.arenas[y]]
                0 <= x < v.arenas.len() && 0 <= y < v.arenas.len() && x != y implies v.arenas[x].index != v.arenas[y].index by {
                assert(v.arenas[x] == m.arenas@[x].view());
                assert(v.arenas[y] == m.arenas@[y].view());
            };
        }
        if !m.issued_once() || !m.flights_held() || !m.holds_known() {
            return None;
        }
        proof {
            let v = m.view();
            let s = ledger_state(v);
            let t = image.state();
            assert(s.arenas =~= t.arenas) by {
                assert forall|x: int| 0 <= x < s.arenas.len() implies s.arenas[x] == t.arenas[x] by {
                    assert(v.arenas[x] == m.arenas@[x].view());
                };
            };
            assert(s.retirements =~= t.retirements);
            assert(s.flights =~= t.flights);
            assert(s.pending =~= t.pending);
            assert(s.pending_publishes =~= t.pending_publishes);
            assert(s.names =~= t.names);
            assert(s == t);
        }
        Some(m)
    }

    /// Whether every number the ledger issued is its own and below the next ([`spec_ids_wf`]).
    fn issued_once(&self) -> (ok: bool)
        ensures
            ok ==> spec_ids_wf(self.view()),
    {
        let next = self.next_id;
        let rs = &self.retirements;
        let fs = &self.flights;
        let mut i: usize = 0;
        while i < rs.len()
            invariant
                0 <= i <= rs@.len(),
                forall|x: int| 0 <= x < i ==> (#[trigger] rs@[x]).id < next,
                forall|x: int, y: int| #![trigger rs@[x], rs@[y]] 0 <= x < y < i ==> rs@[x].id != rs@[y].id,
            decreases rs@.len() - i,
        {
            if rs[i].id >= next {
                return false;
            }
            let mut k: usize = 0;
            while k < i
                invariant
                    0 <= k <= i < rs@.len(),
                    forall|x: int| 0 <= x < k ==> (#[trigger] rs@[x]).id != rs@[i as int].id,
                decreases i - k,
            {
                if rs[k].id == rs[i].id {
                    return false;
                }
                k = k + 1;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < fs.len()
            invariant
                0 <= j <= fs@.len(),
                forall|x: int| 0 <= x < j ==> (#[trigger] fs@[x]).id < next,
                forall|x: int, y: int|
                    #![trigger fs@[x], fs@[y]]
                    0 <= x < y < j ==> fs@[x].id != fs@[y].id && fs@[x].from != fs@[y].from,
                forall|x: int, y: int| #![trigger rs@[x], fs@[y]] 0 <= x < rs@.len() && 0 <= y < j ==> rs@[x].id != fs@[y].id,
            decreases fs@.len() - j,
        {
            if fs[j].id >= next {
                return false;
            }
            let mut k: usize = 0;
            while k < j
                invariant
                    0 <= k <= j < fs@.len(),
                    forall|x: int| 0 <= x < k ==> (#[trigger] fs@[x]).id != fs@[j as int].id && fs@[x].from != fs@[j as int].from,
                decreases j - k,
            {
                if fs[k].id == fs[j].id || page_eq(fs[k].from, fs[j].from) {
                    return false;
                }
                k = k + 1;
            }
            let mut q: usize = 0;
            while q < rs.len()
                invariant
                    0 <= q <= rs@.len(),
                    j < fs@.len(),
                    forall|x: int| 0 <= x < q ==> (#[trigger] rs@[x]).id != fs@[j as int].id,
                decreases rs@.len() - q,
            {
                if rs[q].id == fs[j].id {
                    return false;
                }
                q = q + 1;
            }
            j = j + 1;
        }
        let below = match &self.question {
            Question::Allocate { id, .. } => *id < next,
            Question::Migrate { id, .. } => *id < next,
            Question::Publish { id, .. } => *id < next,
            _ => true,
        };
        if !below {
            return false;
        }
        proof {
            let v = self.view();
            assert forall|x: int, y: int|
                #![trigger v.retirements[x], v.retirements[y]]
                0 <= x < v.retirements.len() && 0 <= y < v.retirements.len() && x != y implies v.retirements[x].id
                    != v.retirements[y].id by {
                if x < y {
                    assert(rs@[x].id != rs@[y].id);
                } else {
                    assert(rs@[y].id != rs@[x].id);
                }
            };
            assert forall|x: int, y: int|
                #![trigger v.flights[x], v.flights[y]]
                0 <= x < v.flights.len() && 0 <= y < v.flights.len() && x != y implies v.flights[x].id != v.flights[y].id
                    && v.flights[x].from != v.flights[y].from by {
                if x < y {
                    assert(fs@[x].id != fs@[y].id && fs@[x].from != fs@[y].from);
                } else {
                    assert(fs@[y].id != fs@[x].id && fs@[y].from != fs@[x].from);
                }
            };
        }
        true
    }

    /// Whether the arena numbered `p.arena` holds a range at the page's offset, of its bytes, as
    /// `hold`.
    fn holds_at(&self, p: Page, hold: Hold) -> (yes: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            yes ==> holds(self.view(), p, hold),
    {
        let a = match position(&self.arenas, p.arena) {
            Some(a) => a,
            None => return false,
        };
        proof {
            assert(self.view().arenas[a as int] == self.arenas@[a as int].view());
            assert(arena_wf(self.view().arenas[a as int].held, self.view().arenas[a as int].bytes));
        }
        let found = self.arenas[a].held.find(p.offset);
        match found {
            Some(h) => {
                if h.bytes == p.bytes && hold_eq(h.hold, hold) {
                    proof {
                        let v = self.view();
                        assert(v.arenas[a as int].held[extents::place(v.arenas[a as int].held, p.offset)] == h);
                        assert(at_arena(v, a as int, p.arena));
                    }
                    true
                } else {
                    false
                }
            },
            None => false,
        }
    }

    /// Whether every move's source is its block's live page (or lies outside this ledger for an
    /// external cross-ledger publish) and its destination in an arena is held for it ([`spec_flights_wf`]).
    fn flights_held(&self) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            ok ==> spec_flights_wf(self.view()),
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                spec_arenas_wf(self.view()),
                0 <= j <= self.flights@.len(),
                forall|x: int| 0 <= x < j ==> {
                    &&& (!self.view().flights[x].external ==> holds(self.view(), (#[trigger] self.view().flights[x]).from, Hold::Live(self.view().flights[x].block)))
                    &&& (self.view().flights[x].external ==> external_arena(self.view(), self.view().flights[x].from.arena))
                    &&& match self.view().flights[x].to {
                        Location::Page(q) => holds(self.view(), q, Hold::Moving { move_id: self.view().flights[x].id }),
                        Location::Tier(_) => !self.view().flights[x].external,
                    }
                },
            decreases self.flights@.len() - j,
        {
            let flight = &self.flights[j];
            if flight.external {
                if position(&self.arenas, flight.from.arena).is_some() {
                    return false;
                }
                proof {
                    let v = self.view();
                    assert forall|a: int| 0 <= a < v.arenas.len() implies (#[trigger] v.arenas[a]).index != flight.from.arena by {
                        assert(self.arenas@[a].view() == v.arenas[a]);
                    };
                }
            } else if !self.holds_at(flight.from, Hold::Live(flight.block)) {
                return false;
            }
            match flight.to {
                Location::Page(q) => {
                    if !self.holds_at(q, Hold::Moving { move_id: flight.id }) {
                        return false;
                    }
                },
                Location::Tier(_) => {
                    if flight.external {
                        return false;
                    }
                },
            }
            j = j + 1;
        }
        true
    }

    /// Whether a retirement numbered `id` exists.
    fn retirement_known(&self, id: u64) -> (yes: bool)
        ensures
            yes ==> exists|i: int| 0 <= i < self.view().retirements.len() && (#[trigger] self.view().retirements[i]).id == id,
    {
        let mut i: usize = 0;
        while i < self.retirements.len()
            invariant
                0 <= i <= self.retirements@.len(),
            decreases self.retirements@.len() - i,
        {
            if self.retirements[i].id == id {
                proof {
                    assert(self.view().retirements[i as int].id == id);
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Whether a move numbered `id` is in flight to `to`.
    fn flight_to(&self, id: u64, to: Location) -> (yes: bool)
        ensures
            yes ==> exists|j: int|
                0 <= j < self.view().flights.len() && (#[trigger] self.view().flights[j]).id == id && self.view().flights[j].to == to,
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                0 <= j <= self.flights@.len(),
            decreases self.flights@.len() - j,
        {
            if self.flights[j].id == id && location_eq(self.flights[j].to, to) {
                proof {
                    assert(self.view().flights[j as int].id == id);
                }
                return true;
            }
            j = j + 1;
        }
        false
    }

    /// Whether every retired range waits for a retirement that exists and every moving range is
    /// the destination of a move in flight ([`spec_holds_wf`]).
    fn holds_known(&self) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            ok ==> spec_holds_wf(self.view()),
    {
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                spec_arenas_wf(self.view()),
                forall|x: int, k: int|
                    #![trigger self.view().arenas[x].held[k]]
                    0 <= x < a && 0 <= k < self.view().arenas[x].held.len() ==> hold_known(self.view(), x, k),
            decreases self.arenas@.len() - a,
        {
            let index = self.arenas[a].index;
            proof {
                assert(self.view().arenas[a as int] == self.arenas@[a as int].view());
                assert(arena_wf(self.view().arenas[a as int].held, self.view().arenas[a as int].bytes));
            }
            let held = self.arenas[a].held.to_vec();
            let mut k: usize = 0;
            while k < held.len()
                invariant
                    0 <= a < self.arenas@.len(),
                    held@ == self.arenas@[a as int].held@,
                    index == self.arenas@[a as int].index,
                    self.view().arenas[a as int] == self.arenas@[a as int].view(),
                    0 <= k <= held@.len(),
                    forall|x: int, y: int|
                        #![trigger self.view().arenas[x].held[y]]
                        0 <= x < a && 0 <= y < self.view().arenas[x].held.len() ==> hold_known(self.view(), x, y),
                    forall|y: int| 0 <= y < k ==> #[trigger] hold_known(self.view(), a as int, y),
                decreases held@.len() - k,
            {
                let h = held[k];
                match h.hold {
                    Hold::Retired { retirement } => {
                        if !self.retirement_known(retirement) {
                            return false;
                        }
                    },
                    Hold::Moving { move_id } => {
                        let to = Location::Page(Page { arena: index, offset: h.offset, bytes: h.bytes });
                        if !self.flight_to(move_id, to) {
                            return false;
                        }
                    },
                    Hold::Live(_) => {},
                }
                proof {
                    assert(self.view().arenas[a as int].held[k as int] == h);
                }
                k = k + 1;
            }
            a = a + 1;
        }
        proof {
            let v = self.view();
            assert forall|x: int, k: int|
                #![trigger v.arenas[x].held[k]]
                0 <= x < v.arenas.len() && 0 <= k < v.arenas[x].held.len() implies hold_known(v, x, k) by {};
        }
        true
    }
}

} // verus!

impl Arenas {
    /// The ledger as an image states it ([`Arenas::restore`]); `None` while outputs wait to be
    /// taken, which an image does not keep. `tag` identifies the ledger on its owning queue pair
    /// (`0` = shared/default, `1` = epoch-private dual mutable).
    pub fn stated(&self, tag: u8) -> Option<LedgerSnapshot> {
        if !self.outputs.is_empty() {
            return None;
        }
        let mut names: Vec<(BlockId, QueueId)> = self
            .names
            .iter()
            .flat_map(|(block, queues)| queues.iter().map(move |queue| (*block, *queue)))
            .collect();
        names.sort_unstable();
        Some(LedgerSnapshot {
            owner: self.owner,
            tag,
            lessee: self.lessee,
            names,
            lessee_open: self.lessee_open,
            late: self.late.clone(),
            late_retired: self.late_retired.clone(),
            arenas: self
                .arenas
                .iter()
                .map(|arena| ArenaSnapshot {
                    index: arena.index,
                    medium: arena.medium,
                    bytes: arena.bytes,
                    held: arena.held.to_vec(),
                })
                .collect(),
            completed: self.completed.clone(),
            writers: self.writers.clone(),
            retirements: self
                .retirements
                .iter()
                .map(|retirement| Retirement {
                    id: retirement.id,
                    readers: retirement.readers.clone(),
                    mover: retirement.mover,
                })
                .collect(),
            flights: self
                .flights
                .iter()
                .map(|flight| Flight {
                    id: flight.id,
                    block: flight.block,
                    from: flight.from,
                    to: flight.to,
                    align: flight.align,
                    released: flight.released.clone(),
                    owner: flight.owner,
                    external: flight.external,
                })
                .collect(),
            question: match &self.question {
                Question::Idle => Question::Idle,
                Question::Allocate {
                    id,
                    demands,
                    second,
                } => Question::Allocate {
                    id: *id,
                    demands: demands.clone(),
                    second: *second,
                },
                Question::Migrate {
                    id,
                    unplaced,
                    retry,
                } => Question::Migrate {
                    id: *id,
                    unplaced: unplaced.clone(),
                    retry: retry.clone(),
                },
                Question::Waiting {
                    retry,
                    flights,
                    retirements,
                } => Question::Waiting {
                    retry: retry.clone(),
                    flights: flights.clone(),
                    retirements: retirements.clone(),
                },
                Question::Publish { id, demands } => Question::Publish {
                    id: *id,
                    demands: demands.clone(),
                },
            },
            pending: self.pending.iter().cloned().collect(),
            pending_publishes: self.pending_publishes.iter().cloned().collect(),
            fresh: self.fresh,
            next_id: self.next_id,
            refusals: self.refusals,
        })
    }

    /// The question the ledger has open and the moves it has in flight, as the outputs it gave
    /// for them: what a backend that resumes the ledger from an image holds in place of the
    /// tokens its predecessor held, whose queue-pair completions were written before the image
    /// was made. The ledger takes one answer per question and one end per move and refuses
    /// every other, so a token made again for the same question changes nothing a second time.
    ///
    /// A move's `after` is the stamps of the batches stated to write the owner's pages now,
    /// which include those of when it was accepted: a copy started after them is started after
    /// its writers.
    pub fn outstanding(&self) -> Vec<Output> {
        let mut outstanding = Vec::new();
        match &self.question {
            Question::Allocate { id, demands, .. } | Question::Publish { id, demands } => {
                outstanding.push(Output::Allocate(Allocate {
                    id: *id,
                    owner: self.lessee,
                    demands: demands.clone(),
                    held: None,
                }))
            }
            Question::Migrate { id, unplaced, .. } => outstanding.push(Output::Migrate(Migrate {
                id: *id,
                owner: self.lessee,
                unplaced: unplaced.clone(),
            })),
            Question::Idle | Question::Waiting { .. } => {}
        }
        // A move goes back to the workers of the lessee that named it, which may have passed the
        // lease since: they carry it out and report its end.
        outstanding.extend(self.flights.iter().map(|flight| {
            Output::Move(Move {
                id: flight.id,
                owner: flight.owner,
                block: flight.block,
                page: flight.from,
                to: flight.to,
                after: self.writers.clone(),
            })
        }));
        outstanding
    }
}

// What an output states, and the responses made by consuming it. None of these constructs an
// effect, or a response other than the one its output answers.

impl Demand {
    /// The demand as the queue pair's allocator is asked it (`storage::Demand`): without the
    /// block, which is the ledger's.
    pub fn stated(&self) -> crate::storage::Demand {
        crate::storage::Demand {
            owner: self.owner,
            context: self.context,
            position: self.position,
            arena: self.arena,
            bytes: self.bytes,
            align: self.align,
            optional: self.optional,
            copy_of: self.copy_of,
        }
    }
}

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
    pub fn demands(&self) -> &[Demand] {
        &self.demands
    }

    /// Every place the owner's arenas hold, for an allocator instance that has answered no
    /// question yet; `None` otherwise.
    pub fn held(&self) -> Option<&[Page]> {
        self.held.as_deref()
    }

    /// The allocator's offsets for the demands, in their order (`None` where it found no room or
    /// leaves an optional page out), as an input of the ledger.
    pub fn answer(self, offsets: Vec<Option<u64>>) -> Input {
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
    pub fn unplaced(&self) -> &[Demand] {
        &self.unplaced
    }

    /// The pages the allocator moves, each to its new place, in the order the base moves them,
    /// as an input of the ledger.
    pub fn answer(self, moves: Vec<(Page, Location)>) -> Input {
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

    /// The block whose page moves.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// The page's place now.
    pub fn page(&self) -> Page {
        self.page
    }

    /// Where the page goes.
    pub fn to(&self) -> Location {
        self.to
    }

    /// The stamps of every batch stated to write the owner's pages when the move was accepted:
    /// the copy starts after them.
    pub fn after(&self) -> &[Stamp] {
        &self.after
    }

    /// The copy and the repointing of the block's tables ended (`ok` when both succeeded);
    /// `after` holds the stamps of the last batches launched with the page's old place. An input
    /// of the ledger.
    pub fn finished(self, ok: bool, after: Vec<Stamp>) -> Input {
        Input::Finished(Finished {
            id: self.id,
            ok,
            after,
        })
    }
}

impl Repointed {
    /// The block whose page moved.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// The page's old place.
    pub fn from(&self) -> Page {
        self.from
    }

    /// The page's new place.
    pub fn to(&self) -> Location {
        self.to
    }

    /// Reader stamps passed to `Finished` when this move completed (used to retire an external
    /// source page in its owning ledger after a cross-ledger publish).
    pub fn after(&self) -> &[Stamp] {
        &self.after
    }
}

impl ExternalEnded {
    /// The block whose external cross-ledger publish move ended.
    pub fn block(&self) -> BlockId {
        self.block
    }

    /// The source page in the external ledger.
    pub fn from(&self) -> Page {
        self.from
    }

    /// Whether the block was released while this external move was in flight.
    pub fn released(&self) -> bool {
        self.released
    }

    /// Reader stamps to wait for before reusing the external source page if `released()` is true.
    pub fn after(&self) -> &[Stamp] {
        &self.after
    }
}

impl Deallocate {
    /// The queue pair whose allocator learns it.
    pub fn owner(&self) -> QueueId {
        self.owner
    }

    /// The foreign previous mover to notify so its tables retire carried-move entries, if any.
    pub fn mover(&self) -> Option<QueueId> {
        self.mover
    }

    /// The places free again.
    pub fn pages(&self) -> &[Page] {
        &self.pages
    }
}

impl Fixed {
    /// The queue pair whose allocator learns the fixity: the lessee.
    pub fn owner(&self) -> QueueId {
        self.owner
    }

    /// The live places whose fixity changed.
    pub fn pages(&self) -> &[Page] {
        &self.pages
    }

    /// Whether the places are fixed from now on, or movable again.
    pub fn fixed(&self) -> bool {
        self.fixed
    }
}

impl Shortage {
    /// The queue pair whose schedule is asked what gives way.
    pub fn owner(&self) -> QueueId {
        self.owner
    }

    /// The required pages left without room.
    pub fn unplaced(&self) -> &[Demand] {
        &self.unplaced
    }
}

impl Unpublished {
    /// The publish relocation demands that found no room.
    pub fn demands(&self) -> &[Demand] {
        &self.demands
    }
}

impl Answered {
    /// The number of the question answered.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn offsets(&self) -> &[Option<u64>] {
        &self.offsets
    }
}

impl Migrated {
    /// The number of the question answered.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn moves(&self) -> &[(Page, Location)] {
        &self.moves
    }
}

impl Finished {
    /// The number of the move that ended.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn ok(&self) -> bool {
        self.ok
    }

    pub fn after(&self) -> &[Stamp] {
        &self.after
    }
}

#[cfg(test)]
mod tests;
