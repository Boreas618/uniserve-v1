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
//! let demand = (1, Demand {
//!     owner: OwnerId(1), context: 0, position: 64, arena: 0,
//!     bytes: 4096, align: 4096, optional: false, copy_of: None,
//! });
//! arenas.take(Input::Step { stamp: (1, GroupId(0), 1), queue: (1, 0), demands: vec![demand] });
//! let Some(Output::Allocate(question)) = arenas.next() else { return };
//! let first = question.answer_ledger(vec![Some(0)]);
//! let second = question.answer_ledger(vec![Some(4096)]);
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
//! let demand = (1, Demand {
//!     owner: OwnerId(1), context: 0, position: 64, arena: 0,
//!     bytes: 4096, align: 4096, optional: false, copy_of: None,
//! });
//! arenas.take(Input::Step { stamp: (1, GroupId(0), 1), queue: (1, 0), demands: vec![demand] });
//! let Some(Output::Allocate(question)) = arenas.next() else { return };
//! arenas.take(question.answer_ledger(vec![Some(0)]));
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
//!                     .map(|(_, demand)| {
//!                         let offset = self.next.div_ceil(demand.align) * demand.align;
//!                         self.next = offset + demand.bytes;
//!                         Some(offset)
//!                     })
//!                     .collect();
//!                 self.events.push_back(question.answer_ledger(offsets));
//!             }
//!             Output::Migrate(question) => self.events.push_back(question.answer_ledger(Vec::new())),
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
//! let page = |block, bytes| (block, Demand {
//!     owner: OwnerId(1), context: 0, position: 64, arena: 0,
//!     bytes, align: 4096, optional: false, copy_of: None,
//! });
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
use crate::storage::Medium;
#[cfg(test)]
use crate::storage::{GroupId, OwnerId};

#[cfg(verus_keep_ghost)]
pub(super) use super::seq_extends;
use super::{BlockId, ClientId, LedgerId, QueueId};

mod alloc;
pub(crate) mod extents;
mod invariants;
mod migrate;
mod publish;
mod retire;
mod snapshot;
mod types;

pub(crate) use extents::Extents;
#[cfg(verus_keep_ghost)]
pub use invariants::*;
#[cfg(not(verus_keep_ghost))]
use invariants::*;
pub(crate) use snapshot::LedgerSnapshot;
#[cfg(verus_keep_ghost)]
pub(crate) use snapshot::{LedgerState, ledger_state};
pub use types::{
    Allocate, Answered, ArenaState, ArenaView, ArenasView, Deallocate, Demand, ExternalEnded,
    Finished, Fixed, Flight, Held, Hold, Input, Location, Migrate, Migrated, Move, Output, Page,
    PagePin, Place, Question, Refused, Repointed, Retirement, Shortage, Stamp, Unpublished,
};

verus! {

// ---------------------------------------------------------------------------------------------
// The ledger of one owner's arenas, and its abstraction
// ---------------------------------------------------------------------------------------------

/// The arenas one owner's allocator answers for: what every byte of them holds, the question
/// the allocator is answering, the moves in flight, and the outputs not yet taken.
#[derive(Debug)]
pub struct Arenas {
    /// The queue pair whose admission made the ledger: its name in the composing pool, which
    /// every page set placed in its arenas records, whoever holds its lease since.
    pub(super) owner: QueueId,
    /// Disambiguates multiple ledgers created by the same queue pair (`0` = shared/default,
    /// `1` = epoch-private dual mutable); combined with `owner` to form the ledger's identity
    /// stamped onto every outgoing `Allocate`, `Migrate`, and `Move`.
    pub(super) tag: u8,
    /// The queue pair that holds the lease of the arenas: its allocator is asked every question,
    /// learns every free place and names every move, and only its steps place pages
    /// ([`Input::Lease`]).
    pub(super) lessee: QueueId,
    /// Per block, the queue pairs whose tables (or a copy of them) name its pages. Only the
    /// lessee's workers repoint tables at a move's end, so a block another queue pair names is
    /// fixed ([`fixed`]): the ledger moves none of its pages. A queue pair names a block from the
    /// lease it passes on, its pin or its step that does not hold the lease, until its session
    /// closes ([`Input::Close`]).
    pub(super) names: DenseMap<BlockId, Vec<QueueId>>,
    /// Pages individually pinned against compaction while an active cross-ledger publish copy is
    /// queued or in flight (`#1433` A1). Keyed by exact `(arena, offset, bytes)` so pinning one
    /// block never pins sibling blocks sharing its `Grow` page set. Reconstructed on
    /// `BufferPool::from_snapshot` from `ro_ledger` external publishes (`FORMATS` stays 17).
    /// Pages individually pinned against compaction while an active cross-ledger publish copy or
    /// copy writer targets them. O(1) lookup by `(arena, offset, bytes)`.
    pub(super) page_pins: DenseMap<(u32, u64, u64), PagePin>,
    /// Derived O(1) index of all active flight source pages (`all_flight_pages[fl.from] == fl.id`).
    pub(super) all_flight_pages: DenseMap<(u32, u64, u64), u64>,
    /// Derived O(1) index of active external-publish flight source pages.
    pub(super) external_flight_pages: DenseMap<(u32, u64, u64), u8>,
    /// Derived O(1) refcount of non-cancelled `copy_of = Page(src)` demands across
    /// `Question::Publish` and `pending_publishes` (`#1433` A2).
    pub(super) publish_demand_counts: DenseMap<(u32, u64, u64), u64>,
    /// Whether the lessee's session is open: a lease passed on while it is names every live
    /// block for it; once it closed, its tables are gone and a lease names nothing for it.
    pub(super) lessee_open: bool,
    /// O(1) set of blocks whose fixity was stated ([`Output::Fixed`]) while the open `migrate`
    /// question was asked: the allocator answered without knowing it, so a move of such a block is
    /// dropped without a refusal ([`Arenas::refusals`]). Empty while no `migrate` question is
    /// open. It decides only what is counted, so the abstraction leaves it out.
    pub(super) late: DenseMap<BlockId, ()>,
    /// O(1) set of pages retired or pinned while the open `migrate` question was asked: the
    /// allocator answered without knowing they left `Hold::Live`, so a move from one of them is
    /// dropped without a refusal ([`Arenas::refusals`]). Empty while no `migrate` question is open.
    pub(super) late_retired: DenseMap<(u32, u64, u64), ()>,
    pub(super) arenas: Vec<ArenaState>,
    /// Per group, the last batch its workers ended; a group not listed has ended none.
    pub(super) completed: Vec<Stamp>,
    /// Per group, the last batch stated to write the owner's pages.
    pub(super) writers: Vec<Stamp>,
    pub(super) retirements: Vec<Retirement>,
    /// Active moves in flight indexed by unique move identifier `fl.id` for O(1) lookup and
    /// swap-remove on completion.
    pub(super) flights: DenseMap<u64, Flight>,
    pub(super) question: Question,
    /// Demands that wait, in order, for the open question to close.
    pub(super) pending: FifoQueue<Vec<(BlockId, Demand)>>,
    /// Publish relocation demands that wait behind active step demands for the open question to
    /// close.
    pub(super) pending_publishes: FifoQueue<Vec<(BlockId, Demand)>>,
    /// Whether a step-end `Advance` arrived while another non-`Migrate` question (such as
    /// `Question::Publish`) occupied the question slot, so the next question closure opens a
    /// step-end `Migrate` ahead of queued `pending_publishes`. The ledger's image carries it, so
    /// a pool restored from an image asks the questions the imaged pool would have asked.
    pub(super) pending_migrate: bool,
    /// Whether the next question goes to an allocator instance that has answered none.
    pub(super) fresh: bool,
    /// The number of the next question, move or retirement.
    pub(super) next_id: u64,
    pub(super) refusals: u64,
    pub(super) outputs: FifoQueue<Output>,
}


impl Arenas {
    pub open(in crate::buffer_pool::arena) spec fn view(&self) -> ArenasView {
        ArenasView {
            owner: self.owner,
            tag: self.tag,
            lessee: self.lessee,
            names: self.names.map_view(),
            page_pins: self.page_pins.map_view(),
            lessee_open: self.lessee_open,
            arenas: Seq::new(self.arenas@.len(), |a: int| self.arenas@[a].view()),
            completed: self.completed@,
            writers: self.writers@,
            retirements: self.retirements@,
            flights: self.flights.vals_spec(),
            question: self.question,
            pending: self.pending.view(),
            pending_publishes: self.pending_publishes.view(),
            fresh: self.fresh,
            next_id: self.next_id,
            refusals: self.refusals,
            outputs: self.outputs.view(),
        }
    }

    /// The ledger's identity `(owner, tag)` in the composing pool, invariant across all steps.
    pub open(in crate::buffer_pool) spec fn spec_ledger(&self) -> LedgerId {
        (self.owner, self.tag)
    }

    /// Well-formedness of derived O(1) pin, late-tracking, flight, and publish-demand indices.
    pub open(in crate::buffer_pool::arena) spec fn indices_wf(&self) -> bool {
        &&& self.page_pins.wf()
        &&& page_pins_wf(self.page_pins.map_view())
        &&& self.late.wf()
        &&& self.late_retired.wf()
        &&& self.flights.wf()
        &&& spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec())
        &&& self.all_flight_pages.wf()
        &&& self.external_flight_pages.wf()
        &&& self.publish_demand_counts.wf()
        &&& spec_flight_index_wf(
            self.flights.vals_spec(),
            self.all_flight_pages.map_view(),
            self.external_flight_pages.map_view(),
        )
        &&& spec_publish_index_wf(
            self.question,
            self.pending_publishes.view(),
            self.publish_demand_counts.map_view(),
        )
    }

    /// The invariant of the ledger: [`spec_inv`] of its abstraction, well-formed queues, and
    /// consistent derived O(1) page indices.
    pub open(in crate::buffer_pool::arena) spec fn wf(&self) -> bool {
        &&& spec_inv(self.view())
        &&& self.outputs.wf()
        &&& self.pending.wf()
        &&& self.pending_publishes.wf()
        &&& self.names.wf()
        &&& self.indices_wf()
    }

    /// The ledger of `owner`'s arenas, each `(index, medium, bytes)`, all free: `None` when two
    /// share a number or one is not a device's or a host's.
    pub fn new(owner: QueueId, arenas: &Vec<(u32, Medium, u64)>) -> (res: Option<Arenas>)
        ensures
            match res {
                Some(m) => m.wf() && m.spec_ledger() == (owner, 0u8) && m.view().owner == owner && m.view().tag == 0u8
                    && m.view().lessee == owner && m.view().arenas.len()
                    == arenas@.len() && forall|idx: u32, h: Held| !m.unheld_contains_spec(idx, h),
                None => true,
            },
    {
        Self::new_with_tag(owner, 0, arenas, 0)
    }

    /// Like [`Self::new`], carrying disambiguating ledger `tag` (`0` = shared/default, `1` =
    /// epoch-private dual mutable) and starting its question/move/retirement numbering at
    /// `first_id` so two ledgers leased by the same queue pair emit disjoint wire identifiers.
    pub(crate) fn new_with_tag(
        owner: QueueId,
        tag: u8,
        arenas: &Vec<(u32, Medium, u64)>,
        first_id: u64,
    ) -> (res: Option<Arenas>)
        ensures
            match res {
                Some(m) => m.wf() && m.spec_ledger() == (owner, tag) && m.view().owner == owner && m.view().tag == tag
                    && m.view().lessee == owner && m.view().arenas.len()
                    == arenas@.len() && forall|idx: u32, h: Held| !m.unheld_contains_spec(idx, h),
                None => true,
            },
            arenas@.len() == 0 ==> res.is_some(),
    {
        let mut out: Vec<ArenaState> = Vec::new();
        let mut i: usize = 0;
        while i < arenas.len()
            invariant
                0 <= i <= arenas@.len(),
                out@.len() == i,
                forall|a: int| 0 <= a < out@.len() ==> (#[trigger] out@[a]).held@.len() == 0,
                forall|a: int, h: Held| 0 <= a < out@.len() ==> !(#[trigger] out@[a].held.unheld_contains_spec(h)),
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
            out.push(ArenaState { index, medium, bytes, held: Extents::new() });
            i = i + 1;
        }
        let m = Arenas {
            owner,
            tag,
            lessee: owner,
            names: DenseMap::new(),
            page_pins: DenseMap::new(),
            all_flight_pages: DenseMap::new(),
            external_flight_pages: DenseMap::new(),
            publish_demand_counts: DenseMap::new(),
            lessee_open: true,
            late: DenseMap::new(),
            late_retired: DenseMap::new(),
            arenas: out,
            completed: Vec::new(),
            writers: Vec::new(),
            retirements: Vec::new(),
            flights: DenseMap::new(),
            question: Question::Idle,
            pending: FifoQueue::new(),
            pending_publishes: FifoQueue::new(),
            pending_migrate: false,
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
            } by {
                assert(v.arenas[a] == m.arenas@[a].view());
            };
            reveal(page_pins_wf);
            reveal(spec_flights_map_wf);
            reveal(spec_flight_index_wf);
            reveal(spec_publish_index_wf);
        }
        Some(m)
    }

    /// A ledger of no arena: what stands in a ledger's place in the pool's table while the ledger
    /// is taken out to be changed and put back at the same place (`DenseMap::swap_val`). It holds
    /// no heap memory.
    pub(crate) fn vacant() -> Arenas {
        let no_arenas: Vec<(u32, Medium, u64)> = Vec::new();
        match Self::new_with_tag((0, 0), 0, &no_arenas, 0) {
            Some(ledger) => ledger,
            None => vstd::pervasive::unreached(),
        }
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
    pub(crate) fn holds_arena(&self, index: u32) -> (yes: bool)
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

    /// Whether arena `index` in this ledger currently marks range `h` as unheld-cached.
    pub closed spec fn unheld_contains_spec(&self, index: u32, h: Held) -> bool {
        exists|a: int| 0 <= a < self.arenas@.len()
            && self.arenas@[a].index == index
            && (#[trigger] self.arenas@[a].held.unheld_contains_spec(h))
    }

    /// A ledger that marks range `h` as unheld-cached in arena `index` necessarily holds `index`.
    pub(crate) proof fn lemma_unheld_requires_holds_arena(&self, index: u32, h: Held)
        requires
            self.wf(),
            self.unheld_contains_spec(index, h),
        ensures
            self.holds_arena_spec(index),
    {
        let a = choose|a: int| 0 <= a < self.arenas@.len()
            && self.arenas@[a].index == index
            && self.arenas@[a].held.unheld_contains_spec(h);
        assert(at_arena(self.view(), a, index));
    }

    /// Sets or clears the per-range unheld-cached flag for the range starting at `(arena, offset)`
    /// without changing `self.view()`.
    pub(crate) fn set_page_unheld(&mut self, arena: u32, offset: u64, flag: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() == old(self).view(),
            final(self).spec_ledger() == old(self).spec_ledger(),
            forall|idx: u32, h: Held| final(self).unheld_contains_spec(idx, h) ==> {
                if idx == arena && h.offset == offset {
                    flag && extents::is_live(h.hold)
                } else {
                    old(self).unheld_contains_spec(idx, h)
                }
            },
            !flag ==> forall|idx: u32, h: Held| final(self).unheld_contains_spec(idx, h)
                ==> old(self).unheld_contains_spec(idx, h) && !(idx == arena && h.offset == offset),
    {
        let ghost pre = self.view();
        if let Some(p) = position(&self.arenas, arena) {
            proof {
                assert(self.arenas@[p as int].view() == pre.arenas[p as int]);
                assert(arena_wf(pre.arenas[p as int].held, pre.arenas[p as int].bytes));
            }
            self.arenas[p].held.set_unheld(offset, flag);
            proof {
                let post = self.view();
                assert(post.arenas =~= pre.arenas);
                assert(post == pre);
                lemma_inv_kept(pre, post);
                assert forall|idx: u32, h: Held| self.unheld_contains_spec(idx, h) implies {
                    if idx == arena && h.offset == offset {
                        flag && extents::is_live(h.hold)
                    } else {
                        old(self).unheld_contains_spec(idx, h)
                    }
                } by {
                    let a = choose|a: int| 0 <= a < self.arenas@.len()
                        && self.arenas@[a].index == idx
                        && self.arenas@[a].held.unheld_contains_spec(h);
                    if a == p as int {
                        assert(idx == arena);
                    } else {
                        assert(old(self).arenas@[a] == self.arenas@[a]);
                        if idx == arena {
                            lemma_arena_unique(pre, a, p as int, arena);
                        }
                    }
                };
            }
        } else {
            proof {
                assert forall|idx: u32, h: Held| self.unheld_contains_spec(idx, h) implies idx != arena by {
                    let a = choose|a: int| 0 <= a < self.arenas@.len()
                        && self.arenas@[a].index == idx
                        && self.arenas@[a].held.unheld_contains_spec(h);
                    assert(self.arenas@[a].index != arena);
                };
            }
        }
    }

    /// Borrowed [`Extents`] tree of arena `index`, if this ledger holds it, allowing callers to
    /// scan leaves in place or query a tail slice without copying the full arena.
    pub(crate) fn arena_extents(&self, index: u32) -> (res: Option<&Extents>)
        requires
            self.wf(),
        ensures
            match res {
                Some(ext) => {
                    &&& self.holds_arena_spec(index)
                    &&& ext@ == self.arena_held_spec(index)
                    &&& ordered(ext@)
                    &&& forall|i: int| 0 <= i < ext@.len() ==> held_end(#[trigger] ext@[i]) <= u64::MAX as int
                    &&& forall|h: Held| ext.unheld_contains_spec(h) ==> self.unheld_contains_spec(index, h)
                },
                None => !self.holds_arena_spec(index),
            },
    {
        match position(&self.arenas, index) {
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
                    assert(self.arenas@[idx as int].index == index);
                }
                Some(&self.arenas[idx].held)
            },
            None => {
                proof {
                    assert forall|a: int| 0 <= a < self.view().arenas.len() implies self.view().arenas[a].index != index by {
                        assert(self.arenas@[a].view() == self.view().arenas[a]);
                    };
                    assert(!self.holds_arena_spec(index));
                }
                None
            },
        }
    }

    /// Whether no arena holds a range and no move is in flight: every byte of the arenas is
    /// free.
    pub(crate) fn holds_nothing(&self) -> (yes: bool) {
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
    pub(crate) fn arena_bytes(&self, index: u32) -> (bytes: Option<u64>) {
        match position(&self.arenas, index) {
            Some(p) => Some(self.arenas[p].bytes),
            None => None,
        }
    }

    /// The byte after the last range the arena numbered `index` holds: it shrinks to no fewer
    /// bytes. `None` when no arena is numbered `index`.
    pub(crate) fn arena_reach(&self, index: u32) -> (end: Option<u64>)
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
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn live_at(&self, page: Page, block: BlockId) -> (yes: bool)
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
    pub(crate) fn drain(&mut self) -> (outputs: Vec<Output>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_ledger() == old(self).spec_ledger(),
            final(self).view().flights == old(self).view().flights,
            unheld_monotone(*old(self), *final(self)),
    {
        let mut outputs: Vec<Output> = Vec::new();
        while self.outputs.len() > 0
            invariant
                self.wf(),
                self.spec_ledger() == old(self).spec_ledger(),
                self.arenas@ == old(self).arenas@,
                self.flights == old(self).flights,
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
    pub(crate) fn owner(&self) -> (owner: QueueId)
        ensures
            owner == self.view().owner,
    {
        self.owner
    }

    /// The queue pair that holds the lease: its allocator answers for these arenas.
    pub(crate) fn lessee(&self) -> (lessee: QueueId)
        ensures
            lessee == self.view().lessee,
    {
        self.lessee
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
    #[cfg(test)]
    pub(crate) fn flights(&self) -> (flights: &[Flight])
        ensures
            flights@ == self.view().flights,
    {
        self.flights.vals()
    }

    /// The question the owner's allocator is answering.
    #[cfg(test)]
    pub(crate) fn question(&self) -> (question: &Question)
        ensures
            *question == self.view().question,
    {
        &self.question
    }

    /// Counts `count` refusals and queues their notice.
    pub(super) fn refuse(&mut self, count: u64)
        requires
            old(self).outputs.wf(),
            count > 0,
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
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
    pub(super) fn snapshot(&self) -> Vec<Page> {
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
    pub(in crate::buffer_pool::arena) fn ask(&mut self, demands: Vec<(BlockId, Demand)>, second: bool)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).publish_demand_counts.wf(),
            !is_publish_question(old(self).question),
            spec_publish_index_wf(
                old(self).question,
                old(self).pending_publishes.view(),
                old(self).publish_demand_counts.map_view(),
            ),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts.wf(),
            spec_publish_index_wf(
                final(self).question,
                final(self).pending_publishes.view(),
                final(self).publish_demand_counts.map_view(),
            ),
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
        let ghost pre_q = self.question;
        self.question = Question::Allocate { id, demands: copy_demands(&demands), second };
        self.next_id = id + 1;
        self.fresh = false;
        self.outputs.push_back(Output::Allocate(Allocate {
            id,
            owner: self.lessee,
            ledger: (self.owner, self.tag),
            arena: None,
            demands,
            held,
        }));
        proof {
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(self.question, k) == spec_question_page_count(pre_q, k) by {};
        }
    }

    /// Asks publish relocation `allocate(demands)` under the next number, clearing queued
    /// publishes without destructive shortages if numbers ran out.
    pub(in crate::buffer_pool::arena) fn ask_publish(&mut self, demands: Vec<(BlockId, Demand)>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).publish_demand_counts.wf(),
            spec_publish_index_wf(
                Question::Publish { id: old(self).next_id, demands },
                old(self).pending_publishes.view(),
                old(self).publish_demand_counts.map_view(),
            ),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts.wf(),
            spec_publish_index_wf(
                final(self).question,
                final(self).pending_publishes.view(),
                final(self).publish_demand_counts.map_view(),
            ),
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
                    self.arenas@ == old(self).arenas@,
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
                    self.arenas@ == old(self).arenas@,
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
            self.publish_demand_counts = DenseMap::new();
            self.pending_migrate = false;
            proof {
                assert(self.view().pending =~= Seq::empty());
                assert(self.view().pending_publishes =~= Seq::empty());
                reveal(spec_publish_index_wf);
            }
            return;
        }
        let id = self.next_id;
        let held = if self.fresh { Some(self.snapshot()) } else { None };
        let copied = copy_demands(&demands);
        self.question = Question::Publish { id, demands: copied };
        self.next_id = id + 1;
        self.fresh = false;
        self.outputs.push_back(Output::Allocate(Allocate {
            id,
            owner: self.lessee,
            ledger: (self.owner, self.tag),
            arena: None,
            demands,
            held,
        }));
        proof {
            reveal(spec_publish_index_wf);
            assert(copied@ =~= demands@);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(self.question, k)
                    == spec_question_page_count(Question::Publish { id, demands }, k) by {};
        }
    }


    /// Reports `demands` and every waiting demand short, and closes the question: numbers ran out.
    pub(in crate::buffer_pool::arena) fn shorten(&mut self, demands: Vec<(BlockId, Demand)>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts.wf(),
            spec_publish_index_wf(
                final(self).question,
                final(self).pending_publishes.view(),
                final(self).publish_demand_counts.map_view(),
            ),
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
                self.arenas@ == old(self).arenas@,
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
                self.arenas@ == old(self).arenas@,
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
        self.publish_demand_counts = DenseMap::new();
        self.pending_migrate = false;
        proof {
            assert(self.view().pending =~= Seq::empty());
            assert(self.view().pending_publishes =~= Seq::empty());
            reveal(spec_publish_index_wf);
        }
    }
}

impl Arenas {
    /// The page set (the arena's block) whose page the move numbered `id` copies, while that move
    /// is in flight: `None` once it ended or for a number the ledger never gave.
    #[verifier::opaque]
    pub open(in crate::buffer_pool::arena) spec fn spec_flight_set(&self, id: u64) -> Option<BlockId> {
        if self.flights.dom_spec().contains(id) {
            Some(self.flights.map_view()[id].block)
        } else {
            None
        }
    }

    /// The page set (the arena's block) whose page the move numbered `id` copies, while that move
    /// is in flight: `None` once it ended or for a number the ledger never gave.
    pub(crate) fn flight_set(&self, id: u64) -> (set: Option<BlockId>)
        requires
            self.wf(),
        ensures
            set == self.spec_flight_set(id),
    {
        proof {
            reveal(Arenas::spec_flight_set);
        }
        match self.flights.get(&id) {
            Some(flight) => Some(flight.block),
            None => None,
        }
    }

    /// Two well-formed ledgers with identical `view().flights` report the exact same
    /// [`Self::spec_flight_set`] for every move number `id`.
    pub(crate) proof fn lemma_same_flights_same_flight_set(a: Arenas, b: Arenas, id: u64)
        requires
            a.wf(),
            b.wf(),
            a.view().flights == b.view().flights,
        ensures
            a.spec_flight_set(id) == b.spec_flight_set(id),
    {
        reveal(Arenas::spec_flight_set);
        reveal(spec_flights_map_wf);
        a.flights.lemma_wf_lens();
        b.flights.lemma_wf_lens();
        assert(spec_flights_map_wf(a.flights.keys_spec(), a.flights.vals_spec()));
        assert(spec_flights_map_wf(b.flights.keys_spec(), b.flights.vals_spec()));
        if a.flights.dom_spec().contains(id) {
            let i = choose|i: int|
                0 <= i < a.flights.keys_spec().len() && a.flights.keys_spec()[i] == id;
            a.flights.lemma_map_view_at(i);
            assert(a.flights.keys_spec()[i] == a.flights.vals_spec()[i].id);
            assert(b.flights.vals_spec()[i] == a.flights.vals_spec()[i]);
            assert(b.flights.keys_spec()[i] == b.flights.vals_spec()[i].id);
            b.flights.lemma_map_view_at(i);
            assert(b.flights.dom_spec().contains(id));
        } else if b.flights.dom_spec().contains(id) {
            let i = choose|i: int|
                0 <= i < b.flights.keys_spec().len() && b.flights.keys_spec()[i] == id;
            b.flights.lemma_map_view_at(i);
            assert(b.flights.keys_spec()[i] == b.flights.vals_spec()[i].id);
            assert(a.flights.vals_spec()[i] == b.flights.vals_spec()[i]);
            assert(a.flights.keys_spec()[i] == a.flights.vals_spec()[i].id);
            a.flights.lemma_map_view_at(i);
            assert(a.flights.dom_spec().contains(id));
        }
    }

    /// Every `Arenas::take` step other than `Input::Finished` preserves [`Self::spec_flight_set`]
    /// for every flight already in flight before the step (`spec_flights`).
    pub(crate) proof fn lemma_take_keeps_flight_set(
        pre: Arenas,
        post: Arenas,
        input: Input,
        id: u64,
    )
        requires
            pre.wf(),
            post.wf(),
            spec_take(pre.view(), post.view(), input),
            !matches!(input, Input::Finished(_)),
            pre.spec_flight_set(id).is_some(),
        ensures
            post.spec_flight_set(id) == pre.spec_flight_set(id),
    {
        reveal(Arenas::spec_flight_set);
        reveal(spec_flights_map_wf);
        pre.flights.lemma_wf_lens();
        post.flights.lemma_wf_lens();
        assert(spec_flights_map_wf(pre.flights.keys_spec(), pre.flights.vals_spec()));
        assert(spec_flights_map_wf(post.flights.keys_spec(), post.flights.vals_spec()));
        let i = choose|i: int|
            0 <= i < pre.flights.keys_spec().len() && pre.flights.keys_spec()[i] == id;
        pre.flights.lemma_map_view_at(i);
        let fl = pre.flights.vals_spec()[i];
        assert(pre.flights.keys_spec()[i] == fl.id);
        assert(fl.id == id);
        match input {
            Input::Migrated(_) | Input::Repoint { .. } => {
                assert(post.view().flights.contains(fl));
                let j = choose|j: int|
                    0 <= j < post.flights.vals_spec().len() && post.flights.vals_spec()[j] == fl;
                assert(post.flights.keys_spec()[j] == post.flights.vals_spec()[j].id);
                post.flights.lemma_map_view_at(j);
            }
            Input::Answered(_) => {
                if is_publish_question(pre.view().question) {
                    assert(post.view().flights.contains(fl));
                    let j = choose|j: int|
                        0 <= j < post.flights.vals_spec().len() && post.flights.vals_spec()[j] == fl;
                    assert(post.flights.keys_spec()[j] == post.flights.vals_spec()[j].id);
                    post.flights.lemma_map_view_at(j);
                } else {
                    Self::lemma_same_flights_same_flight_set(pre, post, id);
                }
            }
            Input::Release { .. } => {
                let fl2 = post.flights.vals_spec()[i];
                assert(fl2.id == fl.id && fl2.block == fl.block);
                assert(post.flights.keys_spec()[i] == fl2.id);
                post.flights.lemma_map_view_at(i);
            }
            Input::Finished(_) => {}
            _ => {
                Self::lemma_same_flights_same_flight_set(pre, post, id);
            }
        }
    }

    /// Whether block `b` is fixed: a queue pair other than the lessee names it ([`fixed`]).
    pub(super) fn is_fixed(&self, b: BlockId) -> (yes: bool)
        requires
            self.names.wf(),
        ensures
            yes == fixed(self.view(), b),
    {
        fixed_in(&self.names, self.lessee, b)
    }

    /// Whether page `p` is individually pinned against compaction for an active cross-ledger
    /// publish copy (`page_pinned`).
    pub(super) fn is_page_pinned(&self, p: Page) -> (yes: bool)
        requires
            self.page_pins.wf(),
        ensures
            yes == page_pinned(self.view(), p),
    {
        self.page_pins.find(&page_key(p)).is_some()
    }

    /// Crate-visible O(1) check whether page `p` carries a cross-ledger publish pin (`page_pinned`).
    pub(crate) fn has_page_pin(&self, p: Page) -> (yes: bool)
        requires
            self.wf(),
        ensures
            yes == page_pinned(self.view(), p),
    {
        self.is_page_pinned(p)
    }

    /// Whether a step-end `Migrate` is deferred behind an active non-`Migrate` question.
    pub(crate) fn has_pending_migrate(&self) -> bool {
        self.pending_migrate
    }

    /// Restores a single per-page publish pin on `page` during [`BufferPool::from_snapshot`]
    /// without emitting outputs or changing [`ledger_state`].
    pub(crate) fn restore_page_pin(&mut self, page: Page)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_ledger() == old(self).spec_ledger(),
            ledger_state(final(self).view()) == ledger_state(old(self).view()),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        if let Some(a) = position(&self.arenas, page.arena) {
            proof {
                assert(self.arenas@[a as int].view() == pre.arenas[a as int]);
                assert(arena_wf(pre.arenas[a as int].held, pre.arenas[a as int].bytes));
            }
            if let Some(e) = self.arenas[a].held.find(page.offset) {
                if e.bytes == page.bytes {
                    if let Hold::Live(_) = e.hold {
                        let key = page_key(page);
                        let writes = match self.page_pins.get(&key) {
                            Some(cur) => cur.writes,
                            None => 0u64,
                        };
                        let _ = self.page_pins.insert(key, PagePin { publish: true, writes });
                    }
                }
            }
        }
        proof {
            reveal(page_pins_wf);
            let post = self.view();
            assert(post.owner == pre.owner);
            assert(post.tag == pre.tag);
            assert(post.lessee == pre.lessee);
            assert(post.names == pre.names);
            assert(post.lessee_open == pre.lessee_open);
            assert(post.arenas == pre.arenas);
            assert(post.completed == pre.completed);
            assert(post.writers == pre.writers);
            assert(post.retirements == pre.retirements);
            assert(post.flights == pre.flights);
            assert(post.question == pre.question);
            assert(post.pending == pre.pending);
            assert(post.pending_publishes == pre.pending_publishes);
            assert(post.fresh == pre.fresh);
            assert(post.next_id == pre.next_id);
            assert(post.refusals == pre.refusals);
            assert(ledger_state(post) == ledger_state(pre));
        }
    }

    /// Restores a single copy-write pin on `page` during [`BufferPool::from_snapshot`] without
    /// emitting outputs or changing [`ledger_state`].
    pub(crate) fn restore_write_pin(&mut self, page: Page)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_ledger() == old(self).spec_ledger(),
            ledger_state(final(self).view()) == ledger_state(old(self).view()),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        if let Some(a) = position(&self.arenas, page.arena) {
            proof {
                assert(self.arenas@[a as int].view() == pre.arenas[a as int]);
                assert(arena_wf(pre.arenas[a as int].held, pre.arenas[a as int].bytes));
            }
            if let Some(e) = self.arenas[a].held.find(page.offset) {
                if e.bytes == page.bytes {
                    if let Hold::Live(_) = e.hold {
                        let key = page_key(page);
                        let (publish, writes) = match self.page_pins.get(&key) {
                            Some(cur) => (cur.publish, if cur.writes < u64::MAX { cur.writes + 1 } else { u64::MAX }),
                            None => (false, 1u64),
                        };
                        let _ = self.page_pins.insert(key, PagePin { publish, writes });
                    }
                }
            }
        }
        proof {
            reveal(page_pins_wf);
            let post = self.view();
            assert(post.owner == pre.owner);
            assert(post.tag == pre.tag);
            assert(post.lessee == pre.lessee);
            assert(post.names == pre.names);
            assert(post.lessee_open == pre.lessee_open);
            assert(post.arenas == pre.arenas);
            assert(post.completed == pre.completed);
            assert(post.writers == pre.writers);
            assert(post.retirements == pre.retirements);
            assert(post.flights == pre.flights);
            assert(post.question == pre.question);
            assert(post.pending == pre.pending);
            assert(post.pending_publishes == pre.pending_publishes);
            assert(post.fresh == pre.fresh);
            assert(post.next_id == pre.next_id);
            assert(post.refusals == pre.refusals);
            assert(ledger_state(post) == ledger_state(pre));
        }
    }

    /// Collects every source page of an active cross-ledger publish (external flight, open
    /// `Question::Publish`, or queued `pending_publishes` whose source arena lies outside this
    /// ledger). Used by [`BufferPool::from_snapshot`] to reconstruct per-page publish pins on
    /// sibling mutable ledgers without persisting redundant wire state.
    pub(crate) fn active_external_publish_pages(&self) -> Vec<Page>
        requires
            self.wf(),
    {
        let mut pages: Vec<Page> = Vec::new();
        let mut f: usize = 0;
        while f < self.flights.len()
            invariant
                self.flights.wf(),
                0 <= f <= self.flights.keys_spec().len(),
            decreases self.flights.keys_spec().len() - f,
        {
            let fl = self.flights.val_at(f);
            if fl.external {
                pages.push(fl.from);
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
                if let Some(Location::Page(src)) = demands[i].1.copy_of {
                    if position(&self.arenas, src.arena).is_none() {
                        pages.push(src);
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
                    if let Some(Location::Page(src)) = batch[i].1.copy_of {
                        if position(&self.arenas, src.arena).is_none() {
                            pages.push(src);
                        }
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        pages
    }

    /// Every live range of the arenas, as its block and its page.
    pub(super) fn live_pages(&self) -> (pages: Vec<(BlockId, Page)>)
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
    pub(super) fn pages_of(&self, blocks: &Vec<BlockId>) -> (pages: Vec<Page>)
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
    pub(super) fn non_live_pages(&self) -> (pages: Vec<Page>)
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
                    Hold::Retired { retirement: _retirement } => {
                        let page = page_of_exec(index, held[k]);
                        pages.push(page);
                        proof {
                            assert(v.arenas[a as int].held[k as int] == held@[k as int]);
                            assert(at_arena(v, a as int, page.arena));
                            assert(holds(v, page, Hold::Retired { retirement: _retirement }));
                            assert(stated_fixity(v, page, true));
                            assert forall|j: int| 0 <= j < pages@.len() implies stated_fixity(v, #[trigger] pages@[j], true) by {
                                if j < before.len() {
                                    assert(pages@[j] == before[j]);
                                }
                            };
                        }
                    },
                    Hold::Moving { move_id: _move_id } => {
                        let page = page_of_exec(index, held[k]);
                        pages.push(page);
                        proof {
                            assert(v.arenas[a as int].held[k as int] == held@[k as int]);
                            assert(at_arena(v, a as int, page.arena));
                            assert(holds(v, page, Hold::Moving { move_id: _move_id }));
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
    pub(super) fn append_fixed_pages(fixed_pages: &mut Vec<Page>, extra: &Vec<Page>, Ghost(v): Ghost<ArenasView>)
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

    /// The live pages of `live` split by fixity (names, moving source, or publish pin): the fixed,
    /// then the movable.
    fn fixity_of(&self, live: &Vec<(BlockId, Page)>) -> (split: (Vec<Page>, Vec<Page>))
        requires
            self.names.wf(),
            self.page_pins.wf(),
            self.flights.wf(),
            spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
            self.all_flight_pages.wf(),
            spec_flight_index_wf(
                self.flights.vals_spec(),
                self.all_flight_pages.map_view(),
                self.external_flight_pages.map_view(),
            ),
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
                self.page_pins.wf(),
                self.flights.wf(),
                spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
                self.all_flight_pages.wf(),
                spec_flight_index_wf(
                    self.flights.vals_spec(),
                    self.all_flight_pages.map_view(),
                    self.external_flight_pages.map_view(),
                ),
                forall|n: int| 0 <= n < live@.len() ==> holds(self.view(), (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
                forall|j: int| 0 <= j < fixed_pages@.len() ==> stated_fixity(self.view(), #[trigger] fixed_pages@[j], true),
                forall|j: int| 0 <= j < movable@.len() ==> stated_fixity(self.view(), #[trigger] movable@[j], false),
            decreases live@.len() - i,
        {
            let (b, page) = live[i];
            let moving = self.flight_from(page).is_some();
            let fixed = self.is_fixed(b) || moving || self.is_page_pinned(page);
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
    pub(super) fn state_fixity(&mut self, pages: Vec<Page>, fixed: bool, Ghost(s): Ghost<ArenasView>)
        requires
            old(self).outputs.wf(),
            s.lessee == old(self).lessee,
            forall|j: int| 0 <= j < pages@.len() ==> stated_fixity(s, #[trigger] pages@[j], fixed),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).outputs.wf(),
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
            final(self).view() == (ArenasView { outputs: final(self).view().outputs, ..old(self).view() }),
            fixity_stated(old(self).view(), final(self).view(), s),
    {
        if pages.len() > 0 {
            self.outputs.push_back(Output::Fixed(Fixed { owner: self.lessee, pages, fixed }));
        }
    }

    /// Notes `blocks` late-fixed while a `migrate` question is open in O(blocks.len()): its answer
    /// was given without their fixity, so a move of one of them is dropped without a refusal
    /// ([`Arenas::migrated`]).
    pub(super) fn note_late(&mut self, blocks: &Vec<BlockId>)
        requires
            old(self).late.wf(),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).view() == old(self).view(),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late.wf(),
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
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
                self.arenas@ == old(self).arenas@,
                self.view() == old(self).view(),
                self.outputs == old(self).outputs,
                self.pending == old(self).pending,
                self.pending_publishes == old(self).pending_publishes,
                self.names == old(self).names,
                self.page_pins == old(self).page_pins,
                self.late.wf(),
                self.late_retired == old(self).late_retired,
                self.flights == old(self).flights,
                self.all_flight_pages == old(self).all_flight_pages,
                self.external_flight_pages == old(self).external_flight_pages,
                self.publish_demand_counts == old(self).publish_demand_counts,
            decreases blocks@.len() - i,
        {
            let _ = self.late.insert(blocks[i], ());
            i = i + 1;
        }
    }

    /// Notes `pages` late-retired or late-pinned while a `migrate` question is open in
    /// O(pages.len()): its answer was given without knowing they became unmovable, so a move from
    /// one of them is dropped without a refusal ([`Arenas::migrated`]).
    pub(super) fn note_late_retired(&mut self, pages: &Vec<Page>)
        requires
            old(self).late_retired.wf(),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).view() == old(self).view(),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired.wf(),
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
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
                self.arenas@ == old(self).arenas@,
                self.view() == old(self).view(),
                self.outputs == old(self).outputs,
                self.pending == old(self).pending,
                self.pending_publishes == old(self).pending_publishes,
                self.names == old(self).names,
                self.page_pins == old(self).page_pins,
                self.late == old(self).late,
                self.late_retired.wf(),
                self.flights == old(self).flights,
                self.all_flight_pages == old(self).all_flight_pages,
                self.external_flight_pages == old(self).external_flight_pages,
                self.publish_demand_counts == old(self).publish_demand_counts,
            decreases pages@.len() - i,
        {
            let _ = self.late_retired.insert(page_key(pages[i]), ());
            i = i + 1;
        }
    }
}

impl Arenas {
    /// The arena numbered `arena` takes `bytes`, unless a range it holds reaches past them.
    pub(super) fn resize(&mut self, arena: u32, bytes: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Resize { arena, bytes }),
            unheld_monotone(*old(self), *final(self)),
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
                            0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id
                                && !post.flights[j].repoint
                                && post.flights[j].to == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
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
    pub(super) fn lease(&mut self, lessee: QueueId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Lease { lessee }),
            unheld_monotone(*old(self), *final(self)),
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
        self.publish_demand_counts = DenseMap::new();
        self.pending_migrate = false;
        proof {
            assert(spec_publish_index_wf(
                self.question,
                self.pending_publishes.view(),
                self.publish_demand_counts.map_view(),
            )) by {
                reveal(spec_publish_index_wf);
            };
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
            proof {
                assert(self.flights.keys_spec().len() == pre.flights.len()) by {
                    reveal(spec_flights_map_wf);
                };
            }
            let mut f: usize = 0;
            while f < self.flights.len()
                invariant
                    self.flights.wf(),
                    0 <= f <= self.flights.keys_spec().len(),
                    self.flights.keys_spec().len() == pre.flights.len(),
                    self.flights.vals_spec() == pre.flights,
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
                decreases self.flights.keys_spec().len() - f,
            {
                let ghost m0 = self.view();
                let b = self.flights.val_at(f).block;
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
        self.late = DenseMap::new();
        self.late_retired = DenseMap::new();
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
            assert(post.pending =~= Seq::<Vec<(BlockId, Demand)>>::empty());
            assert(post.pending_publishes =~= Seq::<Vec<(BlockId, Demand)>>::empty());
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
    pub(super) fn pin(&mut self, queue: QueueId, block: BlockId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Pin { queue, block }),
            unheld_monotone(*old(self), *final(self)),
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

    /// `PinPages`: pins each live page of `block` in `pages` individually against compaction in
    /// O(pages.len()), without naming `block` or fixing sibling blocks sharing the same `Grow`
    /// page set. Emits `Output::Fixed(true)` strictly for pages transitioning `unfixed -> fixed`.
    pub(super) fn pin_pages(&mut self, block: BlockId, pages: Vec<Page>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::PinPages { block, pages }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let ghost input = Input::PinPages { block, pages };
        let block_fixed = self.is_fixed(block);
        let mut fixed_pages: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.indices_wf(),
                spec_arenas_wf(self.view()),
                self.view() == (ArenasView { page_pins: self.view().page_pins, ..pre }),
                block_fixed == fixed(pre, block),
                forall|p: Page| #[trigger] page_pinned(self.view(), p) <==> (
                    page_pinned(pre, p) || (
                        exists|k: int| 0 <= k < i && pages@[k] == p && holds(pre, p, Hold::Live(block))
                    )
                ),
                forall|j: int| 0 <= j < fixed_pages@.len() ==> {
                    &&& holds(pre, #[trigger] fixed_pages@[j], Hold::Live(block))
                    &&& page_pinned(self.view(), fixed_pages@[j])
                },
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let ghost prev_v = self.view();
            if self.holds_at(p, Hold::Live(block)) {
                let key = page_key(p);
                let (was_pinned, writes) = match self.page_pins.get(&key) {
                    Some(cur) => (true, cur.writes),
                    None => (false, 0u64),
                };
                let _ = self.page_pins.insert(key, PagePin { publish: true, writes });
                if !was_pinned && !block_fixed && self.flight_from(p).is_none() {
                    fixed_pages.push(p);
                }
            }
            proof {
                reveal(page_pins_wf);
                let cur = self.view();
                assert forall|q: Page| #[trigger] page_pinned(cur, q) <==> (
                    page_pinned(pre, q) || (
                        exists|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block))
                    )
                ) by {
                    if q == p {
                        assert(holds(prev_v, p, Hold::Live(block)) == holds(pre, p, Hold::Live(block)));
                        if holds(pre, p, Hold::Live(block)) {
                            assert(pages@[i as int] == q);
                            assert(cur.page_pins.dom().contains(spec_page_key(p)));
                            assert(page_pinned(cur, q));
                        } else {
                            assert(cur.page_pins == prev_v.page_pins);
                            assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                            if exists|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block)) {
                                assert(false);
                            }
                        }
                    } else {
                        if spec_page_key(q) == spec_page_key(p) {
                            lemma_page_key_injective(q, p);
                        }
                        assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                        if exists|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block)) {
                            let k = choose|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block));
                            assert(k < i);
                        }
                    }
                };
            }
            i = i + 1;
        }
        let ghost pinned_view = self.view();
        proof {
            assert forall|j: int| 0 <= j < fixed_pages@.len() implies stated_fixity(pinned_view, #[trigger] fixed_pages@[j], true) by {
                assert(holds(pinned_view, fixed_pages@[j], Hold::Live(block)));
                assert(page_pinned(pinned_view, fixed_pages@[j]));
            };
        }
        self.note_late_retired(&fixed_pages);
        self.state_fixity(fixed_pages, true, Ghost(pinned_view));
        proof {
            let post = self.view();
            reveal(pin_pages_updated);
            assert(pin_pages_updated(pre, post, block, pages@)) by {
                assert(post.page_pins == pinned_view.page_pins);
                assert forall|q: Page| #[trigger] page_pinned(post, q) <==> (
                    page_pinned(pre, q) || (pages@.contains(q) && holds(pre, q, Hold::Live(block)))
                ) by {
                    assert(page_pinned(post, q) == page_pinned(pinned_view, q));
                    if pages@.contains(q) && holds(pre, q, Hold::Live(block)) {
                        let k = choose|k: int| 0 <= k < pages@.len() && pages@[k] == q;
                        assert(0 <= k < pages@.len());
                    }
                    if exists|k: int| 0 <= k < pages@.len() && pages@[k] == q && holds(pre, q, Hold::Live(block)) {
                        let k = choose|k: int| 0 <= k < pages@.len() && pages@[k] == q && holds(pre, q, Hold::Live(block));
                        assert(pages@[k] == q);
                    }
                };
            };
            assert(fixity_stated(pinned_view, post, pinned_view));
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            lemma_fixity_emitted(pinned_view, post, pinned_view, pre, post, input);
        }
    }

    /// `UnpinPages`: removes per-page publish pins on `pages` in O(pages.len()); any live page of
    /// `block` that transitioned `pinned -> unpinned` (no remaining copy-write pin) and is neither
    /// block-fixed nor moving is stated movable again.
    pub(super) fn unpin_pages(&mut self, block: BlockId, pages: Vec<Page>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::UnpinPages { block, pages }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let ghost input = Input::UnpinPages { block, pages };
        let block_fixed = self.is_fixed(block);
        let mut movable: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.indices_wf(),
                spec_arenas_wf(self.view()),
                self.view() == (ArenasView { page_pins: self.view().page_pins, ..pre }),
                block_fixed == fixed(pre, block),
                forall|p: Page|
                    #[trigger] self.view().page_pins.dom().contains(spec_page_key(p)) ==> (
                        pre.page_pins.dom().contains(spec_page_key(p))
                        && self.view().page_pins[spec_page_key(p)].writes
                            == pre.page_pins[spec_page_key(p)].writes
                    ),
                forall|p: Page| #[trigger] page_pinned(self.view(), p) <==> (
                    if (exists|k: int| 0 <= k < i && pages@[k] == p) {
                        pre.page_pins.dom().contains(spec_page_key(p))
                            && pre.page_pins[spec_page_key(p)].writes > 0
                    } else {
                        page_pinned(pre, p)
                    }
                ),
                movable@.len() > 0 ==> !fixed(pre, block),
                forall|j: int| 0 <= j < movable@.len() ==> {
                    &&& holds(pre, #[trigger] movable@[j], Hold::Live(block))
                    &&& !moving_from(pre, movable@[j])
                    &&& !page_pinned(self.view(), movable@[j])
                },
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let ghost prev_v = self.view();
            let ghost old_movable = movable@;
            let key = page_key(p);
            let became_unpinned = match self.page_pins.remove(&key) {
                Some(cur) => {
                    if cur.writes > 0 {
                        let _ = self.page_pins.insert(key, PagePin { publish: false, writes: cur.writes });
                        false
                    } else {
                        true
                    }
                }
                None => false,
            };
            if became_unpinned && !block_fixed && self.holds_at(p, Hold::Live(block)) && self.flight_from(p).is_none() {
                movable.push(p);
            }
            proof {
                reveal(page_pins_wf);
                let cur = self.view();
                assert forall|q: Page|
                    #[trigger] cur.page_pins.dom().contains(spec_page_key(q)) implies (
                        pre.page_pins.dom().contains(spec_page_key(q))
                        && cur.page_pins[spec_page_key(q)].writes
                            == pre.page_pins[spec_page_key(q)].writes
                    ) by {
                    if q == p {
                        assert(prev_v.page_pins.dom().contains(spec_page_key(p)));
                    } else {
                        if spec_page_key(q) == spec_page_key(p) {
                            lemma_page_key_injective(q, p);
                        }
                        assert(cur.page_pins.dom().contains(spec_page_key(q)) == prev_v.page_pins.dom().contains(spec_page_key(q)));
                        assert(cur.page_pins[spec_page_key(q)] == prev_v.page_pins[spec_page_key(q)]);
                    }
                };
                assert forall|q: Page| #[trigger] page_pinned(cur, q) <==> (
                    if (exists|k: int| 0 <= k < i + 1 && pages@[k] == q) {
                        pre.page_pins.dom().contains(spec_page_key(q))
                            && pre.page_pins[spec_page_key(q)].writes > 0
                    } else {
                        page_pinned(pre, q)
                    }
                ) by {
                    if q == p {
                        assert(pages@[i as int] == q);
                        if prev_v.page_pins.dom().contains(spec_page_key(p)) {
                            assert(prev_v.page_pins[spec_page_key(p)].writes == pre.page_pins[spec_page_key(p)].writes);
                        } else {
                            if pre.page_pins.dom().contains(spec_page_key(p)) && pre.page_pins[spec_page_key(p)].writes > 0 {
                                assert(page_pinned(pre, p));
                                assert(page_pinned(prev_v, p));
                            }
                        }
                    } else {
                        if spec_page_key(q) == spec_page_key(p) {
                            lemma_page_key_injective(q, p);
                        }
                        assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                        if exists|k: int| 0 <= k < i + 1 && pages@[k] == q {
                            let k = choose|k: int| 0 <= k < i + 1 && pages@[k] == q;
                            assert(k < i);
                        }
                    }
                };
                assert(movable@.len() > 0 ==> !fixed(pre, block));
                assert forall|j: int| 0 <= j < movable@.len() implies {
                    &&& holds(pre, #[trigger] movable@[j], Hold::Live(block))
                    &&& !moving_from(pre, movable@[j])
                    &&& !page_pinned(self.view(), movable@[j])
                } by {
                    let m = movable@[j];
                    if j < old_movable.len() {
                        assert(m == old_movable[j]);
                        assert(holds(pre, m, Hold::Live(block)));
                        assert(!moving_from(pre, m));
                        assert(!page_pinned(prev_v, m));
                        if m != p {
                            if spec_page_key(m) == spec_page_key(p) {
                                lemma_page_key_injective(m, p);
                            }
                            assert(!page_pinned(self.view(), m));
                        } else {
                            assert(!prev_v.page_pins.dom().contains(spec_page_key(p)));
                            assert(!page_pinned(self.view(), m));
                        }
                    } else {
                        assert(m == p);
                        assert(became_unpinned);
                        assert(holds(self.view(), p, Hold::Live(block)));
                        assert(holds(pre, m, Hold::Live(block)));
                        assert(!moving_from(self.view(), p));
                        assert(!moving_from(pre, m));
                        assert(!page_pinned(self.view(), m));
                    }
                };
            }
            i = i + 1;
        }
        let ghost s1 = self.view();
        proof {
            assert forall|j: int| 0 <= j < movable@.len() implies stated_fixity(s1, #[trigger] movable@[j], false) by {
                assert(holds(s1, movable@[j], Hold::Live(block)));
                assert(!fixed(s1, block));
                assert(!moving_from(s1, movable@[j]));
                assert(!page_pinned(s1, movable@[j]));
            };
        }
        self.state_fixity(movable, false, Ghost(s1));
        proof {
            let post = self.view();
            reveal(unpin_pages_updated);
            assert(unpin_pages_updated(pre, post, pages@)) by {
                assert(post.page_pins == s1.page_pins);
                assert forall|q: Page| #[trigger] page_pinned(post, q) <==> (
                    if pages@.contains(q) {
                        pre.page_pins.dom().contains(spec_page_key(q))
                            && pre.page_pins[spec_page_key(q)].writes > 0
                    } else {
                        page_pinned(pre, q)
                    }
                ) by {
                    assert(page_pinned(post, q) == page_pinned(s1, q));
                    if pages@.contains(q) {
                        let k = choose|k: int| 0 <= k < pages@.len() && pages@[k] == q;
                        assert(pages@[k] == q);
                    } else {
                        assert forall|k: int| 0 <= k < pages@.len() implies pages@[k] != q by {};
                    }
                };
            };
            assert(fixity_stated(s1, post, s1));
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            lemma_fixity_emitted(s1, post, s1, pre, post, input);
        }
    }

    /// `PinWrite`: pins each live page of `block` in `pages` against compaction for an active copy
    /// writer (`writes += 1`) in O(pages.len()). Emits `Output::Fixed(true)` strictly for pages
    /// transitioning `unfixed -> fixed`.
    pub(super) fn pin_write(&mut self, block: BlockId, pages: Vec<Page>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::PinWrite { block, pages }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let ghost input = Input::PinWrite { block, pages };
        let block_fixed = self.is_fixed(block);
        let mut fixed_pages: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.indices_wf(),
                spec_arenas_wf(self.view()),
                self.view() == (ArenasView { page_pins: self.view().page_pins, ..pre }),
                block_fixed == fixed(pre, block),
                forall|p: Page| #[trigger] page_pinned(self.view(), p) <==> (
                    page_pinned(pre, p) || (
                        exists|k: int| 0 <= k < i && pages@[k] == p && holds(pre, p, Hold::Live(block))
                    )
                ),
                forall|j: int| 0 <= j < fixed_pages@.len() ==> {
                    &&& holds(pre, #[trigger] fixed_pages@[j], Hold::Live(block))
                    &&& page_pinned(self.view(), fixed_pages@[j])
                },
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let ghost prev_v = self.view();
            if self.holds_at(p, Hold::Live(block)) {
                let key = page_key(p);
                let (was_pinned, publish, writes) = match self.page_pins.get(&key) {
                    Some(cur) => (
                        true,
                        cur.publish,
                        if cur.writes < u64::MAX { cur.writes + 1 } else { u64::MAX },
                    ),
                    None => (false, false, 1u64),
                };
                let _ = self.page_pins.insert(key, PagePin { publish, writes });
                if !was_pinned && !block_fixed && self.flight_from(p).is_none() {
                    fixed_pages.push(p);
                }
            }
            proof {
                reveal(page_pins_wf);
                let cur = self.view();
                assert forall|q: Page| #[trigger] page_pinned(cur, q) <==> (
                    page_pinned(pre, q) || (
                        exists|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block))
                    )
                ) by {
                    if q == p {
                        assert(holds(prev_v, p, Hold::Live(block)) == holds(pre, p, Hold::Live(block)));
                        if holds(pre, p, Hold::Live(block)) {
                            assert(pages@[i as int] == q);
                            assert(cur.page_pins.dom().contains(spec_page_key(p)));
                            assert(page_pinned(cur, q));
                        } else {
                            assert(cur.page_pins == prev_v.page_pins);
                            assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                            if exists|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block)) {
                                assert(false);
                            }
                        }
                    } else {
                        if spec_page_key(q) == spec_page_key(p) {
                            lemma_page_key_injective(q, p);
                        }
                        assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                        if exists|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block)) {
                            let k = choose|k: int| 0 <= k < i + 1 && pages@[k] == q && holds(pre, q, Hold::Live(block));
                            assert(k < i);
                        }
                    }
                };
            }
            i = i + 1;
        }
        let ghost pinned_view = self.view();
        proof {
            assert forall|j: int| 0 <= j < fixed_pages@.len() implies stated_fixity(pinned_view, #[trigger] fixed_pages@[j], true) by {
                assert(holds(pinned_view, fixed_pages@[j], Hold::Live(block)));
                assert(page_pinned(pinned_view, fixed_pages@[j]));
            };
        }
        self.note_late_retired(&fixed_pages);
        self.state_fixity(fixed_pages, true, Ghost(pinned_view));
        proof {
            let post = self.view();
            reveal(pin_write_updated);
            assert(pin_write_updated(pre, post, block, pages@)) by {
                assert(post.page_pins == pinned_view.page_pins);
                assert forall|q: Page| #[trigger] page_pinned(post, q) <==> (
                    page_pinned(pre, q) || (pages@.contains(q) && holds(pre, q, Hold::Live(block)))
                ) by {
                    assert(page_pinned(post, q) == page_pinned(pinned_view, q));
                    if pages@.contains(q) && holds(pre, q, Hold::Live(block)) {
                        let k = choose|k: int| 0 <= k < pages@.len() && pages@[k] == q;
                        assert(0 <= k < pages@.len());
                    }
                    if exists|k: int| 0 <= k < pages@.len() && pages@[k] == q && holds(pre, q, Hold::Live(block)) {
                        let k = choose|k: int| 0 <= k < pages@.len() && pages@[k] == q && holds(pre, q, Hold::Live(block));
                        assert(pages@[k] == q);
                    }
                };
            };
            assert(fixity_stated(pinned_view, post, pinned_view));
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            lemma_fixity_emitted(pinned_view, post, pinned_view, pre, post, input);
        }
    }

    /// `UnpinWrite`: decrements the copy-writer pin count on each page in `pages` in
    /// O(pages.len()); any live page of `block` whose pins drop to zero (`!publish && writes == 0`)
    /// and is neither block-fixed nor moving is stated movable again.
    pub(super) fn unpin_write(&mut self, block: BlockId, pages: Vec<Page>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::UnpinWrite { block, pages }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let ghost input = Input::UnpinWrite { block, pages };
        let block_fixed = self.is_fixed(block);
        let mut movable: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.indices_wf(),
                spec_arenas_wf(self.view()),
                self.view() == (ArenasView { page_pins: self.view().page_pins, ..pre }),
                block_fixed == fixed(pre, block),
                forall|p: Page| #[trigger] page_pinned(self.view(), p) ==> page_pinned(pre, p),
                forall|p: Page|
                    (forall|k: int| 0 <= k < i ==> pages@[k] != p)
                        ==> (#[trigger] page_pinned(self.view(), p) == page_pinned(pre, p)),
                forall|p: Page|
                    pre.page_pins.dom().contains(spec_page_key(p)) && pre.page_pins[spec_page_key(p)].publish
                        ==> (#[trigger] self.view().page_pins.dom().contains(spec_page_key(p))
                            && self.view().page_pins[spec_page_key(p)].publish),
                movable@.len() > 0 ==> !fixed(pre, block),
                forall|j: int| 0 <= j < movable@.len() ==> {
                    &&& holds(pre, #[trigger] movable@[j], Hold::Live(block))
                    &&& !moving_from(pre, movable@[j])
                    &&& !page_pinned(self.view(), movable@[j])
                },
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let ghost prev_v = self.view();
            let ghost old_movable = movable@;
            let key = page_key(p);
            let became_unpinned = match self.page_pins.remove(&key) {
                Some(cur) => {
                    let next_writes = if cur.writes > 0 { cur.writes - 1 } else { 0 };
                    if cur.publish || next_writes > 0 {
                        let _ = self.page_pins.insert(
                            key,
                            PagePin { publish: cur.publish, writes: next_writes },
                        );
                        false
                    } else {
                        true
                    }
                }
                None => false,
            };
            if became_unpinned && !block_fixed && self.holds_at(p, Hold::Live(block)) && self.flight_from(p).is_none() {
                movable.push(p);
            }
            proof {
                reveal(page_pins_wf);
                let cur = self.view();
                assert forall|q: Page| #[trigger] page_pinned(cur, q) implies page_pinned(pre, q) by {
                    if q == p {
                        assert(page_pinned(prev_v, p));
                    } else {
                        if spec_page_key(q) == spec_page_key(p) {
                            lemma_page_key_injective(q, p);
                        }
                        assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                    }
                };
                assert forall|q: Page|
                    (forall|k: int| 0 <= k < i + 1 ==> pages@[k] != q)
                    implies (#[trigger] page_pinned(cur, q) == page_pinned(pre, q)) by {
                    assert(pages@[i as int] != q);
                    if spec_page_key(q) == spec_page_key(p) {
                        lemma_page_key_injective(q, p);
                    }
                    assert(page_pinned(cur, q) == page_pinned(prev_v, q));
                };
                assert forall|q: Page|
                    pre.page_pins.dom().contains(spec_page_key(q)) && pre.page_pins[spec_page_key(q)].publish
                    implies (#[trigger] cur.page_pins.dom().contains(spec_page_key(q))
                        && cur.page_pins[spec_page_key(q)].publish) by {
                    assert(prev_v.page_pins.dom().contains(spec_page_key(q)));
                    assert(prev_v.page_pins[spec_page_key(q)].publish);
                    if q != p {
                        if spec_page_key(q) == spec_page_key(p) {
                            lemma_page_key_injective(q, p);
                        }
                        assert(cur.page_pins.dom().contains(spec_page_key(q)));
                        assert(cur.page_pins[spec_page_key(q)] == prev_v.page_pins[spec_page_key(q)]);
                    }
                };
                assert(movable@.len() > 0 ==> !fixed(pre, block));
                assert forall|j: int| 0 <= j < movable@.len() implies {
                    &&& holds(pre, #[trigger] movable@[j], Hold::Live(block))
                    &&& !moving_from(pre, movable@[j])
                    &&& !page_pinned(self.view(), movable@[j])
                } by {
                    let m = movable@[j];
                    if j < old_movable.len() {
                        assert(m == old_movable[j]);
                        assert(holds(pre, m, Hold::Live(block)));
                        assert(!moving_from(pre, m));
                        assert(!page_pinned(prev_v, m));
                        if m != p {
                            if spec_page_key(m) == spec_page_key(p) {
                                lemma_page_key_injective(m, p);
                            }
                            assert(!page_pinned(self.view(), m));
                        } else {
                            assert(!prev_v.page_pins.dom().contains(spec_page_key(p)));
                            assert(!page_pinned(self.view(), m));
                        }
                    } else {
                        assert(m == p);
                        assert(became_unpinned);
                        assert(holds(self.view(), p, Hold::Live(block)));
                        assert(holds(pre, m, Hold::Live(block)));
                        assert(!moving_from(self.view(), p));
                        assert(!moving_from(pre, m));
                        assert(!page_pinned(self.view(), m));
                    }
                };
            }
            i = i + 1;
        }
        let ghost s1 = self.view();
        proof {
            assert forall|j: int| 0 <= j < movable@.len() implies stated_fixity(s1, #[trigger] movable@[j], false) by {
                assert(holds(s1, movable@[j], Hold::Live(block)));
                assert(!fixed(s1, block));
                assert(!moving_from(s1, movable@[j]));
                assert(!page_pinned(s1, movable@[j]));
            };
        }
        self.state_fixity(movable, false, Ghost(s1));
        proof {
            let post = self.view();
            reveal(unpin_write_updated);
            assert(unpin_write_updated(pre, post, pages@)) by {
                assert(post.page_pins == s1.page_pins);
                assert forall|q: Page| #[trigger] page_pinned(post, q) implies page_pinned(pre, q) by {
                    assert(page_pinned(post, q) == page_pinned(s1, q));
                };
                assert forall|q: Page| !pages@.contains(q) implies (#[trigger] page_pinned(post, q) == page_pinned(pre, q)) by {
                    assert(page_pinned(post, q) == page_pinned(s1, q));
                    assert forall|k: int| 0 <= k < pages@.len() implies pages@[k] != q by {};
                };
                assert forall|q: Page|
                    pre.page_pins.dom().contains(spec_page_key(q)) && pre.page_pins[spec_page_key(q)].publish
                    implies #[trigger] page_pinned(post, q) by {
                    assert(s1.page_pins.dom().contains(spec_page_key(q)));
                    assert(page_pinned(post, q) == page_pinned(s1, q));
                };
            };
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
    pub(super) fn close(&mut self, client: ClientId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Close { client }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let ghost input = Input::Close { client };
        // Fast path: when no block in `self.names` stops being fixed by `client` (always true
        // for private ledgers and unrelated open ledgers), skip scanning `live_pages()` entirely.
        if self.names.len() == 0 {
            let open = self.lessee_open && client != self.lessee.0;
            self.lessee_open = open;
            let ghost s1 = self.view();
            proof {
                let post = self.view();
                reveal(close_named);
                assert(close_named(pre, post, client)) by {
                    assert forall|b: BlockId, q: QueueId|
                        #[trigger] named(post, b, q) <==> (named(pre, b, q) && survives_close(q, client))
                    by {
                        assert(!pre.names.dom().contains(b));
                        assert(!post.names.dom().contains(b));
                    };
                };
                assert(fixity_stated(s1, post, s1));
                lemma_held_unchanged(pre, post, input);
                lemma_records_same(pre, post, input);
                lemma_inv_kept(pre, post);
                lemma_fixity_emitted(s1, post, s1, pre, post, input);
            }
            return;
        }
        let (mut names, unfixed_any) = names_without(&self.names, client, self.lessee);
        core::mem::swap(&mut self.names, &mut names);
        let open = self.lessee_open && client != self.lessee.0;
        self.lessee_open = open;
        let ghost s1 = self.view();
        if !unfixed_any {
            proof {
                let post = self.view();
                reveal(close_named);
                assert(close_named(pre, post, client));
                assert(fixity_stated(s1, post, s1));
                lemma_held_unchanged(pre, post, input);
                lemma_records_same(pre, post, input);
                lemma_inv_kept(pre, post);
                lemma_fixity_emitted(s1, post, s1, pre, post, input);
            }
            return;
        }
        let live = self.live_pages();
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
                self.indices_wf(),
                self.view() == s1,
                forall|n: int| 0 <= n < live@.len() ==> holds(s1, (#[trigger] live@[n]).1, Hold::Live(live@[n].0)),
                forall|j: int| 0 <= j < movable@.len() ==> stated_fixity(s1, #[trigger] movable@[j], false),
            decreases live@.len() - i,
        {
            let (b, page) = live[i];
            if fixed_in(&names, self.lessee, b) && !self.is_fixed(b) && self.flight_from(page).is_none() && !self.is_page_pinned(page) {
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
    pub(crate) fn isolated(&self, block: BlockId, queue: QueueId) -> (yes: bool)
        requires
            self.wf(),
        ensures
            yes == exists|j: int|
                0 <= j < self.view().flights.len() && (#[trigger] self.view().flights[j]).block == block
                    && self.view().flights[j].owner != queue,
    {
        proof {
            assert(self.flights.keys_spec().len() == self.flights.vals_spec().len()) by {
                reveal(spec_flights_map_wf);
            };
        }
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                self.flights.wf(),
                self.flights.keys_spec().len() == self.flights.vals_spec().len(),
                0 <= j <= self.flights.keys_spec().len(),
                forall|i: int| 0 <= i < j ==> !((#[trigger] self.flights.vals_spec()[i]).block == block && self.flights.vals_spec()[i].owner != queue),
            decreases self.flights.keys_spec().len() - j,
        {
            let fl = self.flights.val_at(j);
            let owner = fl.owner;
            if fl.block == block && (owner.0 != queue.0 || owner.1 != queue.1) {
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
    pub(crate) fn first_arena(&self) -> (res: Option<u32>)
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

    /// Whether any move in flight in this ledger starts from `page` in O(1).
    pub(crate) fn has_flight_from(&self, page: Page) -> (yes: bool)
        requires
            self.wf(),
        ensures
            yes == moving_from(self.view(), page),
    {
        let k = page_key(page);
        let yes = self.all_flight_pages.find(&k).is_some();
        proof {
            reveal(spec_flight_index_wf);
            assert(yes == self.all_flight_pages.map_view().dom().contains(k));
            if yes {
                let j = choose|j: int| 0 <= j < self.flights.vals_spec().len()
                    && spec_page_key((#[trigger] self.flights.vals_spec()[j]).from) == k;
                lemma_page_key_injective(self.flights.vals_spec()[j].from, page);
                assert(self.flights.vals_spec()[j].from == page);
            } else {
                if moving_from(self.view(), page) {
                    let j = choose|j: int| 0 <= j < self.flights.vals_spec().len() && (#[trigger] self.flights.vals_spec()[j]).from == page;
                    assert(spec_page_key(self.flights.vals_spec()[j].from) == k);
                }
            }
        }
        yes
    }


    /// A new allocator instance answers from now on: the next question carries every held place.
    pub(super) fn instance(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Instance),
            unheld_monotone(*old(self), *final(self)),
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

/// No `Arenas` step ever marks a range unheld-cached (`false -> true`).
pub open spec fn unheld_monotone(pre: Arenas, post: Arenas) -> bool {
    forall|idx: u32, h: Held|
        post.unheld_contains_spec(idx, h) ==> pre.unheld_contains_spec(idx, h)
}

/// Transitivity of [`unheld_monotone`].
pub(super) proof fn lemma_unheld_monotone_trans(a: Arenas, b: Arenas, c: Arenas)
    requires
        unheld_monotone(a, b),
        unheld_monotone(b, c),
    ensures
        unheld_monotone(a, c),
{
    reveal(unheld_monotone);
}

/// Unchanged `arenas` trivially satisfies [`unheld_monotone`].
pub(super) proof fn lemma_unheld_monotone_same_arenas(a: Arenas, b: Arenas)
    requires
        a.arenas@ == b.arenas@,
    ensures
        unheld_monotone(a, b),
{
    reveal(unheld_monotone);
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
            && post.spec_ledger() == pre.spec_ledger()
            && unheld_monotone(pre, post)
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
            Input::PinPages { block, pages } => self.pin_pages(block, pages),
            Input::UnpinPages { block, pages } => self.unpin_pages(block, pages),
            Input::PinWrite { block, pages } => self.pin_write(block, pages),
            Input::UnpinWrite { block, pages } => self.unpin_write(block, pages),
            Input::Close { client } => self.close(client),
            Input::Resize { arena, bytes } => self.resize(arena, bytes),
            Input::Publish { demands } => self.publish(demands),
            Input::Repoint { block, pages } => self.repoint(block, pages),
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

} // verus!

#[cfg(test)]
mod tests;
