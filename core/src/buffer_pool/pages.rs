//! The pages of the pool's context classes: one arena ledger ([`arena::Arenas`]) per queue pair that
//! owns arenas, the questions they put to that queue pair's allocator, and the blocks they place.
//!
//! A class the session declares with a [`Context`] holds its blocks as pages of the device arena
//! of its owner's group (an arena region of the layout), placed by the arena's allocator: the
//! pool derives each step's demands from the classes' page shapes ([`BufferPool::grow`]), asks
//! the queue pair's ledger, and records the pages each `Place` names in the blocks of the page
//! set it placed. The ledger checks every offset and move against I1, keeps bytes a page left
//! until their readers' stamps, and moves a page only after its writers and frees the source
//! only after its readers ([`super::arena`]).
//!
//! # Composition
//!
//! | Pool | Ledger of a queue pair |
//! | --- | --- |
//! | `Grow` | [`arena::Input::Step`] to the ledger that holds the group's arenas, whichever session's queue pair asks: one page set per item, the pages of the blocks the item's owner does not hold yet, placed whole or not at all |
//! | `Lease` | [`arena::Input::Lease`] to the ledger that holds the arena, once the session maps every arena of it ([`BufferPool::lease`]) |
//! | `Pin` of a paged block's key, or the `Clone` that copies it | [`arena::Input::Pin`] of its page set to the ledger that holds it, which makes it unmovable unless the queue pair holds the lease; neither takes a block a page of which another queue pair's workers move ([`arena::Arenas::foreign_move`]) |
//! | an answer made by consuming [`Allocate`] or [`Migrate`], a move's end by consuming [`Move`] | the ledger's own [`arena::Allocate::answer`], [`arena::Migrate::answer`], [`arena::Move::finished`] |
//! | the drop of a paged block's last reference ([`BufferPool::reclaim`]) | [`arena::Input::Release`] of its pages, its readers having ended |
//! | `Advance` of any group | [`arena::Input::Advance`] to every ledger: a shared page's readers may be of another session |
//! | the end of an input that gives up pages (a request, a tick, a task's end, a borrow's end, a roll-back, a session's end) | [`arena::Input::Advance`] of the pool's first group's word again, or with no group open of each ledger's own first word ([`BufferPool::return_due`]): the pages given up under stamps already reached return to the allocator before the next input |
//! | `Instance` | [`arena::Input::Instance`] to the ledger the queue pair holds the lease of |
//! | `Resize` | [`arena::Input::Resize`], with the arena region's units, from the lessee alone |
//!
//! # One ledger per arena, leased to one queue pair
//!
//! An arena region has one ledger, whichever sessions name it: an epoch's standby, a target of
//! its layout, its relaunch and the previous epoch at a rollback all name the serving epoch's
//! arena. The ledger is made at the admission of the first session that names the arena, under
//! its scheduler's queue pair, the name every page set placed there records ([`Paged::ledger`]).
//! The ledger's lease is held by one queue pair at a time, the lessee: its allocator answers
//! every question, learns every free place and names every move, and the pool sends those
//! tokens to it. A session admitted while an open session's queue pair holds the lease maps the
//! arena; it is granted the lease at its admission once the lessee's session closed, and takes
//! it by `Lease` when it is promoted; the ledger outlives a lessee's session that closes while
//! such a session is open, even holding nothing. Its steps are placed by the lessee's allocator meanwhile,
//! and the ledger makes their blocks unmovable, as it makes every block live when a lease
//! passes and every block another queue pair pins or copies (`arena::Input::Pin`): only the
//! tables of the lessee's workers are repointed at a move's end. For the same reason no queue
//! pair pins or copies a block a page of which another queue pair's workers move.
//!
//! The ledger's `Place` records the pages in their blocks and completes the `Grow` item with
//! [`Completion::Place`]; `Repointed` repoints a block's record; `Shortage` gives up the set's
//! blocks and completes the item with [`Completion::Shortage`]. `Allocate`, `Migrate` and `Move`
//! leave as tokens ([`Output::Allocate`], [`Output::Migrate`], [`Output::Move`]); `Deallocate`
//! leaves as [`Output::Freed`] and `Refused` as [`Output::Refused`].
//!
//! # Only the pool makes effects
//!
//! A token's fields are private and it has no public constructor and no `Clone`; a backend
//! answers a question only by consuming it, so an answer always names the queue pair whose
//! allocator was asked, and a reply that names no held token cannot become an input:
//!
//! ```compile_fail,E0451
//! use evoserve_core::buffer_pool::{Answer, Input};
//! let forged = Input::Answer(Answer { owner: (1, 0), input: todo!(), vacated: Vec::new() });
//! ```

use vstd::prelude::*;

use crate::storage::{Completion, Context, GroupId, Location, OwnerId, Page, RequestId, Stamps};

use crate::machine::Machine;

use super::arena;
#[cfg(verus_keep_ghost)]
use super::keeps_outputs;
use super::machine::Output;
use super::{
    BlockId, BufferPool, ClientId, Held, QueueId, Taken, Validity, table_get, table_insert,
    table_remove,
};
use crate::storage::Cause;

verus! {

/// Where a block of a context class lies: in the arenas of the ledger of queue pair `ledger`, in
/// the arena region `arena`, asked as page set `set`; its pages, in the order of its class's page
/// shapes, are there once the set is placed (empty before), each a place in the arena or, after
/// a move to a tier, the tier.
#[derive(Debug)]
// NAME-PENDING: `Paged`; `PageTable` (Linux mm page tables; vLLM `block_table`), `Mapping` (Linux `struct address_space` `mapping`).
pub(crate) struct Paged {
    pub(crate) ledger: QueueId,
    pub(crate) arena: u8,
    pub(crate) set: usize,
    pub(crate) pages: Vec<Location>,
}

/// A page set a ledger was asked to place, and what its placement completes. It holds one
/// reference to each of its blocks until it is placed or short.
// NAME-PENDING: `Placing`; `PendingFault` (the fault an L4 pager has not yet resolved, Liedtke 1995), `Outstanding` (NVMe outstanding commands, NVM Express Base Specification).
pub(crate) struct Placing {
    /// The queue pair and the request whose completion waits for it.
    pub(crate) queue: QueueId,
    pub(crate) request: RequestId,
    pub(crate) owner: OwnerId,
    /// Its blocks in demand order: the block, its class, its position and its number of pages.
    pub(crate) blocks: Vec<(BlockId, u8, u32, u32)>,
    pub(crate) then: Continuation,
}

/// The continuation of a page set's placement: what its request does once the set is placed.
pub(crate) enum Continuation {
    /// A `Grow` item: the owner's contexts reach position `through`, and its table holds the
    /// set's blocks.
    Grow { through: u32 },
    /// The copies of the request into the set's blocks: their `Copy` completion, whose places to
    /// write the placement states.
    Copy { completion: Completion },
    /// A task of the request that writes the set's blocks: it starts once they are placed.
    Task,
}

/// What a ledger's output asks of the pool itself: the outputs the pool carries out are
/// forwarded to its backend as they leave the ledger.
// NAME-PENDING: `Effect` (algebraic effects and handlers, Plotkin and Pretnar, ESOP 2009); `Upcall` (Clark, SOSP 1985).
pub(crate) enum Effect {
    /// The page set `set` is placed at `pages`, in demand order.
    Placed { set: usize, pages: Vec<Page> },
    /// A page of page set `set` moved from `from` to `to`.
    Repointed { set: usize, from: Page, to: Location },
    /// The page sets of `demands` found no room.
    Short { demands: Vec<arena::Demand> },
}

/// The question `allocate`, put to a queue pair's allocator. Answering it consumes it
/// ([`Allocate::answer`]).
#[derive(Debug, PartialEq, Eq)]
// NAME-PENDING: `Allocate` (Linux mm `alloc_pages`; the allocator's `allocate`); `FaultQuestion` (L4 pager protocol).
pub struct Allocate {
    /// The ledger that asked: its name in the pool.
    ledger: QueueId,
    question: arena::Allocate,
}

/// The question `migrate`, put to a queue pair's allocator. Answering it consumes it
/// ([`Migrate::answer`]).
#[derive(Debug, PartialEq, Eq)]
// NAME-PENDING: `Migrate` (Linux mm/migrate.c `migrate_pages`); `Compact` (Linux mm/compaction.c).
pub struct Migrate {
    /// The ledger that asked: its name in the pool.
    ledger: QueueId,
    question: arena::Migrate,
}

/// A copy of a page to `to`, then the repointing of the tables that name it; reporting its end
/// consumes it ([`Move::finished`]).
#[derive(Debug, PartialEq, Eq)]
// NAME-PENDING: `Move`; `Migration` (Linux mm/migrate.c, `struct migration_target_control`).
pub struct Move {
    /// The ledger whose move it is: its name in the pool, by which the move's end reaches it
    /// whoever holds its lease by then.
    ledger: QueueId,
    /// The ledger's move, which names the queue pair whose workers carry it out.
    inner: arena::Move,
}

/// An allocator's answer or a move's end, made only by consuming the token it answers, for the
/// queue pair whose ledger asked. `vacated` are the places a page passes through within one
/// answer's moves ([`Migrate::answer`]): never written, they return to the allocator at once.
#[derive(Debug, PartialEq, Eq)]
// NAME-PENDING: `Answer`; `Reply` (seL4 reply capability, `seL4_Reply`; L4 IPC reply, Liedtke 1995).
pub struct Answer {
    /// The ledger the answer is an input of.
    ledger: QueueId,
    /// The queue pair whose allocator answered, or whose workers ended the move.
    owner: QueueId,
    input: arena::Input,
    vacated: Vec<Page>,
}

/// A context class as a `Grow` derives its demands: its number, how it grows, its page shapes
/// `(bytes, alignment)`, and the arena region of the step's group.
// NAME-PENDING: `Shape` (NumPy `ndarray.shape`); `KVCacheSpec` (vLLM v1).
pub(crate) struct Shape {
    /// The ledger that holds the arena region and leases it to the step's queue pair.
    pub(crate) ledger: QueueId,
    pub(crate) class: u8,
    pub(crate) context: Context,
    pub(crate) pages: Vec<(u64, u64)>,
    pub(crate) region: u8,
}

/// Whether `location` is the place `page`.
fn at_place(location: Location, page: Page) -> bool {
    match location {
        Location::Page(p) => p.arena == page.arena && p.offset == page.offset && p.bytes == page.bytes,
        Location::Tier(_) => false,
    }
}

/// A copy of a list of page shapes.
fn copy_shapes(pages: &Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(pages.len());
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            0 <= i <= pages@.len(),
        decreases pages@.len() - i,
    {
        out.push(pages[i]);
        i = i + 1;
    }
    out
}

/// The position a `Grow` item reaches in context class `class`: its reach of the class, `None`
/// when it names none.
fn reach_of(reaches: &[(u8, u32)], class: u8) -> (res: Option<u32>)
    ensures
        res.is_some() ==> exists|i: int| 0 <= i < reaches@.len() && reaches@[i].0 == class,
{
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            0 <= i <= reaches@.len(),
        decreases reaches@.len() - i,
    {
        if reaches[i].0 == class {
            return Some(reaches[i].1);
        }
        i = i + 1;
    }
    None
}

/// The furthest position a `Grow` item reaches in any of its appended classes, 0 when it reaches
/// none. An overwritten class's reach names a checkpoint, not a position of the request.
fn reaches_top(shapes: &Vec<Shape>, reaches: &Vec<(u8, u32)>) -> u32 {
    let mut top: u32 = 0;
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            0 <= i <= reaches@.len(),
        decreases reaches@.len() - i,
    {
        let mut appends = false;
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                0 <= s <= shapes@.len(),
                i < reaches@.len(),
            decreases shapes@.len() - s,
        {
            if shapes[s].class == reaches[i].0 {
                if let Context::Appended { .. } = shapes[s].context {
                    appends = true;
                }
            }
            s = s + 1;
        }
        if appends && reaches[i].1 > top {
            top = reaches[i].1;
        }
        i = i + 1;
    }
    top
}

/// Whether every reach of a `Grow` item names a context class of the group, each class once.
fn reaches_named(shapes: &Vec<Shape>, reaches: &Vec<(u8, u32)>) -> bool {
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            0 <= i <= reaches@.len(),
        decreases reaches@.len() - i,
    {
        let class = reaches[i].0;
        let mut shaped = false;
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                0 <= s <= shapes@.len(),
            decreases shapes@.len() - s,
        {
            if shapes[s].class == class {
                shaped = true;
            }
            s = s + 1;
        }
        if !shaped {
            return false;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                0 <= j <= i,
                i < reaches@.len(),
            decreases i - j,
        {
            if reaches[j].0 == class {
                return false;
            }
            j = j + 1;
        }
        i = i + 1;
    }
    true
}

/// The blocks `[held, need)` an appended context of `positions` positions a block lacks up to
/// position `through`, given the last position it holds.
fn appended(last: Option<u32>, positions: u32, through: u32) -> (u64, u64) {
    let held: u64 = match last {
        Some(p) => p as u64 + 1,
        None => 0,
    };
    if positions == 0 {
        return (held, held);
    }
    let need = (through as u64 + positions as u64 - 1) / (positions as u64);
    (held, need)
}

/// The pages an overwritten context lacks for a `Grow` reach `checkpoint`, as
/// `(live, checkpoint)`: its live page (position 0) when the owner holds none, and the checkpoint
/// `checkpoint` (the state after that many blocks, which the step writes as it crosses their end)
/// when it is not 0 and the owner holds none there.
fn overwritten(table: &Vec<(u32, Held)>, checkpoint: u32) -> (bool, bool) {
    let live = table_get(table, 0).is_none();
    let saved = checkpoint > 0 && table_get(table, checkpoint).is_none();
    (live, saved)
}

/// The bytes of one block of `pages`, saturating.
fn block_bytes(pages: &Vec<(u64, u64)>) -> u64 {
    let mut total: u64 = 0;
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            0 <= i <= pages@.len(),
        decreases pages@.len() - i,
    {
        total = if total <= u64::MAX - pages[i].0 { total + pages[i].0 } else { u64::MAX };
        i = i + 1;
    }
    total
}

/// The highest position a position-sorted table holds, if any.
fn last_position(table: &Vec<(u32, Held)>) -> Option<u32> {
    if table.len() == 0 {
        None
    } else {
        Some(table[table.len() - 1].0)
    }
}

impl BufferPool {
    /// The ledger of queue pair `queue`, if it owns arenas.
    pub(crate) fn ledger_find(&self, queue: QueueId) -> (res: Option<usize>)
        requires
            self.ledgers.wf(),
        ensures
            match res {
                Some(idx) => idx < self.ledgers.keys_spec().len(),
                None => true,
            },
    {
        self.ledgers.find(&queue)
    }

    /// The bytes of arena region `region`: its units, of its part bytes each (offsets are in one
    /// rank's part, shared by every rank of the group).
    pub(crate) fn arena_bytes(&self, region: u8) -> u64 {
        let r = region as usize;
        if r < self.regions.len() {
            super::util::sat_mul_u64(self.regions[r].units() as u64, self.regions[r].part_bytes)
        } else {
            0
        }
    }

    /// Gives `input` to the ledger of `queue` and drains it: what leaves for the backend is
    /// queued, and what concerns the pool's records is returned. Nothing when `queue` owns no
    /// arenas.
    pub(crate) fn ledger_take(&mut self, queue: QueueId, input: arena::Input) -> (effects: Vec<Effect>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let mut effects: Vec<Effect> = Vec::new();
        if self.ledger_find(queue).is_none() {
            return effects;
        }
        let mut ledger = match self.ledgers.remove(&queue) {
            Some(l) => l,
            None => return effects,
        };
        let ghost taken = ledger;
        proof {
            assert(old(self).ledgers.dom_spec().contains(queue));
            assert(taken == old(self).ledgers.map_view()[queue]);
        }
        ledger.take(input);
        let mut outputs = ledger.drain();
        // Questions and free places go to the lessee, whose allocator answers; a move goes to the
        // lessee whose allocator named it (`arena::Move::owner`), whose workers carry it out and
        // repoint their tables. Answers and ends come back to this ledger by its name.
        let lessee = ledger.lessee();
        let _ = self.ledgers.insert(queue, ledger);
        proof {
            assert forall|q: QueueId| #[trigger] self.ledgers.dom_spec().contains(q) implies self.ledgers.map_view()[q].wf() by {
                if q != queue {
                    assert(old(self).ledgers.dom_spec().contains(q));
                }
            };
        }
        let mut forward: Vec<Output> = Vec::new();
        while outputs.len() > 0
            decreases outputs@.len(),
        {
            match outputs.remove(0) {
                arena::Output::Allocate(q) => forward.push(Output::Allocate(Allocate { ledger: queue, question: q })),
                arena::Output::Migrate(q) => forward.push(Output::Migrate(Migrate { ledger: queue, question: q })),
                arena::Output::Move(m) => forward.push(Output::Move(Move { ledger: queue, inner: m })),
                arena::Output::Deallocate(d) => forward.push(Output::Freed { queue: lessee, pages: d.into_pages() }),
                arena::Output::Refused(r) => forward.push(Output::Refused { queue: lessee, count: r.counted() }),
                arena::Output::Place(pl) => {
                    let (set, pages) = pl.into_parts();
                    effects.push(Effect::Placed { set, pages });
                }
                arena::Output::Repointed(r) => {
                    let (set, from, to) = r.into_parts();
                    effects.push(Effect::Repointed { set, from, to });
                }
                arena::Output::Shortage(sh) => effects.push(Effect::Short { demands: sh.into_unplaced() }),
            }
        }
        self.ask(forward);
        effects
    }

    /// Queues `outputs` for the backend after those already queued.
    fn ask(&mut self, outputs: Vec<Output>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let mut rest = outputs;
        while rest.len() > 0
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.copies == old(self).copies,
                self.blocks@ == old(self).blocks@,
            decreases rest@.len(),
        {
            let output = rest.remove(0);
            self.asked.push_back(output);
        }
    }

    /// Carries the effects of a ledger's outputs out on the pool's records.
    pub(crate) fn apply(&mut self, effects: Vec<Effect>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut rest = effects;
        while rest.len() > 0
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases rest@.len(),
        {
            match rest.remove(0) {
                Effect::Placed { set, pages } => self.placed(set, pages),
                Effect::Repointed { set, from, to } => self.repointed(set, from, to),
                Effect::Short { demands } => self.short(demands),
            }
        }
    }

    /// The page set `set` is placed: each of its blocks takes its pages, in demand order, and
    /// the set's request is completed with the blocks its owner still holds. A set the pool does
    /// not wait for is ignored.
    fn placed(&mut self, set: usize, pages: Vec<Page>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let placing = match self.placing.remove(&(set as u64)) {
            Some(p) => p,
            None => return,
        };
        let mut stated: Vec<(u8, u32, Vec<Page>)> = Vec::new();
        let mut at: usize = 0;
        let mut i: usize = 0;
        while i < placing.blocks.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= placing.blocks@.len(),
            decreases placing.blocks@.len() - i,
        {
            let (bid, class, position, count) = placing.blocks[i];
            let mut own: Vec<Page> = Vec::new();
            let mut k: u32 = 0;
            while k < count && at < pages.len()
                invariant
                    0 <= k <= count,
                decreases count - k,
            {
                own.push(pages[at]);
                at = at + 1;
                k = k + 1;
            }
            self.set_block_pages(bid, &own);
            // Only the placement references a block its holder gave up before it was placed.
            if self.block_refs(bid) > 1 {
                stated.push((class, position, own));
            }
            self.reclaim(bid);
            i = i + 1;
        }
        let task = (placing.queue, placing.request);
        match placing.then {
            Continuation::Grow { through } => {
                self.complete(task.0, task.1, Completion::Place { owner: placing.owner, through, blocks: stated });
            }
            Continuation::Copy { completion } => {
                let completion = self.written_to(task, completion);
                self.complete(task.0, task.1, completion);
            }
            Continuation::Task => {
                // The task starts once the last of its page sets is placed, if it still copies.
                if self.copies_find(task).is_some() && !self.waits_placing(task) {
                    self.begin_span(task);
                    self.started.push_back(task);
                }
            }
        }
    }

    /// Opens the handoff span of task `task`, if it has a trace: the bytes its copies write, on
    /// every rank (a page states one rank's part).
    pub(crate) fn begin_span(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).blocks@ == old(self).blocks@,
    {
        let trace = match self.traces_get(task) {
            Some(t) => t,
            None => return,
        };
        let mut bytes: u64 = 0;
        if let Some(idx) = self.copies_find(task) {
            let copies = self.copies.val_at(idx);
            let mut i: usize = 0;
            while i < copies.len()
                invariant
                    self.inv(),
                    0 <= i <= copies@.len(),
                decreases copies@.len() - i,
            {
                let places = self.block_stated(copies[i].write);
                let mut k: usize = 0;
                while k < places.len()
                    invariant
                        0 <= k <= places@.len(),
                    decreases places@.len() - k,
                {
                    let region = places[k].arena as usize;
                    let ranks = if region < self.regions.len() && self.regions[region].part_bytes > 0 {
                        self.regions[region].unit_bytes / self.regions[region].part_bytes
                    } else {
                        1
                    };
                    bytes = super::util::sat_add_u64(bytes, super::util::sat_mul_u64(places[k].bytes, ranks));
                    k = k + 1;
                }
                i = i + 1;
            }
        }
        self.spans.push_back(super::SpanEvent::Begin { trace, bytes });
    }

    /// Whether a page set of task `task` is still to be placed.
    fn waits_placing(&self, task: (QueueId, RequestId)) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.placing.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.placing.keys_spec().len() - i,
        {
            let placing = self.placing.val_at(i);
            if placing.queue == task.0 && placing.request == task.1 {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// The `Copy` completion of task `task` with the places its copies write, in their order.
    fn written_to(&self, task: (QueueId, RequestId), completion: Completion) -> Completion
        requires
            self.inv(),
    {
        let mut to: Vec<Page> = Vec::new();
        if let Some(idx) = self.copies_find(task) {
            let copies = self.copies.val_at(idx);
            let mut i: usize = 0;
            while i < copies.len()
                invariant
                    self.inv(),
                    0 <= i <= copies@.len(),
                decreases copies@.len() - i,
            {
                let places = self.block_stated(copies[i].write);
                let mut k: usize = 0;
                while k < places.len()
                    invariant
                        0 <= k <= places@.len(),
                    decreases places@.len() - k,
                {
                    to.push(places[k]);
                    k = k + 1;
                }
                i = i + 1;
            }
        }
        match completion {
            Completion::Copy { group, keys, from, encodings, parts, .. } => {
                Completion::Copy { group, keys, from, to, encodings, parts }
            }
            other => other,
        }
    }

    /// Records `pages` as the pages of paged block `bid`, and indexes them.
    fn set_block_pages(&mut self, bid: BlockId, pages: &Vec<Page>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
    {
        if bid >= self.blocks.len() {
            return;
        }
        let mut located: Vec<Location> = Vec::with_capacity(pages.len());
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
            decreases pages@.len() - i,
        {
            located.push(Location::Page(pages[i]));
            i = i + 1;
        }
        let mut slot = self.blocks[bid].take();
        if let Some(mut b) = slot {
            if let Some(mut paged) = b.paged {
                paged.pages = located;
                b.paged = Some(paged);
            }
            slot = Some(b);
        }
        self.blocks.set(bid, slot);
        let mut k: usize = 0;
        while k < pages.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.blocks@.len() == old(self).blocks@.len(),
                0 <= k <= pages@.len(),
            decreases pages@.len() - k,
        {
            let _ = self.places.insert((pages[k].arena, pages[k].offset), bid as u64);
            k = k + 1;
        }
    }

    /// A page of page set `set` moved from `from` to `to`: the block that held it there holds it
    /// at `to` from now on.
    fn repointed(&mut self, set: usize, from: Page, to: Location)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let bid = match self.places.remove(&(from.arena, from.offset)) {
            Some(b) => b as usize,
            None => return,
        };
        if bid >= self.blocks.len() {
            return;
        }
        let mut slot = self.blocks[bid].take();
        if let Some(mut b) = slot {
            if let Some(mut paged) = b.paged {
                if paged.set == set {
                    let mut i: usize = 0;
                    while i < paged.pages.len()
                        invariant
                            0 <= i <= paged.pages@.len(),
                        decreases paged.pages@.len() - i,
                    {
                        if at_place(paged.pages[i], from) {
                            paged.pages.set(i, to);
                        }
                        i = i + 1;
                    }
                    if let Location::Page(q) = to {
                        let _ = self.places.insert((q.arena, q.offset), bid as u64);
                    }
                }
                b.paged = Some(paged);
            }
            slot = Some(b);
        }
        self.blocks.set(bid, slot);
    }

    /// The page sets of `demands` found no room: their blocks are given up, and their requests
    /// complete short.
    fn short(&mut self, demands: Vec<arena::Demand>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= demands@.len(),
            decreases demands@.len() - i,
        {
            // The demands of a set are listed one after another: the first of them gives it up.
            if let Some(placing) = self.placing.remove(&(demands[i].block as u64)) {
                let client = placing.queue.0;
                let task = (placing.queue, placing.request);
                let growing = match placing.then {
                    Continuation::Grow { .. } => true,
                    _ => false,
                };
                // A request that copies into the set gives its copies up, and with them what they
                // read and write; a task that would write them never starts. A request asked for
                // several sets responds once, at its first set short.
                let mut answered = growing;
                if !growing {
                    if let Some(copies) = self.copies_remove(task) {
                        answered = true;
                        let mut rest = copies;
                        while rest.len() > 0
                            invariant
                                self.inv(),
                                keeps_outputs(*old(self), *self),
                                self.now == old(self).now,
                                self.regions@.len() == old(self).regions@.len(),
                            decreases rest@.len(),
                        {
                            let copy = rest.remove(0);
                            self.drop_copy(client, copy);
                        }
                    }
                    if self.imports_remove(task).is_some() {
                        let _ = self.responses_remove(task);
                        if let Some(oidx) = self.owners_find(client, placing.owner) {
                            self.owner_set_moving(oidx, false);
                        }
                    }
                }
                let mut k: usize = 0;
                while k < placing.blocks.len()
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        0 <= k <= placing.blocks@.len(),
                    decreases placing.blocks@.len() - k,
                {
                    let (bid, class, position, _) = placing.blocks[k];
                    if growing {
                        self.unlist(client, placing.owner, class, position, bid);
                    }
                    self.reclaim(bid);
                    k = k + 1;
                }
                if answered {
                    self.complete(placing.queue, placing.request, Completion::Shortage { owner: Some(placing.owner) });
                }
            }
            i = i + 1;
        }
    }

    /// Takes private block `bid` out of the owner's table at `(class, position)`, where it still
    /// is, and drops the table's reference to it.
    fn unlist(&mut self, client: ClientId, owner: OwnerId, class: u8, position: u32, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let oidx = match self.owners_find(client, owner) {
            Some(i) => i,
            None => return,
        };
        let listed = if (class as usize) < self.owners.val_at(oidx).tables.len() {
            match table_get(&self.owners.val_at(oidx).tables[class as usize], position) {
                Some(Held::Private(b)) => b == bid,
                _ => false,
            }
        } else {
            false
        };
        if !listed {
            return;
        }
        let mut found = super::Owner { group: GroupId(0), slot: 0, tables: Vec::new(), moving: false };
        self.owners.swap_val(oidx, &mut found);
        let _ = table_remove(&mut found.tables[class as usize], position);
        self.owners.swap_val(oidx, &mut found);
        self.disown_block(bid);
        self.reclaim(bid);
    }

    /// The context classes of session `client` with the arena region of group `group` each, and
    /// the ledger that holds those arenas: `None` when a context class has no single region on the
    /// group, or no one ledger holds every one of their regions. Any session that names an arena
    /// asks its ledger for pages; the ledger asks its lessee's allocator.
    fn shapes(&self, queue: QueueId, group: GroupId) -> (res: Option<Vec<Shape>>)
        requires
            self.inv(),
    {
        let client = queue.0;
        let cidx = self.classes_find(client)?;
        let classes = &self.classes.val_at(cidx).0;
        let mut held: Option<usize> = None;
        let mut out: Vec<Shape> = Vec::new();
        let mut c: usize = 0;
        while c < classes.len() && c < 256
            invariant
                self.inv(),
                0 <= c,
                match held {
                    Some(lidx) => lidx < self.ledgers.keys_spec().len(),
                    None => true,
                },
            decreases classes@.len() - c,
        {
            if let Some(context) = classes[c].context {
                let region = match self.region(client, group, c as u8) {
                    Ok(r) => r,
                    Err(_) => return None,
                };
                let lidx = match held {
                    Some(lidx) => lidx,
                    None => match self.arena_ledger(region) {
                        Some(lidx) => lidx,
                        None => return None,
                    },
                };
                held = Some(lidx);
                if !self.ledgers.val_at(lidx).holds_arena(region as u32) || classes[c].pages.len() == 0 {
                    return None;
                }
                let ledger = *self.ledgers.key_at(lidx);
                out.push(Shape { ledger, class: c as u8, context, pages: copy_shapes(&classes[c].pages), region });
            }
            c = c + 1;
        }
        Some(out)
    }

    /// `Grow`: the step of `group` whose batch `stamp` writes the pages its items need. Every
    /// item's owner must be attached to the group and settled, and need no more bytes than its
    /// arena holds; then each item becomes one page set of the blocks its owner does not hold up
    /// to its positions (an appended context's blocks past the last it holds, an overwritten
    /// context's live page and the checkpoint its reach names), asked of the queue pair's ledger
    /// in item order, each placed whole or not at all. An item that needs no block is placed at
    /// once. A checkpoint is a required page of its set like any other: the step writes it, and
    /// its `Commit` then finds it.
    pub(crate) fn grow(
        &mut self,
        queue: QueueId,
        id: RequestId,
        group: GroupId,
        stamp: u64,
        items: &[(OwnerId, Vec<(u8, u32)>)],
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        if self.groups_find(client, group).is_none() {
            return Err(Cause::Group);
        }
        let shapes = match self.shapes(queue, group) {
            Some(s) => s,
            None => return Err(Cause::Class),
        };
        // Every item is checked before anything changes.
        let mut v: usize = 0;
        while v < items.len()
            invariant
                self.inv(),
                0 <= v <= items@.len(),
            decreases items@.len() - v,
        {
            let owner = items[v].0;
            let reaches = &items[v].1;
            if !reaches_named(&shapes, reaches) {
                return Err(Cause::Class);
            }
            let oidx = match self.settled(client, owner) {
                Ok(i) => i,
                Err(cause) => return Err(cause),
            };
            if self.owners.val_at(oidx).group != group {
                return Err(Cause::Group);
            }
            let mut s: usize = 0;
            while s < shapes.len()
                invariant
                    self.inv(),
                    0 <= s <= shapes@.len(),
                    oidx < self.owners.keys_spec().len(),
                decreases shapes@.len() - s,
            {
                let shape = &shapes[s];
                let reach = reach_of(reaches, shape.class);
                let through = match reach { Some(t) => t, None => 0 };
                let tabled = (shape.class as usize) < self.owners.val_at(oidx).tables.len();
                match shape.context {
                    Context::Appended { positions } => {
                        let (held, need) = if reach.is_some() && tabled {
                            let table = &self.owners.val_at(oidx).tables[shape.class as usize];
                            appended(last_position(table), positions, through)
                        } else {
                            (0, 0)
                        };
                        let bytes = block_bytes(&shape.pages);
                        let fits = if bytes > 0 { self.arena_bytes(shape.region) / bytes } else { u64::MAX };
                        if need > held && need - held > fits {
                            return Err(Cause::Size);
                        }
                        // A position a copy writes for is not grown into (R1).
                        if need > held {
                            if need > u32::MAX as u64
                                || !self.free_positions(client, owner, shape.class, held as u32, (need - held) as u32)
                            {
                                return Err(Cause::Position);
                            }
                        }
                    },
                    Context::Overwritten => {
                        let (live, saved) = if reach.is_some() && tabled {
                            overwritten(&self.owners.val_at(oidx).tables[shape.class as usize], through)
                        } else {
                            (false, false)
                        };
                        // Neither the live page nor the checkpoint is grown into where a copy
                        // writes (R1).
                        if live && !self.free_positions(client, owner, shape.class, 0, 1) {
                            return Err(Cause::Position);
                        }
                        if saved && !self.free_positions(client, owner, shape.class, through, 1) {
                            return Err(Cause::Position);
                        }
                    },
                }
                s = s + 1;
            }
            v = v + 1;
        }

        let mut demands: Vec<arena::Demand> = Vec::new();
        let mut i: usize = 0;
        while i < items.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= items@.len(),
            decreases items@.len() - i,
        {
            let owner = items[i].0;
            let through = reaches_top(&shapes, &items[i].1);
            let set = self.next_set;
            self.next_set = if self.next_set < usize::MAX { self.next_set + 1 } else { 0 };
            let blocks = self.grow_item(queue, owner, group, &shapes, set, &items[i].1, &mut demands);
            if blocks.len() == 0 {
                self.complete(queue, id, Completion::Place { owner, through, blocks: Vec::new() });
            } else {
                let then = Continuation::Grow { through };
                let _ = self.placing.insert(set as u64, Placing { queue, request: id, owner, blocks, then });
            }
            i = i + 1;
        }
        // Every shape's arena is the one ledger's (`shapes`), whichever session's queue pair asks.
        if demands.len() > 0 && shapes.len() > 0 {
            let step = arena::Input::Step { stamp: (client, group, stamp), demands };
            let effects = self.ledger_take(shapes[0].ledger, step);
            self.apply(effects);
        }
        Ok(None)
    }

    /// The blocks one `Grow` item makes for `owner`, in each context class up to the position the
    /// item reaches in it (none in a class it names no reach of), each listed private in the
    /// owner's table and held by the placement too; their demands are appended to `demands` as
    /// page set `set`. An overwritten class grows its live page and the checkpoint its reach
    /// names, each only where the owner holds none.
    fn grow_item(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        group: GroupId,
        shapes: &Vec<Shape>,
        set: usize,
        reaches: &Vec<(u8, u32)>,
        demands: &mut Vec<arena::Demand>,
    ) -> (blocks: Vec<(BlockId, u8, u32, u32)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let mut blocks: Vec<(BlockId, u8, u32, u32)> = Vec::new();
        let memory = self.memory(client, group);
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= s <= shapes@.len(),
            decreases shapes@.len() - s,
        {
            let shape = &shapes[s];
            let class = shape.class;
            let oidx = match self.owners_find(client, owner) {
                Some(i) => i,
                None => return blocks,
            };
            let reach = reach_of(reaches.as_slice(), class);
            let through = match reach { Some(t) => t, None => 0 };
            let tabled = (class as usize) < self.owners.val_at(oidx).tables.len();
            let valid = Validity::In(self.lies_in(shape.region, memory));
            match shape.context {
                Context::Appended { positions } => {
                    let (first, end) = if reach.is_some() && tabled {
                        appended(last_position(&self.owners.val_at(oidx).tables[class as usize]), positions, through)
                    } else {
                        (0, 0)
                    };
                    let mut position = first;
                    while position < end && position <= u32::MAX as u64
                        invariant
                            self.inv(),
                            keeps_outputs(*old(self), *self),
                            self.now == old(self).now,
                            self.regions@.len() == old(self).regions@.len(),
                        decreases end - position,
                    {
                        self.grow_block(client, owner, shape, set, through, valid, position as u32, demands, &mut blocks);
                        position = position + 1;
                    }
                },
                Context::Overwritten => {
                    let (live, saved) = if reach.is_some() && tabled {
                        overwritten(&self.owners.val_at(oidx).tables[class as usize], through)
                    } else {
                        (false, false)
                    };
                    if live {
                        self.grow_block(client, owner, shape, set, through, valid, 0, demands, &mut blocks);
                    }
                    if saved {
                        self.grow_block(client, owner, shape, set, through, valid, through, demands, &mut blocks);
                    }
                },
            }
            s = s + 1;
        }
        blocks
    }

    /// One block of a `Grow` item: a block of `shape`'s class at `position` of the owner's table,
    /// private to the owner and held by the placement too, whose page demands are appended to
    /// `demands` as page set `set` (the item reaching `through` in the class) and which is listed
    /// in `blocks` with its class, position and number of pages.
    fn grow_block(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        shape: &Shape,
        set: usize,
        through: u32,
        valid: Validity,
        position: u32,
        demands: &mut Vec<arena::Demand>,
        blocks: &mut Vec<(BlockId, u8, u32, u32)>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let class = shape.class;
        let pages = &shape.pages;
        let paged = Paged { ledger: shape.ledger, arena: shape.region, set, pages: Vec::new() };
        // The owner's table and the placement each hold the block.
        let bid = self.alloc_paged_block(class, valid, paged);
        if let Some(oidx) = self.owners_find(client, owner) {
            let mut found = super::Owner { group: GroupId(0), slot: 0, tables: Vec::new(), moving: false };
            self.owners.swap_val(oidx, &mut found);
            if (class as usize) < found.tables.len() {
                let _ = table_insert(&mut found.tables[class as usize], position, Held::Private(bid));
            }
            self.owners.swap_val(oidx, &mut found);
        }
        let mut k: usize = 0;
        while k < pages.len()
            invariant
                0 <= k <= pages@.len(),
            decreases pages@.len() - k,
        {
            demands.push(arena::Demand {
                block: set,
                owner,
                context: class as u32,
                position: through,
                arena: shape.region as u32,
                bytes: pages[k].0,
                align: pages[k].1,
                optional: false,
                copy_of: None,
            });
            k = k + 1;
        }
        blocks.push((bid, class, position, pages.len() as u32));
    }

    /// The ledger that holds arena region `region`, if any.
    pub(crate) fn arena_ledger(&self, region: u8) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => idx < self.ledgers.keys_spec().len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.ledgers.keys_spec().len() - i,
        {
            if self.ledgers.val_at(i).holds_arena(region as u32) {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Whether an eviction queue pair `queue` asks reaches the copies in region `region`: the
    /// region is an arena `queue` places (its own ledger's, or one whose lease it holds), or a
    /// region no allocator answers for, whose copies are no scheduler's own.
    pub(crate) fn evicts_in(&self, queue: QueueId, region: u8) -> (yes: bool)
        requires
            self.inv(),
    {
        match self.arena_ledger(region) {
            Some(lidx) => {
                let ledger = self.ledgers.val_at(lidx);
                ledger.owner() == queue || ledger.lessee() == queue
            },
            None => true,
        }
    }

    /// The ledger queue pair `queue` holds the lease of, if any.
    pub(crate) fn lease_find(&self, queue: QueueId) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => idx < self.ledgers.keys_spec().len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.ledgers.keys_spec().len() - i,
        {
            let lessee = self.ledgers.val_at(i).lessee();
            if lessee.0 == queue.0 && lessee.1 == queue.1 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Whether session `client` names arena region `region` as the region of a context class on
    /// one of its groups: it maps the arena.
    fn maps_arena(&self, client: ClientId, region: u8) -> bool
        requires
            self.inv(),
    {
        let cidx = match self.classes_find(client) {
            Some(i) => i,
            None => return false,
        };
        let classes = &self.classes.val_at(cidx).0;
        let mut g: usize = 0;
        while g < self.groups.len()
            invariant
                self.inv(),
                0 <= g,
            decreases self.groups.keys_spec().len() - g,
        {
            if self.groups.key_at(g).0 == client {
                let group = self.groups.val_at(g);
                let mut c: usize = 0;
                while c < classes.len() && c < group.regions.len()
                    invariant
                        0 <= c,
                    decreases classes@.len() - c,
                {
                    if classes[c].context.is_some() && group.regions[c].len() == 1 && group.regions[c][0] == region {
                        return true;
                    }
                    c = c + 1;
                }
            }
            g = g + 1;
        }
        false
    }

    /// `Lease`: queue pair `queue` takes the lease of the ledger that holds arena region `arena`,
    /// as an engine does when it is promoted (a standby after the serving engine, a target at its
    /// switch, the previous epoch at a rollback). Its session must map every arena of the ledger
    /// and the queue pair hold the lease of no other ledger. The previous lessee's open question
    /// and its waiting demands end short ([`arena::Input::Lease`]); its pages stay its blocks',
    /// released as they were, and no block live now is moved from now on.
    pub(crate) fn lease(&mut self, queue: QueueId, arena: u32) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        if arena > 255 {
            return Err(Cause::Class);
        }
        let lidx = match self.arena_ledger(arena as u8) {
            Some(i) => i,
            None => return Err(Cause::Class),
        };
        let ledger = *self.ledgers.key_at(lidx);
        if let Some(other) = self.lease_find(queue) {
            if other != lidx {
                return Err(Cause::Class);
            }
        }
        let arenas = self.ledgers.val_at(lidx).arenas();
        let mut a: usize = 0;
        while a < arenas.len()
            invariant
                self.inv(),
                0 <= a,
            decreases arenas@.len() - a,
        {
            let index = arenas[a].index();
            if index > 255 || !self.maps_arena(queue.0, index as u8) {
                return Err(Cause::Class);
            }
            a = a + 1;
        }
        let effects = self.ledger_take(ledger, arena::Input::Lease { lessee: queue });
        self.apply(effects);
        Ok(Some(Completion::Done))
    }

    /// `Resize`: the quota of arena region `arena` changed to `bytes`, of its part bytes a unit.
    /// It grows as far as its memory space's quota holds; an arena of a ledger shrinks only once
    /// no page reaches past the new end, any other region gives up its free units past it. The
    /// response states the bytes it takes now. Only the queue pair whose ledger holds an arena
    /// resizes it.
    pub(crate) fn resize(&mut self, queue: QueueId, arena: u32, bytes: u64) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        if arena > 255 || (arena as usize) >= self.regions.len() {
            return Err(Cause::Class);
        }
        let region = arena as u8;
        let part = self.regions[region as usize].part_bytes;
        if part == 0 || bytes % part != 0 || bytes / part > u32::MAX as u64 {
            return Err(Cause::Size);
        }
        let wanted = (bytes / part) as u32;
        let owner = self.arena_ledger(region);
        let mut ledger = queue;
        if let Some(lidx) = owner {
            let lessee = self.ledgers.val_at(lidx).lessee();
            if lessee.0 != queue.0 || lessee.1 != queue.1 {
                return Err(Cause::Class);
            }
            ledger = *self.ledgers.key_at(lidx);
        }
        let now = self.regions[region as usize].units();
        if wanted > now {
            let _ = self.grow_region_from_quota(region, wanted - now);
            if owner.is_some() {
                let grown = self.arena_bytes(region);
                let effects = self.ledger_take(ledger, arena::Input::Resize { arena, bytes: grown });
                self.apply(effects);
            }
        } else if wanted < now {
            let end = self.regions[region as usize].tail_of(wanted);
            match owner {
                Some(_) => {
                    let effects = self.ledger_take(ledger, arena::Input::Resize { arena, bytes });
                    self.apply(effects);
                    let taken = match self.ledger_find(ledger) {
                        Some(lidx) => self.ledgers.val_at(lidx).arena_bytes(arena),
                        None => None,
                    };
                    if taken == Some(bytes) {
                        self.shrink_region_to_quota(region, end);
                    }
                }
                None => self.shrink_region_to_quota(region, end),
            }
        }
        Ok(Some(Completion::Resized { bytes: self.arena_bytes(region) }))
    }

    /// New paged blocks of context class `class` for request `request` of queue pair `queue`,
    /// for `owner` of group `group`: one for each entry of `sources`, each page copying the place
    /// its entry names (none when the bytes come from elsewhere), asked of the queue pair's ledger
    /// as one page set placed whole or not at all, whose placement completes the request as `then`
    /// states. Each block is held by the caller and by the placement. `None`, with nothing asked,
    /// when the class has no arena on the group; otherwise the blocks, and the effects of the
    /// ledger's outputs for the caller to carry out once it holds them.
    pub(crate) fn alloc_pages(
        &mut self,
        queue: QueueId,
        request: RequestId,
        (owner, group, class, at): (OwnerId, GroupId, u8, u32),
        sources: &Vec<Option<Vec<Page>>>,
        then: Continuation,
    ) -> (res: Option<(Vec<BlockId>, Vec<Effect>)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).copies == old(self).copies,
    {
        let client = queue.0;
        let shapes = match self.shapes(queue, group) {
            Some(s) => s,
            None => return None,
        };
        let mut found: Option<usize> = None;
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                0 <= s <= shapes@.len(),
                match found {
                    Some(f) => f < shapes@.len(),
                    None => true,
                },
            decreases shapes@.len() - s,
        {
            if shapes[s].class == class {
                found = Some(s);
            }
            s = s + 1;
        }
        let shape = match found {
            Some(s) => &shapes[s],
            None => return None,
        };
        let set = self.next_set;
        self.next_set = if self.next_set < usize::MAX { self.next_set + 1 } else { 0 };
        let valid = Validity::In(self.lies_in(shape.region, self.memory(client, group)));
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut listed: Vec<(BlockId, u8, u32, u32)> = Vec::new();
        let mut demands: Vec<arena::Demand> = Vec::new();
        let mut b: usize = 0;
        while b < sources.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.copies == old(self).copies,
                0 <= b <= sources@.len(),
            decreases sources@.len() - b,
        {
            let paged = Paged { ledger: shape.ledger, arena: shape.region, set, pages: Vec::new() };
            let bid = self.alloc_paged_block(class, valid, paged);
            // The caller holds the block with no ownership of its own: a copy's write.
            self.disown_block(bid);
            let mut k: usize = 0;
            while k < shape.pages.len()
                invariant
                    0 <= k <= shape.pages@.len(),
                    b < sources@.len(),
                decreases shape.pages@.len() - k,
            {
                let copy_of = match &sources[b] {
                    Some(places) if k < places.len() => Some(Location::Page(places[k])),
                    _ => None,
                };
                demands.push(arena::Demand {
                    block: set,
                    owner,
                    context: class as u32,
                    position: at,
                    arena: shape.region as u32,
                    bytes: shape.pages[k].0,
                    align: shape.pages[k].1,
                    optional: false,
                    copy_of,
                });
                k = k + 1;
            }
            blocks.push(bid);
            listed.push((bid, class, at, shape.pages.len() as u32));
            b = b + 1;
        }
        let ledger = shape.ledger;
        let _ = self.placing.insert(set as u64, Placing { queue, request, owner, blocks: listed, then });
        let effects = self.ledger_take(ledger, arena::Input::Step { stamp: (client, group, 0), demands });
        Some((blocks, effects))
    }

    /// Whether class `class` of session `client` holds its blocks as pages: a class of a context
    /// the model declares.
    pub(crate) fn paged_class(&self, client: ClientId, class: u8) -> bool
        requires
            self.inv(),
    {
        match self.class(client, class) {
            Ok(c) => c.context.is_some(),
            Err(_) => false,
        }
    }

    /// Drops one reference to each block of `lists`.
    pub(crate) fn reclaim_all(&mut self, lists: Vec<Vec<BlockId>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut i: usize = 0;
        while i < lists.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= lists@.len(),
            decreases lists@.len() - i,
        {
            let mut k: usize = 0;
            while k < lists[i].len()
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    0 <= i < lists@.len(),
                    0 <= k <= lists@[i as int]@.len(),
                decreases lists@[i as int]@.len() - k,
            {
                self.reclaim(lists[i][k]);
                k = k + 1;
            }
            i = i + 1;
        }
    }

    /// The places of the pages of a block of context class `class` of session `client`, one
    /// after another in the one place `places` names (a host copy holds a block's pages in their
    /// order): `None` unless `places` is one place that holds them all.
    pub(crate) fn split_place(&self, places: &Vec<Page>, client: ClientId, class: u8) -> Option<Vec<Page>>
        requires
            self.inv(),
    {
        if places.len() != 1 {
            return None;
        }
        let whole = places[0];
        let found = match self.class(client, class) {
            Ok(c) => c,
            Err(_) => return None,
        };
        let mut out: Vec<Page> = Vec::with_capacity(found.pages.len());
        let mut used: u64 = 0;
        let mut i: usize = 0;
        while i < found.pages.len()
            invariant
                0 <= i <= found.pages@.len(),
                used <= whole.bytes,
            decreases found.pages@.len() - i,
        {
            let bytes = found.pages[i].0;
            if bytes > whole.bytes - used || whole.offset > u64::MAX - used {
                return None;
            }
            out.push(Page { arena: whole.arena, offset: whole.offset + used, bytes });
            used = used + bytes;
            i = i + 1;
        }
        Some(out)
    }

    /// The end of an allocator's question or of a move, made by consuming its token: given to
    /// the ledger of the queue pair whose allocator was asked.
    pub fn answered(&mut self, answer: Answer)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let effects = self.ledger_take(answer.ledger, answer.input);
        self.apply(effects);
        if answer.vacated.len() > 0 {
            let mut freed: Vec<Output> = Vec::new();
            freed.push(Output::Freed { queue: answer.owner, pages: answer.vacated });
            self.ask(freed);
        }
        self.settle();
    }

    /// `Instance`: a new allocator instance answers the queue pair from now on.
    pub(crate) fn instance(&mut self, queue: QueueId) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ledger = match self.lease_find(queue) {
            Some(lidx) => *self.ledgers.key_at(lidx),
            None => return Err(Cause::Group),
        };
        let effects = self.ledger_take(ledger, arena::Input::Instance);
        self.apply(effects);
        Ok(Some(Completion::Done))
    }

    /// Gives up the pages of paged block `block` to its ledger: its last reference is gone, and
    /// every step that may read it ended (the pool waited for their stamps), so its bytes are
    /// due at once; the input that gave them up returns them ([`Self::return_due`]).
    pub(crate) fn release_pages(&mut self, paged: Option<Paged>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        if let Some(paged) = paged {
            let mut pages: Vec<Page> = Vec::new();
            let mut i: usize = 0;
            while i < paged.pages.len()
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@ == old(self).regions@,
                    self.groups == old(self).groups,
                    self.blocks@ == old(self).blocks@,
                    0 <= i <= paged.pages@.len(),
                decreases paged.pages@.len() - i,
            {
                if let Location::Page(p) = paged.pages[i] {
                    pages.push(p);
                    let _ = self.places.remove(&(p.arena, p.offset));
                }
                i = i + 1;
            }
            if pages.len() > 0 {
                // A release makes no placement, move end or shortage.
                let _ = self.ledger_take(
                    paged.ledger,
                    arena::Input::Release { block: paged.set, pages, after: Vec::new() },
                );
            }
        }
    }

    /// Gives every ledger the `completed` word of group `(client, group)`: retired bytes whose
    /// readers it reaches return, a shortage episode waiting for them asks again, and a ledger
    /// with no question open asks for the moves its allocator wants on its own.
    pub(crate) fn advance_ledgers(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut queues: Vec<QueueId> = Vec::new();
        let mut i: usize = 0;
        while i < self.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.ledgers.keys_spec().len() - i,
        {
            queues.push(*self.ledgers.key_at(i));
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < queues.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= k <= queues@.len(),
            decreases queues@.len() - k,
        {
            let effects = self.ledger_take(queues[k], arena::Input::Advance { client, group, completed });
            self.apply(effects);
            k = k + 1;
        }
        self.retire_ledgers(None);
    }

    /// Returns to their allocators the retired bytes no step can read any more: every ledger
    /// reads the word of the pool's first group again, or with no group one of its own words,
    /// which raises no word (a word of 0 a ledger does not hold yet is no batch's end) and
    /// returns each retirement whose readers are all reached.
    ///
    /// A handler that gives up a block's last reference (a release, an eviction, a detach, a
    /// lend whose lease passes) retires its pages under stamps already reached
    /// ([`Self::release_pages`]), so they are due at once. A ledger returns them only on an
    /// `Advance`, and the backend delivers one only when a `completed` word moves: without this
    /// they would wait for the next batch to end, which a request alone and short of room, whose
    /// step waits for those very pages, never starts.
    pub(crate) fn return_due(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        if self.groups.len() > 0 {
            let (client, group) = *self.groups.key_at(0);
            let completed = self.groups.val_at(0).completed;
            self.advance_ledgers(client, group, completed);
            return;
        }
        // No session is open (a lost engine's import gave up its pages after every session
        // closed): each ledger reads one of its own words again, which raises none.
        let mut words: Vec<(QueueId, arena::Stamp)> = Vec::new();
        let mut i: usize = 0;
        while i < self.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.ledgers.keys_spec().len() - i,
        {
            if let Some(word) = self.ledgers.val_at(i).first_word() {
                words.push((*self.ledgers.key_at(i), word));
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < words.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= k <= words@.len(),
            decreases words@.len() - k,
        {
            let (queue, (client, group, completed)) = words[k];
            let effects = self.ledger_take(queue, arena::Input::Advance { client, group, completed });
            self.apply(effects);
            k = k + 1;
        }
        self.retire_ledgers(None);
    }

    /// Whether a session open beside `closing` maps an arena of the ledger at `lidx`: it may take
    /// the ledger's lease, so the ledger stays while it is open.
    fn mapped_by_open(&self, lidx: usize, closing: Option<ClientId>) -> bool
        requires
            self.inv(),
            lidx < self.ledgers.keys_spec().len(),
    {
        let arenas = self.ledgers.val_at(lidx).arenas();
        let mut s: usize = 0;
        while s < self.sessions.len()
            invariant
                self.inv(),
                0 <= s,
            decreases self.sessions.keys_spec().len() - s,
        {
            let client = *self.sessions.key_at(s);
            let other = match closing {
                Some(c) => c != client,
                None => true,
            };
            if other {
                let mut a: usize = 0;
                while a < arenas.len()
                    invariant
                        self.inv(),
                        0 <= a,
                    decreases arenas@.len() - a,
                {
                    let index = arenas[a].index();
                    if index <= 255 && self.maps_arena(client, index as u8) {
                        return true;
                    }
                    a = a + 1;
                }
            }
            s = s + 1;
        }
        false
    }

    /// The ledgers that leave: of a closed session, or of `client` as its session closes, each
    /// once it holds nothing and no other open session maps its arenas. A closed session's
    /// ledger outlives it while blocks of its arenas are held (cached or pinned by other
    /// sessions), so that their release still returns their bytes; its frees go to no
    /// allocator.
    pub(crate) fn retire_ledgers(&mut self, client: Option<ClientId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut queues: Vec<QueueId> = Vec::new();
        let mut q: usize = 0;
        while q < self.ledgers.len()
            invariant
                self.inv(),
                0 <= q,
            decreases self.ledgers.keys_spec().len() - q,
        {
            let queue = *self.ledgers.key_at(q);
            // A ledger goes with its lessee's session, whichever session's admission made it.
            let lessee = self.ledgers.val_at(q).lessee();
            let closed = match client {
                Some(c) => lessee.0 == c,
                None => self.sessions_find(lessee.0).is_none(),
            };
            // It stays while a session that maps its arenas is open: that session takes its
            // lease (`Lease`).
            if closed && self.ledgers.val_at(q).holds_nothing() && !self.mapped_by_open(q, client) {
                queues.push(queue);
            }
            q = q + 1;
        }
        let mut r: usize = 0;
        while r < queues.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= r <= queues@.len(),
            decreases queues@.len() - r,
        {
            let _ = self.ledgers.remove(&queues[r]);
            r = r + 1;
        }
    }
}

} // verus!

impl Allocate {
    /// The queue pair whose allocator is asked.
    pub fn owner(&self) -> QueueId {
        self.question.owner()
    }

    /// The question's number, which the allocator's answer names.
    pub fn id(&self) -> u64 {
        self.question.id()
    }

    /// The pages asked, in order.
    pub fn demands(&self) -> &[arena::Demand] {
        self.question.demands()
    }

    /// Every place the queue pair's arenas hold, for an allocator instance that answers its first
    /// question.
    pub fn held(&self) -> Option<&[Page]> {
        self.question.held()
    }

    /// The question as its queue-pair completion states it.
    pub fn stated(&self) -> Completion {
        Completion::Ask {
            question: self.id(),
            migrate: false,
            demands: self.demands().iter().map(arena::Demand::stated).collect(),
            held: self.held().map(<[Page]>::to_vec),
        }
    }

    /// The allocator's offsets for the demands, in order: answering consumes the question.
    pub fn answer(self, offsets: Vec<Option<u64>>) -> super::Input {
        let owner = self.owner();
        super::Input::Answer(Answer {
            ledger: self.ledger,
            owner,
            input: self.question.answer(offsets),
            vacated: Vec::new(),
        })
    }
}

impl Migrate {
    /// The queue pair whose allocator is asked.
    pub fn owner(&self) -> QueueId {
        self.question.owner()
    }

    /// The question's number, which the allocator's answer names.
    pub fn id(&self) -> u64 {
        self.question.id()
    }

    /// The pages `allocate` left without room; none when the allocator is asked at a step's end.
    pub fn unplaced(&self) -> &[arena::Demand] {
        self.question.unplaced()
    }

    /// The question as its queue-pair completion states it.
    pub fn stated(&self) -> Completion {
        Completion::Ask {
            question: self.id(),
            migrate: true,
            demands: self.unplaced().iter().map(arena::Demand::stated).collect(),
            held: None,
        }
    }

    /// The allocator's moves, in the order it wants them carried out: answering consumes the
    /// question. The moves are composed before the ledger checks them ([`composed`]).
    pub fn answer(self, moves: Vec<(Page, Location)>) -> super::Input {
        let owner = self.owner();
        let (copies, vacated) = composed(moves);
        super::Input::Answer(Answer {
            ledger: self.ledger,
            owner,
            input: self.question.answer(copies),
            vacated,
        })
    }
}

/// The moves of one answer as copies, and the places they vacate on the way: a move of a page
/// that an earlier move of the answer brings to its place continues that move, so the page is
/// copied once, from its first place to its last, and a page brought back to its first place is
/// not copied. The allocator states its moves in the order it wants them carried out, each from
/// where the moves before it left the page; the ledger moves a page in flight no further, so a
/// later move of a page that is still arriving at its place becomes part of the move that brings
/// it there. The places the page passes through are never written: the allocator, which takes
/// back the source of every move it named, takes them back at once.
fn composed(moves: Vec<(Page, Location)>) -> (Vec<(Page, Location)>, Vec<Page>) {
    // The moves so far, in order, and the index of the move that brings a page to each place.
    let mut copies: Vec<Option<(Page, Location)>> = Vec::with_capacity(moves.len());
    let mut vacated: Vec<Page> = Vec::new();
    let mut arriving: std::collections::BTreeMap<(u32, u64, u64), usize> =
        std::collections::BTreeMap::new();
    for (page, to) in moves {
        let at = (page.arena, page.offset, page.bytes);
        // A place arriving names the move that is still bringing its page there.
        match arriving
            .remove(&at)
            .and_then(|index| copies[index].map(|(first, _)| (index, first)))
        {
            Some((index, first)) => {
                vacated.push(page);
                if to == Location::Page(first) {
                    copies[index] = None;
                } else {
                    copies[index] = Some((first, to));
                    if let Location::Page(last) = to {
                        arriving.insert((last.arena, last.offset, last.bytes), index);
                    }
                }
            }
            None => {
                if let Location::Page(last) = to {
                    arriving.insert((last.arena, last.offset, last.bytes), copies.len());
                }
                copies.push(Some((page, to)));
            }
        }
    }
    (copies.into_iter().flatten().collect(), vacated)
}

impl Move {
    /// The queue pair whose allocator named the move, the ledger's lessee then: its workers
    /// carry the move out and report its end, whoever holds the lease since.
    pub fn owner(&self) -> QueueId {
        self.inner.owner()
    }

    /// The move's number, which its end names.
    pub fn id(&self) -> u64 {
        self.inner.id()
    }

    /// The page that moves.
    pub fn page(&self) -> Page {
        self.inner.page()
    }

    /// Where it goes.
    pub fn to(&self) -> Location {
        self.inner.to()
    }

    /// The batches of the owner's session stated to write the page when the move was accepted:
    /// the copy starts after them.
    pub fn after(&self) -> Stamps {
        self.inner
            .after()
            .iter()
            .filter(|stamp| stamp.0 == self.owner().0)
            .map(|stamp| (stamp.1, stamp.2))
            .collect()
    }

    /// The move as its queue-pair completion states it.
    pub fn stated(&self) -> Completion {
        Completion::Move {
            id: self.id(),
            page: self.page(),
            to: self.to(),
            after: self.after(),
        }
    }

    /// The move ended, `ok` when it was carried out, with `after` the stamps of the last batches
    /// of the owner's session launched with the page's old place: reporting consumes the move.
    pub fn finished(self, ok: bool, after: Stamps) -> super::Input {
        let owner = self.owner();
        let after = after
            .into_iter()
            .map(|(group, sequence)| (owner.0, group, sequence))
            .collect();
        super::Input::Answer(Answer {
            ledger: self.ledger,
            owner,
            input: self.inner.finished(ok, after),
            vacated: Vec::new(),
        })
    }
}

impl BufferPool {
    /// The tokens of every question the ledgers have open and every move they have in flight
    /// ([`arena::Arenas::outstanding`]), for a backend that resumes the pool from an image
    /// ([`BufferPool::resume`]).
    pub(crate) fn outstanding(&self) -> Vec<Output> {
        let mut outstanding = Vec::new();
        for (name, ledger) in self.ledgers.iter() {
            for output in ledger.outstanding() {
                match output {
                    arena::Output::Allocate(question) => {
                        outstanding.push(Output::Allocate(Allocate {
                            ledger: *name,
                            question,
                        }));
                    }
                    arena::Output::Migrate(question) => {
                        outstanding.push(Output::Migrate(Migrate {
                            ledger: *name,
                            question,
                        }));
                    }
                    // A move made before the lease passed is carried out by the workers of the
                    // lessee that named it, which the image states: its token goes back to them.
                    arena::Output::Move(inner) => outstanding.push(Output::Move(Move {
                        ledger: *name,
                        inner,
                    })),
                    _ => {}
                }
            }
        }
        outstanding
    }
}
