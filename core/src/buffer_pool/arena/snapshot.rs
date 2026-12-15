//! Portable snapshot serialization, verified restoration, and outstanding tokens for [`Arenas`].

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::storage::{Location, Medium, Page};

#[cfg(verus_keep_ghost)]
use super::extents;
use super::extents::Extents;
use super::invariants::*;
use super::types::*;
use super::{Arenas, BlockId, QueueId};

verus! {

// ---------------------------------------------------------------------------------------------
// The ledger as an image states it
// ---------------------------------------------------------------------------------------------

/// One arena of a ledger as an image states it: its number, medium and bytes, and the ranges it
/// holds, in order of offset.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub(crate) struct ArenaSnapshot {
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
pub(crate) struct LedgerSnapshot {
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
    pub pending: Vec<Vec<(BlockId, Demand)>>,
    pub pending_publishes: Vec<Vec<(BlockId, Demand)>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
    /// Whether a step-end `Advance` arrived while a question other than `migrate` was open, so
    /// that the next question to close opens the step's `migrate` ahead of the waiting publishes
    /// (`Arenas::pending_migrate`): a pool restored from the image asks what the imaged pool
    /// would have asked. `None` in an image of format 21, which has no such field: the field is
    /// then left out of the encoding, and a ledger restored from it has no `migrate` pending
    /// (`crate::buffer_pool::Snapshot::express`).
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub pending_migrate: Option<bool>,
    /// The flight ids in `flights` that are zero-copy page-table repoints (`Flight::repoint`),
    /// kept out-of-band so positional `Flight` serialization stays compatible with older snapshot
    /// formats. `None` when no repoint flight is active or in older formats.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub repoints: Option<Vec<u64>>,
}

/// A question as a ledger's state compares it: each list by its values.
#[cfg(verus_keep_ghost)]
pub(crate) ghost enum QuestionState {
    Idle,
    Allocate { id: u64, demands: Seq<(BlockId, Demand)>, second: bool },
    Migrate { id: u64, unplaced: Seq<(BlockId, Demand)>, retry: Seq<(BlockId, Demand)> },
    Waiting { retry: Seq<(BlockId, Demand)>, flights: Seq<u64>, retirements: Seq<u64> },
    Publish { id: u64, demands: Seq<(BlockId, Demand)> },
}

/// What an image keeps of a ledger, each list by its values: every field of its abstraction but
/// the outputs, and each arena without its owner, which is the ledger's.
#[cfg(verus_keep_ghost)]
pub(crate) ghost struct LedgerState {
    pub owner: QueueId,
    pub tag: u8,
    pub lessee: QueueId,
    pub names: ISet<(BlockId, QueueId)>,
    pub lessee_open: bool,
    pub arenas: Seq<(u32, Medium, u64, Seq<Held>)>,
    pub completed: Seq<Stamp>,
    pub writers: Seq<Stamp>,
    pub retirements: Seq<(u64, Seq<Stamp>, Option<QueueId>)>,
    pub flights: Seq<(u64, BlockId, Page, Location, u64, Option<Seq<Stamp>>, QueueId, bool, bool)>,
    pub question: QuestionState,
    pub pending: Seq<Seq<(BlockId, Demand)>>,
    pub pending_publishes: Seq<Seq<(BlockId, Demand)>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
}

pub(crate) open spec fn question_state(q: Question) -> QuestionState {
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

pub(crate) open spec fn retirement_state(r: Retirement) -> (u64, Seq<Stamp>, Option<QueueId>) {
    (r.id, r.readers@, r.mover)
}

pub(crate) open spec fn released_state(r: Option<Vec<Stamp>>) -> Option<Seq<Stamp>> {
    match r {
        Some(v) => Some(v@),
        None => None,
    }
}

pub(crate) open spec fn flight_state(f: Flight) -> (u64, BlockId, Page, Location, u64, Option<Seq<Stamp>>, QueueId, bool, bool) {
    (f.id, f.block, f.from, f.to, f.align, released_state(f.released), f.owner, f.external, f.repoint)
}

pub(crate) open spec fn snapshot_flight_repoint(f: Flight, repoints: Option<Vec<u64>>) -> bool {
    f.repoint || match repoints {
        Some(rs) => rs@.contains(f.id),
        None => false,
    }
}

pub(crate) open spec fn snapshot_flight_state(
    f: Flight,
    repoints: Option<Vec<u64>>,
) -> (u64, BlockId, Page, Location, u64, Option<Seq<Stamp>>, QueueId, bool, bool) {
    (
        f.id,
        f.block,
        f.from,
        f.to,
        f.align,
        released_state(f.released),
        f.owner,
        f.external,
        snapshot_flight_repoint(f, repoints),
    )
}

pub(crate) open spec fn arena_state(a: ArenaView) -> (u32, Medium, u64, Seq<Held>) {
    (a.index, a.medium, a.bytes, a.held)
}

pub(crate) open spec fn arena_snapshot_state(a: ArenaSnapshot) -> (u32, Medium, u64, Seq<Held>) {
    (a.index, a.medium, a.bytes, a.held@)
}

pub(crate) open spec fn demands_state(d: Vec<(BlockId, Demand)>) -> Seq<(BlockId, Demand)> {
    d@
}

/// The names of a ledger as pairs of a block and a queue pair that names it.
pub(crate) open spec fn names_state(names: Map<BlockId, Vec<QueueId>>) -> ISet<(BlockId, QueueId)> {
    ISet::new(|e: (BlockId, QueueId)| names_has(names, e.0, e.1))
}

/// The state of a ledger's abstraction.
pub(crate) open spec fn ledger_state(v: ArenasView) -> LedgerState {
    LedgerState {
        owner: v.owner,
        tag: v.tag,
        lessee: v.lessee,
        names: names_state(v.names),
        lessee_open: v.lessee_open,
        arenas: v.arenas.map_values(|a: ArenaView| arena_state(a)),
        completed: v.completed,
        writers: v.writers,
        retirements: v.retirements.map_values(|r: Retirement| retirement_state(r)),
        flights: v.flights.map_values(|f: Flight| flight_state(f)),
        question: question_state(v.question),
        pending: v.pending.map_values(|d: Vec<(BlockId, Demand)>| demands_state(d)),
        pending_publishes: v.pending_publishes.map_values(|d: Vec<(BlockId, Demand)>| demands_state(d)),
        fresh: v.fresh,
        next_id: v.next_id,
        refusals: v.refusals,
    }
}

impl LedgerSnapshot {
    /// The ledger's state the snapshot states.
    pub(crate) open spec fn state(&self) -> LedgerState {
        LedgerState {
            owner: self.owner,
            tag: self.tag,
            lessee: self.lessee,
            names: ISet::new(|e: (BlockId, QueueId)| self.names@.contains(e)),
            lessee_open: self.lessee_open,
            arenas: self.arenas@.map_values(|a: ArenaSnapshot| arena_snapshot_state(a)),
            completed: self.completed@,
            writers: self.writers@,
            retirements: self.retirements@.map_values(|r: Retirement| retirement_state(r)),
            flights: self.flights@.map_values(|f: Flight| snapshot_flight_state(f, self.repoints)),
            question: question_state(self.question),
            pending: self.pending@.map_values(|d: Vec<(BlockId, Demand)>| demands_state(d)),
            pending_publishes: self.pending_publishes@.map_values(|d: Vec<(BlockId, Demand)>| demands_state(d)),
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

fn copy_flight(f: &Flight, repoint: bool) -> (g: Flight)
    ensures
        flight_state(g) == (
            f.id,
            f.block,
            f.from,
            f.to,
            f.align,
            released_state(f.released),
            f.owner,
            f.external,
            repoint,
        ),
{
    let released = match &f.released {
        Some(readers) => Some(copy_stamps(readers)),
        None => None,
    };
    Flight {
        id: f.id,
        block: f.block,
        from: f.from,
        to: f.to,
        align: f.align,
        released,
        owner: f.owner,
        external: f.external,
        repoint,
    }
}

fn is_repoint_id(repoints: &Option<Vec<u64>>, id: u64) -> (yes: bool)
    ensures
        yes == match *repoints {
            Some(rs) => rs@.contains(id),
            None => false,
        },
{
    match repoints {
        Some(rs) => contains_id(rs, id),
        None => false,
    }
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
            0 <= j < v.flights.len() && (#[trigger] v.flights[j]).id == move_id
                && !v.flights[j].repoint
                && v.flights[j].to == Location::Page(page_of(v.arenas[a].index, v.arenas[a].held[k])),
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
    pub(crate) fn restore(image: &LedgerSnapshot) -> (res: Option<Arenas>)
        ensures
            match res {
                Some(m) => m.wf()
                    && m.spec_ledger() == (image.owner, image.tag)
                    && ledger_state(m.view()) == image.state()
                    && forall|idx: u32, h: Held| !m.unheld_contains_spec(idx, h),
                None => true,
            },
    {
        let owner = image.owner;
        let tag = image.tag;
        let mut arenas: Vec<ArenaState> = Vec::new();
        let mut a: usize = 0;
        while a < image.arenas.len()
            invariant
                0 <= a <= image.arenas@.len(),
                arenas@.len() == a,
                forall|x: int| 0 <= x < a ==> {
                    &&& arena_wf((#[trigger] arenas@[x]).held@, arenas@[x].bytes)
                    &&& arena_state(arenas@[x].view()) == arena_snapshot_state(image.arenas@[x])
                    &&& forall|h: Held| !arenas@[x].held.unheld_contains_spec(h)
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

        let mut flights: DenseMap<u64, Flight> = DenseMap::new();
        let mut f: usize = 0;
        while f < image.flights.len()
            invariant
                0 <= f <= image.flights@.len(),
                flights.wf(),
                flights.keys_spec().len() == f,
                flights.vals_spec().len() == f,
                forall|x: int| 0 <= x < f ==> (#[trigger] flights.keys_spec()[x]) == flights.vals_spec()[x].id,
                forall|x: int| 0 <= x < f ==> flight_state(#[trigger] flights.vals_spec()[x]) == snapshot_flight_state(image.flights@[x], image.repoints),
            decreases image.flights@.len() - f,
        {
            let repoint = image.flights[f].repoint || is_repoint_id(&image.repoints, image.flights[f].id);
            let fl = copy_flight(&image.flights[f], repoint);
            if flights.contains_key(&fl.id) {
                return None;
            }
            let ghost pre_keys = flights.keys_spec();
            let ghost pre_vals = flights.vals_spec();
            let _prev = flights.insert(fl.id, fl);
            proof {
                reveal(crate::collections::dense_insert_vals_spec);
                assert(_prev.is_none());
                assert(flights.keys_spec() =~= pre_keys.push(fl.id));
                assert(flights.vals_spec() =~= pre_vals.push(fl));
                assert forall|x: int| 0 <= x < f + 1 implies (#[trigger] flights.keys_spec()[x]) == flights.vals_spec()[x].id by {
                    if x < f {
                        assert(flights.keys_spec()[x] == pre_keys[x]);
                        assert(flights.vals_spec()[x] == pre_vals[x]);
                    }
                };
                assert forall|x: int| 0 <= x < f + 1 implies flight_state(#[trigger] flights.vals_spec()[x]) == snapshot_flight_state(image.flights@[x], image.repoints) by {
                    if x < f {
                        assert(flights.vals_spec()[x] == pre_vals[x]);
                    }
                };
            }
            f = f + 1;
        }

        let mut pending: FifoQueue<Vec<(BlockId, Demand)>> = FifoQueue::new();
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

        let mut pending_publishes: FifoQueue<Vec<(BlockId, Demand)>> = FifoQueue::new();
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

        let mut all_flight_pages: DenseMap<(u32, u64, u64), u64> = DenseMap::new();
        let mut external_flight_pages: DenseMap<(u32, u64, u64), u8> = DenseMap::new();
        let mut fi: usize = 0;
        while fi < flights.len()
            invariant
                flights.wf(),
                0 <= fi <= flights.vals_spec().len(),
                all_flight_pages.wf(),
                external_flight_pages.wf(),
                forall|k: (u32, u64, u64)| #[trigger] all_flight_pages.map_view().dom().contains(k) <==> (
                    exists|j: int| 0 <= j < fi && spec_page_key((#[trigger] flights.vals_spec()[j]).from) == k
                ),
                forall|j: int| 0 <= j < fi ==>
                    all_flight_pages.map_view()[spec_page_key((#[trigger] flights.vals_spec()[j]).from)] == flights.vals_spec()[j].id,
                forall|k: (u32, u64, u64)| #[trigger] external_flight_pages.map_view().dom().contains(k) <==> (
                    exists|j: int| 0 <= j < fi && (#[trigger] flights.vals_spec()[j]).external && spec_page_key(flights.vals_spec()[j].from) == k
                ),
            decreases flights.vals_spec().len() - fi,
        {
            let fl = flights.val_at(fi);
            let k = page_key(fl.from);
            let fl_id = fl.id;
            let ext = fl.external;
            if all_flight_pages.contains_key(&k) {
                return None;
            }
            let ghost pre_all = all_flight_pages.map_view();
            let _ = all_flight_pages.insert(k, fl_id);
            if ext {
                let _ = external_flight_pages.insert(k, 1u8);
            }
            proof {
                assert forall|x: (u32, u64, u64)| #[trigger] all_flight_pages.map_view().dom().contains(x) <==> (
                    exists|j: int| 0 <= j < fi + 1 && spec_page_key((#[trigger] flights.vals_spec()[j]).from) == x
                ) by {
                    if x == k {
                        assert(flights.vals_spec()[fi as int].from == flights.vals_spec()[fi as int].from);
                    } else if exists|j: int| 0 <= j < fi + 1 && spec_page_key((#[trigger] flights.vals_spec()[j]).from) == x {
                        let j = choose|j: int| 0 <= j < fi + 1 && spec_page_key((#[trigger] flights.vals_spec()[j]).from) == x;
                        assert(j < fi);
                    }
                };
                assert forall|j: int| 0 <= j < fi + 1 implies
                    all_flight_pages.map_view()[spec_page_key((#[trigger] flights.vals_spec()[j]).from)] == flights.vals_spec()[j].id
                by {
                    if j < fi {
                        let jk = spec_page_key(flights.vals_spec()[j].from);
                        assert(pre_all.dom().contains(jk));
                        assert(jk != k);
                        assert(all_flight_pages.map_view()[jk] == pre_all[jk]);
                    }
                };
                assert forall|x: (u32, u64, u64)| #[trigger] external_flight_pages.map_view().dom().contains(x) <==> (
                    exists|j: int| 0 <= j < fi + 1 && (#[trigger] flights.vals_spec()[j]).external && spec_page_key(flights.vals_spec()[j].from) == x
                ) by {
                    if ext && x == k {
                        assert(flights.vals_spec()[fi as int].external);
                    } else if exists|j: int| 0 <= j < fi + 1 && (#[trigger] flights.vals_spec()[j]).external && spec_page_key(flights.vals_spec()[j].from) == x {
                        let j = choose|j: int| 0 <= j < fi + 1 && (#[trigger] flights.vals_spec()[j]).external && spec_page_key(flights.vals_spec()[j].from) == x;
                        assert(j < fi);
                    }
                };
            }
            fi = fi + 1;
        }

        let mut publish_demand_counts: DenseMap<(u32, u64, u64), u64> = DenseMap::new();
        proof {
            reveal(spec_publish_index_wf);
            assert(pending_publishes.view().subrange(0, 0) =~= Seq::<Vec<(BlockId, Demand)>>::empty());
        }
        if let Question::Publish { demands, .. } = &question {
            super::publish::index_demands_into(
                &mut publish_demand_counts,
                demands,
                Ghost(Question::Idle),
                Ghost(Seq::empty()),
            );
            proof {
                reveal(spec_publish_index_wf);
                assert forall|k: (u32, u64, u64)| {
                    let c = spec_question_page_count(question, k)
                        + spec_batches_page_count(pending_publishes.view().subrange(0, 0), k);
                    &&& (c > 0 ==> #[trigger] publish_demand_counts.map_view().dom().contains(k))
                    &&& (publish_demand_counts.map_view().dom().contains(k) ==> publish_demand_counts.map_view()[k] > 0)
                    &&& (publish_demand_counts.map_view().dom().contains(k) && publish_demand_counts.map_view()[k] < u64::MAX ==> publish_demand_counts.map_view()[k] as nat == c)
                    &&& (!publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                } by {
                    assert(spec_question_page_count(Question::Idle, k) == 0);
                    assert(spec_question_page_count(question, k) == spec_demands_page_count(demands@, k));
                    assert(spec_batches_page_count(pending_publishes.view().subrange(0, 0), k) == 0);
                };
            }
        } else {
            proof {
                reveal(spec_publish_index_wf);
                assert forall|k: (u32, u64, u64)| {
                    let c = spec_question_page_count(question, k)
                        + spec_batches_page_count(pending_publishes.view().subrange(0, 0), k);
                    &&& (c > 0 ==> #[trigger] publish_demand_counts.map_view().dom().contains(k))
                    &&& (publish_demand_counts.map_view().dom().contains(k) ==> publish_demand_counts.map_view()[k] > 0)
                    &&& (publish_demand_counts.map_view().dom().contains(k) && publish_demand_counts.map_view()[k] < u64::MAX ==> publish_demand_counts.map_view()[k] as nat == c)
                    &&& (!publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                } by {
                    assert(spec_question_page_count(question, k) == 0);
                    assert(spec_batches_page_count(pending_publishes.view().subrange(0, 0), k) == 0);
                };
            }
        }
        let pp_len = pending_publishes.len();
        let mut ppi: usize = 0;
        while ppi < pp_len
            invariant
                0 <= ppi <= pp_len,
                pp_len == pending_publishes.view().len(),
                pending_publishes.wf(),
                publish_demand_counts.wf(),
                spec_publish_index_wf(
                    question,
                    pending_publishes.view().subrange(0, ppi as int),
                    publish_demand_counts.map_view(),
                ),
            decreases pp_len - ppi,
        {
            if let Some(batch) = pending_publishes.get(ppi) {
                let ghost prefix = pending_publishes.view().subrange(0, ppi as int);
                super::publish::index_demands_into(
                    &mut publish_demand_counts,
                    batch,
                    Ghost(question),
                    Ghost(prefix),
                );
                proof {
                    reveal(spec_publish_index_wf);
                    let next_prefix = pending_publishes.view().subrange(0, ppi as int + 1);
                    assert(next_prefix =~= prefix.push(*batch));
                    assert forall|k: (u32, u64, u64)| {
                        let c = spec_question_page_count(question, k)
                            + spec_batches_page_count(next_prefix, k);
                        &&& (c > 0 ==> #[trigger] publish_demand_counts.map_view().dom().contains(k))
                        &&& (publish_demand_counts.map_view().dom().contains(k) ==> publish_demand_counts.map_view()[k] > 0)
                        &&& (publish_demand_counts.map_view().dom().contains(k) && publish_demand_counts.map_view()[k] < u64::MAX ==> publish_demand_counts.map_view()[k] as nat == c)
                        &&& (!publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                    } by {
                        lemma_batches_page_count_push(prefix, *batch, k);
                    };
                }
            }
            ppi = ppi + 1;
        }
        let mut late: DenseMap<BlockId, ()> = DenseMap::new();
        let mut li: usize = 0;
        while li < image.late.len()
            invariant
                0 <= li <= image.late@.len(),
                late.wf(),
            decreases image.late@.len() - li,
        {
            let _ = late.insert(image.late[li], ());
            li = li + 1;
        }
        let mut late_retired: DenseMap<(u32, u64, u64), ()> = DenseMap::new();
        let mut lri: usize = 0;
        while lri < image.late_retired.len()
            invariant
                0 <= lri <= image.late_retired@.len(),
                late_retired.wf(),
            decreases image.late_retired@.len() - lri,
        {
            let _ = late_retired.insert(page_key(image.late_retired[lri]), ());
            lri = lri + 1;
        }
        proof {
            assert(pending_publishes.view().subrange(0, pp_len as int) =~= pending_publishes.view());
            reveal(page_pins_wf);
            reveal(spec_flights_map_wf);
            reveal(spec_flight_index_wf);
        }

        let m = Arenas {
            owner,
            tag,
            lessee: image.lessee,
            names,
            page_pins: DenseMap::new(),
            all_flight_pages,
            external_flight_pages,
            publish_demand_counts,
            lessee_open: image.lessee_open,
            late,
            late_retired,
            arenas,
            completed: copy_stamps(&image.completed),
            writers: copy_stamps(&image.writers),
            retirements,
            flights,
            question,
            pending,
            pending_publishes,
            pending_migrate: match image.pending_migrate {
                Some(pending) => pending,
                None => false,
            },
            fresh: image.fresh,
            next_id: image.next_id,
            refusals: image.refusals,
            outputs: FifoQueue::new(),
        };
        proof {
            let v = m.view();
            assert forall|x: int| 0 <= x < v.arenas.len() implies {
                &&& arena_wf((#[trigger] v.arenas[x]).held, v.arenas[x].bytes)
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
        requires
            self.flights.wf(),
            self.flights.keys_spec().len() == self.flights.vals_spec().len(),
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
                fs.wf(),
                fs.keys_spec().len() == fs.vals_spec().len(),
                0 <= j <= fs.vals_spec().len(),
                forall|x: int| 0 <= x < j ==> (#[trigger] fs.vals_spec()[x]).id < next,
                forall|x: int, y: int|
                    #![trigger fs.vals_spec()[x], fs.vals_spec()[y]]
                    0 <= x < y < j ==> fs.vals_spec()[x].id != fs.vals_spec()[y].id && fs.vals_spec()[x].from != fs.vals_spec()[y].from,
                forall|x: int, y: int| #![trigger rs@[x], fs.vals_spec()[y]] 0 <= x < rs@.len() && 0 <= y < j ==> rs@[x].id != fs.vals_spec()[y].id,
            decreases fs.vals_spec().len() - j,
        {
            let fj = fs.val_at(j);
            if fj.id >= next {
                return false;
            }
            let mut k: usize = 0;
            while k < j
                invariant
                    fs.wf(),
                    fs.keys_spec().len() == fs.vals_spec().len(),
                    0 <= k <= j < fs.vals_spec().len(),
                    *fj == fs.vals_spec()[j as int],
                    forall|x: int| 0 <= x < k ==> (#[trigger] fs.vals_spec()[x]).id != fs.vals_spec()[j as int].id && fs.vals_spec()[x].from != fs.vals_spec()[j as int].from,
                decreases j - k,
            {
                let fk = fs.val_at(k);
                if fk.id == fj.id || page_eq(fk.from, fj.from) {
                    return false;
                }
                k = k + 1;
            }
            let mut q: usize = 0;
            while q < rs.len()
                invariant
                    fs.wf(),
                    0 <= q <= rs@.len(),
                    j < fs.vals_spec().len(),
                    *fj == fs.vals_spec()[j as int],
                    forall|x: int| 0 <= x < q ==> (#[trigger] rs@[x]).id != fs.vals_spec()[j as int].id,
                decreases rs@.len() - q,
            {
                if rs[q].id == fj.id {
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
                    assert(fs.vals_spec()[x].id != fs.vals_spec()[y].id && fs.vals_spec()[x].from != fs.vals_spec()[y].from);
                } else {
                    assert(fs.vals_spec()[y].id != fs.vals_spec()[x].id && fs.vals_spec()[y].from != fs.vals_spec()[x].from);
                }
            };
        }
        true
    }

    /// Whether the arena numbered `p.arena` holds a range at the page's offset, of its bytes, as
    /// `hold`.
    pub(super) fn holds_at(&self, p: Page, hold: Hold) -> (yes: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            yes == holds(self.view(), p, hold),
    {
        let a = match position(&self.arenas, p.arena) {
            Some(a) => a,
            None => {
                proof {
                    if holds(self.view(), p, hold) {
                        let (c, k) = choose|c: int, k: int|
                            #![trigger self.view().arenas[c].held[k]]
                            at_arena(self.view(), c, p.arena)
                                && 0 <= k < self.view().arenas[c].held.len()
                                && self.view().arenas[c].held[k].offset == p.offset
                                && self.view().arenas[c].held[k].bytes == p.bytes
                                && self.view().arenas[c].held[k].hold == hold;
                        assert(self.arenas@[c].view() == self.view().arenas[c]);
                        assert(self.arenas@[c].index == p.arena);
                    }
                }
                return false;
            },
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
                    proof {
                        let v = self.view();
                        if holds(v, p, hold) {
                            let (c, k) = choose|c: int, k: int|
                                #![trigger v.arenas[c].held[k]]
                                at_arena(v, c, p.arena)
                                    && 0 <= k < v.arenas[c].held.len()
                                    && v.arenas[c].held[k].offset == p.offset
                                    && v.arenas[c].held[k].bytes == p.bytes
                                    && v.arenas[c].held[k].hold == hold;
                            assert(at_arena(v, a as int, p.arena));
                            lemma_arena_unique(v, a as int, c, p.arena);
                            let idx = extents::place(v.arenas[a as int].held, p.offset);
                            assert(v.arenas[a as int].held[idx] == h);
                            if k != idx {
                                assert(ordered(v.arenas[a as int].held));
                                if k < idx {
                                    assert(held_end(v.arenas[a as int].held[k]) <= v.arenas[a as int].held[idx].offset as int);
                                } else {
                                    assert(held_end(v.arenas[a as int].held[idx]) <= v.arenas[a as int].held[k].offset as int);
                                }
                            }
                        }
                    }
                    false
                }
            },
            None => {
                proof {
                    let v = self.view();
                    if holds(v, p, hold) {
                        let (c, k) = choose|c: int, k: int|
                            #![trigger v.arenas[c].held[k]]
                            at_arena(v, c, p.arena)
                                && 0 <= k < v.arenas[c].held.len()
                                && v.arenas[c].held[k].offset == p.offset
                                && v.arenas[c].held[k].bytes == p.bytes
                                && v.arenas[c].held[k].hold == hold;
                        assert(at_arena(v, a as int, p.arena));
                        lemma_arena_unique(v, a as int, c, p.arena);
                        assert(starts_in(v.arenas[a as int].held, p.offset));
                    }
                }
                false
            },
        }
    }

    /// Whether every move's source is its block's live page (or lies outside this ledger for an
    /// external cross-ledger publish) and its destination in an arena is held for it ([`spec_flights_wf`]).
    fn flights_held(&self) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
            self.flights.wf(),
            self.flights.keys_spec().len() == self.flights.vals_spec().len(),
        ensures
            ok ==> spec_flights_wf(self.view()),
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                spec_arenas_wf(self.view()),
                self.flights.wf(),
                self.flights.keys_spec().len() == self.flights.vals_spec().len(),
                0 <= j <= self.flights.vals_spec().len(),
                forall|x: int| 0 <= x < j ==> {
                    &&& (!self.view().flights[x].external ==> holds(self.view(), (#[trigger] self.view().flights[x]).from, Hold::Live(self.view().flights[x].block)))
                    &&& (self.view().flights[x].external ==> external_arena(self.view(), self.view().flights[x].from.arena) && !self.view().flights[x].repoint)
                    &&& match self.view().flights[x].to {
                        Location::Page(q) => self.view().flights[x].repoint || holds(self.view(), q, Hold::Moving { move_id: self.view().flights[x].id }),
                        Location::Tier(_) => !self.view().flights[x].external && !self.view().flights[x].repoint,
                    }
                },
            decreases self.flights.vals_spec().len() - j,
        {
            let flight = self.flights.val_at(j);
            if flight.external {
                if flight.repoint || position(&self.arenas, flight.from.arena).is_some() {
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
                    if !flight.repoint && !self.holds_at(q, Hold::Moving { move_id: flight.id }) {
                        return false;
                    }
                },
                Location::Tier(_) => {
                    if flight.external || flight.repoint {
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

    /// Whether a non-repoint move numbered `id` is in flight to `to` (O(1) via `self.flights.find`).
    fn flight_to(&self, id: u64, to: Location) -> (yes: bool)
        requires
            self.flights.wf(),
        ensures
            yes ==> exists|j: int|
                0 <= j < self.view().flights.len() && (#[trigger] self.view().flights[j]).id == id
                    && !self.view().flights[j].repoint && self.view().flights[j].to == to,
    {
        match self.flights.find(&id) {
            Some(j) => {
                let fl = self.flights.val_at(j);
                if fl.id == id && !fl.repoint && location_eq(fl.to, to) {
                    proof {
                        assert(self.view().flights[j as int].id == id);
                    }
                    true
                } else {
                    false
                }
            },
            None => false,
        }
    }

    /// Whether every retired range waits for a retirement that exists and every moving range is
    /// the destination of a move in flight ([`spec_holds_wf`]).
    fn holds_known(&self) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
            self.flights.wf(),
        ensures
            ok ==> spec_holds_wf(self.view()),
    {
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                spec_arenas_wf(self.view()),
                self.flights.wf(),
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
                    self.flights.wf(),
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
    /// The ledger as an image states it ([`Arenas::restore`]), each set in the order the ledger
    /// iterates it, which the restored ledger keeps; `None` while outputs wait to be taken, which
    /// an image does not keep.
    pub(crate) fn stated(&self) -> Option<LedgerSnapshot> {
        if !self.outputs.is_empty() {
            return None;
        }
        let names: Vec<(BlockId, QueueId)> = self
            .names
            .iter()
            .flat_map(|(block, queues)| queues.iter().map(move |queue| (*block, *queue)))
            .collect();
        let late: Vec<BlockId> = self.late.keys().to_vec();
        let late_retired: Vec<Page> = self
            .late_retired
            .keys()
            .iter()
            .map(|&(arena, offset, bytes)| Page {
                arena,
                offset,
                bytes,
            })
            .collect();
        Some(LedgerSnapshot {
            owner: self.owner,
            tag: self.tag,
            lessee: self.lessee,
            names,
            lessee_open: self.lessee_open,
            late,
            late_retired,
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
                .vals()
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
                    repoint: flight.repoint,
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
            pending_migrate: Some(self.pending_migrate),
            repoints: {
                let ids: Vec<u64> = self
                    .flights
                    .vals()
                    .iter()
                    .filter(|flight| flight.repoint)
                    .map(|flight| flight.id)
                    .collect();
                if ids.is_empty() { None } else { Some(ids) }
            },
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
    pub(crate) fn outstanding(&self) -> Vec<Output> {
        let mut outstanding = Vec::new();
        let ledger = (self.owner, self.tag);
        let single_arena = if self.arenas.len() == 1 {
            Some(self.arenas[0].index)
        } else {
            None
        };
        match &self.question {
            Question::Allocate { id, demands, .. } | Question::Publish { id, demands } => {
                outstanding.push(Output::Allocate(Allocate {
                    id: *id,
                    owner: self.lessee,
                    ledger,
                    arena: single_arena,
                    demands: demands.clone(),
                    held: None,
                }))
            }
            Question::Migrate { id, unplaced, .. } => outstanding.push(Output::Migrate(Migrate {
                id: *id,
                owner: self.lessee,
                ledger,
                arena: single_arena,
                unplaced: unplaced.clone(),
            })),
            Question::Idle | Question::Waiting { .. } => {}
        }
        // A move goes back to the workers of the lessee that named it, which may have passed the
        // lease since: they carry it out and report its end.
        outstanding.extend(self.flights.vals().iter().map(|flight| {
            Output::Move(Move {
                id: flight.id,
                owner: flight.owner,
                ledger,
                block: flight.block,
                page: flight.from,
                to: flight.to,
                after: self.writers.clone(),
                repoint: flight.repoint,
            })
        }));
        outstanding
    }
}
