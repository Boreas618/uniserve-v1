//! Step demand queueing, allocation staging, and answer validation for [`Arenas`].

use vstd::prelude::*;

use crate::storage::Page;

use super::super::util::vec_reverse;
use super::invariants::*;
use super::types::*;
use super::{Arenas, BlockId, QueueId};
#[cfg(verus_keep_ghost)]
use super::{extents, unheld_monotone};

verus! {

/// Ghost context carried into [`Arenas::finish_answered_allocate`].
type AllocateContext = (
    ArenasView,
    ArenasView,
    ArenasView,
    Answered,
    Seq<(BlockId, Demand)>,
    bool,
    Seq<Vec<Held>>,
    Seq<Vec<Held>>,
    u64,
);

/// Staged result of validating allocator offsets for one answer: accepted and undone ranges per
/// arena, placed blocks, unplaced demands, retried demands, and the count of refused offsets.
pub(super) type TakeAnswer = (
    Vec<Vec<Held>>,
    Vec<Vec<Held>>,
    Vec<Place>,
    Vec<(BlockId, Demand)>,
    Vec<(BlockId, Demand)>,
    u64,
);

/// The range `x` of the arena at position `p` is a live page of a demand of `demands`.
pub open spec fn of_demand(v: ArenasView, p: int, x: Held, demands: Seq<(BlockId, Demand)>) -> bool {
    exists|d: int|
        0 <= d < demands.len() && x.hold == Hold::Live((#[trigger] demands[d]).0) && demands[d].1.arena
            == v.arenas[p].index && demands[d].1.bytes == x.bytes && demands[d].1.align == x.align
}

/// What an answer has staged so far, per arena: the ranges it accepted (`temp`) and those of
/// blocks it could not place whole (`undone`), each ordered and inside the arena, apart from each
/// other and from what the arena holds; every accepted range a live page of a demand.
pub open spec fn staged(v: ArenasView, temp: Seq<Vec<Held>>, undone: Seq<Vec<Held>>, demands: Seq<(BlockId, Demand)>) -> bool {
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
    demands: Seq<(BlockId, Demand)>,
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
    demands: Seq<(BlockId, Demand)>,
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
pub open spec fn some_broken(v: ArenasView, demands: Seq<(BlockId, Demand)>, offsets: Seq<Option<u64>>, n: int) -> bool {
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
pub(super) proof fn lemma_stage_accepted(
    v: ArenasView,
    temp0: Seq<Vec<Held>>,
    temp1: Seq<Vec<Held>>,
    undone: Seq<Vec<Held>>,
    demands: Seq<(BlockId, Demand)>,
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
pub(super) proof fn lemma_stage_undone(
    v: ArenasView,
    temp: Seq<Vec<Held>>,
    undone0: Seq<Vec<Held>>,
    undone1: Seq<Vec<Held>>,
    demands: Seq<(BlockId, Demand)>,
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
        &&& arena_wf(m.arenas[b].held, m.arenas[b].bytes)
    }
    &&& forall|b: int, x: Held|
        0 <= b < pre.arenas.len() ==> (#[trigger] m.arenas[b].held.contains(x) <==> (pre.arenas[b].held.contains(x)
            || temp[b]@.contains(x)))
}

/// A page staged for a block is live for it once the answer's ranges are merged.
pub(super) proof fn lemma_staged_holds(pre: ArenasView, m: ArenasView, temp: Seq<Vec<Held>>, page: Page, block: BlockId)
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
pub(super) proof fn lemma_answered_done(
    pre: ArenasView,
    m: ArenasView,
    o: ArenasView,
    post: ArenasView,
    ans: Answered,
    demands: Seq<(BlockId, Demand)>,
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
        post.tag == o.tag,
        post.lessee == o.lessee,
        post.names == o.names,
        post.page_pins == o.page_pins,
        post.lessee_open == o.lessee_open,
        o.refusals <= post.refusals,
        o.next_id <= post.next_id,
        super::seq_extends(o.outputs, post.outputs),
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
        forall|k: int| o.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, Input::Answered(ans), #[trigger] post.outputs[k]),
        spec_publish_backpressure(pre, post, Input::Answered(ans)),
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
    } by {
        assert(post.arenas[b] == m.arenas[b]);
    };
    // I1.
    assert forall|a: int| 0 <= a < post.arenas.len() implies {
        &&& arena_wf((#[trigger] post.arenas[a]).held, post.arenas[a].bytes)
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
        &&& (post.flights[j].external ==> external_arena(post, post.flights[j].from.arena) && !post.flights[j].repoint)
        &&& match post.flights[j].to {
            Location::Page(q) => post.flights[j].repoint || holds(post, q, Hold::Moving { move_id: post.flights[j].id }),
            Location::Tier(_) => !post.flights[j].external && !post.flights[j].repoint,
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
                if !pre.flights[j].repoint {
                    assert(holds(pre, q, Hold::Moving { move_id: pre.flights[j].id }));
                }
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
            0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id
                && !post.flights[j].repoint
                && post.flights[j].to == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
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


impl Arenas {
    /// Returns the single arena index targeted by every demand in `demands`, or `None` when
    /// `demands` is empty or spans multiple arenas.
    fn single_demand_arena(demands: &Vec<(BlockId, Demand)>) -> (res: Option<u32>) {
        if demands.len() == 0 {
            return None;
        }
        let arena = demands[0].1.arena;
        let mut i: usize = 1;
        while i < demands.len()
            invariant
                1 <= i <= demands@.len(),
            decreases demands@.len() - i,
        {
            if demands[i].1.arena != arena {
                return None;
            }
            i = i + 1;
        }
        Some(arena)
    }

    /// Appends `demands` onto `pending`, coalescing with the tail queued batch whenever both
    /// target the exact same single arena and have distinct boundary `BlockId`s. Coalescing keeps
    /// each `Upcall`'s single-arena tag intact and preserves per-`BlockId` runs in `take_answer`
    /// while collapsing bursts of concurrent `Import` / `Grow` allocations into one round-trip.
    fn enqueue_pending_step(
        pending: &mut crate::collections::FifoQueue<Vec<(BlockId, Demand)>>,
        demands: Vec<(BlockId, Demand)>,
    )
        requires
            old(pending).wf(),
            demands@.len() > 0,
        ensures
            final(pending).wf(),
            final(pending).view().len() > 0,
    {
        let arena = Self::single_demand_arena(&demands);
        if let Some(a) = arena {
            if let Some(mut prev) = pending.pop_back() {
                let prev_len = prev.len();
                let same_arena = prev_len > 0 && match Self::single_demand_arena(&prev) {
                    Some(pa) => pa == a,
                    None => false,
                };
                if same_arena && prev[prev_len - 1].0 != demands[0].0 {
                    let mut k: usize = 0;
                    while k < demands.len()
                        invariant
                            0 <= k <= demands@.len(),
                        decreases demands@.len() - k,
                    {
                        prev.push(demands[k]);
                        k = k + 1;
                    }
                    pending.push_back(prev);
                    return;
                }
                pending.push_back(prev);
            }
        }
        pending.push_back(demands);
    }

    /// Asks `migrate(unplaced)` under the next number, to ask `allocate(retry)` again once its
    /// moves are done, and reports `retry` short once numbers ran out.
    pub(super) fn ask_migrate(&mut self, unplaced: Vec<(BlockId, Demand)>, retry: Vec<(BlockId, Demand)>)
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
            old(self).next_id < u64::MAX ==> asked_migrate(old(self).view(), final(self).view(), unplaced@, retry@),
            old(self).next_id == u64::MAX ==> exhausted(old(self).view(), final(self).view()),
    {
        if self.next_id == u64::MAX {
            self.shorten(retry);
            return;
        }
        let id = self.next_id;
        let ghost pre_q = self.question;
        self.pending_migrate = false;
        self.question = Question::Migrate { id, unplaced: copy_demands(&unplaced), retry };
        self.next_id = id + 1;
        let single_arena = if self.arenas.len() == 1 {
            Some(self.arenas[0].index)
        } else {
            None
        };
        self.outputs.push_back(Output::Migrate(Migrate {
            id,
            owner: self.lessee,
            ledger: (self.owner, self.tag),
            arena: single_arena,
            unplaced,
        }));
        proof {
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(self.question, k) == spec_question_page_count(pre_q, k) by {};
        }
    }

    /// Closes the open question, and asks for the demands that waited first, if any: active step
    /// demands take priority, followed by any deferred step-end `Migrate` (`#1440` T3), and then
    /// queued publish relocations.
    pub(super) fn finish_question(&mut self)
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
            old(self).view().pending.len() == 0 && old(self).pending_migrate && old(self).next_id < u64::MAX ==> {
                &&& asked_migrate(old(self).view(), final(self).view(), Seq::empty(), Seq::empty())
                &&& final(self).view().pending == old(self).view().pending
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes
            },
            old(self).view().pending.len() == 0
                && !(old(self).pending_migrate && old(self).next_id < u64::MAX)
                && old(self).view().pending_publishes.len() > 0
                && old(self).next_id < u64::MAX ==> {
                &&& asked_publish(old(self).view(), final(self).view(), old(self).view().pending_publishes[0]@)
                &&& final(self).view().pending == old(self).view().pending
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes.subrange(
                    1,
                    old(self).view().pending_publishes.len() as int,
                )
            },
            old(self).view().pending.len() == 0
                && !(old(self).pending_migrate && old(self).next_id < u64::MAX)
                && old(self).view().pending_publishes.len() > 0
                && old(self).next_id == u64::MAX ==> exhausted(
                old(self).view(),
                final(self).view(),
            ),
            old(self).view().pending.len() == 0
                && !(old(self).pending_migrate && old(self).next_id < u64::MAX)
                && old(self).view().pending_publishes.len() == 0 ==> final(self).view() == (ArenasView {
                question: Question::Idle,
                ..old(self).view()
            }),
    {
        let ghost pre = self.view();
        self.question = Question::Idle;
        proof {
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(Question::Idle, k) == spec_question_page_count(pre.question, k) by {};
        }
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
        } else if self.pending_migrate && self.next_id < u64::MAX {
            self.pending_migrate = false;
            self.ask_migrate(Vec::new(), Vec::new());
            proof {
                assert(self.view().pending =~= pre.pending);
                assert(self.view().pending_publishes =~= pre.pending_publishes);
            }
        } else if let Some(demands) = self.pending_publishes.pop_front() {
            let ghost mid = self.view();
            proof {
                reveal(spec_publish_index_wf);
                assert forall|k: (u32, u64, u64)|
                    spec_question_page_count(Question::Publish { id: self.next_id, demands }, k)
                        + spec_batches_page_count(self.pending_publishes.view(), k)
                    == spec_batches_page_count(pre.pending_publishes, k) by {
                    assert(pre.pending_publishes[0] == demands);
                    assert(self.pending_publishes.view() =~= pre.pending_publishes.subrange(1, pre.pending_publishes.len() as int));
                };
            }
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
            self.pending_migrate = false;
            proof {
                assert(self.view().pending =~= pre.pending);
                assert(self.view().pending_publishes =~= pre.pending_publishes);
            }
        }
    }

    /// Closes an allocation question that ended in `Output::Shortage`, draining queued publish
    /// relocations ahead of waiting step demands so committed blocks free `MutableArena` instead
    /// of starving behind retrying `Grow` allocations, and firing any deferred step-end `Migrate`
    /// before returning to `Idle`.
    pub(super) fn finish_question_prefer_publish(&mut self)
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
            old(self).view().pending_publishes.len() == 0
                && old(self).view().pending.len() == 0
                && old(self).pending_migrate
                && old(self).next_id < u64::MAX ==> {
                &&& asked_migrate(old(self).view(), final(self).view(), Seq::empty(), Seq::empty())
                &&& final(self).view().pending == old(self).view().pending
                &&& final(self).view().pending_publishes == old(self).view().pending_publishes
            },
            old(self).view().pending_publishes.len() == 0
                && old(self).view().pending.len() == 0
                && !(old(self).pending_migrate && old(self).next_id < u64::MAX) ==> final(self).view() == (ArenasView {
                question: Question::Idle,
                ..old(self).view()
            }),
    {
        let ghost pre = self.view();
        self.question = Question::Idle;
        proof {
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(Question::Idle, k) == spec_question_page_count(pre.question, k) by {};
        }
        if let Some(demands) = self.pending_publishes.pop_front() {
            let ghost mid = self.view();
            proof {
                reveal(spec_publish_index_wf);
                assert forall|k: (u32, u64, u64)|
                    spec_question_page_count(Question::Publish { id: self.next_id, demands }, k)
                        + spec_batches_page_count(self.pending_publishes.view(), k)
                    == spec_batches_page_count(pre.pending_publishes, k) by {
                    assert(pre.pending_publishes[0] == demands);
                    assert(self.pending_publishes.view() =~= pre.pending_publishes.subrange(1, pre.pending_publishes.len() as int));
                };
            }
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
        } else if self.pending_migrate && self.next_id < u64::MAX {
            self.pending_migrate = false;
            self.ask_migrate(Vec::new(), Vec::new());
            proof {
                assert(self.view().pending =~= pre.pending);
                assert(self.view().pending_publishes =~= pre.pending_publishes);
            }
        } else {
            self.pending_migrate = false;
            proof {
                assert(self.view().pending =~= pre.pending);
                assert(self.view().pending_publishes =~= pre.pending_publishes);
            }
        }
    }

    /// Whether no retirement numbered in `ids` is left.
    pub(super) fn none_retired(&self, ids: &Vec<u64>) -> (none: bool)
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
    pub(super) fn check_waiting(&mut self)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).publish_demand_counts.wf(),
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
            proof {
                reveal(spec_publish_index_wf);
                assert forall|k: (u32, u64, u64)|
                    spec_question_page_count(Question::Idle, k) == spec_question_page_count(pre.question, k) by {};
            }
            self.ask(retry, true);
            proof {
                assert(mid == (ArenasView { question: Question::Idle, ..pre }));
            }
        }
    }


    /// A step of queue pair `queue`'s groups: its batch stamp writes the owner's pages; its demands
    /// are asked now, or once the open question closes. A step of a session that does not hold the
    /// lease (the previous lessee draining its requests, or a session that maps the arena) is
    /// placed by the lessee's allocator, but `queue`'s tables name its pages: `queue` names the
    /// blocks of its demands, and the live pages of a block that becomes fixed are stated fixed
    /// before the question asks for its demands.
    pub(super) fn step(&mut self, stamp: Stamp, queue: QueueId, demands: Vec<(BlockId, Demand)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Step { stamp, queue, demands }),
            unheld_monotone(*old(self), *final(self)),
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
                    self.arenas@ == old(self).arenas@,
                    self.outputs.wf(),
                    self.pending.wf(),
                    self.pending_publishes.wf(),
                    self.names.wf(),
                    self.view() == (ArenasView { names: self.view().names, ..pre }),
                    names_kept(pre.names, self.view().names),
                    forall|i: int| 0 <= i < d ==> named(self.view(), #[trigger] demands@[i].0, queue),
                    forall|b: BlockId, q: QueueId| #[trigger] named(self.view(), b, q) ==> named(pre, b, q) || (q == queue
                        && exists|i: int| 0 <= i < d && (#[trigger] demands@[i]).0 == b),
                    forall|k: int| 0 <= k < newly@.len() ==> fixed(self.view(), #[trigger] newly@[k]),
                decreases demands@.len() - d,
            {
                let ghost before = self.view();
                let block = demands[d].0;
                let was = self.is_fixed(block);
                name_block(&mut self.names, block, queue);
                proof {
                    let cur = self.view();
                    assert(names_kept(before.names, cur.names));
                    assert forall|k: int| 0 <= k < newly@.len() implies fixed(cur, #[trigger] newly@[k]) by {
                        lemma_fixed_kept(before.names, cur.names, pre.lessee, newly@[k]);
                    };
                    assert forall|i: int| 0 <= i < d + 1 implies named(cur, #[trigger] demands@[i].0, queue) by {
                        if i < d {
                            assert(named(before, demands@[i].0, queue));
                        }
                    };
                    assert forall|b: BlockId, q: QueueId| #[trigger] named(cur, b, q) implies named(pre, b, q) || (q == queue
                        && exists|i: int| 0 <= i < d + 1 && (#[trigger] demands@[i]).0 == b) by {
                        if !named(before, b, q) {
                            assert(b == block && q == queue);
                            assert(demands@[d as int].0 == b);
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
                Self::enqueue_pending_step(&mut self.pending, demands);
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


    /// Checks the offset `o` the allocator chose for the `i`-th demand against I1: inside its
    /// arena at its alignment, apart from every range the arena holds, from every range the
    /// answer staged, and from the run's other candidates. The candidate, or `None` to refuse.
    pub(super) fn candidate(
        &self,
        temp: &Vec<Vec<Held>>,
        undone: &Vec<Vec<Held>>,
        run: &Vec<(usize, Held)>,
        demands: &Vec<(BlockId, Demand)>,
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
                    &&& candidate_ok(self.view(), temp@, undone@, demands@, demands@[i as int].0, c)
                    &&& c.1.offset == o
                    &&& forall|j: int| 0 <= j < run@.len() && (#[trigger] run@[j]).0 == c.0 ==> apart(run@[j].1, c.1.offset as int, c.1.bytes as int)
                },
                None => true,
            },
            breaks(self.view(), demands@[i as int], Some(o)) ==> res.is_none(),
    {
        let ghost v = self.view();
        let d = demands[i];
        let p = match position(&self.arenas, d.1.arena) {
            Some(p) => p,
            None => return None,
        };
        proof {
            assert(self.arenas@[p as int].view() == v.arenas[p as int]);
            assert(arena_wf(v.arenas[p as int].held, v.arenas[p as int].bytes));
            assert(ordered(temp@[p as int]@) && ordered(undone@[p as int]@));
        }
        let bytes = self.arenas[p].bytes;
        if d.1.bytes == 0 || d.1.align == 0 || d.1.bytes > bytes || o > bytes - d.1.bytes || o % d.1.align != 0 {
            return None;
        }
        if !self.arenas[p].held.fits(o, d.1.bytes) || !fits(&temp[p], o, d.1.bytes) || !fits(&undone[p], o, d.1.bytes) {
            return None;
        }
        if !run_apart(run, p, o, d.1.bytes) {
            return None;
        }
        let e = Held { offset: o, bytes: d.1.bytes, align: d.1.align, hold: Hold::Live(d.0) };
        proof {
            assert(of_demand(v, p as int, e, demands@));
            assert(within(e, v.arenas[p as int].bytes));
            assert(at_arena(v, p as int, d.1.arena));
            assert(free_in(v.arenas[p as int].held, o as int, d.1.bytes as int));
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
    pub(super) fn take_answer(&self, demands: &Vec<(BlockId, Demand)>, offsets: &Vec<Option<u64>>) -> (res: TakeAnswer)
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
        let mut unplaced: Vec<(BlockId, Demand)> = Vec::new();
        let mut retry: Vec<(BlockId, Demand)> = Vec::new();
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
            let block = demands[i].0;
            let mut run: Vec<(usize, Held)> = Vec::new();
            // The block's demands that found no candidate: what it lacks room for.
            let mut failing: Vec<(BlockId, Demand)> = Vec::new();
            let mut whole = true;
            let mut required = false;
            while i < demands.len() && demands[i].0 == block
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
                if !demands[i].1.optional {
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
                                    assert(demands@[i as int].0 == block);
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
    pub(super) fn answered(&mut self, ans: Answered)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Answered(ans)),
            unheld_monotone(*old(self), *final(self)),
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
        let (q_demands, second) = match question {
            Question::Allocate { demands, second, .. } => (demands, second),
            _ => (Vec::new(), false),
        };
        proof {
            assert(q_demands@ == demands);
        }
        proof {
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(self.question, k) == spec_question_page_count(pre.question, k) by {};
        }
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
                },
                forall|b: int| 0 <= b < p ==> arena_wf((#[trigger] self.view().arenas[b]).held, pre.arenas[b].bytes),
                forall|b: int, x: Held|
                    0 <= b < p ==> (#[trigger] self.view().arenas[b].held.contains(x) <==> (pre.arenas[b].held.contains(x)
                        || temp@[b]@.contains(x))),
                unheld_monotone(*old(self), *self),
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
                assert(unheld_monotone(*old(self), *self)) by {
                    assert forall|idx: u32, h: Held| self.unheld_contains_spec(idx, h)
                        implies old(self).unheld_contains_spec(idx, h) by {
                        let a = choose|a: int| 0 <= a < self.arenas@.len()
                            && self.arenas@[a].index == idx
                            && self.arenas@[a].held.unheld_contains_spec(h);
                        if a == p as int {
                            assert(self.arenas@[p as int].held.unheld_contains_spec(h));
                        }
                    };
                };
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
                unheld_monotone(*old(self), *self),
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
        self.finish_answered_allocate(
            Ghost((pre, m, o, ans, demands, second, temp@, undone@, refused)),
            q_demands,
            ans.offsets,
            unplaced,
            retry,
            second,
        );
    }

    /// Closes an answered `Question::Allocate`: either opens `Question::Migrate` for a first-pass
    /// retry, or drains doomed same-arena `pending_publishes` and advances to the next queued
    /// question (emitting `Output::Shortage` first when `second && retry.len() > 0`).
    #[verifier::spinoff_prover]
    fn finish_answered_allocate(
        &mut self,
        Ghost(ctx): Ghost<AllocateContext>,
        q_demands: Vec<(BlockId, Demand)>,
        ans_offsets: Vec<Option<u64>>,
        unplaced: Vec<(BlockId, Demand)>,
        retry: Vec<(BlockId, Demand)>,
        second: bool,
    )
        requires
            spec_inv(ctx.0),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            old(self).indices_wf(),
            old(self).view() == ctx.2,
            q_demands@ == ctx.4,
            ans_offsets@ == ctx.3.spec_offsets(),
            second == ctx.5,
            match ctx.0.question {
                Question::Allocate { id, demands: d, second: s } => id == ctx.3.spec_id() && d@ == ctx.4 && s == ctx.5,
                _ => false,
            },
            staged(ctx.0, ctx.6, ctx.7, ctx.4),
            some_broken(ctx.0, ctx.4, ctx.3.spec_offsets(), ctx.4.len() as int) ==> ctx.8 > 0,
            ctx.1 == (ArenasView { arenas: ctx.1.arenas, question: Question::Idle, ..ctx.0 }),
            merged(ctx.0, ctx.1, ctx.6),
            ctx.2 == (ArenasView { refusals: ctx.2.refusals, outputs: ctx.2.outputs, ..ctx.1 }),
            ctx.8 > 0 ==> (ctx.2.refusals > ctx.0.refusals || ctx.0.refusals == u64::MAX),
            ctx.0.refusals <= ctx.2.refusals,
            super::seq_extends(ctx.1.outputs, ctx.2.outputs),
            forall|k: int| ctx.1.outputs.len() <= k < ctx.2.outputs.len() ==> match #[trigger] ctx.2.outputs[k] {
                Output::Place(pl) => forall|j: int| 0 <= j < pl.spec_pages().len() ==> staged_page(ctx.0, ctx.6, #[trigger] pl.spec_pages()[j], pl.spec_block()),
                Output::Fixed(f) => f.spec_owner() == ctx.1.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(ctx.1, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> undone_page(ctx.0, ctx.7, #[trigger] d.spec_pages()[j]),
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            },
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).wf(),
            spec_take(ctx.0, final(self).view(), Input::Answered(ctx.3)),
    {
        let ghost pre = ctx.0;
        let ghost m = ctx.1;
        let ghost o = ctx.2;
        let ghost ans = ctx.3;
        let ghost demands = ctx.4;
        let ghost temp = ctx.6;
        let ghost undone = ctx.7;
        let ghost refused = ctx.8;
        let ghost input = Input::Answered(ans);
        if retry.len() == 0 {
            let refused_arenas = super::publish::collect_refused_arenas(&q_demands, &ans_offsets);
            self.drain_refused_pending_publishes(&refused_arenas);
            let ghost o1 = self.view();
            self.finish_question();
            proof {
                let post = self.view();
                assert forall|k: int| o.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                    if k < o1.outputs.len() {
                        assert(post.outputs[k] == o1.outputs[k]);
                        assert(o1.outputs[k] is Unpublished);
                    } else if post.next_id != u64::MAX {
                        assert(k == o1.outputs.len());
                        assert(post.outputs[k] == post.outputs.last());
                    }
                };
                super::publish::lemma_backpressure_after_drain(pre, o1, post, ans, demands, refused_arenas@);
            }
        } else if !second {
            self.ask_migrate(unplaced, retry);
            proof {
                let post = self.view();
                assert forall|k: int| o.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                    if post.next_id != u64::MAX {
                        assert(k == o.outputs.len());
                        assert(post.outputs[k] == post.outputs.last());
                    }
                };
                assert(spec_publish_backpressure(pre, post, input));
            }
        } else {
            let mut refused_arenas = super::publish::collect_refused_arenas(&q_demands, &ans_offsets);
            super::publish::append_demand_arenas(&mut refused_arenas, &retry);
            self.outputs.push_back(Output::Shortage(Shortage { owner: self.lessee, unplaced: retry }));
            let ghost o1 = self.view();
            self.drain_refused_pending_publishes(&refused_arenas);
            let ghost o2 = self.view();
            self.finish_question_prefer_publish();
            proof {
                let post = self.view();
                assert(o1.outputs.last() == post.outputs[o.outputs.len() as int]);
                assert forall|k: int| o.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                    if k == o.outputs.len() {
                        assert(post.outputs[k] == o1.outputs.last());
                    } else if k < o2.outputs.len() {
                        assert(post.outputs[k] == o2.outputs[k]);
                        assert(o2.outputs[k] is Unpublished);
                    } else if post.next_id != u64::MAX {
                        assert(k == o2.outputs.len());
                        assert(post.outputs[k] == post.outputs.last());
                    }
                };
                super::publish::lemma_backpressure_after_drain(pre, o2, post, ans, demands, refused_arenas@);
            }
        }
        proof {
            let post = self.view();
            lemma_answered_done(pre, m, o, post, ans, demands, second, temp, undone, refused);
        }
    }

}

} // verus!
