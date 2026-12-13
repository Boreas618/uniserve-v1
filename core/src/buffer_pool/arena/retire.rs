//! Page retirement, reader-stamp advancement, and extent compaction for [`Arenas`].

use vstd::prelude::*;

use crate::storage::{GroupId, Page};

use super::super::util::vec_reverse;
use super::invariants::*;
use super::types::*;
use super::{Arenas, BlockId, ClientId, QueueId};
#[cfg(verus_keep_ghost)]
use super::{extents, unheld_monotone};

verus! {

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
pub(super) proof fn lemma_released_mark(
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
        next.flights[j].repoint == cur.flights[j].repoint,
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
pub(super) proof fn lemma_released_set(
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
pub(super) proof fn lemma_release_wf(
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
pub(super) proof fn lemma_release_kept(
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
pub(super) proof fn lemma_release_ids(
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
pub(super) proof fn lemma_release_moves(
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
        &&& (post.flights[j].external ==> external_arena(post, post.flights[j].from.arena) && !post.flights[j].repoint)
        &&& match post.flights[j].to {
            Location::Page(q) => post.flights[j].repoint || holds(post, q, Hold::Moving { move_id: post.flights[j].id }),
            Location::Tier(_) => !post.flights[j].external && !post.flights[j].repoint,
        }
    } by {
        let fl = pre.flights[j];
        assert(post.flights[j] == fl || marked(fl, post.flights[j], block, pages, after));
        assert(post.flights[j].from == fl.from && post.flights[j].block == fl.block && post.flights[j].to == fl.to
            && post.flights[j].id == fl.id && post.flights[j].external == fl.external && post.flights[j].repoint == fl.repoint);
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
                if !fl.repoint {
                    assert(holds(pre, q, Hold::Moving { move_id: fl.id }));
                    let (b, m) = choose|b: int, m: int|
                        #![trigger pre.arenas[b].held[m]]
                        at_arena(pre, b, q.arena) && 0 <= m < pre.arenas[b].held.len() && pre.arenas[b].held[m].offset
                            == q.offset && pre.arenas[b].held[m].bytes == q.bytes && pre.arenas[b].held[m].hold
                            == Hold::Moving { move_id: fl.id };
                    assert(post.arenas[b].held[m] == pre.arenas[b].held[m] || retired_here(pre, b, m, post.arenas[b].held[m], block, pages, rid));
                    assert(post.arenas[b].held[m] == pre.arenas[b].held[m]);
                    assert(at_arena(post, b, q.arena));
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
        if x == pre.arenas[a].held[k] {
            match x.hold {
                Hold::Retired { retirement } => {
                    let i = choose|i: int| 0 <= i < pre.retirements.len() && (#[trigger] pre.retirements[i]).id == retirement;
                    assert(post.retirements[i] == pre.retirements[i]);
                },
                Hold::Moving { move_id } => {
                    let j = choose|j: int|
                        0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == move_id
                            && !pre.flights[j].repoint
                            && pre.flights[j].to == Location::Page(page_of(pre.arenas[a].index, pre.arenas[a].held[k]));
                    assert(post.flights[j] == pre.flights[j] || marked(pre.flights[j], post.flights[j], block, pages, after));
                    assert(post.flights[j].id == pre.flights[j].id && post.flights[j].to == pre.flights[j].to
                        && post.flights[j].repoint == pre.flights[j].repoint);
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
pub(super) proof fn lemma_release_done(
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
pub(super) proof fn lemma_advance_freed(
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
pub(super) proof fn lemma_held_not_free(s: Seq<Held>, x: Held)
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
pub(super) proof fn lemma_advance_wf(pre: ArenasView, s1: ArenasView, post: ArenasView, due: Seq<u64>)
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
pub(super) proof fn lemma_advance_kept(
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
pub(super) proof fn lemma_advance_records(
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
pub(super) proof fn lemma_advance_moves(pre: ArenasView, s1: ArenasView, post: ArenasView, due: Seq<u64>)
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
        &&& (post.flights[j].external ==> external_arena(post, post.flights[j].from.arena) && !post.flights[j].repoint)
        &&& match post.flights[j].to {
            Location::Page(q) => post.flights[j].repoint || holds(post, q, Hold::Moving { move_id: post.flights[j].id }),
            Location::Tier(_) => !post.flights[j].external && !post.flights[j].repoint,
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
                if !fl.repoint {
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
pub(super) proof fn lemma_advance_emitted(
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
        post.tag == pre.tag,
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
pub(super) proof fn lemma_advance_done(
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
        && post.completed == s1.completed && post.writers == s1.writers && post.owner == s1.owner
        && post.tag == s1.tag);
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


impl Arenas {
    /// The block gives up `pages`: each that is its live page is retired under `after`, or, while
    /// it moves, waits for its move's end marked with `after`; any other is refused.
    pub(super) fn release(&mut self, block: BlockId, pages: Vec<Page>, after: Vec<Stamp>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Release { block, pages, after }),
            unheld_monotone(*old(self), *final(self)),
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
                self.names.wf(),
                self.indices_wf(),
                released(pre, self.view(), block, pages@, after@, rid),
                unheld_monotone(*old(self), *self),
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
                                let fl_cur = self.flights.val_at(j);
                                if fl_cur.released.is_none() {
                                    let updated = Flight {
                                        id: fl_cur.id,
                                        block: fl_cur.block,
                                        from: fl_cur.from,
                                        to: fl_cur.to,
                                        align: fl_cur.align,
                                        released: Some(copy_stamps(&after)),
                                        owner: fl_cur.owner,
                                        external: fl_cur.external,
                                        repoint: fl_cur.repoint,
                                    };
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
                                    self.flights.set_val(j, updated);
                                    ok = true;
                                    proof {
                                        reveal(spec_flights_map_wf);
                                        assert forall|f: int| 0 <= f < self.flights.keys_spec().len() implies
                                            #[trigger] self.flights.keys_spec()[f] == self.flights.vals_spec()[f].id
                                        by {
                                            if f == j as int {
                                                assert(self.flights.vals_spec()[f].id == cur.flights[f].id);
                                            }
                                        };
                                        lemma_flight_index_same_sources(
                                            cur.flights,
                                            self.flights.vals_spec(),
                                            self.all_flight_pages.map_view(),
                                            self.external_flight_pages.map_view(),
                                        );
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
                let fl_cur = self.flights.val_at(j);
                if fl_cur.external && fl_cur.block == block && fl_cur.released.is_none() {
                    let updated = Flight {
                        id: fl_cur.id,
                        block: fl_cur.block,
                        from: fl_cur.from,
                        to: fl_cur.to,
                        align: fl_cur.align,
                        released: Some(copy_stamps(&after)),
                        owner: fl_cur.owner,
                        external: fl_cur.external,
                        repoint: fl_cur.repoint,
                    };
                    proof {
                        assert(cur.flights[j as int] == pre.flights[j as int]);
                        assert(pages@[i as int] == p);
                    }
                    self.flights.set_val(j, updated);
                    ok = true;
                    proof {
                        reveal(spec_flights_map_wf);
                        assert forall|f: int| 0 <= f < self.flights.keys_spec().len() implies
                            #[trigger] self.flights.keys_spec()[f] == self.flights.vals_spec()[f].id
                        by {
                            if f == j as int {
                                assert(self.flights.vals_spec()[f].id == cur.flights[f].id);
                            }
                        };
                        lemma_flight_index_same_sources(
                            cur.flights,
                            self.flights.vals_spec(),
                            self.all_flight_pages.map_view(),
                            self.external_flight_pages.map_view(),
                        );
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
    pub(super) fn due_retirements(&self) -> (due: Vec<u64>)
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
    pub(super) fn compact_all(&mut self, due: &Vec<u64>, due_set: &DueSet) -> (freed: Vec<Page>)
        requires
            spec_arenas_wf(old(self).view()),
            due_set.wf(due@),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
        ensures
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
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
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let mut freed: Vec<Page> = Vec::new();
        let mut a: usize = 0;
        while a < self.arenas.len()
            invariant
                0 <= a <= self.arenas@.len(),
                pre == old(self).view(),
                spec_arenas_wf(pre),
                due_set.wf(due@),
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
                unheld_monotone(*old(self), *self),
            decreases self.arenas@.len() - a,
        {
            let ghost cur = self.view();
            let ghost before = freed@;
            proof {
                assert(cur.arenas[a as int] == pre.arenas[a as int]);
                assert(arena_wf(pre.arenas[a as int].held, pre.arenas[a as int].bytes));
            }
            let index = self.arenas[a].index;
            self.arenas[a].held.compact(due, due_set, index, &mut freed);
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
    pub(super) fn drop_retirements(&mut self, due: &Vec<u64>, due_set: &DueSet)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            due_set.wf(due@),
            forall|m: int, n: int|
                #![trigger old(self).view().retirements[m], old(self).view().retirements[n]]
                0 <= m < old(self).view().retirements.len() && 0 <= n < old(self).view().retirements.len() && m != n
                    ==> old(self).view().retirements[m].id != old(self).view().retirements[n].id,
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
                self.arenas@ == old(self).arenas@,
                records == pre.retirements,
                pre == old(self).view(),
                due_set.wf(due@),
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
                if !due_set.contains(due, r.id) {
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
    pub(super) fn collect_due_mover_pages(&self, due: &Vec<u64>, due_set: &DueSet) -> (groups: Vec<(QueueId, Vec<Page>)>)
        requires
            spec_arenas_wf(self.view()),
            due_set.wf(due@),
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
                due_set.wf(due@),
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
                if (m.0 != self.lessee.0 || m.1 != self.lessee.1) && due_set.contains(due, r.id) {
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
                due_set.wf(due@),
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
                    due_set.wf(due@),
                    forall|r: u64| #[trigger] sub_due@.contains(r) ==> due@.contains(r),
                    forall|j: int| 0 <= j < k
                        && contains_id_spec(due@, (#[trigger] v.retirements[j]).id)
                        && v.retirements[j].mover == Some(m)
                        ==> sub_due@.contains(v.retirements[j].id),
                decreases self.retirements@.len() - k,
            {
                let r = &self.retirements[k];
                if let Some(rm) = r.mover {
                    if rm.0 == m.0 && rm.1 == m.1 && due_set.contains(due, r.id) {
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
            let sub_due_set = DueSet::new(&sub_due);
            let mut pages: Vec<Page> = Vec::new();
            let mut a: usize = 0;
            while a < self.arenas.len()
                invariant
                    0 <= a <= self.arenas@.len(),
                    v == self.view(),
                    spec_arenas_wf(v),
                    sub_due_set.wf(sub_due@),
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
                        sub_due_set.wf(sub_due@),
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
                        Hold::Retired { retirement } => sub_due_set.contains(&sub_due, retirement),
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
    pub(super) fn advance(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Advance { client, group, completed }),
            unheld_monotone(*old(self), *final(self)),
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
            let due_set = DueSet::new(&due);
            let mut mover_groups = self.collect_due_mover_pages(&due, &due_set);
            let ghost mg = mover_groups@;
            vec_reverse(&mut mover_groups);
            let ghost before_compact = *self;
            let freed = self.compact_all(&due, &due_set);
            let ghost sc = self.view();
            proof {
                super::lemma_unheld_monotone_same_arenas(*old(self), before_compact);
                super::lemma_unheld_monotone_trans(*old(self), before_compact, *self);
            }
            self.drop_retirements(&due, &due_set);
            let ghost sr = self.view();
            while mover_groups.len() > 0
                invariant
                    unheld_monotone(*old(self), *self),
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
        let is_migrate = match self.question {
            Question::Migrate { .. } => true,
            _ => false,
        };
        // A word of 0 the table did not hold is read, not a batch's end: no step of the lessee's
        // session ended for it.
        if grew && completed > 0 && client == self.lessee.0 {
            if idle && self.next_id < u64::MAX {
                self.ask_migrate(Vec::new(), Vec::new());
            } else if !idle && !is_migrate {
                self.pending_migrate = true;
            }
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
            final(self).view().tag == old(self).view().tag,
            final(self).view().lessee == old(self).view().lessee,
            final(self).view().arenas.len() == old(self).view().arenas.len(),
            final(self).view().flights == old(self).view().flights,
            final(self).spec_ledger() == old(self).spec_ledger(),
            unheld_monotone(*old(self), *final(self)),
    {
        if self.retirements.len() == 0 {
            return;
        }
        let ghost pre = self.view();
        let due = self.due_retirements();
        if due.len() == 0 {
            return;
        }
        let due_set = DueSet::new(&due);
        let mut mover_groups = self.collect_due_mover_pages(&due, &due_set);
        vec_reverse(&mut mover_groups);
        let freed = self.compact_all(&due, &due_set);
        let ghost sc = self.view();
        self.drop_retirements(&due, &due_set);
        let ghost sr = self.view();
        while mover_groups.len() > 0
            invariant
                unheld_monotone(*old(self), *self),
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
            assert(post.tag == pre.tag);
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


}

} // verus!
