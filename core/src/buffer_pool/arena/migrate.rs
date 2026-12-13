//! Compaction moves, flight tracking, and move completion for [`Arenas`].

use vstd::prelude::*;

use crate::storage::{Location, Page};

use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::retire::lemma_held_not_free;
use super::types::*;
use super::{Arenas, BlockId};
#[cfg(verus_keep_ghost)]
use super::{extents, unheld_monotone};
use crate::collections::DenseMap;

verus! {

/// Whether the move's end retires its source: it ended well or its block was released.
/// A failed move or zero-copy repoint (`ok == false` while un-released) leaves the source live
/// so `Completion::Freed` is never emitted while a worker's `PageTable` still names the page.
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
    ||| (pre.arenas[b].held.contains(x) && !(!fl.external && b == sa && x == src) && !(has_moving_dst(fl) && b == da && x == dst))
    ||| (!fl.external && b == sa && x == source_after(f, fl, src))
    ||| (has_moving_dst(fl) && b == da && f.spec_ok() && x == destination_after(fl, dst))
}

/// The ledger `s1` once the move `fl` (the `j`-th) ended by `f`: its source at `src` in the arena
/// at `sa` (when internal), its destination, if in an arena, at `dst` in the arena at `da`.
pub(super) open spec fn move_ended(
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
    &&& s1.flights == swap_removed(pre.flights, j)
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
        &&& arena_wf(s1.arenas[b].held, s1.arenas[b].bytes)
    }
    &&& !fl.external ==> {
        &&& at_arena(pre, sa, fl.from.arena)
        &&& pre.arenas[sa].held.contains(src)
        &&& src.offset == fl.from.offset
        &&& src.bytes == fl.from.bytes
        &&& src.hold == Hold::Live(fl.block)
    }
    &&& has_moving_dst(fl) ==> {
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
    &&& (has_moving_dst(fl) && !f.spec_ok()) ==> free_in(s1.arenas[da].held, dst.offset as int, dst.bytes as int)
    &&& super::seq_extends(pre.outputs, s1.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
        Output::Deallocate(d) => has_moving_dst(fl) && !f.spec_ok() && d.spec_pages() == seq![page_in(fl.to)],
        Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && !fl.repoint && r.spec_block() == fl.block && r.spec_from()
            == fl.from && r.spec_to() == fl.to,
        Output::ExternalEnded(e) => fl.external && (!f.spec_ok() || fl.released.is_some()) && e.spec_block() == fl.block
            && e.spec_from() == fl.from && e.spec_released() == fl.released.is_some(),
        Output::Fixed(x) => x.spec_owner() == pre.lessee && forall|i: int|
            0 <= i < x.spec_pages().len() ==> stated_fixity(s1, #[trigger] x.spec_pages()[i], x.spec_fixed()),
        _ => false,
    }
    &&& (has_moving_dst(fl) && !f.spec_ok()) ==> deallocated(pre, s1, page_in(fl.to))
}

/// I1 once a move ended.
pub(super) proof fn lemma_end_wf(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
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
    } by {
        assert(post.arenas[a] == s1.arenas[a]);
    };
}

/// What a move's end does to each range (I3): its source and destination turn, or the failed
/// destination is freed and deallocated; every other range is kept.
pub(super) proof fn lemma_end_ranges(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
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
        } else if has_moving_dst(fl) && e == dst && a == da {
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
pub(super) proof fn lemma_end_fresh(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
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
pub(super) proof fn lemma_end_musts(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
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
    reveal(swap_removed);
    assert forall|jj: int| 0 <= jj < pre.flights.len() && (#[trigger] pre.flights[jj]).id == f.spec_id() implies end_ok(
        post,
        f,
        pre.flights[jj],
    ) by {
        if jj != j {
            assert(pre.flights[jj].id != pre.flights[j].id);
        }
        assert forall|k: int| 0 <= k < post.flights.len() implies (#[trigger] post.flights[k]).id != fl.id by {
            let kk = if k == j { pre.flights.len() - 1 } else { k };
            assert(post.flights[k] == pre.flights[kk]);
            assert(pre.flights[kk].id != pre.flights[j].id);
        };
        if !fl.external {
            let x = source_after(f, fl, src);
            assert(s1.arenas[sa].held.contains(x) <==> kept_by_end(pre, sa, x, f, fl, sa, src, da, dst));
            let k = choose|k: int| 0 <= k < post.arenas[sa].held.len() && post.arenas[sa].held[k] == x;
            assert(holds(post, fl.from, x.hold));
        }
        if has_moving_dst(fl) {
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
pub(super) proof fn lemma_end_flight_ids(pre: ArenasView, post: ArenasView, f: Finished, j: int)
    requires
        spec_ids_wf(pre),
        0 <= j < pre.flights.len(),
        pre.flights[j].id == f.spec_id(),
        post.flights == swap_removed(pre.flights, j),
        pre.next_id <= post.next_id,
    ensures
        spec_flights(pre, post, Input::Finished(f)),
        forall|jj: int| 0 <= jj < post.flights.len() ==> (#[trigger] post.flights[jj]).id < post.next_id,
        forall|a: int, b: int|
            #![trigger post.flights[a], post.flights[b]]
            0 <= a < post.flights.len() && 0 <= b < post.flights.len() && a != b ==> post.flights[a].id
                != post.flights[b].id && post.flights[a].from != post.flights[b].from,
{
    reveal(swap_removed);
    let last = pre.flights.len() - 1;
    // `post.flights[k]` is `pre.flights[last]` at `k == j`, and `pre.flights[k]` elsewhere.
    assert forall|k: int| 0 <= k < post.flights.len() implies pre.flights.contains(#[trigger] post.flights[k])
        && post.flights[k].id != f.spec_id() by {
        let kk = if k == j { last } else { k };
        assert(post.flights[k] == pre.flights[kk]);
        assert(pre.flights[kk].id != pre.flights[j].id);
    };
    assert forall|i: int| 0 <= i < pre.flights.len() && (#[trigger] pre.flights[i]).id != f.spec_id() implies post.flights.contains(
        pre.flights[i],
    ) by {
        assert(i != j);
        let k = if i == last { j } else { i };
        assert(post.flights[k] == pre.flights[i]);
    };
    assert forall|jj: int| 0 <= jj < post.flights.len() implies (#[trigger] post.flights[jj]).id < post.next_id by {
        let kk = if jj == j { last } else { jj };
        assert(post.flights[jj] == pre.flights[kk]);
    };
    assert forall|a: int, b: int|
        #![trigger post.flights[a], post.flights[b]]
        0 <= a < post.flights.len() && 0 <= b < post.flights.len() && a != b implies post.flights[a].id
        != post.flights[b].id && post.flights[a].from != post.flights[b].from by {
        let ka = if a == j { last } else { a };
        let kb = if b == j { last } else { b };
        assert(post.flights[a] == pre.flights[ka] && post.flights[b] == pre.flights[kb]);
    };
}

/// The retirements once a move ended: those of `pre` as they were, and at most one more, which
/// takes the ended move's number; every number below the next and apart from every other's.
pub(super) proof fn lemma_end_retirement_ids(pre: ArenasView, post: ArenasView, f: Finished, j: int)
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
pub(super) proof fn lemma_end_ids_apart(pre: ArenasView, post: ArenasView, f: Finished, j: int)
    requires
        spec_ids_wf(pre),
        0 <= j < pre.flights.len(),
        pre.flights[j].id == f.spec_id(),
        post.flights == swap_removed(pre.flights, j),
        forall|i: int| 0 <= i < pre.retirements.len() ==> #[trigger] post.retirements[i] == pre.retirements[i],
        post.retirements.len() > pre.retirements.len() ==> post.retirements.len() == pre.retirements.len() + 1
            && post.retirements.last().id == f.spec_id(),
    ensures
        forall|i: int, jj: int|
            #![trigger post.retirements[i], post.flights[jj]]
            0 <= i < post.retirements.len() && 0 <= jj < post.flights.len() ==> post.retirements[i].id
                != post.flights[jj].id,
{
    reveal(swap_removed);
    let last = pre.retirements.len() as int;
    let fl_last = pre.flights.len() - 1;
    assert forall|i: int, jj: int|
        #![trigger post.retirements[i], post.flights[jj]]
        0 <= i < post.retirements.len() && 0 <= jj < post.flights.len() implies post.retirements[i].id
        != post.flights[jj].id by {
        let kk = if jj == j { fl_last } else { jj };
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
pub(super) proof fn lemma_end_ids(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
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
pub(super) proof fn lemma_end_flights(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
    requires
        spec_ids_wf(pre),
        spec_flights_wf(pre),
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        post.arenas == s1.arenas,
        post.flights == s1.flights,
    ensures
        spec_flights_wf(post),
{
    reveal(swap_removed);
    assert forall|jj: int| 0 <= jj < post.flights.len() implies {
        &&& (!post.flights[jj].external ==> holds(post, (#[trigger] post.flights[jj]).from, Hold::Live(post.flights[jj].block)))
        &&& (post.flights[jj].external ==> external_arena(post, post.flights[jj].from.arena) && !post.flights[jj].repoint)
        &&& match post.flights[jj].to {
            Location::Page(q) => post.flights[jj].repoint || holds(post, q, Hold::Moving { move_id: post.flights[jj].id }),
            Location::Tier(_) => !post.flights[jj].external && !post.flights[jj].repoint,
        }
    } by {
        let kk = if jj == j { pre.flights.len() - 1 } else { jj };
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
                if !g.repoint {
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
                }
            },
            Location::Tier(_) => {},
        }
    };
}

/// Once a move ended, a retired range waits for a retirement, and a moving range for its move.
pub(super) proof fn lemma_end_holds(pre: ArenasView, s1: ArenasView, post: ArenasView, f: Finished, fl: Flight, j: int, sa: int, src: Held, da: int, dst: Held)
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
    reveal(swap_removed);
    let last = pre.retirements.len() as int;
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies match post.arenas[a].held[k].hold {
        Hold::Retired { retirement } => exists|i: int|
            0 <= i < post.retirements.len() && (#[trigger] post.retirements[i]).id == retirement,
        Hold::Moving { move_id } => exists|jj: int|
            0 <= jj < post.flights.len() && (#[trigger] post.flights[jj]).id == move_id
                && !post.flights[jj].repoint
                && post.flights[jj].to == Location::Page(page_of(post.arenas[a].index, post.arenas[a].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = post.arenas[a].held[k];
        assert(post.arenas[a].held.contains(x));
        assert(kept_by_end(pre, a, x, f, fl, sa, src, da, dst));
        if pre.arenas[a].held.contains(x) && !(!fl.external && a == sa && x == src) && !(has_moving_dst(fl) && a == da && x == dst) {
            let i = choose|i: int| 0 <= i < pre.arenas[a].held.len() && pre.arenas[a].held[i] == x;
            match x.hold {
                Hold::Retired { retirement } => {
                    let r = choose|r: int| 0 <= r < pre.retirements.len() && (#[trigger] pre.retirements[r]).id == retirement;
                    assert(post.retirements[r] == pre.retirements[r]);
                },
                Hold::Moving { move_id } => {
                    let g = choose|g: int|
                        0 <= g < pre.flights.len() && (#[trigger] pre.flights[g]).id == move_id
                            && !pre.flights[g].repoint
                            && pre.flights[g].to == Location::Page(page_of(pre.arenas[a].index, pre.arenas[a].held[i]));
                    if g == j {
                        // The ended move's destination is `dst`, at its own place.
                        assert(has_moving_dst(fl));
                        assert(page_in(fl.to) == page_of(pre.arenas[a].index, x));
                        assert(at_arena(pre, a, page_in(fl.to).arena));
                        lemma_arena_unique(pre, a, da, page_in(fl.to).arena);
                        let n = choose|n: int| 0 <= n < pre.arenas[da].held.len() && pre.arenas[da].held[n] == dst;
                        lemma_ordered_unique(pre.arenas[da].held, i, n);
                        assert(false);
                    }
                    let kk = if g == pre.flights.len() - 1 { j } else { g };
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
pub(super) proof fn lemma_end_emitted(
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
pub(super) proof fn lemma_end_done(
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
        && post.completed == pre.completed && post.writers == pre.writers && post.owner == pre.owner
        && post.tag == pre.tag);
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
pub(super) proof fn lemma_end_state(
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
        v0 == (ArenasView { flights: swap_removed(pre.flights, j), ..pre }),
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
            &&& arena_wf(v1.arenas[sa].held, v1.arenas[sa].bytes)
            &&& forall|x: Held| #[trigger] v1.arenas[sa].held.contains(x) <==> ((pre.arenas[sa].held.contains(x) && x != src) || x
                == source_after(f, fl, src))
        },
        // The destination.
        has_moving_dst(fl) ==> {
            &&& at_arena(pre, da, page_in(fl.to).arena)
            &&& pre.arenas[da].held.contains(dst)
            &&& v1.arenas[da].held.contains(dst)
            &&& dst.offset == page_in(fl.to).offset
            &&& dst.bytes == page_in(fl.to).bytes
            &&& dst.hold == Hold::Moving { move_id: fl.id }
        },
        v2 == (ArenasView { arenas: v2.arenas, ..v1 }),
        !has_moving_dst(fl) ==> v2.arenas == v1.arenas,
        has_moving_dst(fl) ==> {
            &&& v2.arenas.len() == v1.arenas.len()
            &&& forall|b: int| 0 <= b < pre.arenas.len() && b != da ==> #[trigger] v2.arenas[b] == v1.arenas[b]
            &&& v2.arenas[da].index == v1.arenas[da].index
            &&& v2.arenas[da].medium == v1.arenas[da].medium
            &&& v2.arenas[da].bytes == v1.arenas[da].bytes
            &&& arena_wf(v2.arenas[da].held, v2.arenas[da].bytes)
            &&& f.spec_ok() ==> forall|x: Held| #[trigger] v2.arenas[da].held.contains(x) <==> ((v1.arenas[da].held.contains(x)
                && x != dst) || x == destination_after(fl, dst))
            &&& !f.spec_ok() ==> forall|x: Held| #[trigger] v2.arenas[da].held.contains(x) <==> (v1.arenas[da].held.contains(x)
                && x != dst)
            &&& !f.spec_ok() ==> free_in(v2.arenas[da].held, dst.offset as int, dst.bytes as int)
        },
        // The outputs.
        dealloc == (if has_moving_dst(fl) && !f.spec_ok() { seq![page_in(fl.to)] } else { Seq::<Page>::empty() }),
        s1 == (ArenasView { outputs: s1.outputs, ..v2 }),
        super::seq_extends(v2.outputs, s1.outputs),
        forall|k: int| v2.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
            Output::Deallocate(d) => d.spec_pages() == dealloc && dealloc.len() > 0,
            Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && !fl.repoint && r.spec_block() == fl.block && r.spec_from()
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
    assert(s1.flights == swap_removed(pre.flights, j));
    assert(s1.arenas == v2.arenas);
    assert(s1.retirements == v1.retirements);
    assert(v0.retirements == pre.retirements);
    // Every arena keeps I1, and its number and size.
    assert forall|b: int| 0 <= b < pre.arenas.len() implies {
        &&& (#[trigger] s1.arenas[b]).index == pre.arenas[b].index
        &&& s1.arenas[b].medium == pre.arenas[b].medium
        &&& s1.arenas[b].bytes == pre.arenas[b].bytes
        &&& arena_wf(s1.arenas[b].held, s1.arenas[b].bytes)
    } by {
        assert(arena_wf(pre.arenas[b].held, pre.arenas[b].bytes));
        if fl.external || b != sa {
            assert(v1.arenas[b] == pre.arenas[b]);
        }
        if has_moving_dst(fl) && b != da {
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
        assert(fl.external || sa_ != dst || !has_moving_dst(fl));
        // `v1`'s arena `b` against `pre`'s.
        let in1 = v1.arenas[b].held.contains(x);
        if !fl.external && b == sa {
            assert(in1 <==> ((pre.arenas[sa].held.contains(x) && x != src) || x == sa_));
        } else {
            assert(v1.arenas[b] == pre.arenas[b]);
        }
        if has_moving_dst(fl) {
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
    if has_moving_dst(fl) && !f.spec_ok() {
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
        Output::Deallocate(d) => has_moving_dst(fl) && !f.spec_ok() && d.spec_pages() == seq![page_in(fl.to)],
        Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && !fl.repoint && r.spec_block() == fl.block && r.spec_from()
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

/// A move's output, as `emitted_one` states it of the ledger `v` after the step.
pub open spec fn move_out(pre: ArenasView, v: ArenasView, m: Move) -> bool {
    &&& pre.next_id <= m.spec_id()
    &&& m.spec_ledger() == (pre.owner, pre.tag)
    &&& m.spec_after() == v.writers
    &&& exists|j: int|
        0 <= j < v.flights.len() && (#[trigger] v.flights[j]).id == m.spec_id() && v.flights[j].block == m.spec_block()
            && v.flights[j].from == m.spec_page() && v.flights[j].to == m.spec_to() && v.flights[j].released.is_none()
            && !v.flights[j].repoint && !m.spec_repoint()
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
            && !page_pinned(pre, cur.flights[j].from)
            && cur.flights[j].owner == pre.lessee
    &&& super::seq_extends(pre.outputs, cur.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < cur.outputs.len() ==> match #[trigger] cur.outputs[k] {
        Output::Move(m) => move_out(pre, cur, m),
        _ => false,
    }
}

/// Holds grow with the ranges an arena holds.
pub(super) proof fn lemma_holds_grow(v: ArenasView, w: ArenasView, p: Page, h: Hold)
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
    &&& !page_pinned(c0, page)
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
    &&& c1.flights.last() == (Flight { id: fid, block, from: page, to, align, released: None, owner: c0.lessee, external, repoint: false })
    &&& match c1.outputs.last() {
        Output::Move(m) => m.spec_id() == fid && m.spec_ledger() == (c0.owner, c0.tag) && m.spec_block() == block
            && m.spec_page() == page && m.spec_to() == to && m.spec_after() == c0.writers && m.spec_owner() == c0.lessee
            && !m.spec_repoint(),
        _ => false,
    }
    &&& c1.arenas.len() == c0.arenas.len()
    &&& !is_page(to) ==> c1.arenas == c0.arenas
    &&& is_page(to) ==> {
        &&& forall|b: int| 0 <= b < c0.arenas.len() && b != qa ==> #[trigger] c1.arenas[b] == c0.arenas[b]
        &&& c1.arenas[qa].index == c0.arenas[qa].index
        &&& c1.arenas[qa].medium == c0.arenas[qa].medium
        &&& c1.arenas[qa].bytes == c0.arenas[qa].bytes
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
pub(super) proof fn lemma_move_arenas(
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
pub(super) proof fn lemma_move_ids(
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
pub(super) proof fn lemma_move_flights(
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
        &&& (c1.flights[j].external ==> external_arena(c1, c1.flights[j].from.arena) && !c1.flights[j].repoint)
        &&& match c1.flights[j].to {
            Location::Page(q) => c1.flights[j].repoint || holds(c1, q, Hold::Moving { move_id: c1.flights[j].id }),
            Location::Tier(_) => !c1.flights[j].external && !c1.flights[j].repoint,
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
                    if !g.repoint {
                        lemma_holds_grow(c0, c1, q, Hold::Moving { move_id: g.id });
                    }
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
pub(super) proof fn lemma_move_holds(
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
            0 <= j < c1.flights.len() && (#[trigger] c1.flights[j]).id == move_id
                && !c1.flights[j].repoint
                && c1.flights[j].to == Location::Page(page_of(c1.arenas[b].index, c1.arenas[b].held[k])),
        Hold::Live(_) => true,
    } by {
        let x = c1.arenas[b].held[k];
        assert(c1.arenas[b].held.contains(x));
        if is_page(to) && b == qa && x == moving_range(to, align, fid) {
            assert(c1.arenas[b].index == page_in(to).arena);
            assert(page_of(c1.arenas[b].index, x) == page_in(to));
            assert(to == Location::Page(page_in(to)));
            assert(!c1.flights[last].repoint);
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
                        0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).id == move_id
                            && !c0.flights[j].repoint
                            && c0.flights[j].to == Location::Page(page_of(c0.arenas[b].index, c0.arenas[b].held[i]));
                    assert(c1.flights[j] == c0.flights[j]);
                },
                _ => {},
            }
        }
    };
}

/// A move's step keeps what the answer's progress states against `pre`.
pub(super) proof fn lemma_move_progress(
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
pub(super) proof fn lemma_move_started(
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
    } by {
        if is_page(to) && b != qa {
            assert(c1.arenas[b] == c0.arenas[b]);
        }
    };
}

/// The moves of an answered `migrate` question are a step of the ledger, and keep its invariant.
pub(super) proof fn lemma_migrated_done(pre: ArenasView, c: ArenasView, s1: ArenasView, post: ArenasView, mig: Migrated, retry: Seq<(BlockId, Demand)>)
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
        post.tag == s1.tag,
        post.lessee == s1.lessee,
        post.names == s1.names,
        post.page_pins == s1.page_pins,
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
        && !page_pinned(pre, post.flights[k].from)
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


impl Arenas {
    /// The move in flight from `p`, if any, in O(1) via `all_flight_pages` + `flights`.
    pub(super) fn flight_from(&self, p: Page) -> (res: Option<usize>)
        requires
            self.flights.wf(),
            spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
            self.all_flight_pages.wf(),
            spec_flight_index_wf(
                self.flights.vals_spec(),
                self.all_flight_pages.map_view(),
                self.external_flight_pages.map_view(),
            ),
        ensures
            match res {
                Some(j) => j < self.flights.keys_spec().len()
                    && j < self.view().flights.len()
                    && self.view().flights[j as int].from == p,
                None => !moving_from(self.view(), p),
            },
    {
        let k = page_key(p);
        let id = match self.all_flight_pages.get(&k) {
            Some(id) => *id,
            None => {
                proof {
                    reveal(spec_flight_index_wf);
                    if moving_from(self.view(), p) {
                        let j = choose|j: int|
                            0 <= j < self.view().flights.len() && (#[trigger] self.view().flights[j]).from == p;
                        assert(spec_page_key(self.view().flights[j].from) == k);
                    }
                }
                return None;
            },
        };
        let res = self.flights.find(&id);
        proof {
            reveal(spec_flight_index_wf);
            reveal(spec_flights_map_wf);
            assert(self.all_flight_pages.map_view().dom().contains(k));
            assert(self.all_flight_pages.map_view()[k] == id);
            let w = choose|w: int|
                0 <= w < self.view().flights.len() && spec_page_key((#[trigger] self.view().flights[w]).from) == k;
            lemma_page_key_injective(self.view().flights[w].from, p);
            assert(self.view().flights[w].from == p);
            assert(self.view().flights[w].id == id);
            assert(self.flights.keys_spec()[w] == id);
            self.flights.lemma_map_view_at(w);
            assert(self.flights.dom_spec().contains(id));
            match res {
                Some(j) => {
                    assert(self.flights.keys_spec()[j as int] == id);
                    self.flights.lemma_map_view_at(j as int);
                    assert(self.flights.vals_spec()[j as int] == self.flights.map_view()[id]);
                    assert(self.flights.vals_spec()[w] == self.flights.map_view()[id]);
                    assert(self.view().flights[j as int].from == p);
                },
                None => {
                    assert(false);
                },
            }
        }
        res
    }

    /// The move in flight numbered `id`, if any, in O(1) via `self.flights.find`.
    pub(super) fn flight_index(&self, id: u64) -> (res: Option<usize>)
        requires
            self.flights.wf(),
            spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
        ensures
            match res {
                Some(j) => j < self.flights.keys_spec().len()
                    && j < self.view().flights.len()
                    && self.view().flights[j as int].id == id,
                None => forall|k: int| 0 <= k < self.view().flights.len() ==> (#[trigger] self.view().flights[k]).id != id,
            },
    {
        let res = self.flights.find(&id);
        proof {
            reveal(spec_flights_map_wf);
            match res {
                Some(j) => {
                    assert(self.flights.keys_spec()[j as int] == id);
                    assert(self.view().flights[j as int].id == id);
                },
                None => {
                    assert forall|k: int| 0 <= k < self.view().flights.len() implies (#[trigger] self.view().flights[k]).id != id by {
                        if self.view().flights[k].id == id {
                            assert(self.flights.keys_spec()[k] == id);
                            self.flights.lemma_map_view_at(k);
                            assert(self.flights.dom_spec().contains(id));
                        }
                    };
                },
            }
        }
        res
    }

    /// The move `id` of a shortage episode ended: the episode no longer waits for it, and waits for
    /// the retirement of its source when the move retired it.
    pub(super) fn note_moved(&mut self, id: u64, retired: bool)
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
            final(self).publish_demand_counts == old(self).publish_demand_counts,
            spec_publish_index_wf(
                final(self).question,
                final(self).pending_publishes.view(),
                final(self).publish_demand_counts.map_view(),
            ),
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
        let ghost pre_q = self.question;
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
        proof {
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(self.question, k) == spec_question_page_count(pre_q, k) by {};
        }
    }

    /// The position of the range the arenas hold at the page `p` as `hold`.
    pub(super) fn locate(&self, p: Page, Ghost(hold): Ghost<Hold>) -> (a: usize)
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
    pub(super) fn end_places(&self, fl: &Flight) -> (res: (usize, usize))
        requires
            spec_arenas_wf(self.view()),
            !fl.external ==> holds(self.view(), fl.from, Hold::Live(fl.block)),
            has_moving_dst(*fl) ==> holds(self.view(), page_in(fl.to), Hold::Moving { move_id: fl.id }),
        ensures
            !fl.external ==> {
                &&& at_arena(self.view(), res.0 as int, fl.from.arena)
                &&& 0 <= extents::place(self.view().arenas[res.0 as int].held, fl.from.offset) < self.view().arenas[res.0 as int].held.len()
                &&& self.view().arenas[res.0 as int].held[extents::place(self.view().arenas[res.0 as int].held, fl.from.offset)].offset == fl.from.offset
                &&& self.view().arenas[res.0 as int].held[extents::place(self.view().arenas[res.0 as int].held, fl.from.offset)].bytes == fl.from.bytes
                &&& self.view().arenas[res.0 as int].held[extents::place(self.view().arenas[res.0 as int].held, fl.from.offset)].hold == Hold::Live(fl.block)
            },
            has_moving_dst(*fl) ==> {
                &&& at_arena(self.view(), res.1 as int, page_in(fl.to).arena)
                &&& 0 <= extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset) < self.view().arenas[res.1 as int].held.len()
                &&& self.view().arenas[res.1 as int].held[extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset)].offset == page_in(fl.to).offset
                &&& self.view().arenas[res.1 as int].held[extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset)].bytes == page_in(fl.to).bytes
                &&& self.view().arenas[res.1 as int].held[extents::place(self.view().arenas[res.1 as int].held, page_in(fl.to).offset)].hold == Hold::Moving { move_id: fl.id }
            },
            !has_moving_dst(*fl) ==> res.1 == res.0,
    {
        let sa = if fl.external { 0 } else { self.locate(fl.from, Ghost(Hold::Live(fl.block))) };
        if fl.repoint {
            return (sa, sa);
        }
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
    pub(super) fn end_source(&mut self, fin: &Finished, fl: &Flight, sa: usize, Ghost(sk): Ghost<int>, Ghost(src): Ghost<Held>)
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
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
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
            unheld_monotone(*old(self), *final(self)),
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
    pub(super) fn end_destination(&mut self, fin: &Finished, fl: &Flight, da: usize, Ghost(dk): Ghost<int>, Ghost(dst): Ghost<Held>) -> (pages: Vec<Page>)
        requires
            has_moving_dst(*fl) ==> {
                &&& 0 <= da < old(self).view().arenas.len()
                &&& arena_wf(old(self).view().arenas[da as int].held, old(self).view().arenas[da as int].bytes)
                &&& 0 <= dk < old(self).view().arenas[da as int].held.len()
                &&& old(self).view().arenas[da as int].held[dk] == dst
                &&& dst.offset == page_in(fl.to).offset
            },
        ensures
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
            final(self).view() == (ArenasView { arenas: final(self).view().arenas, ..old(self).view() }),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            pages@ == (if has_moving_dst(*fl) && !fin.spec_ok() { seq![page_in(fl.to)] } else { Seq::<Page>::empty() }),
            !has_moving_dst(*fl) ==> final(self).view().arenas == old(self).view().arenas,
            has_moving_dst(*fl) ==> {
                &&& final(self).view().arenas.len() == old(self).view().arenas.len()
                &&& forall|b: int|
                    0 <= b < old(self).view().arenas.len() && b != da ==> #[trigger] final(self).view().arenas[b]
                        == old(self).view().arenas[b]
                &&& final(self).view().arenas[da as int].index == old(self).view().arenas[da as int].index
                &&& final(self).view().arenas[da as int].medium == old(self).view().arenas[da as int].medium
                &&& final(self).view().arenas[da as int].bytes == old(self).view().arenas[da as int].bytes
                &&& arena_wf(final(self).view().arenas[da as int].held, final(self).view().arenas[da as int].bytes)
                &&& fin.spec_ok() ==> forall|x: Held|
                    #[trigger] final(self).view().arenas[da as int].held.contains(x) <==> ((old(self).view().arenas[da
                        as int].held.contains(x) && x != dst) || x == destination_after(*fl, dst))
                &&& !fin.spec_ok() ==> forall|x: Held|
                    #[trigger] final(self).view().arenas[da as int].held.contains(x) <==> (old(self).view().arenas[da
                        as int].held.contains(x) && x != dst)
                &&& !fin.spec_ok() ==> free_in(final(self).view().arenas[da as int].held, dst.offset as int, dst.bytes as int)
            },
            unheld_monotone(*old(self), *final(self)),
    {
        let mut pages: Vec<Page> = Vec::new();
        if !fl.repoint {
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
        }
        proof {
            if has_moving_dst(*fl) && !fin.spec_ok() {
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
    pub(super) fn end_outputs(&mut self, fin: &Finished, fl: &Flight, pages: Vec<Page>)
        requires
            old(self).outputs.wf(),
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
            final(self).view() == (ArenasView { outputs: final(self).view().outputs, ..old(self).view() }),
            final(self).outputs.wf(),
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            super::seq_extends(old(self).view().outputs, final(self).view().outputs),
            forall|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len()
                    ==> match #[trigger] final(self).view().outputs[k] {
                    Output::Deallocate(d) => d.spec_pages() == pages@ && pages@.len() > 0,
                    Output::Repointed(r) => fin.spec_ok() && fl.released.is_none() && !fl.repoint && r.spec_block() == fl.block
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
        if fin.ok && fl.released.is_none() && !fl.repoint {
            let after = copy_stamps(&fin.after);
            self.outputs.push_back(Output::Repointed(Repointed { block: fl.block, from: fl.from, to: fl.to, after }));
        } else if fl.external && !fl.repoint {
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

    /// Removes the `j`-th flight from `self.flights` and its O(1) source-page indices in O(1),
    /// returning the removed flight while keeping `spec_flights_map_wf` and `spec_flight_index_wf`.
    pub(super) fn take_flight(&mut self, j: usize) -> (fl: Flight)
        requires
            old(self).wf(),
            j < old(self).flights.keys_spec().len(),
            j < old(self).view().flights.len(),
        ensures
            fl == old(self).view().flights[j as int],
            final(self).arenas@ == old(self).arenas@,
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
            final(self).flights.wf(),
            final(self).all_flight_pages.wf(),
            final(self).external_flight_pages.wf(),
            spec_flights_map_wf(final(self).flights.keys_spec(), final(self).flights.vals_spec()),
            spec_flight_index_wf(
                final(self).flights.vals_spec(),
                final(self).all_flight_pages.map_view(),
                final(self).external_flight_pages.map_view(),
            ),
            final(self).view() == (ArenasView {
                flights: swap_removed(old(self).view().flights, j as int),
                ..old(self).view()
            }),
            spec_arenas_wf(final(self).view()),
            !fl.external ==> holds(final(self).view(), fl.from, Hold::Live(fl.block)),
            has_moving_dst(fl) ==> holds(final(self).view(), page_in(fl.to), Hold::Moving { move_id: fl.id }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre_self = *self;
        let ghost pre = self.view();
        let ghost pre_all = self.all_flight_pages.map_view();
        let ghost pre_ext = self.external_flight_pages.map_view();
        let (_, fl) = self.flights.remove_at(j);
        let fl_key = page_key(fl.from);
        let _ = self.all_flight_pages.remove(&fl_key);
        if fl.external {
            let _ = self.external_flight_pages.remove(&fl_key);
        }
        proof {
            let v0 = self.view();
            lemma_flights_remove_wf(
                pre_self.flights,
                self.flights,
                pre_all,
                self.all_flight_pages.map_view(),
                pre_ext,
                self.external_flight_pages.map_view(),
                j as int,
                fl,
            );
            if !fl.external {
                assert(holds(pre, fl.from, Hold::Live(fl.block)));
            }
            if !fl.repoint {
                match fl.to {
                    Location::Page(q) => {
                        assert(holds(pre, q, Hold::Moving { move_id: fl.id }));
                    },
                    Location::Tier(_) => {},
                }
            }
            assert(v0.arenas == pre.arenas);
            lemma_same_arenas(pre, v0);
            super::lemma_unheld_monotone_same_arenas(pre_self, *self);
        }
        fl
    }

    /// Emits fixity transitions and records late-retired / late-fixed state at a move's end.
    pub(super) fn end_fixity(&mut self, fin: &Finished, fl: &Flight, retire: bool)
        requires
            old(self).outputs.wf(),
            old(self).names.wf(),
            old(self).page_pins.wf(),
            old(self).late.wf(),
            old(self).late_retired.wf(),
            old(self).flights.wf(),
            old(self).all_flight_pages.wf(),
            spec_flights_map_wf(old(self).flights.keys_spec(), old(self).flights.vals_spec()),
            spec_flight_index_wf(
                old(self).flights.vals_spec(),
                old(self).all_flight_pages.map_view(),
                old(self).external_flight_pages.map_view(),
            ),
            spec_arenas_wf(old(self).view()),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).outputs.wf(),
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late.wf(),
            final(self).late_retired.wf(),
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
            final(self).view() == (ArenasView { outputs: final(self).view().outputs, ..old(self).view() }),
            fixity_stated(old(self).view(), final(self).view(), old(self).view()),
    {
        let ghost s0 = self.view();
        if retire {
            let mut late_pages: Vec<Page> = Vec::new();
            if !fl.external {
                late_pages.push(fl.from);
            }
            if !fl.repoint && fl.released.is_some() {
                if let Location::Page(q) = fl.to {
                    late_pages.push(q);
                }
            }
            if late_pages.len() > 0 {
                self.note_late_retired(&late_pages);
            }
        }
        if fin.ok && fl.released.is_none() && !fl.repoint {
            if let Location::Page(q) = fl.to {
                if self.holds_at(q, Hold::Live(fl.block)) {
                    let b_fixed = self.is_fixed(fl.block);
                    let p_pinned = self.is_page_pinned(q);
                    if b_fixed || p_pinned {
                        let mut pages: Vec<Page> = Vec::new();
                        pages.push(q);
                        proof {
                            assert(pages@[0] == q);
                            assert(stated_fixity(s0, q, true));
                        }
                        if p_pinned {
                            self.note_late_retired(&pages);
                        }
                        self.state_fixity(pages, true, Ghost(s0));
                        if b_fixed {
                            let mut blocks: Vec<BlockId> = Vec::new();
                            blocks.push(fl.block);
                            self.note_late(&blocks);
                        }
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
            if !self.is_fixed(fl.block)
                && !self.is_page_pinned(fl.from)
                && self.holds_at(fl.from, Hold::Live(fl.block))
                && self.flight_from(fl.from).is_none()
            {
                let mut pages: Vec<Page> = Vec::new();
                pages.push(fl.from);
                proof {
                    assert(pages@[0] == fl.from);
                    assert(stated_fixity(s0, fl.from, false));
                }
                self.state_fixity(pages, false, Ghost(s0));
            }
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
    pub(super) fn finished(&mut self, fin: Finished)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Finished(fin)),
            unheld_monotone(*old(self), *final(self)),
    {
        // Every arena's ranges are ordered (I1) and a range is found at the place of its offset:
        // facts the steps and lemmas below read whole, so this body only passes them on. Hidden,
        // they are not instantiated over every pair of the ranges of the four ledgers it names.
        hide(ordered);
        hide(extents::place);
        hide(unheld_monotone);
        let ghost pre_self = *self;
        let ghost pre = self.view();
        let ghost input = Input::Finished(fin);
        let j = match self.flight_index(fin.id) {
            Some(j) => j,
            None => {
                self.refuse(1);
                proof {
                    lemma_ignored(pre, self.view(), input);
                    super::lemma_unheld_monotone_same_arenas(pre_self, *self);
                }
                return;
            },
        };
        let fl = self.take_flight(j);
        let ghost v0 = self.view();
        let retire = fin.ok || fl.released.is_some();
        // The source and the destination, located before anything changes.
        let (sa, da) = self.end_places(&fl);
        let ghost sk = if !fl.external { extents::place(v0.arenas[sa as int].held, fl.from.offset) } else { 0 };
        let ghost dk = if has_moving_dst(fl) {
            extents::place(v0.arenas[da as int].held, page_in(fl.to).offset)
        } else {
            sk
        };
        let ghost src = if !fl.external {
            self.arenas@[sa as int].held@[sk]
        } else {
            Held { offset: 0, bytes: 0, align: 0, hold: Hold::Live(fl.block) }
        };
        let ghost dst = if has_moving_dst(fl) { self.arenas@[da as int].held@[dk] } else { src };
        proof {
            if !fl.external {
                assert(pre.arenas[sa as int].held[sk] == src);
                assert(pre.arenas[sa as int].held.contains(src));
                assert(arena_wf(v0.arenas[sa as int].held, v0.arenas[sa as int].bytes));
            }
            if has_moving_dst(fl) {
                assert(pre.arenas[da as int].held[dk] == dst);
                assert(pre.arenas[da as int].held.contains(dst));
                assert(arena_wf(v0.arenas[da as int].held, v0.arenas[da as int].bytes));
            }
        }
        let ghost before_src = *self;
        self.end_source(&fin, &fl, sa, Ghost(sk), Ghost(src));
        let ghost after_src = *self;
        let ghost v1 = self.view();
        proof {
            super::lemma_unheld_monotone_trans(pre_self, before_src, after_src);
            if has_moving_dst(fl) {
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
        let ghost after_dst = *self;
        let ghost v2 = self.view();
        proof {
            super::lemma_unheld_monotone_trans(pre_self, after_src, after_dst);
        }
        let ghost dealloc = pages@;
        self.end_outputs(&fin, &fl, pages);
        let ghost s0 = self.view();
        proof {
            lemma_end_state(pre, v0, v1, v2, s0, fin, fl, j as int, sa as int, src, da as int, dst, dealloc);
            lemma_end_wf(pre, s0, s0, fin, fl, j as int, sa as int, src, da as int, dst);
        }
        self.end_fixity(&fin, &fl, retire);
        let ghost s1 = self.view();
        proof {
            lemma_end_fixed(pre, s0, s1, fin, fl, j as int, sa as int, src, da as int, dst);
        }
        self.note_moved(fl.id, retire);
        let ghost s2 = self.view();
        self.check_waiting();
        proof {
            super::lemma_unheld_monotone_same_arenas(after_dst, *self);
            super::lemma_unheld_monotone_trans(pre_self, after_dst, *self);
            lemma_end_done(pre, s1, s2, self.view(), fin, fl, j as int, sa as int, src, da as int, dst);
        }
    }

    /// Checks a move the allocator answered: from a live page that is not moving, to a tier, or
    /// to free bytes of an arena at the page's alignment. Returns the page's block, its alignment
    /// and the destination's arena, or `None` for a move the ledger refuses. Whether the block is
    /// fixed is the caller's to check ([`Arenas::migrated`]).
    pub(super) fn check_move(&self, page: Page, to: Location) -> (res: Option<(BlockId, u64, usize)>)
        requires
            spec_arenas_wf(self.view()),
            self.flights.wf(),
            spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
            self.all_flight_pages.wf(),
            spec_flight_index_wf(
                self.flights.vals_spec(),
                self.all_flight_pages.map_view(),
                self.external_flight_pages.map_view(),
            ),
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
    pub(super) fn migrated(&mut self, mig: Migrated)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Migrated(mig)),
            unheld_monotone(*old(self), *final(self)),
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
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)|
                spec_question_page_count(self.question, k) == spec_question_page_count(pre.question, k) by {};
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
        let mut late: DenseMap<BlockId, ()> = DenseMap::new();
        core::mem::swap(&mut late, &mut self.late);
        let mut late_retired: DenseMap<(u32, u64, u64), ()> = DenseMap::new();
        core::mem::swap(&mut late_retired, &mut self.late_retired);
        let mut accepted: Vec<u64> = Vec::new();
        let mut move_fixed: Vec<Page> = Vec::new();
        let mut refused: u64 = 0;
        let mut i: usize = 0;
        while i < mig.moves.len()
            invariant
                0 <= i <= mig.moves@.len(),
                late.wf(),
                late_retired.wf(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.page_pins.wf(),
                self.late.wf(),
                self.late_retired.wf(),
                self.flights.wf(),
                spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
                self.all_flight_pages.wf(),
                self.external_flight_pages.wf(),
                self.publish_demand_counts.wf(),
                spec_flight_index_wf(
                    self.flights.vals_spec(),
                    self.all_flight_pages.map_view(),
                    self.external_flight_pages.map_view(),
                ),
                spec_publish_index_wf(
                    self.question,
                    self.pending_publishes.view(),
                    self.publish_demand_counts.map_view(),
                ),
                migrating(pre, self.view()),
                unheld_monotone(*old(self), *self),
                forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(self.view(), #[trigger] move_fixed@[j], true),
            decreases mig.moves@.len() - i,
        {
            let (page, to) = mig.moves[i];
            let ghost c0 = self.view();
            // A move needs a number: once they ran out, every move is refused.
            let checked = if self.next_id < u64::MAX { self.check_move(page, to) } else { None };
            // A block another queue pair names or a page individually publish-pinned is fixed: no
            // move of it starts. A move of a block stated fixed or a page retired/pinned after the
            // question was asked is dropped without a refusal: the allocator could not know, and
            // its destination returns to it as a refused move's does, when the next question finds
            // that the move did not start.
            let checked = match checked {
                Some((block, align, qa)) => {
                    if self.is_fixed(block) {
                        if !late.contains_key(&block) {
                            refused = if refused < u64::MAX { refused + 1 } else { refused };
                        }
                        None
                    } else if self.is_page_pinned(page) {
                        if !late_retired.contains_key(&page_key(page)) {
                            refused = if refused < u64::MAX { refused + 1 } else { refused };
                        }
                        None
                    } else {
                        Some((block, align, qa))
                    }
                },
                None => {
                    if !late_retired.contains_key(&page_key(page)) {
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
                    let ghost pre_all = self.all_flight_pages.map_view();
                    let ghost pre_ext = self.external_flight_pages.map_view();
                    let ghost pre_keys = self.flights.keys_spec();
                    let ghost pre_vals = self.flights.vals_spec();
                    proof {
                        reveal(spec_flights_map_wf);
                        if self.flights.dom_spec().contains(fid) {
                            let idx = choose|idx: int| 0 <= idx < pre_keys.len() && pre_keys[idx] == fid;
                            assert(pre_vals[idx].id == fid);
                            assert(c0.flights[idx].id < c0.next_id);
                        }
                        assert(!self.flights.dom_spec().contains(fid));
                    }
                    let fl = Flight { id: fid, block, from: page, to, align, released: None, owner, external: false, repoint: false };
                    let _prev = self.flights.insert(fid, fl);
                    let _ = self.all_flight_pages.insert(page_key(page), fid);
                    let after = copy_stamps(&self.writers);
                    self.outputs.push_back(Output::Move(Move {
                        id: fid,
                        owner,
                        ledger: (self.owner, self.tag),
                        block,
                        page,
                        to,
                        after,
                        repoint: false,
                    }));
                    accepted.push(fid);
                    let ghost c1 = self.view();
                    let ghost mf0 = move_fixed@;
                    move_fixed.push(page);
                    if let Location::Page(q) = to {
                        move_fixed.push(q);
                    }
                    proof {
                        reveal(crate::collections::dense_insert_vals_spec);
                        reveal(spec_flights_map_wf);
                        assert(_prev.is_none());
                        assert(self.flights.keys_spec() =~= pre_keys.push(fid));
                        assert(self.flights.vals_spec() =~= pre_vals.push(fl));
                        assert forall|k: int| 0 <= k < self.flights.keys_spec().len() implies
                            #[trigger] self.flights.keys_spec()[k] == self.flights.vals_spec()[k].id
                        by {
                            if k < pre_keys.len() {
                                assert(self.flights.keys_spec()[k] == pre_keys[k]);
                                assert(self.flights.vals_spec()[k] == pre_vals[k]);
                            }
                        };
                        lemma_flight_index_push(
                            c0.flights,
                            self.flights.vals_spec(),
                            pre_all,
                            self.all_flight_pages.map_view(),
                            pre_ext,
                            self.external_flight_pages.map_view(),
                            fl,
                        );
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
            let ghost pre_q = self.question;
            self.question = Question::Waiting { retry, flights: accepted, retirements: Vec::new() };
            let ghost s2 = self.view();
            proof {
                reveal(spec_publish_index_wf);
                assert forall|k: (u32, u64, u64)|
                    spec_question_page_count(self.question, k) == spec_question_page_count(pre_q, k) by {};
            }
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


}

} // verus!
