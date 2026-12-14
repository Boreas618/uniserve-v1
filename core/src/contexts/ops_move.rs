//! Changes of group: `MoveGroup`.
//!
//! `move_group` changes a request's group at a step boundary, copying to the new group every
//! shared block the request holds that the group does not know.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use crate::collections::DenseMap;
use crate::key::Key;

#[cfg(verus_keep_ghost)]
use super::ops_fault::{
    config_body, content_body, lemma_below, lemma_config_wf, lemma_content_inv, lemma_req_inv,
    lemma_retained_inv, lemma_step_inv, req_body, retained_body, step_body,
};
use super::safety::{dec_held_cell, inc_held_cell};
#[cfg(verus_keep_ghost)]
use super::safety::{
    has_holder, lemma_digests_frame, lemma_free_hint_frame, lemma_group_tails_insert,
    lemma_group_unheld_insert_unnamed, lemma_held_inv_frame, lemma_id_index_frame,
    lemma_snap_frame, lemma_snap_slot_frame, lemma_tail_count_can_inc,
    lemma_tail_count_same_shared, spec_snaps_kept,
};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {
// ---------------------------------------------------------------------------
// MoveGroup
// ---------------------------------------------------------------------------

/// `f` is shared block `e` copied to another group under its key, without an identity there.
spec fn move_copy(e: Shared, f: Shared) -> bool {
    &&& f.computation == e.computation
    &&& f.ctx == e.ctx
    &&& f.form == e.form
    &&& f.id.is_none()
    &&& f.tokens@ == e.tokens@
    &&& f.val@ == e.val@
}

/// A cell of `p` before `(c, k)` in row-major order holds the shared block under `x`.
spec fn move_scanned(p: Request, ni: int, c: int, k: int, x: Key) -> bool {
    exists|c2: int, k2: int|
        0 <= c2 && 0 <= k2 < ni && (c2 < c || (c2 == c && k2 < k))
        && #[trigger] p.tab@[c2]@[k2] == Cell::Shared(x)
}

/// `cur` is `pre` whose group `g2` gained a copy of every shared block request `r` holds in its
/// cells before `(c, k)` and `g2` did not know.
spec fn move_copied(pre: Contexts, cur: Contexts, r: int, g2: int, c: int, k: int) -> bool {
    let p = pre.reqs@[r];
    let g1 = p.group as int;
    &&& cur.block_size == pre.block_size
    &&& cur.max_len == pre.max_len
    &&& cur.max_bound == pre.max_bound
    &&& cur.max_in_flight == pre.max_in_flight
    &&& cur.max_ahead == pre.max_ahead
    &&& cur.num_indices == pre.num_indices
    &&& cur.decls@ == pre.decls@
    &&& cur.tier == pre.tier
    &&& cur.computation == pre.computation
    &&& cur.publishing == pre.publishing
    &&& cur.ever@ == pre.ever@
    &&& cur.pubs@ == pre.pubs@
    &&& cur.skipped@ == pre.skipped@
    &&& cur.outputs == pre.outputs
    &&& cur.reqs@ == pre.reqs@
    &&& cur.by_id == pre.by_id
    &&& cur.free_hint == pre.free_hint
    &&& cur.tail_count_inv()
    &&& cur.shared@.len() == pre.shared@.len()
    &&& forall|g: int| 0 <= g < pre.shared@.len() && g != g2 ==> #[trigger] cur.shared@[g] == pre.shared@[g]
    &&& cur.shared@[g2].wf()
    &&& forall|x: Key| #[trigger] cur.has(g2, x)
        <==> (pre.has(g2, x) || move_scanned(p, pre.num_indices as int, c, k, x))
    &&& forall|x: Key| pre.has(g2, x) ==> #[trigger] cur.entry(g2, x) == pre.entry(g2, x)
    &&& forall|x: Key| !pre.has(g2, x) && #[trigger] cur.has(g2, x) ==> move_copy(pre.entry(g1, x), cur.entry(g2, x))
}

proof fn lemma_scanned_next(p: Request, ni: int, c: int, k: int, x: Key)
    requires
        0 <= c,
        0 <= k < ni,
    ensures
        move_scanned(p, ni, c, k + 1, x) <==> (move_scanned(p, ni, c, k, x) || p.tab@[c]@[k] == Cell::Shared(x)),
{
    if move_scanned(p, ni, c, k + 1, x) {
        let (c2, k2) = choose|c2: int, k2: int|
            0 <= c2 && 0 <= k2 < ni && (c2 < c || (c2 == c && k2 < k + 1))
            && #[trigger] p.tab@[c2]@[k2] == Cell::Shared(x);
        if !(c2 == c && k2 == k) {
            assert(move_scanned(p, ni, c, k, x));
        }
    }
    if move_scanned(p, ni, c, k, x) {
        let (c2, k2) = choose|c2: int, k2: int|
            0 <= c2 && 0 <= k2 < ni && (c2 < c || (c2 == c && k2 < k))
            && #[trigger] p.tab@[c2]@[k2] == Cell::Shared(x);
        assert(move_scanned(p, ni, c, k + 1, x));
    }
    if p.tab@[c]@[k] == Cell::Shared(x) {
        assert(move_scanned(p, ni, c, k + 1, x));
    }
}

/// A row whose cells from `lim` on hold no shared block is scanned once its first `lim` are.
proof fn lemma_scanned_row(p: Request, ni: int, c: int, lim: int, x: Key)
    requires
        0 <= c,
        0 <= lim <= ni,
        forall|k2: int| lim <= k2 < ni ==> !(#[trigger] p.tab@[c]@[k2] is Shared),
    ensures
        move_scanned(p, ni, c, lim, x) <==> move_scanned(p, ni, c + 1, 0, x),
{
    if move_scanned(p, ni, c + 1, 0, x) {
        let (c2, k2) = choose|c2: int, k2: int|
            0 <= c2 && 0 <= k2 < ni && (c2 < c + 1 || (c2 == c + 1 && k2 < 0))
            && #[trigger] p.tab@[c2]@[k2] == Cell::Shared(x);
        if c2 == c {
            assert(k2 < lim);
        }
        assert(move_scanned(p, ni, c, lim, x));
    }
    if move_scanned(p, ni, c, lim, x) {
        let (c2, k2) = choose|c2: int, k2: int|
            0 <= c2 && 0 <= k2 < ni && (c2 < c || (c2 == c && k2 < lim))
            && #[trigger] p.tab@[c2]@[k2] == Cell::Shared(x);
        assert(move_scanned(p, ni, c + 1, 0, x));
    }
}

/// Scanning every row finds exactly the shared blocks request `r` holds.
proof fn lemma_scanned_holds(s: Contexts, r: int, x: Key)
    ensures
        move_scanned(s.reqs@[r], s.num_indices as int, s.decls@.len() as int, 0, x) <==> s.holds(r, x),
{
    let p = s.reqs@[r];
    let ni = s.num_indices as int;
    let nc = s.decls@.len() as int;
    if move_scanned(p, ni, nc, 0, x) {
        let (c2, k2) = choose|c2: int, k2: int|
            0 <= c2 && 0 <= k2 < ni && (c2 < nc || (c2 == nc && k2 < 0))
            && #[trigger] p.tab@[c2]@[k2] == Cell::Shared(x);
        assert(s.reqs@[r].tab@[c2]@[k2] == Cell::Shared(x));
    }
    if s.holds(r, x) {
        let (c2, k2) = choose|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && #[trigger] s.reqs@[r].tab@[c2]@[k2] == Cell::Shared(x);
        assert(move_scanned(p, ni, nc, 0, x));
    }
}

/// The move, whose catalogue `cur` built, ends with the request's change of group.
proof fn lemma_move_spec(pre: Contexts, cur: Contexts, post: Contexts, request: usize, group: usize)
    requires
        pre.config_wf(),
        (request as int) < pre.reqs@.len(),
        (group as int) < pre.shared@.len(),
        group != pre.reqs@[request as int].group,
        pre.reqs@[request as int].steps@.len() == 0,
        pre.reqs@[request as int].state == RequestState::Waiting
            || pre.reqs@[request as int].state == RequestState::Running,
        move_copied(pre, cur, request as int, group as int, pre.decls@.len() as int, 0),
        post.block_size == cur.block_size,
        post.max_len == cur.max_len,
        post.max_bound == cur.max_bound,
        post.max_in_flight == cur.max_in_flight,
        post.max_ahead == cur.max_ahead,
        post.num_indices == cur.num_indices,
        post.decls@ == cur.decls@,
        post.tier == cur.tier,
        post.computation == cur.computation,
        post.publishing == cur.publishing,
        post.ever@ == cur.ever@,
        post.pubs@ == cur.pubs@,
        post.skipped@ == cur.skipped@,
        post.shared@ == cur.shared@,
        post.reqs@.len() == cur.reqs@.len(),
        forall|rr: int| 0 <= rr < cur.reqs@.len() && rr != request as int ==>
            #[trigger] post.reqs@[rr] == cur.reqs@[rr],
        ({
            let p = cur.reqs@[request as int];
            let q = post.reqs@[request as int];
            &&& q.group == group
            &&& q.state == p.state
            &&& q.n == p.n
            &&& q.rec@ == p.rec@
            &&& q.inputs@ == p.inputs@
            &&& q.salt@ == p.salt@
            &&& q.skip_reading_prefix_cache == p.skip_reading_prefix_cache
            &&& q.no_write == p.no_write
            &&& q.chain@ == p.chain@
            &&& q.steps@ == p.steps@
            &&& spec_same_cells(q, p)
        }),
    ensures
        spec_move(pre, post, request, group),
{
    reveal(spec_move);
    let r = request as int;
    let g2 = group as int;
    let p = pre.reqs@[r];
    assert forall|g: int| 0 <= g < post.shared@.len() implies (#[trigger] post.shared@[g]).wf() by {
        if g != g2 {
            assert(cur.shared@[g] == pre.shared@[g]);
        }
    };
    assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g2 implies
        #[trigger] spec_group_same(pre, post, gg)
    by {
        assert(cur.shared@[gg] == pre.shared@[gg]);
    };
    assert forall|x: Key| #[trigger] post.has(g2, x) <==> (pre.has(g2, x) || pre.holds(r, x)) by {
        assert(post.has(g2, x) == cur.has(g2, x));
        lemma_scanned_holds(pre, r, x);
    };
    assert forall|x: Key| pre.has(g2, x) implies #[trigger] post.entry(g2, x) == pre.entry(g2, x) by {
        assert(post.entry(g2, x) == cur.entry(g2, x));
    };
    assert forall|x: Key| !pre.has(g2, x) && pre.holds(r, x) implies
        move_copy(pre.entry(p.group as int, x), #[trigger] post.entry(g2, x))
    by {
        lemma_scanned_holds(pre, r, x);
        assert(cur.has(g2, x));
        assert(post.entry(g2, x) == cur.entry(g2, x));
    };
    assert(spec_others_same(pre, post, r));
}

/// The moved request keeps its part of the invariant in the new group: its cells, committed
/// positions, steps and contents are the ones it had, and every shared block it holds is one the
/// new group knows once the move copied it there.
proof fn lemma_move_request_body(pre: Contexts, post: Contexts, r: usize, group: usize)
    requires
        pre.state_wf(),
        spec_move(pre, post, r, group),
    ensures
        ({
            let q = post.reqs@[r as int];
            &&& config_body(post, q)
            &&& req_body(post, q)
            &&& q.state == RequestState::Running ==> {
                &&& step_body(post.decls@, post.num_indices, post.block_size, post.max_len, q)
                &&& content_body(post.decls@, post.num_indices, post.block_size, post.computation, q)
                &&& retained_body(post.decls@, post.block_size, q)
            }
        }),
{
    reveal(spec_move);
    let ri = r as int;
    let p = pre.reqs@[ri];
    let q = post.reqs@[ri];
    lemma_req_inv(pre);
    lemma_step_inv(pre);
    lemma_content_inv(pre);
    lemma_retained_inv(pre);
    assert(config_body(pre, p));
    assert(req_body(pre, p));
    assert(q.steps@ =~= p.steps@);

    // A shared block the request holds is one its old group knows, and the move copies it to the
    // new group.
    assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
        && q.state == RequestState::Running implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Shared(d) => post.has(q.group as int, d),
            _ => true,
        }
    by {
        if let Cell::Shared(d) = q.tab@[c]@[k] {
            assert(p.tab@[c]@[k] == Cell::Shared(d));
            assert(pre.holds(ri, d));
        }
    };
    if p.state == RequestState::Running {
        assert(step_body(pre.decls@, pre.num_indices, pre.block_size, pre.max_len, p));
        assert(content_body(pre.decls@, pre.num_indices, pre.block_size, pre.computation, p));
        assert(retained_body(pre.decls@, pre.block_size, p));
    }
}

/// A move preserves the invariant, keeps a running request running with every position it
/// holds (C7), and changes no record (C11).
#[verifier::spinoff_prover]
proof fn lemma_move_preserves(pre: Contexts, post: Contexts, r: usize, group: usize)
    requires
        pre.state_wf(),
        spec_move(pre, post, r, group),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_move);
    let ri = r as int;
    let p = pre.reqs@[ri];
    let q = post.reqs@[ri];
    let g1 = p.group as int;
    let g2 = group as int;

    // The request keeps every cell, its committed positions and its record.
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        &&& rr < pre.reqs@.len()
        &&& spec_snaps_kept(pre.decls@, pre.num_indices as int, pre.reqs@[rr], post.reqs@[rr])
    } by {
        if rr != ri {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
        assert(post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@);
    };
    lemma_snap_frame(pre, post);

    lemma_req_inv(pre);
    lemma_req_inv(post);
    lemma_step_inv(pre);
    lemma_step_inv(post);
    lemma_content_inv(pre);
    lemma_content_inv(post);
    lemma_retained_inv(pre);
    lemma_retained_inv(post);
    assert(req_body(pre, p));
    assert(q.steps@ =~= p.steps@);

    // Every group keeps the shared blocks it knew.
    assert forall|g: int, x: Key| #[trigger] pre.has(g, x) implies
        post.has(g, x) && post.entry(g, x) == pre.entry(g, x)
    by {
        if g != g2 {
            assert(spec_group_same(pre, post, g));
        }
    };
    assert forall|g: int, x: Key| #[trigger] post.has(g, x) && g != g2 implies
        pre.has(g, x) && post.entry(g, x) == pre.entry(g, x)
    by {
        assert(spec_group_same(pre, post, g));
    };

    // A shared block the request holds is one its old group knows.
    assert forall|x: Key| #[trigger] pre.holds(ri, x) implies pre.has(g1, x) by {
        let (c, k) = choose|c: int, k: int|
            0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
            && #[trigger] pre.reqs@[ri].tab@[c]@[k] == Cell::Shared(x);
        if p.state != RequestState::Running {
            assert(p.tab@[c]@[k] == Cell::Empty);
        }
    };

    // `shared_inv`: a copy has its source's key and contents and no identity.
    assert forall|g: int, d: Key| #[trigger] post.has(g, d) implies {
        let e = post.entry(g, d);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        if g == g2 && !pre.has(g2, d) {
            assert(pre.holds(ri, d));
            assert(pre.has(g1, d));
            assert(post.entry(g, d).spec_key() == pre.entry(g1, d).spec_key());
        } else {
            assert(pre.has(g, d));
        }
    };
    assert forall|ga: int, da: Key, gb: int, db: Key|
        #[trigger] post.has(ga, da) && #[trigger] post.has(gb, db)
        && post.entry(ga, da).id.is_some()
        && post.entry(ga, da).id == post.entry(gb, db).id implies ga == gb && da == db
    by {
        if ga == g2 && !pre.has(g2, da) {
            assert(pre.holds(ri, da));
        } else if gb == g2 && !pre.has(g2, db) {
            assert(pre.holds(ri, db));
        } else {
            assert(pre.has(ga, da) && pre.has(gb, db));
        }
    };

    // Every request but `r` is unchanged; `r` changes its group alone.
    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        &&& config_body(post, #[trigger] post.reqs@[rr])
        &&& req_body(post, post.reqs@[rr])
        &&& post.reqs@[rr].state == RequestState::Running ==> {
            &&& step_body(post.decls@, post.num_indices, post.block_size, post.max_len, post.reqs@[rr])
            &&& content_body(post.decls@, post.num_indices, post.block_size, post.computation, post.reqs@[rr])
            &&& retained_body(post.decls@, post.block_size, post.reqs@[rr])
        }
    } by {
        let pr = pre.reqs@[rr];
        assert(config_body(pre, pr));
        assert(req_body(pre, pr));
        if rr == ri {
            lemma_move_request_body(pre, post, r, group);
        } else {
            assert(post.reqs@[rr] == pr);
        }
    };

    lemma_config_wf(pre, post);

    assert forall|rr: int|
        0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] post.reqs@[rr]).group != pre.reqs@[rr].group
        && pre.reqs@[rr].state == RequestState::Running implies
        post.reqs@[rr].state == RequestState::Running && post.reqs@[rr].n == pre.reqs@[rr].n
    by {
        if rr != ri {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
    assert forall|rr: int|
        0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        if rr != ri {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
        assert(post.reqs@[rr].rec@ == pre.reqs@[rr].rec@);
    };
}

/// A move followed by a change of the output queue alone is a move.
proof fn lemma_move_stutter(pre: Contexts, mid: Contexts, post: Contexts, r: usize, group: usize)
    requires
        spec_move(pre, mid, r, group),
        spec_stutter(mid, post),
    ensures
        spec_move(pre, post, r, group),
{
    reveal(spec_move);
    let g2 = group as int;
    assert(spec_group_same(mid, post, g2));
    assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g2 implies
        #[trigger] spec_group_same(pre, post, gg)
    by {
        assert(spec_group_same(pre, mid, gg));
        assert(spec_group_same(mid, post, gg));
    };
    assert forall|x: Key| #[trigger] post.has(g2, x) <==> (pre.has(g2, x) || pre.holds(r as int, x)) by {
        assert(post.has(g2, x) == mid.has(g2, x));
    };
    assert forall|x: Key| pre.has(g2, x) implies #[trigger] post.entry(g2, x) == pre.entry(g2, x) by {
        assert(post.entry(g2, x) == mid.entry(g2, x));
    };
    assert forall|x: Key| !pre.has(g2, x) && pre.holds(r as int, x) implies
        move_copy(pre.entry(pre.reqs@[r as int].group as int, x), #[trigger] post.entry(g2, x))
    by {
        assert(post.entry(g2, x) == mid.entry(g2, x));
        assert(mid.has(g2, x));
    };
}


impl Contexts {
    // -----------------------------------------------------------------------
    // MoveGroup
    // -----------------------------------------------------------------------

    /// `Input::MoveGroup`: request `request`, waiting or running with no step in flight, moves
    /// to group `group`. Every shared block it holds that `group` does not know is copied there
    /// under its key (each once); the others it maps there. Emits `MovedGroup`, or `Rejected`
    /// when the request or group is unknown, the request is already there, has steps in flight,
    /// or has ended.
    pub(crate) fn move_group(&mut self, request: usize, group: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_move(*old(self), *final(self), request, group) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected { reason: "move: unknown request" });
            return;
        }
        if group >= self.shared.len() {
            self.emit(Output::Rejected { reason: "move: unknown group" });
            return;
        }
        let from = self.reqs[request].group;
        if from == group {
            self.emit(Output::Rejected { reason: "move: request already in group" });
            return;
        }
        if self.reqs[request].steps.len() > 0 {
            self.emit(Output::Rejected { reason: "move: steps in flight" });
            return;
        }
        let running = matches!(self.reqs[request].state, RequestState::Running);
        if !running && !matches!(self.reqs[request].state, RequestState::Waiting) {
            self.emit(Output::Rejected { reason: "move: request not active" });
            return;
        }

        let ghost pre = *self;
        let mut copied: Vec<Key> = Vec::new();
        if running {
            self.move_copy_held(request, group, &mut copied, Ghost(pre));
        } else {
            // A waiting request holds no cell: the catalogue gains nothing.
            proof {
                lemma_req_inv(pre);
                assert(req_body(pre, pre.reqs@[request as int]));
                assert forall|x: Key| #[trigger] pre.has(group as int, x) <==> (pre.has(group as int, x)
                    || move_scanned(pre.reqs@[request as int], pre.num_indices as int, pre.decls@.len() as int, 0, x))
                by {
                    lemma_scanned_holds(pre, request as int, x);
                };
            }
        }
        let ghost cur = *self;
        self.reqs[request].group = group;

        proof {
            lemma_move_spec(pre, cur, *self, request, group);
            lemma_move_preserves(pre, *self, request, group);
            reveal(spec_move);
            assert forall|gg: int, d: Key| #[trigger] self.has(gg, d) && self.entry(gg, d).id.is_some() implies
                pre.has(gg, d) && pre.entry(gg, d).id == self.entry(gg, d).id
            by {
                if gg != group as int {
                    assert(spec_group_same(pre, *self, gg));
                } else if !pre.has(group as int, d) {
                    assert(pre.holds(request as int, d));
                    assert(move_copy(pre.entry(from as int, d), self.entry(group as int, d)));
                }
            };
            assert forall|gg: int, d: Key| #[trigger] pre.has(gg, d) && pre.entry(gg, d).id.is_some() implies
                self.has(gg, d) && self.entry(gg, d).id == pre.entry(gg, d).id
            by {
                if gg != group as int {
                    assert(spec_group_same(pre, *self, gg));
                }
            };
            lemma_id_index_frame(pre, *self);
            if running {
                reveal(Contexts::held_inv);
                let g1 = from as int;
                let g2 = group as int;
                let nc = self.decls@.len();
                let ni = self.num_indices as int;
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies {
                    &&& Contexts::group_held_ok(
                        #[trigger] self.held@[gg],
                        self.holders@[gg],
                        self.reqs@.len() as int,
                        self.decls@.len() as int,
                        self.num_indices as int,
                    )
                    &&& self.group_holders_match(gg, self.holders@[gg])
                } by {
                    assert(pre.held_inv());
                    assert(Contexts::group_held_ok(
                        pre.held@[gg],
                        pre.holders@[gg],
                        pre.reqs@.len() as int,
                        pre.decls@.len() as int,
                        pre.num_indices as int,
                    ));
                    assert(pre.group_holders_match(gg, pre.holders@[gg]));
                    if gg == g1 {
                        assert forall|rr: int, c: int, k: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= c < nc
                            && 0 <= k < ni implies
                            match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, c, k)),
                                _ => true,
                            }
                        by {
                            assert(rr != request as int);
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                            if let Cell::Shared(dx) = self.reqs@[rr].tab@[c]@[k] {
                                assert(has_holder(pre.holders@[gg], dx, (rr, c, k)));
                                assert(has_holder(self.holders@[gg], dx, (rr, c, k)));
                            }
                        };
                        assert forall|dx: Key, cell: (int, int, int)|
                            self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                            self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                        by {
                            assert(has_holder(self.holders@[gg], dx, cell));
                            assert(cell.0 != request as int);
                            assert(has_holder(pre.holders@[gg], dx, cell));
                            assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                            assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                        };
                    } else if gg == g2 {
                        assert forall|rr: int, c: int, k: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= c < nc
                            && 0 <= k < ni implies
                            match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, c, k)),
                                _ => true,
                            }
                        by {
                            if rr != request as int {
                                assert(self.reqs@[rr] == pre.reqs@[rr]);
                                assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                                if let Cell::Shared(dx) = self.reqs@[rr].tab@[c]@[k] {
                                    assert(has_holder(pre.holders@[gg], dx, (rr, c, k)));
                                    assert(has_holder(self.holders@[gg], dx, (rr, c, k)));
                                }
                            } else {
                                assert(self.reqs@[rr].tab@[c]@[k] == pre.reqs@[rr].tab@[c]@[k]);
                                if let Cell::Shared(dx) = self.reqs@[rr].tab@[c]@[k] {
                                    assert(has_holder(self.holders@[gg], dx, (rr, c, k)));
                                }
                            }
                        };
                        assert forall|dx: Key, cell: (int, int, int)|
                            self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                            self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                        by {
                            assert(has_holder(self.holders@[gg], dx, cell));
                            if cell.0 != request as int {
                                assert(has_holder(pre.holders@[gg], dx, cell));
                                assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                                assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                            } else {
                                assert(self.reqs@[request as int].tab@[cell.1]@[cell.2] == pre.reqs@[request as int].tab@[cell.1]@[cell.2]);
                            }
                        };
                    } else {
                        assert(self.held@[gg] == pre.held@[gg]);
                        assert(self.holders@[gg] == pre.holders@[gg]);
                        assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                        assert forall|rr: int, c: int, k: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= c < nc
                            && 0 <= k < ni implies
                            match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, c, k)),
                                _ => true,
                            }
                        by {
                            assert(rr != request as int);
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                        };
                        assert forall|dx: Key, cell: (int, int, int)|
                            self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                            self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                        by {
                            assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                            assert(cell.0 != request as int);
                            assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                        };
                    }
                };
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                    #[trigger] self.unheld_named@[gg],
                    self.shared@[gg].map_view(),
                    self.held@[gg].map_view(),
                ) by {
                    if gg != g1 && gg != g2 {
                        assert(cur.held@[gg] == pre.held@[gg]);
                        assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                        assert(self.shared@[gg] == pre.shared@[gg]);
                        assert(Contexts::group_unheld_ok(
                            pre.unheld_named@[gg],
                            pre.shared@[gg].map_view(),
                            pre.held@[gg].map_view(),
                        ));
                    }
                };
            } else {
                assert forall|rr: int, c: int, k: int|
                    0 <= rr < self.reqs@.len()
                    && self.reqs@[rr].state == RequestState::Running
                    && 0 <= c < self.decls@.len()
                    && 0 <= k < self.num_indices as int implies
                    match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                        Cell::Shared(d) => pre.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                        _ => true,
                    }
                by {
                    assert(rr != request as int);
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                };
                assert forall|gg: int, d: Key, rr: int, c: int, k: int|
                    #[trigger] pre.cell_holds_shared(gg, d, rr, c, k) implies self.cell_holds_shared(gg, d, rr, c, k)
                by {
                    assert(rr != request as int);
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                };
                lemma_held_inv_frame(pre, *self);
            }
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < pre.reqs@.len()
                &&& pre.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k]
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
                    assert(self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@);
                }
            };
            lemma_snap_slot_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& self.reqs@[rr].state == pre.reqs@[rr].state
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            if !running {
                lemma_tail_count_same_shared(pre, *self);
            } else {
                assert(self.tail_count_inv()) by {
                    reveal(Contexts::tail_count_inv);
                };
            }
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::MovedGroup { request, from, to: group, copied });
        proof {
            lemma_move_stutter(pre, mid, *self, request, group);
        }
    }

    /// Copies to group `g2` every shared block running request `r` holds that `g2` does not
    /// know, each once, under its key and without an identity; adds each digest copied to
    /// `copied`.
    fn move_copy_held(
        &mut self,
        r: usize,
        g2: usize,
        copied: &mut Vec<Key>,
        Ghost(pre): Ghost<Contexts>,
    )
        requires
            pre.wf(),
            *old(self) == pre,
            (r as int) < pre.reqs@.len(),
            (g2 as int) < pre.shared@.len(),
            pre.reqs@[r as int].group != g2,
            pre.reqs@[r as int].state == RequestState::Running,
        ensures
            move_copied(pre, *final(self), r as int, g2 as int, pre.decls@.len() as int, 0),
            final(self).held@.len() == pre.shared@.len(),
            final(self).holders@.len() == pre.shared@.len(),
            final(self).unheld_named@.len() == pre.shared@.len(),
            forall|gg: int| 0 <= gg < pre.shared@.len() && gg != pre.reqs@[r as int].group as int && gg != g2 as int ==> {
                &&& #[trigger] final(self).held@[gg] == pre.held@[gg]
                &&& final(self).holders@[gg] == pre.holders@[gg]
                &&& final(self).unheld_named@[gg] == pre.unheld_named@[gg]
            },
            Contexts::group_held_ok(
                final(self).held@[pre.reqs@[r as int].group as int],
                final(self).holders@[pre.reqs@[r as int].group as int],
                pre.reqs@.len() as int,
                pre.decls@.len() as int,
                pre.num_indices as int,
            ),
            Contexts::group_unheld_ok(
                final(self).unheld_named@[pre.reqs@[r as int].group as int],
                final(self).shared@[pre.reqs@[r as int].group as int].map_view(),
                final(self).held@[pre.reqs@[r as int].group as int].map_view(),
            ),
            Contexts::group_held_ok(
                final(self).held@[g2 as int],
                final(self).holders@[g2 as int],
                pre.reqs@.len() as int,
                pre.decls@.len() as int,
                pre.num_indices as int,
            ),
            Contexts::group_unheld_ok(
                final(self).unheld_named@[g2 as int],
                final(self).shared@[g2 as int].map_view(),
                final(self).held@[g2 as int].map_view(),
            ),
            forall|dx: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(self).holders@[pre.reqs@[r as int].group as int], dx, cell) ==>
                cell.0 != r as int && has_holder(pre.holders@[pre.reqs@[r as int].group as int], dx, cell),
            forall|dx: Key, cell: (int, int, int)|
                cell.0 != r as int && #[trigger] has_holder(pre.holders@[pre.reqs@[r as int].group as int], dx, cell) ==>
                has_holder(final(self).holders@[pre.reqs@[r as int].group as int], dx, cell),
            forall|dx: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(self).holders@[g2 as int], dx, cell) ==>
                (cell.0 != r as int && has_holder(pre.holders@[g2 as int], dx, cell))
                    || (cell.0 == r as int && 0 <= cell.1 < pre.decls@.len() && 0 <= cell.2 < pre.num_indices as int
                        && pre.reqs@[r as int].tab@[cell.1]@[cell.2] == Cell::Shared(dx)),
            forall|dx: Key, cell: (int, int, int)|
                cell.0 != r as int && #[trigger] has_holder(pre.holders@[g2 as int], dx, cell) ==>
                has_holder(final(self).holders@[g2 as int], dx, cell),
            forall|cc: int, kk: int| 0 <= cc < pre.decls@.len() && 0 <= kk < pre.num_indices as int ==>
                match #[trigger] pre.reqs@[r as int].tab@[cc]@[kk] {
                    Cell::Shared(dx) => has_holder(final(self).holders@[g2 as int], dx, (r as int, cc, kk)),
                    _ => true,
                },
    {
        let ghost p = pre.reqs@[r as int];
        let g1 = self.reqs[r].group;
        let nc = self.decls.len();
        let ni = self.num_indices;
        let b = self.block_size;
        let n = self.reqs[r].n;

        proof {
            reveal(Contexts::held_inv);
            assert(pre.held_inv());
        }
        let mut g1_held = GroupHeld {
            held: DenseMap::new(),
            unheld: DenseMap::new(),
            holders: Ghost(self.holders@[g1 as int]),
        };
        self.held.set_and_swap(g1, &mut g1_held.held);
        self.unheld_named.set_and_swap(g1, &mut g1_held.unheld);

        let mut g2_held = GroupHeld {
            held: DenseMap::new(),
            unheld: DenseMap::new(),
            holders: Ghost(self.holders@[g2 as int]),
        };
        self.held.set_and_swap(g2, &mut g2_held.held);
        self.unheld_named.set_and_swap(g2, &mut g2_held.unheld);
        let ghost mid_held = self.held@;
        let ghost mid_unheld = self.unheld_named@;

        proof {
            lemma_req_inv(pre);
            assert(req_body(pre, p));
            assert(Contexts::group_held_ok(g1_held.held, g1_held.holders@, pre.reqs@.len() as int, nc as int, ni as int));
            assert(pre.group_holders_match(g1 as int, g1_held.holders@));
            assert(Contexts::group_unheld_ok(g1_held.unheld, self.shared@[g1 as int].map_view(), g1_held.held.map_view()));
            assert(Contexts::group_held_ok(g2_held.held, g2_held.holders@, pre.reqs@.len() as int, nc as int, ni as int));
            assert(pre.group_holders_match(g2 as int, g2_held.holders@));
            assert(Contexts::group_unheld_ok(g2_held.unheld, self.shared@[g2 as int].map_view(), g2_held.held.map_view()));
            assert forall|dx: Key, cell: (int, int, int)|
                #[trigger] has_holder(g1_held.holders@, dx, cell) && cell.0 == r as int implies
                0 <= cell.1 < nc && 0 <= cell.2 < ni && p.tab@[cell.1]@[cell.2] == Cell::Shared(dx)
            by {
                assert(pre.cell_holds_shared(g1 as int, dx, cell.0, cell.1, cell.2));
            };
            assert forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni implies
                match #[trigger] p.tab@[cc]@[kk] {
                    Cell::Shared(dx) => has_holder(g1_held.holders@, dx, (r as int, cc, kk)),
                    _ => true,
                }
            by {
                assert(pre.reqs@[r as int].tab@[cc]@[kk] == p.tab@[cc]@[kk]);
            };
            assert forall|dx: Key, cell: (int, int, int)|
                #[trigger] has_holder(g2_held.holders@, dx, cell) implies cell.0 != r as int
            by {
                assert(pre.cell_holds_shared(g2 as int, dx, cell.0, cell.1, cell.2));
            };
            assert forall|x: Key| !move_scanned(p, ni as int, 0, 0, x) by {};
            lemma_below(0, n as int, b as int);
            assert((n as int) < (ni as int) * (b as int));
            assert(p.snap_slot@.len() == nc) by {
                reveal(Contexts::snap_slot_inv);
            };
            lemma_tail_count_same_shared(pre, *self);
        }

        let mut c: usize = 0;
        while c < nc
            invariant
                pre.wf(),
                req_body(pre, p),
                (r as int) < pre.reqs@.len(),
                (g2 as int) < pre.shared@.len(),
                p == pre.reqs@[r as int],
                g1 == p.group,
                g1 != g2,
                p.state == RequestState::Running,
                nc == pre.decls@.len(),
                p.snap_slot@.len() == nc,
                ni == pre.num_indices,
                b == pre.block_size,
                b >= 1,
                n == p.n,
                (n as int) < (ni as int) * (b as int),
                0 <= c <= nc,
                self.held@ == mid_held,
                self.holders@ == pre.holders@,
                self.unheld_named@ == mid_unheld,
                Contexts::group_held_ok(g1_held.held, g1_held.holders@, pre.reqs@.len() as int, nc as int, ni as int),
                Contexts::group_unheld_ok(g1_held.unheld, self.shared@[g1 as int].map_view(), g1_held.held.map_view()),
                Contexts::group_held_ok(g2_held.held, g2_held.holders@, pre.reqs@.len() as int, nc as int, ni as int),
                Contexts::group_unheld_ok(g2_held.unheld, self.shared@[g2 as int].map_view(), g2_held.held.map_view()),
                forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(g1_held.holders@, dx, cell) ==>
                    has_holder(pre.holders@[g1 as int], dx, cell),
                forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(pre.holders@[g1 as int], dx, cell) ==>
                    has_holder(g1_held.holders@, dx, cell),
                forall|dx: Key, cell: (int, int, int)|
                    #[trigger] has_holder(g1_held.holders@, dx, cell) && cell.0 == r as int ==>
                    0 <= cell.1 < nc && 0 <= cell.2 < ni && cell.1 >= c as int && p.tab@[cell.1]@[cell.2] == Cell::Shared(dx),
                forall|cc: int, kk: int| c <= cc < nc && 0 <= kk < ni ==>
                    match #[trigger] p.tab@[cc]@[kk] {
                        Cell::Shared(dx) => has_holder(g1_held.holders@, dx, (r as int, cc, kk)),
                        _ => true,
                    },
                forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(g2_held.holders@, dx, cell) ==>
                    has_holder(pre.holders@[g2 as int], dx, cell),
                forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(pre.holders@[g2 as int], dx, cell) ==>
                    has_holder(g2_held.holders@, dx, cell),
                forall|dx: Key, cell: (int, int, int)|
                    #[trigger] has_holder(g2_held.holders@, dx, cell) && cell.0 == r as int ==>
                    0 <= cell.1 < nc && 0 <= cell.2 < ni && cell.1 < c as int && p.tab@[cell.1]@[cell.2] == Cell::Shared(dx),
                forall|cc: int, kk: int| 0 <= cc < c && 0 <= kk < ni ==>
                    match #[trigger] p.tab@[cc]@[kk] {
                        Cell::Shared(dx) => has_holder(g2_held.holders@, dx, (r as int, cc, kk)),
                        _ => true,
                    },
                move_copied(pre, *self, r as int, g2 as int, c as int, 0),
            decreases nc - c,
        {
            // An appended context holds shared blocks only within its window among its committed
            // positions (`lo .. n / b`); an overwritten one holds at most one snapshot at
            // `snap_slot[c]` (O(1) via `snap_slot_inv`).
            let append = matches!(self.decls[c].kind, Kind::Append);
            if !append {
                if let Some(k) = self.reqs[r].snap_slot[c] {
                    if k < ni {
                        let ghost before = *self;
                        if let Cell::Shared(d) = self.reqs[r].tab[c][k] {
                            proof {
                                assert(pre.has(g1 as int, d));
                                assert(before.shared@[g1 as int] == pre.shared@[g1 as int]);
                            }
                            if !self.shared[g2].contains_key(&d) {
                                if let Some(e) = self.shared[g1].get(&d) {
                                    let f = Shared {
                                        computation: e.computation,
                                        ctx: e.ctx,
                                        form: e.form,
                                        id: None,
                                        fenced: false,
                                        tokens: e.tokens,
                                        val: e.val,
                                    };
                                    let f_is_tail = matches!(f.form, KeyForm::Tail);
                                    let ghost copy = f;
                                    proof {
                                        assert(move_copy(pre.entry(g1 as int, d), copy));
                                        assert(!before.has(g2 as int, d));
                                        assert(!pre.has(g2 as int, d));
                                    }
                                    self.shared[g2].insert(d, f);
                                    if f_is_tail {
                                        let _shared_len = self.shared[g2].len();
                                        proof {
                                            reveal(Contexts::tail_count_inv);
                                            lemma_tail_count_can_inc(
                                                before.shared@[g2 as int].map_view(),
                                                self.shared@[g2 as int],
                                                d,
                                                copy,
                                                before.tail_count@[g2 as int],
                                            );
                                        }
                                        let cur = self.tail_count[g2];
                                        self.tail_count.set(g2, cur + 1);
                                    }
                                    copied.push(d);
                                    proof {
                                        assert(self.tail_count_inv()) by {
                                            reveal(Contexts::tail_count_inv);
                                            lemma_group_tails_insert(
                                                before.shared@[g2 as int].map_view(),
                                                self.shared@[g2 as int].map_view(),
                                                d,
                                                copy,
                                            );
                                            assert forall|gg: int| 0 <= gg < self.shared@.len() implies
                                                #[trigger] self.tail_count@[gg] as nat == Contexts::group_tails_of(self.shared@[gg].map_view()).len()
                                            by {
                                                if gg != g2 as int {
                                                    assert(self.shared@[gg] == before.shared@[gg]);
                                                    assert(self.tail_count@[gg] == before.tail_count@[gg]);
                                                }
                                            };
                                        };
                                        lemma_group_unheld_insert_unnamed(
                                            g2_held.unheld,
                                            before.shared@[g2 as int].map_view(),
                                            self.shared@[g2 as int].map_view(),
                                            g2_held.held.map_view(),
                                            d,
                                            copy,
                                        );
                                        assert forall|x: Key| #[trigger] self.has(g2 as int, x)
                                            <==> (before.has(g2 as int, x) || x == d) by {};
                                        assert forall|x: Key| x != d implies #[trigger] self.entry(g2 as int, x)
                                            == before.entry(g2 as int, x) by {};
                                        assert(self.entry(g2 as int, d) == copy);
                                        assert forall|g: int| 0 <= g < pre.shared@.len() && g != g2 as int implies
                                            #[trigger] self.shared@[g] == pre.shared@[g] by {
                                            assert(self.shared@[g] == before.shared@[g]);
                                        };
                                    }
                                }
                            }
                            dec_held_cell(
                                &mut g1_held,
                                &self.shared[g1],
                                d,
                                Ghost((r as int, c as int, k as int)),
                                Ghost((pre.reqs@.len() as int, nc as int, ni as int)),
                            );
                            inc_held_cell(
                                &mut g2_held,
                                &self.shared[g2],
                                d,
                                Ghost((r as int, c as int, k as int)),
                                Ghost((pre.reqs@.len() as int, nc as int, ni as int)),
                            );
                        }
                    }
                }
                proof {
                    let slot = p.snap_slot@[c as int];
                    assert forall|k2: int| 0 <= k2 < ni as int && Some(k2 as usize) != slot implies
                        #[trigger] p.tab@[c as int]@[k2] == Cell::Empty
                    by {
                        reveal(Contexts::snap_slot_inv);
                        assert(pre.snap_slot_inv());
                        assert(pre.reqs@[r as int] == p);
                    };
                    assert forall|x: Key| move_scanned(p, ni as int, c as int + 1, 0, x)
                        <==> (move_scanned(p, ni as int, c as int, 0, x)
                            || match slot {
                                Some(ks) => (ks as int) < ni as int && p.tab@[c as int]@[ks as int] == Cell::Shared(x),
                                None => false,
                            })
                    by {
                        if move_scanned(p, ni as int, c as int + 1, 0, x) {
                            let (cc, kk) = choose|cc: int, kk: int|
                                0 <= cc < p.tab@.len() && 0 <= kk < ni as int
                                && (cc < c as int + 1)
                                && p.tab@[cc]@[kk] == Cell::Shared(x);
                            if cc == c as int {
                                assert(p.tab@[c as int]@[kk] != Cell::Empty);
                                assert(slot == Some(kk as usize));
                            }
                        } else if move_scanned(p, ni as int, c as int, 0, x) {
                            let (cc, kk) = choose|cc: int, kk: int|
                                0 <= cc < p.tab@.len() && 0 <= kk < ni as int
                                && (cc < c as int)
                                && p.tab@[cc]@[kk] == Cell::Shared(x);
                            assert(cc < c as int + 1);
                        } else if let Some(ks) = slot {
                            if (ks as int) < ni as int && p.tab@[c as int]@[ks as int] == Cell::Shared(x) {
                                assert(0 <= c as int && (c as int) < p.tab@.len() && 0 <= (ks as int) && (ks as int) < ni as int);
                            }
                        }
                    };
                }
                c = c + 1;
                continue;
            }
            let w = self.decls[c].window;
            let lim = n / b;
            let lo_raw = if w == 0 || w >= n { 0 } else { (n - w) / b };
            let lo = if lo_raw < lim { lo_raw } else { lim };
            proof {
                // `n < ni * b`, so block `n / b` is one of the indices.
                lemma_below(ni as int, n as int, b as int);
                assert(p.tab@[c as int]@.len() == ni as int);
                assert forall|k2: int| 0 <= k2 < lo as int implies
                    !(#[trigger] p.tab@[c as int]@[k2] is Shared)
                by {
                    if let Cell::Shared(_) = p.tab@[c as int]@[k2] {
                        assert(w > 0 && n >= w);
                        lemma_fundamental_div_mod((n - w) as int, b as int);
                        lemma_mod_pos_bound((n - w) as int, b as int);
                        assert((k2 + 1) * (b as int) <= (n - w) as int) by (nonlinear_arith)
                            requires
                                b >= 1,
                                0 <= k2 < ((n - w) as int) / (b as int),
                                (n - w) as int == (b as int) * (((n - w) as int) / (b as int)) + ((n - w) as int) % (b as int),
                                ((n - w) as int) % (b as int) >= 0;
                    }
                };
                assert forall|x: Key| move_scanned(p, ni as int, c as int, 0, x)
                    <==> move_scanned(p, ni as int, c as int, lo as int, x)
                by {
                    if move_scanned(p, ni as int, c as int, lo as int, x) {
                        let (cc, kk) = choose|cc: int, kk: int|
                            0 <= cc < p.tab@.len() && 0 <= kk < ni as int
                            && (cc < c as int || (cc == c as int && kk < lo as int))
                            && p.tab@[cc]@[kk] == Cell::Shared(x);
                        if cc == c as int {
                            assert(!(p.tab@[c as int]@[kk] is Shared));
                        }
                    } else if move_scanned(p, ni as int, c as int, 0, x) {
                        let (cc, kk) = choose|cc: int, kk: int|
                            0 <= cc < p.tab@.len() && 0 <= kk < ni as int
                            && cc < c as int
                            && p.tab@[cc]@[kk] == Cell::Shared(x);
                        assert(cc < c as int || (cc == c as int && kk < lo as int));
                    }
                };
            }

            let mut k: usize = lo;
            while k < lim
                invariant
                    pre.wf(),
                    req_body(pre, p),
                    (r as int) < pre.reqs@.len(),
                    (g2 as int) < pre.shared@.len(),
                    p == pre.reqs@[r as int],
                    g1 == p.group,
                    g1 != g2,
                    p.state == RequestState::Running,
                    nc == pre.decls@.len(),
                    ni == pre.num_indices,
                    b == pre.block_size,
                    b >= 1,
                    n == p.n,
                    0 <= c < nc,
                    self.decls@[c as int].kind == Kind::Append,
                    0 <= lo <= k <= lim,
                    lim == n / b,
                    lim <= ni,
                    forall|k2: int| 0 <= k2 < lo as int ==> !(#[trigger] p.tab@[c as int]@[k2] is Shared),
                    p.tab@[c as int]@.len() == ni as int,
                    self.held@ == mid_held,
                    self.holders@ == pre.holders@,
                    self.unheld_named@ == mid_unheld,
                    Contexts::group_held_ok(g1_held.held, g1_held.holders@, pre.reqs@.len() as int, nc as int, ni as int),
                    Contexts::group_unheld_ok(g1_held.unheld, self.shared@[g1 as int].map_view(), g1_held.held.map_view()),
                    Contexts::group_held_ok(g2_held.held, g2_held.holders@, pre.reqs@.len() as int, nc as int, ni as int),
                    Contexts::group_unheld_ok(g2_held.unheld, self.shared@[g2 as int].map_view(), g2_held.held.map_view()),
                    forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(g1_held.holders@, dx, cell) ==>
                        has_holder(pre.holders@[g1 as int], dx, cell),
                    forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(pre.holders@[g1 as int], dx, cell) ==>
                        has_holder(g1_held.holders@, dx, cell),
                    forall|dx: Key, cell: (int, int, int)|
                        #[trigger] has_holder(g1_held.holders@, dx, cell) && cell.0 == r as int ==>
                        0 <= cell.1 < nc && 0 <= cell.2 < ni
                            && (cell.1 > c as int || (cell.1 == c as int && cell.2 >= k as int))
                            && p.tab@[cell.1]@[cell.2] == Cell::Shared(dx),
                    forall|cc: int, kk: int|
                        0 <= cc < nc && 0 <= kk < ni && (cc > c as int || (cc == c as int && kk >= k as int)) ==>
                        match #[trigger] p.tab@[cc]@[kk] {
                            Cell::Shared(dx) => has_holder(g1_held.holders@, dx, (r as int, cc, kk)),
                            _ => true,
                        },
                    forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(g2_held.holders@, dx, cell) ==>
                        has_holder(pre.holders@[g2 as int], dx, cell),
                    forall|dx: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(pre.holders@[g2 as int], dx, cell) ==>
                        has_holder(g2_held.holders@, dx, cell),
                    forall|dx: Key, cell: (int, int, int)|
                        #[trigger] has_holder(g2_held.holders@, dx, cell) && cell.0 == r as int ==>
                        0 <= cell.1 < nc && 0 <= cell.2 < ni
                            && (cell.1 < c as int || (cell.1 == c as int && cell.2 < k as int))
                            && p.tab@[cell.1]@[cell.2] == Cell::Shared(dx),
                    forall|cc: int, kk: int|
                        0 <= cc < nc && 0 <= kk < ni && (cc < c as int || (cc == c as int && kk < k as int)) ==>
                        match #[trigger] p.tab@[cc]@[kk] {
                            Cell::Shared(dx) => has_holder(g2_held.holders@, dx, (r as int, cc, kk)),
                            _ => true,
                        },
                    move_copied(pre, *self, r as int, g2 as int, c as int, k as int),
                decreases lim - k,
            {
                let ghost before = *self;
                proof {
                    assert forall|x: Key| move_scanned(p, ni as int, c as int, k as int + 1, x)
                        <==> (move_scanned(p, ni as int, c as int, k as int, x)
                            || p.tab@[c as int]@[k as int] == Cell::Shared(x))
                    by {
                        lemma_scanned_next(p, ni as int, c as int, k as int, x);
                    };
                }
                if let Cell::Shared(d) = self.reqs[r].tab[c][k] {
                    proof {
                        // The request's group knows every shared block it holds.
                        assert(pre.has(g1 as int, d));
                        assert(before.shared@[g1 as int] == pre.shared@[g1 as int]);
                    }
                    if !self.shared[g2].contains_key(&d) {
                        if let Some(e) = self.shared[g1].get(&d) {
                            let f = Shared {
                                computation: e.computation,
                                ctx: e.ctx,
                                form: e.form,
                                id: None,
                                fenced: false,
                                tokens: e.tokens,
                                val: e.val,
                            };
                            let f_is_tail = matches!(f.form, KeyForm::Tail);
                            let ghost copy = f;
                            proof {
                                assert(move_copy(pre.entry(g1 as int, d), copy));
                                assert(!before.has(g2 as int, d));
                                assert(!pre.has(g2 as int, d));
                            }
                            self.shared[g2].insert(d, f);
                            if f_is_tail {
                                let _shared_len = self.shared[g2].len();
                                proof {
                                    reveal(Contexts::tail_count_inv);
                                    lemma_tail_count_can_inc(
                                        before.shared@[g2 as int].map_view(),
                                        self.shared@[g2 as int],
                                        d,
                                        copy,
                                        before.tail_count@[g2 as int],
                                    );
                                }
                                let cur = self.tail_count[g2];
                                self.tail_count.set(g2, cur + 1);
                            }
                            copied.push(d);
                            proof {
                                assert(self.tail_count_inv()) by {
                                    reveal(Contexts::tail_count_inv);
                                    lemma_group_tails_insert(
                                        before.shared@[g2 as int].map_view(),
                                        self.shared@[g2 as int].map_view(),
                                        d,
                                        copy,
                                    );
                                    assert forall|gg: int| 0 <= gg < self.shared@.len() implies
                                        #[trigger] self.tail_count@[gg] as nat == Contexts::group_tails_of(self.shared@[gg].map_view()).len()
                                    by {
                                        if gg != g2 as int {
                                            assert(self.shared@[gg] == before.shared@[gg]);
                                            assert(self.tail_count@[gg] == before.tail_count@[gg]);
                                        }
                                    };
                                };
                                lemma_group_unheld_insert_unnamed(
                                    g2_held.unheld,
                                    before.shared@[g2 as int].map_view(),
                                    self.shared@[g2 as int].map_view(),
                                    g2_held.held.map_view(),
                                    d,
                                    copy,
                                );
                                assert forall|x: Key| #[trigger] self.has(g2 as int, x)
                                    <==> (before.has(g2 as int, x) || x == d) by {};
                                assert forall|x: Key| x != d implies #[trigger] self.entry(g2 as int, x)
                                    == before.entry(g2 as int, x) by {};
                                assert(self.entry(g2 as int, d) == copy);
                                assert forall|g: int| 0 <= g < pre.shared@.len() && g != g2 as int implies
                                    #[trigger] self.shared@[g] == pre.shared@[g] by {
                                    assert(self.shared@[g] == before.shared@[g]);
                                };
                            }
                        }
                    }
                    dec_held_cell(
                        &mut g1_held,
                        &self.shared[g1],
                        d,
                        Ghost((r as int, c as int, k as int)),
                        Ghost((pre.reqs@.len() as int, nc as int, ni as int)),
                    );
                    inc_held_cell(
                        &mut g2_held,
                        &self.shared[g2],
                        d,
                        Ghost((r as int, c as int, k as int)),
                        Ghost((pre.reqs@.len() as int, nc as int, ni as int)),
                    );
                }
                k = k + 1;
            }

            proof {
                assert forall|k2: int| lim as int <= k2 < ni as int implies
                    !(#[trigger] p.tab@[c as int]@[k2] is Shared)
                by {
                    lemma_below(k2, n as int, b as int);
                };
                assert forall|x: Key| move_scanned(p, ni as int, c as int, lim as int, x)
                    <==> move_scanned(p, ni as int, c as int + 1, 0, x)
                by {
                    lemma_scanned_row(p, ni as int, c as int, lim as int, x);
                };
            }
            c = c + 1;
        }

        let ghost after_copy = *self;
        self.held.set_and_swap(g1, &mut g1_held.held);
        self.unheld_named.set_and_swap(g1, &mut g1_held.unheld);
        self.held.set_and_swap(g2, &mut g2_held.held);
        self.unheld_named.set_and_swap(g2, &mut g2_held.unheld);
        self.holders = Ghost(self.holders@.update(g1 as int, g1_held.holders@).update(g2 as int, g2_held.holders@));
        proof {
            assert(self.shared@ == after_copy.shared@);
            lemma_tail_count_same_shared(after_copy, *self);
            assert forall|x: Key| #[trigger] self.has(g2 as int, x) <==> after_copy.has(g2 as int, x) by {};
            assert forall|x: Key| self.has(g2 as int, x) implies #[trigger] self.entry(g2 as int, x) == after_copy.entry(g2 as int, x) by {};
        }
    }
}

} // verus!
