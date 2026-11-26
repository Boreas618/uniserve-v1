//! Registration, release and the shared-block catalogue: `try_new`, `AddRequest`, `Forget`,
//! `Learned`, `Reclaim`, `Replace`, `Discard`, `Preempt`.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey};
use crate::key::Key;

use super::keys::chain_of;
#[cfg(verus_keep_ghost)]
use super::keys::*;
#[cfg(verus_keep_ghost)]
use super::safety::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Request tables
// ---------------------------------------------------------------------------

/// The private contents of a request holding no position: `contexts` rows of `indices` blank
/// blocks of `b` slots.
pub open(crate) spec fn blank_cells(contexts: nat, indices: nat, b: nat) -> Seq<Seq<Seq<Option<SpecContent>>>> {
    Seq::new(contexts, |_c: int| Seq::new(indices, |_k: int| blank_val(b)))
}

/// No private overwritten value in any of `contexts` contexts.
pub open(crate) spec fn no_values(contexts: nat) -> Seq<Option<SpecContent>> {
    Seq::new(contexts, |_c: int| None)
}

/// What `Replace` leaves of request `p` (`spec_replace`): it waits if it ran, and holds no
/// step, no position and no cell, in tables of `nc` contexts.
pub open(crate) spec fn spec_replaced(p: Request, q: Request, nc: int, ni: int, b: nat) -> bool {
    &&& q.state == if p.state == RequestState::Running { RequestState::Waiting } else { p.state }
    &&& q.n == 0
    &&& q.steps@.len() == 0
    &&& spec_same_record(q, p)
    &&& spec_req_shape(q, nc, ni, b)
    &&& spec_cells_released(q, b)
}

/// A slot holder with nothing in it, swapped into `reqs` while a request is changed in place.
/// Every vector is empty, so it allocates nothing.
pub(super) fn vacant_request() -> (res: Request) {
    Request {
        state: RequestState::Free,
        rec: Vec::new(),
        inputs: Vec::new(),
        salt: Ghost(Seq::empty()),
        skip_reading_prefix_cache: false,
        no_write: false,
        n: 0,
        group: 0,
        chain: Vec::new(),
        tab: Vec::new(),
        live: Vec::new(),
        steps: Vec::new(),
        pval: Ghost(Seq::empty()),
        lval: Ghost(Seq::empty()),
    }
}

/// One context's row of `indices` empty cells.
fn empty_row(indices: usize) -> (row: Vec<Cell>)
    ensures
        row@.len() == indices,
        forall|k: int| 0 <= k < indices ==> row@[k] == Cell::Empty,
{
    let mut row: Vec<Cell> = Vec::with_capacity(indices);
    let mut k: usize = 0;
    while k < indices
        invariant
            k <= indices,
            row@.len() == k,
            forall|j: int| 0 <= j < k ==> row@[j] == Cell::Empty,
        decreases indices - k,
    {
        row.push(Cell::Empty);
        k = k + 1;
    }
    row
}

/// Empties every cell of `tab`, whose rows hold `indices` cells each, in place, and returns
/// every `(row, index)` cell that was not empty.
fn clear_cells(tab: &mut Vec<Vec<Cell>>, indices: usize) -> (released: Vec<(usize, usize)>)
    requires
        forall|c: int| 0 <= c < old(tab)@.len() ==> (#[trigger] old(tab)@[c])@.len() == indices,
    ensures
        final(tab)@.len() == old(tab)@.len(),
        forall|c: int| 0 <= c < final(tab)@.len() ==> (#[trigger] final(tab)@[c])@.len() == indices,
        forall|c: int, k: int| 0 <= c < final(tab)@.len() && 0 <= k < indices ==>
            (#[trigger] final(tab)@[c]@[k]) == Cell::Empty,
{
    let rows = tab.len();
    let mut released: Vec<(usize, usize)> = Vec::new();
    let mut c: usize = 0;
    while c < rows
        invariant
            c <= rows,
            rows == old(tab)@.len(),
            tab@.len() == rows,
            forall|cc: int| 0 <= cc < rows ==> (#[trigger] tab@[cc])@.len() == indices,
            forall|cc: int, k: int| 0 <= cc < c && 0 <= k < indices ==> (#[trigger] tab@[cc]@[k]) == Cell::Empty,
        decreases rows - c,
    {
        // Take the row out of the table so its cells change in place.
        let mut row: Vec<Cell> = Vec::new();
        tab.set_and_swap(c, &mut row);
        let mut k: usize = 0;
        while k < indices
            invariant
                k <= indices,
                row@.len() == indices,
                forall|j: int| 0 <= j < k ==> row@[j] == Cell::Empty,
            decreases indices - k,
        {
            if !matches!(row[k], Cell::Empty) {
                released.push((c, k));
                row.set(k, Cell::Empty);
            }
            k = k + 1;
        }
        tab.set_and_swap(c, &mut row);
        c = c + 1;
    }
    released
}

/// Clears every flag of `live` in place.
fn clear_live(live: &mut Vec<bool>)
    ensures
        final(live)@.len() == old(live)@.len(),
        forall|c: int| 0 <= c < final(live)@.len() ==> !(#[trigger] final(live)@[c]),
{
    let len = live.len();
    let mut c: usize = 0;
    while c < len
        invariant
            c <= len,
            len == old(live)@.len(),
            live@.len() == len,
            forall|j: int| 0 <= j < c ==> !(#[trigger] live@[j]),
        decreases len - c,
    {
        if live[c] {
            live.set(c, false);
        }
        c = c + 1;
    }
}

/// Resizes the empty table `tab` (rows of `indices` empty cells) to `contexts` rows: rows past
/// them go, and missing rows are added empty.
fn resize_rows(tab: &mut Vec<Vec<Cell>>, contexts: usize, indices: usize)
    requires
        forall|c: int| 0 <= c < old(tab)@.len() ==> (#[trigger] old(tab)@[c])@.len() == indices,
        forall|c: int, k: int| 0 <= c < old(tab)@.len() && 0 <= k < indices ==>
            (#[trigger] old(tab)@[c]@[k]) == Cell::Empty,
    ensures
        final(tab)@.len() == contexts,
        forall|c: int| 0 <= c < contexts ==> (#[trigger] final(tab)@[c])@.len() == indices,
        forall|c: int, k: int| 0 <= c < contexts && 0 <= k < indices ==> (#[trigger] final(tab)@[c]@[k]) == Cell::Empty,
{
    tab.truncate(contexts);
    while tab.len() < contexts
        invariant
            tab@.len() <= contexts,
            forall|c: int| 0 <= c < tab@.len() ==> (#[trigger] tab@[c])@.len() == indices,
            forall|c: int, k: int| 0 <= c < tab@.len() && 0 <= k < indices ==> (#[trigger] tab@[c]@[k]) == Cell::Empty,
        decreases contexts - tab@.len(),
    {
        tab.push(empty_row(indices));
    }
}

/// Resizes the cleared flags `live` to `contexts` flags, all clear.
fn resize_live(live: &mut Vec<bool>, contexts: usize)
    requires
        forall|c: int| 0 <= c < old(live)@.len() ==> !(#[trigger] old(live)@[c]),
    ensures
        final(live)@.len() == contexts,
        forall|c: int| 0 <= c < contexts ==> !(#[trigger] final(live)@[c]),
{
    live.truncate(contexts);
    while live.len() < contexts
        invariant
            live@.len() <= contexts,
            forall|c: int| 0 <= c < live@.len() ==> !(#[trigger] live@[c]),
        decreases contexts - live@.len(),
    {
        live.push(false);
    }
}

/// Whether the layer can run declaration `d` when a declaration may state an `ahead` of up to
/// `max_ahead` (`Contexts::decl_ok`).
fn decl_fits(d: &ContextDecl, max_ahead: usize) -> (res: bool)
    ensures
        res <==> {
            &&& d.after <= 1
            &&& d.ahead <= max_ahead
            &&& d.kind == Kind::Overwrite ==> (d.ahead == 0 && d.after == 0 && !d.by_content)
            &&& d.by_content ==> d.after == 0
        },
{
    let overwrite_ok = match d.kind {
        Kind::Overwrite => d.ahead == 0 && d.after == 0 && !d.by_content,
        Kind::Append => true,
    };
    d.after <= 1 && d.ahead <= max_ahead && overwrite_ok && (!d.by_content || d.after == 0)
}

/// The lowest `Free` slot of `reqs` at or past `i` is a `Free` slot, or `reqs.len()` when none
/// is.
proof fn lemma_first_free(reqs: Seq<Request>, i: int)
    requires
        0 <= i <= reqs.len(),
    ensures
        i <= spec_first_free(reqs, i) <= reqs.len(),
        spec_first_free(reqs, i) < reqs.len() ==> reqs[spec_first_free(reqs, i)].state == RequestState::Free,
    decreases reqs.len() - i,
{
    if i < reqs.len() && reqs[i].state != RequestState::Free {
        lemma_first_free(reqs, i + 1);
    }
}

// ---------------------------------------------------------------------------
// The actions preserve the invariant
// ---------------------------------------------------------------------------

/// `AddRequest` preserves the invariant, C7 and C11: the slot the request arrives in is idle and
/// every other request is unchanged.
proof fn lemma_add_request_preserves(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
    inputs: Seq<Placeholder>,
    salt: Seq<u8>,
    skip: bool,
    no_write: bool,
)
    requires
        pre.state_wf(),
        spec_add_request(pre, post, home, prompt, inputs, salt, skip, no_write),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_add_request);
    let r = spec_first_free(pre.reqs@, 0);
    lemma_first_free(pre.reqs@, 0);
    lemma_shared_same_views(pre, post);
    lemma_shared_inv_same(pre, post);
    lemma_holders_kept(pre, post);

    assert(spec_idle(post, post.reqs@[r]));
    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies
        (rr < pre.reqs@.len() && (#[trigger] post.reqs@[rr]) == pre.reqs@[rr]) || spec_idle(post, post.reqs@[rr])
    by {
        if rr != r {
            assert(rr < pre.reqs@.len());
        }
    };
    lemma_idle_frame(pre, post);

    // The slot the request arrives in was free (or new): every other record is unchanged.
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        assert(rr != r);
        assert(post.reqs@[rr] == pre.reqs@[rr]);
    };
}

/// `Forget` preserves the invariant, C7 and C11: the freed slot keeps its released tables and
/// leaves C11's scope.
proof fn lemma_forget_preserves(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_forget(pre, post, r),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_forget);
    lemma_shared_same_views(pre, post);
    lemma_shared_inv_same(pre, post);
    lemma_holders_kept(pre, post);

    assert(pre.reqs@[r as int] == pre.reqs@[r as int]);
    assert(spec_idle(post, post.reqs@[r as int]));
    lemma_idle_frame(pre, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        assert(post.reqs@[rr] == pre.reqs@[rr]);
    };
}

/// `Discard` and `Preempt` preserve the invariant, C7 and C11: waiting or running request `r`
/// ends or waits with its record, holding nothing, and every other request is unchanged.
proof fn lemma_end_preserves(pre: Contexts, post: Contexts, r: int)
    requires
        pre.state_wf(),
        spec_same_config(pre, post),
        post.ver == pre.ver,
        post.ever@ == pre.ever@,
        post.pubs@ == pre.pubs@,
        spec_shared_same(pre, post),
        0 <= r < pre.reqs@.len(),
        spec_others_same(pre, post, r),
        pre.reqs@[r].state == RequestState::Running || pre.reqs@[r].state == RequestState::Waiting,
        ({
            let q = post.reqs@[r];
            &&& q.state == RequestState::Done || q.state == RequestState::Waiting
            &&& q.n == 0
            &&& q.steps@.len() == 0
            &&& spec_same_record(q, pre.reqs@[r])
            &&& spec_req_shape(q, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat)
            &&& spec_cells_released(q, pre.block_size as nat)
        }),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    lemma_shared_same_views(pre, post);
    lemma_shared_inv_same(pre, post);
    lemma_holders_kept(pre, post);

    assert(pre.reqs@[r] == pre.reqs@[r]);
    assert(spec_idle(post, post.reqs@[r]));
    lemma_idle_frame(pre, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        assert(post.reqs@[rr].rec@ == pre.reqs@[rr].rec@);
    };
}

/// `Learned` preserves the invariant, C7 and C11: the group gains (or names) a block that holds
/// the content its key names, under an identity no other block has.
pub(crate) proof fn lemma_learned_preserves(pre: Contexts, post: Contexts, group: usize, block: usize, key: SpecKey, digest: Key)
    requires
        pre.state_wf(),
        spec_learned(pre, post, group, block, key, digest),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_learned);
    let g = group as int;
    let b = pre.block_size as nat;

    // Every other group's blocks are unchanged.
    assert forall|gg: int, x: Key| gg != g && 0 <= gg < pre.shared@.len() implies
        (#[trigger] post.has(gg, x)) == pre.has(gg, x) && post.entry(gg, x) == pre.entry(gg, x)
    by {
        assert(spec_group_same(pre, post, gg));
    };

    // `post` knows every block `pre` knows, the learned one under its key.
    assert forall|gg: int, x: Key| #[trigger] pre.has(gg, x) implies post.has(gg, x) by {
        if gg != g {
            assert(post.has(gg, x) == pre.has(gg, x));
        }
    };

    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies {
        let e = post.entry(gg, d);
        &&& e.val@.len() == b as int
        &&& e.val@ =~= key_content(e.spec_key(), b)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        if gg != g || d != digest {
            if gg != g {
                assert(post.has(gg, d) == pre.has(gg, d) && post.entry(gg, d) == pre.entry(gg, d));
            } else {
                assert(pre.has(gg, d));
            }
            assert(pre.has(gg, d));
            assert(post.entry(gg, d) == pre.entry(gg, d));
        } else if pre.has(g, digest) {
            assert(pre.entry(g, digest).spec_key() == post.entry(g, digest).spec_key());
        } else {
            assert(post.entry(g, digest).spec_key() == key);
        }
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        let new1 = g1 == g && d1 == digest;
        let new2 = g2 == g && d2 == digest;
        if !new1 {
            if g1 != g {
                assert(post.has(g1, d1) == pre.has(g1, d1) && post.entry(g1, d1) == pre.entry(g1, d1));
            }
            assert(pre.has(g1, d1) && post.entry(g1, d1) == pre.entry(g1, d1));
        }
        if !new2 {
            if g2 != g {
                assert(post.has(g2, d2) == pre.has(g2, d2) && post.entry(g2, d2) == pre.entry(g2, d2));
            }
            assert(pre.has(g2, d2) && post.entry(g2, d2) == pre.entry(g2, d2));
        }
    };
    assert(post.shared_inv());
    lemma_tier_ever(pre.tier.map_view(), pre.ever@, post.ever@, b);

    lemma_holders_kept(pre, post);
    lemma_idle_frame(pre, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {};
}

/// `Reclaim` preserves the invariant, C7 and C11: the dropped block is one no request of its
/// group holds.
pub(crate) proof fn lemma_reclaim_preserves(pre: Contexts, post: Contexts, block: usize)
    requires
        pre.state_wf(),
        spec_reclaim(pre, post, block),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_reclaim);
    let (g, x) = choose|g: int, x: Key| #[trigger] pre.has(g, x) && pre.entry(g, x).id == Some(block) && {
        &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && pre.reqs@[rr].group as int == g ==> !#[trigger] pre.holds(rr, x)
        &&& spec_shared_same_except(pre, post, g)
        &&& post.shared@[g].map_view() == pre.shared@[g].map_view().remove(x)
    };

    // `post` knows every block `pre` knows but the reclaimed one, unchanged.
    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies
        pre.has(gg, d) && post.entry(gg, d) == pre.entry(gg, d)
    by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };
    assert forall|gg: int, d: Key| #[trigger] pre.has(gg, d) && (gg != g || d != x) implies post.has(gg, d) by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };

    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies {
        let e = post.entry(gg, d);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        assert(pre.has(gg, d));
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(pre.has(g1, d1) && pre.has(g2, d2));
    };
    assert(post.shared_inv());

    // No request of the group holds the reclaimed block, so every block a running request
    // holds is still known.
    assert forall|r: int, c: int, k: int|
        0 <= r < pre.reqs@.len() && pre.reqs@[r].state == RequestState::Running
        && 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int implies
        match #[trigger] pre.reqs@[r].tab@[c]@[k] {
            Cell::Shared(d) => post.has(pre.reqs@[r].group as int, d),
            _ => true,
        }
    by {
        assert(pre.reqs@[r] == pre.reqs@[r]);
        match pre.reqs@[r].tab@[c]@[k] {
            Cell::Shared(d) => {
                assert(pre.has(pre.reqs@[r].group as int, d));
                if pre.reqs@[r].group as int == g && d == x {
                    assert(pre.holds(r, x));
                }
            },
            _ => {},
        }
    };
    assert(spec_holders_kept(pre, post));
    lemma_idle_frame(pre, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {};
}

/// `Replace` preserves the invariant, C7 and C11: no request runs after it. The new
/// declarations' `decl_ok` is a precondition: `spec_replace` states it under a trigger on
/// `match decls` (an `if` term), which the solver cannot instantiate.
proof fn lemma_replace_preserves(pre: Contexts, post: Contexts, decls: Option<Seq<ContextDecl>>)
    requires
        pre.state_wf(),
        spec_replace(pre, post, decls),
        forall|c: int| 0 <= c < post.decls@.len() ==> pre.decl_ok(#[trigger] post.decls@[c]),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_replace);
    reveal(Contexts::step_inv);
    reveal(Contexts::content_inv);
    reveal(Contexts::retained_inv);
    lemma_shared_same_views(pre, post);
    lemma_shared_inv_same(pre, post);
    let nd = match decls {
        Some(ds) => ds,
        None => pre.decls@,
    };
    assert(post.decls@ == nd);

    assert forall|r: int| 0 <= r < post.reqs@.len() implies spec_idle(post, #[trigger] post.reqs@[r]) by {
        let p = pre.reqs@[r];
        let q = post.reqs@[r];
        assert(pre.reqs@[r] == p);
        assert(spec_req_shape(q, nd.len() as int, pre.num_indices as int, pre.block_size as nat));
        assert(spec_same_record(q, p));
        assert(q.state != RequestState::Running);
        if q.state != RequestState::Free {
            assert(p.state != RequestState::Free);
        }
    };
    assert forall|c: int| 0 <= c < post.decls@.len() implies post.decl_ok(#[trigger] post.decls@[c]) by {
        assert(pre.decl_ok(post.decls@[c]));
    };
    assert(post.config_wf());
    assert(post.req_inv());
    assert(post.step_inv());
    assert(post.content_inv());
    assert(post.retained_inv());
    assert(post.snap_inv()) by {
        reveal(Contexts::snap_inv);
    };
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        assert(post.reqs@[rr].rec@ == pre.reqs@[rr].rec@);
    };
}

// ---------------------------------------------------------------------------
// The operations
// ---------------------------------------------------------------------------

impl Contexts {
    /// Creates a machine for `groups` groups over the declarations `decls`, with block size
    /// `block_size`, maximum record length `max_len`, per-step bound `max_bound` and per-request
    /// in-flight limit `max_in_flight`; `None` when a dimension is `0`, a declaration is one the
    /// layer cannot run, or the sizes overflow.
    pub fn try_new(
        block_size: usize,
        max_len: usize,
        max_bound: usize,
        max_in_flight: usize,
        decls: Vec<ContextDecl>,
        groups: usize,
    ) -> (res: Option<Contexts>)
        ensures
            match res {
                Some(s) => spec_init(s) && s.wf() && s.spec_decls() == decls@,
                None => true,
            },
    {
        if block_size == 0 || max_len == 0 || max_bound == 0 || max_in_flight == 0 || groups == 0 {
            return None;
        }

        // The largest `ahead` the declarations state: every request's tables keep that many
        // positions past `max_len` for a drafter's chain.
        let mut max_ahead: usize = 0;
        let mut c: usize = 0;
        while c < decls.len()
            invariant
                c <= decls@.len(),
                forall|j: int| 0 <= j < c ==> (#[trigger] decls@[j]).ahead <= max_ahead,
                forall|j: int| 0 <= j < c ==> {
                    let d = #[trigger] decls@[j];
                    &&& d.after <= 1
                    &&& d.kind == Kind::Overwrite ==> (d.ahead == 0 && d.after == 0 && !d.by_content)
                    &&& d.by_content ==> d.after == 0
                },
            decreases decls@.len() - c,
        {
            if !decl_fits(&decls[c], usize::MAX) {
                return None;
            }
            if decls[c].ahead > max_ahead {
                max_ahead = decls[c].ahead;
            }
            c = c + 1;
        }

        // Positions run through `max_len + max_ahead`, held in whole blocks.
        if max_len > usize::MAX - max_ahead {
            return None;
        }
        let reach = max_len + max_ahead;
        if reach > usize::MAX - block_size {
            return None;
        }
        let num_indices = (reach + block_size - 1) / block_size;
        proof {
            let bb = block_size as int;
            let x = reach as int + bb - 1;
            lemma_fundamental_div_mod(x, bb);
            lemma_mod_pos_bound(x, bb);
            assert((num_indices as int) * bb == bb * (x / bb)) by (nonlinear_arith)
                requires num_indices as int == x / bb;
        }

        let mut shared: Vec<DenseMap<Key, Shared>> = Vec::new();
        let mut g: usize = 0;
        while g < groups
            invariant
                g <= groups,
                shared@.len() == g,
                forall|gg: int| 0 <= gg < g ==> (#[trigger] shared@[gg]).wf()
                    && shared@[gg].map_view() == Map::<Key, Shared>::empty(),
            decreases groups - g,
        {
            shared.push(DenseMap::new());
            g = g + 1;
        }

        let res = Contexts {
            block_size,
            max_len,
            max_bound,
            max_in_flight,
            max_ahead,
            num_indices,
            decls,
            shared,
            tier: DenseMap::new(),
            reqs: Vec::new(),
            ver: 1,
            ever: Ghost(Set::empty()),
            pubs: Ghost(Set::empty()),
            outputs: FifoQueue::new(),
        };
        proof {
            reveal(Contexts::step_inv);
            reveal(Contexts::content_inv);
            reveal(Contexts::retained_inv);
            reveal(Contexts::snap_inv);
            reveal(tier_inv);
            reveal(tier_wf);
            assert forall|c: int| 0 <= c < res.decls@.len() implies res.decl_ok(#[trigger] res.decls@[c]) by {
                assert(res.decls@[c] == decls@[c]);
            };
            assert(res.config_wf());
            assert(res.shared_inv());
            assert(res.wf());
        }
        Some(res)
    }

    /// Releases every cell of request `r` (`Contexts.tla` `ReleaseAll({r})`): its tables become
    /// empty, its private values go, and it no longer holds any shared block. Returns every
    /// `(context, index)` cell it held. Nothing else changes.
    pub(super) fn release_cells(&mut self, r: usize) -> (released: Vec<(usize, usize)>)
        requires
            (r as int) < old(self).reqs@.len(),
            spec_req_shape(
                old(self).reqs@[r as int],
                old(self).decls@.len() as int,
                old(self).num_indices as int,
                old(self).block_size as nat,
            ),
        ensures
            final(self).tier == old(self).tier,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).max_bound == old(self).max_bound,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).max_ahead == old(self).max_ahead,
            final(self).num_indices == old(self).num_indices,
            final(self).decls@ == old(self).decls@,
            final(self).shared@ == old(self).shared@,
            final(self).ver == old(self).ver,
            final(self).ever@ == old(self).ever@,
            final(self).pubs@ == old(self).pubs@,
            final(self).outputs == old(self).outputs,
            final(self).reqs@.len() == old(self).reqs@.len(),
            forall|rr: int| 0 <= rr < old(self).reqs@.len() && rr != r as int ==>
                (#[trigger] final(self).reqs@[rr]) == old(self).reqs@[rr],
            ({
                let p = old(self).reqs@[r as int];
                let q = final(self).reqs@[r as int];
                &&& q.state == p.state
                &&& q.n == p.n
                &&& q.steps@ == p.steps@
                &&& spec_same_record(q, p)
                &&& spec_req_shape(q, old(self).decls@.len() as int, old(self).num_indices as int, old(self).block_size as nat)
                &&& spec_cells_released(q, old(self).block_size as nat)
            }),
    {
        let ghost b = self.block_size as nat;
        let ghost nc = self.decls@.len();
        let ghost ni = self.num_indices as nat;
        let indices = self.num_indices;

        // Take the request out of its slot so its tables change in place.
        let mut req = vacant_request();
        self.reqs.set_and_swap(r, &mut req);

        let released = clear_cells(&mut req.tab, indices);
        clear_live(&mut req.live);
        req.pval = Ghost(blank_cells(nc, ni, b));
        req.lval = Ghost(no_values(nc));

        self.reqs.set_and_swap(r, &mut req);
        released
    }

    /// The lowest `Free` slot, or `reqs.len()` when none is free (`spec_first_free`).
    pub(crate) fn first_free(&self) -> (r: usize)
        ensures
            r as int == spec_first_free(self.reqs@, 0),
            r <= self.reqs@.len(),
            r < self.reqs@.len() ==> self.reqs@[r as int].state == RequestState::Free,
    {
        proof {
            lemma_first_free(self.reqs@, 0);
        }
        let len = self.reqs.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.reqs@.len(),
                spec_first_free(self.reqs@, 0) == spec_first_free(self.reqs@, i as int),
            decreases len - i,
        {
            if matches!(self.reqs[i].state, RequestState::Free) {
                return i;
            }
            i = i + 1;
        }
        i
    }

    /// `Input::AddRequest`.
    pub(crate) fn add_request(
        &mut self,
        home: usize,
        prompt: Vec<Token>,
        inputs: Vec<Placeholder>,
        salt: Vec<u8>,
        skip_reading_prefix_cache: bool,
        no_write: bool,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_add_request(*old(self), *final(self), home, prompt@, inputs@, salt@, skip_reading_prefix_cache, no_write)
                || spec_stutter(*old(self), *final(self)),
    {
        let ghost tokens = prompt@;
        let ghost rows = inputs@;
        if home >= self.shared.len() {
            self.emit(Output::Rejected { reason: "add request: unknown home group" });
            return;
        }
        if prompt.len() == 0 || prompt.len() >= self.max_len {
            self.emit(Output::Rejected { reason: "add request: prompt length out of range" });
            return;
        }
        let r = self.first_free();
        if r == self.reqs.len() && r == usize::MAX {
            self.emit(Output::Rejected { reason: "add request: no slot" });
            return;
        }

        // The chain starts from the request's isolation key, so every key of its blocks covers it.
        let chain = chain_of(salt.as_slice(), prompt.as_slice(), inputs.as_slice(), self.block_size);
        if r < self.reqs.len() {
            // A free slot's tables are empty and of the layer's shape (`req_inv`): keep them and
            // give the slot the request's record.
            let mut req = vacant_request();
            self.reqs.set_and_swap(r, &mut req);
            req.state = RequestState::Waiting;
            req.rec = prompt;
            req.inputs = inputs;
            req.salt = Ghost(salt@);
            req.skip_reading_prefix_cache = skip_reading_prefix_cache;
            req.no_write = no_write;
            req.chain = chain;
            req.group = home;
            self.reqs.set_and_swap(r, &mut req);
        } else {
            let contexts = self.decls.len();
            let indices = self.num_indices;
            let mut tab: Vec<Vec<Cell>> = Vec::with_capacity(contexts);
            let mut live: Vec<bool> = Vec::with_capacity(contexts);
            let mut c: usize = 0;
            while c < contexts
                invariant
                    c <= contexts,
                    tab@.len() == c,
                    live@.len() == c,
                    forall|cc: int| 0 <= cc < c ==> (#[trigger] tab@[cc])@.len() == indices,
                    forall|cc: int, k: int| 0 <= cc < c && 0 <= k < indices ==> (#[trigger] tab@[cc]@[k]) == Cell::Empty,
                    forall|cc: int| 0 <= cc < c ==> !(#[trigger] live@[cc]),
                decreases contexts - c,
            {
                tab.push(empty_row(indices));
                live.push(false);
                c = c + 1;
            }
            let req = Request {
                state: RequestState::Waiting,
                rec: prompt,
                inputs,
                salt: Ghost(salt@),
                skip_reading_prefix_cache,
                no_write,
                n: 0,
                group: home,
                chain,
                tab,
                live,
                steps: Vec::new(),
                pval: Ghost(blank_cells(contexts as nat, indices as nat, self.block_size as nat)),
                lval: Ghost(no_values(contexts as nat)),
            };
            self.reqs.push(req);
        }

        proof {
            reveal(spec_add_request);
            lemma_first_free(old(self).reqs@, 0);
            if (r as int) < old(self).reqs@.len() {
                assert(old(self).reqs@[r as int] == old(self).reqs@[r as int]);
            }
            assert(spec_add_request(*old(self), *self, home, tokens, rows, salt@, skip_reading_prefix_cache, no_write));
            lemma_add_request_preserves(*old(self), *self, home, tokens, rows, salt@, skip_reading_prefix_cache, no_write);
        }
        let ghost mid = *self;
        self.emit(Output::Added { request: r });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_add_request);
        }
    }

    /// `Input::Forget`.
    pub(crate) fn forget(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_forget(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
            spec_forget_enabled(*old(self), request) ==> spec_forget(*old(self), *final(self), request),
    {
        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Done) {
            self.emit(Output::Rejected { reason: "forget: no ended request" });
            return;
        }

        // The slot keeps its (released) tables for the next request; the record and its chain
        // go now.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.state = RequestState::Free;
        req.rec = Vec::new();
        req.inputs = Vec::new();
        req.chain = Vec::new();
        self.reqs.set_and_swap(request, &mut req);

        proof {
            reveal(spec_forget);
            assert(old(self).reqs@[request as int] == old(self).reqs@[request as int]);
            assert(spec_forget(*old(self), *self, request));
            lemma_forget_preserves(*old(self), *self, request);
        }
        let ghost mid = *self;
        self.emit(Output::Forgotten { request });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_forget);
        }
    }

    /// The group and the catalogue index of the shared block the buffer pool names `block`, if
    /// the layer knows one.
    pub(crate) fn find_block(&self, block: usize) -> (res: Option<(usize, usize)>)
        requires
            self.config_wf(),
        ensures
            match res {
                Some((g, i)) => {
                    &&& (g as int) < self.shared@.len()
                    &&& (i as int) < self.shared@[g as int].keys_spec().len()
                    &&& self.has(g as int, self.shared@[g as int].keys_spec()[i as int])
                    &&& self.entry(g as int, self.shared@[g as int].keys_spec()[i as int]).id == Some(block)
                },
                None => forall|g: int, x: Key| #[trigger] self.has(g, x) ==> self.entry(g, x).id != Some(block),
            },
    {
        let groups = self.shared.len();
        let mut g: usize = 0;
        while g < groups
            invariant
                self.config_wf(),
                g <= groups,
                groups == self.shared@.len(),
                forall|gg: int, x: Key| 0 <= gg < g && #[trigger] self.has(gg, x) ==> self.entry(gg, x).id != Some(block),
            decreases groups - g,
        {
            let map = &self.shared[g];
            let len = map.len();
            let mut i: usize = 0;
            while i < len
                invariant
                    (g as int) < self.shared@.len(),
                    map.wf(),
                    *map == self.shared@[g as int],
                    i <= len,
                    len == map.keys_spec().len(),
                    forall|j: int| 0 <= j < i ==> (#[trigger] map.vals_spec()[j]).id != Some(block),
                decreases len - i,
            {
                if map.val_at(i).id == Some(block) {
                    proof {
                        map.lemma_map_view_at(i as int);
                    }
                    return Some((g, i));
                }
                i = i + 1;
            }
            proof {
                assert forall|x: Key| #[trigger] self.has(g as int, x) implies
                    self.entry(g as int, x).id != Some(block)
                by {
                    let j = lemma_map_index(*map, x);
                };
            }
            g = g + 1;
        }
        None
    }

    /// `Input::Learned`.
    pub(crate) fn learned(&mut self, group: usize, block: usize, key: BlockKey)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_learned(*old(self), *final(self), group, block, key.spec_view(), key.spec_digest()) || spec_stutter(*old(self), *final(self)),
    {
        if group >= self.shared.len() || key.ver == 0 || key.ver > self.ver || key.ctx >= self.decls.len() {
            self.emit(Output::Rejected { reason: "learned: key out of range" });
            return;
        }
        // The buffer pool's identities name one block each: an identity another block holds is
        // refused, while the block under the digest may hold it already (a commit's duplicate
        // learns the identity of the copy the pool kept).
        let digest = key.digest;
        match self.find_block(block) {
            Some((g, i)) => {
                if g != group || !self.shared[g].key_at(i).key_eq(&digest) {
                    self.emit(Output::Rejected { reason: "learned: block already known" });
                    return;
                }
            },
            None => {},
        }

        let entry = match self.shared[group].get(&digest) {
            Some(e) => {
                // A block the group knows by the digest takes the pool's identity, whether or
                // not it had one; it must be the one the key names.
                if e.ver != key.ver || e.ctx != key.ctx || !key_form_eq(e.form, key.form) {
                    self.emit(Output::Rejected { reason: "learned: digest names another block" });
                    return;
                }
                Shared { ver: e.ver, ctx: e.ctx, form: e.form, id: Some(block), tokens: e.tokens, val: e.val }
            },
            None => {
                // A block the layer did not know holds the content its key names; a prefix or a
                // snapshot is of a prefix its publisher committed.
                if !matches!(key.form, KeyForm::Content) {
                    self.ever = Ghost(self.ever@.insert(key.tokens@));
                }
                Shared {
                    ver: key.ver,
                    ctx: key.ctx,
                    form: key.form,
                    id: Some(block),
                    tokens: key.tokens,
                    val: Ghost(key_content(key.spec_view(), self.block_size as nat)),
                }
            },
        };

        let mut map = DenseMap::new();
        self.shared.set_and_swap(group, &mut map);
        let _ = map.insert(digest, entry);
        self.shared.set_and_swap(group, &mut map);

        proof {
            reveal(spec_learned);
            let g = group as int;
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.shared@[gg]).wf() by {
                if gg != g {
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                }
            };
            assert forall|gg: int| 0 <= gg < old(self).shared@.len() && gg != g implies
                #[trigger] spec_group_same(*old(self), *self, gg)
            by {
                assert(self.shared@[gg] == old(self).shared@[gg]);
            };
            assert(spec_learned(*old(self), *self, group, block, key.spec_view(), key.spec_digest()));
            lemma_learned_preserves(*old(self), *self, group, block, key.spec_view(), key.spec_digest());
        }
        let ghost mid = *self;
        self.emit(Output::Learned { group, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_learned);
        }
    }

    /// Whether some running request of group `g` holds the shared block under `digest`. A
    /// request that is not running holds no cell, and an appended context holds shared blocks
    /// only through its committed positions (`req_inv`), so only those cells are read.
    pub(crate) fn group_holds(&self, g: usize, digest: &Key) -> (res: bool)
        requires
            self.state_wf(),
        ensures
            !res ==> forall|rr: int| 0 <= rr < self.reqs@.len() && self.reqs@[rr].group as int == g as int
                ==> !#[trigger] self.holds(rr, *digest),
    {
        let target = Cell::Shared(*digest);
        let contexts = self.decls.len();
        let indices = self.num_indices;
        let b = self.block_size;
        let count = self.reqs.len();
        let mut r: usize = 0;
        while r < count
            invariant
                self.state_wf(),
                r <= count,
                count == self.reqs@.len(),
                contexts == self.decls@.len(),
                indices == self.num_indices,
                b == self.block_size,
                target == Cell::Shared(*digest),
                forall|rr: int| 0 <= rr < r && self.reqs@[rr].group as int == g as int
                    ==> !#[trigger] self.holds(rr, *digest),
            decreases count - r,
        {
            let req = &self.reqs[r];
            proof {
                assert(self.reqs@[r as int] == *req);
            }
            if req.group == g && matches!(req.state, RequestState::Running) {
                let mut c: usize = 0;
                while c < contexts
                    invariant
                        self.state_wf(),
                        (r as int) < self.reqs@.len(),
                        *req == self.reqs@[r as int],
                        req.state == RequestState::Running,
                        c <= contexts,
                        contexts == self.decls@.len(),
                        indices == self.num_indices,
                        b == self.block_size,
                        target == Cell::Shared(*digest),
                        forall|cc: int, k: int| 0 <= cc < c && 0 <= k < indices
                            ==> (#[trigger] req.tab@[cc]@[k]) != target,
                    decreases contexts - c,
                {
                    // An appended context holds shared blocks only in its first `n / b` blocks.
                    let mut end = if matches!(self.decls[c].kind, Kind::Append) { req.n / b } else { indices };
                    if end > indices {
                        end = indices;
                    }
                    let row = &req.tab[c];
                    let mut k: usize = 0;
                    while k < end
                        invariant
                            k <= end,
                            end <= indices,
                            row@.len() == indices,
                            forall|kk: int| 0 <= kk < k ==> (#[trigger] row@[kk]) != target,
                        decreases end - k,
                    {
                        if cell_eq(&row[k], &target) {
                            return true;
                        }
                        k = k + 1;
                    }
                    proof {
                        assert forall|kk: int| end <= kk < indices implies (#[trigger] row@[kk]) != target by {
                            if self.decls@[c as int].kind == Kind::Append && row@[kk] == target {
                                assert(req.tab@[c as int]@[kk] == target);
                                lemma_block_past(kk, req.n as int, b as int);
                            }
                        };
                    }
                    c = c + 1;
                }
            }
            r = r + 1;
        }
        false
    }

    /// `Input::Reclaim`.
    pub(crate) fn reclaim(&mut self, block: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_reclaim(*old(self), *final(self), block) || spec_stutter(*old(self), *final(self)),
    {
        let (g, idx) = match self.find_block(block) {
            Some(found) => found,
            None => {
                self.emit(Output::Rejected { reason: "reclaim: unknown block" });
                return;
            },
        };
        let digest = *self.shared[g].key_at(idx);
        if self.group_holds(g, &digest) {
            self.emit(Output::Rejected { reason: "reclaim: block held" });
            return;
        }

        let mut map = DenseMap::new();
        self.shared.set_and_swap(g, &mut map);
        let _ = map.remove_at(idx);
        self.shared.set_and_swap(g, &mut map);

        proof {
            reveal(spec_reclaim);
            let gi = g as int;
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.shared@[gg]).wf() by {
                if gg != gi {
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                }
            };
            assert forall|gg: int| 0 <= gg < old(self).shared@.len() && gg != gi implies
                #[trigger] spec_group_same(*old(self), *self, gg)
            by {
                assert(self.shared@[gg] == old(self).shared@[gg]);
            };
            assert(old(self).has(gi, digest));
            assert(spec_reclaim(*old(self), *self, block));
            lemma_reclaim_preserves(*old(self), *self, block);
        }
        let ghost mid = *self;
        self.emit(Output::Reclaimed { group: g, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_reclaim);
        }
    }

    /// Whether `Input::Replace` of `decls` is enabled ([`spec_replace_enabled`]): the version
    /// can advance, no step is in flight, and every declaration fits the layer's indices.
    pub(crate) fn replaceable(&self, decls: &Option<Vec<ContextDecl>>) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == spec_replace_enabled(*self, decls_view(*decls)),
    {
        if self.ver == usize::MAX {
            return false;
        }
        let count = self.reqs.len();
        let mut r: usize = 0;
        while r < count
            invariant
                self.wf(),
                r <= count,
                count == self.reqs@.len(),
                forall|rr: int| 0 <= rr < r ==> (#[trigger] self.reqs@[rr]).steps@.len() == 0,
            decreases count - r,
        {
            if self.reqs[r].steps.len() > 0 {
                return false;
            }
            r = r + 1;
        }
        match decls {
            Some(ds) => {
                let mut c: usize = 0;
                while c < ds.len()
                    invariant
                        self.wf(),
                        (self.ver as int) < usize::MAX as int,
                        forall|rr: int| 0 <= rr < self.reqs@.len() ==> (#[trigger] self.reqs@[rr]).steps@.len() == 0,
                        decls_view(*decls) == Some(ds@),
                        c <= ds@.len(),
                        forall|j: int| 0 <= j < c ==> self.decl_ok(#[trigger] ds@[j]),
                    decreases ds@.len() - c,
                {
                    if !decl_fits(&ds[c], self.max_ahead) {
                        proof {
                            assert(!self.decl_ok(ds@[c as int]));
                            assert(!spec_decls_ok(*self, ds@));
                        }
                        return false;
                    }
                    c = c + 1;
                }
                true
            },
            None => true,
        }
    }

    /// `Input::Replace`. Accepted whenever it is enabled.
    pub(crate) fn replace(&mut self, decls: Option<Vec<ContextDecl>>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_replace(*old(self), *final(self), decls_view(decls)) || spec_stutter(*old(self), *final(self)),
            spec_replace_enabled(*old(self), decls_view(decls)) ==> spec_replace(*old(self), *final(self), decls_view(decls)),
    {
        let ghost arg = decls_view(decls);
        let ghost nd = match arg { Some(ds) => ds, None => old(self).decls@ };

        // The new declarations run within the indices the layer keeps (`max_ahead` is fixed).
        let contexts = match &decls {
            Some(ds) => {
                let mut c: usize = 0;
                while c < ds.len()
                    invariant
                        *self == *old(self),
                        self.wf(),
                        arg == decls_view(decls),
                        arg == Some(ds@),
                        c <= ds@.len(),
                        forall|j: int| 0 <= j < c ==> self.decl_ok(#[trigger] ds@[j]),
                    decreases ds@.len() - c,
                {
                    if !decl_fits(&ds[c], self.max_ahead) {
                        proof {
                            assert(!old(self).decl_ok(ds@[c as int]));
                            assert(!spec_decls_ok(*old(self), ds@));
                        }
                        self.emit(Output::Rejected { reason: "replace: declaration the layer cannot run" });
                        return;
                    }
                    c = c + 1;
                }
                proof {
                    assert(nd == ds@);
                }
                ds.len()
            },
            None => self.decls.len(),
        };
        proof {
            assert forall|c: int| 0 <= c < nd.len() implies old(self).decl_ok(#[trigger] nd[c]) by {
                if arg.is_none() {
                    assert(nd == old(self).decls@);
                }
            };
        }
        if self.ver == usize::MAX {
            self.emit(Output::Rejected { reason: "replace: version exhausted" });
            return;
        }

        // A replacement happens at a step boundary: no step is in flight.
        let count = self.reqs.len();
        let mut r: usize = 0;
        while r < count
            invariant
                *self == *old(self),
                self.wf(),
                r <= count,
                count == self.reqs@.len(),
                forall|rr: int| 0 <= rr < r ==> (#[trigger] self.reqs@[rr]).steps@.len() == 0,
            decreases count - r,
        {
            if self.reqs[r].steps.len() > 0 {
                proof {
                    assert(old(self).reqs@[r as int].steps@.len() > 0);
                }
                self.emit(Output::Rejected { reason: "replace: steps in flight" });
                return;
            }
            r = r + 1;
        }

        // Every running request gives up its contexts and waits; every slot's tables take the
        // new number of contexts.
        let ghost pre = *self;
        let ghost b = self.block_size as nat;
        let ghost ni = self.num_indices as nat;
        let indices = self.num_indices;
        let mut reset: Vec<usize> = Vec::new();
        let mut r: usize = 0;
        while r < count
            invariant
                pre == *old(self),
                pre.state_wf(),
                forall|c: int| 0 <= c < nd.len() ==> pre.decl_ok(#[trigger] nd[c]),
                forall|rr: int| 0 <= rr < count ==> (#[trigger] pre.reqs@[rr]).steps@.len() == 0,
                r <= count,
                count == pre.reqs@.len(),
                contexts == nd.len(),
                indices == pre.num_indices,
                b == pre.block_size as nat,
                ni == pre.num_indices as nat,
                self.block_size == pre.block_size,
                self.max_len == pre.max_len,
                self.max_bound == pre.max_bound,
                self.max_in_flight == pre.max_in_flight,
                self.max_ahead == pre.max_ahead,
                self.num_indices == pre.num_indices,
                self.decls@ == pre.decls@,
                self.shared@ == pre.shared@,
                self.ver == pre.ver,
                self.ever@ == pre.ever@,
                self.pubs@ == pre.pubs@,
                self.outputs == pre.outputs,
                self.reqs@.len() == count,
                forall|rr: int| 0 <= rr < r ==>
                    spec_replaced(pre.reqs@[rr], #[trigger] self.reqs@[rr], contexts as int, ni as int, b),
                forall|rr: int| r <= rr < count ==> (#[trigger] self.reqs@[rr]) == pre.reqs@[rr],
            decreases count - r,
        {
            let mut req = vacant_request();
            self.reqs.set_and_swap(r, &mut req);
            proof {
                assert(pre.reqs@[r as int] == req);
            }
            if matches!(req.state, RequestState::Running) {
                let _ = clear_cells(&mut req.tab, indices);
                clear_live(&mut req.live);
                req.state = RequestState::Waiting;
                req.n = 0;
                reset.push(r);
            }
            resize_rows(&mut req.tab, contexts, indices);
            resize_live(&mut req.live, contexts);
            req.pval = Ghost(blank_cells(contexts as nat, ni, b));
            req.lval = Ghost(no_values(contexts as nat));
            self.reqs.set_and_swap(r, &mut req);
            r = r + 1;
        }

        if let Some(ds) = decls {
            self.decls = ds;
        }
        self.ver = self.ver + 1;

        proof {
            reveal(spec_replace);
            assert(self.decls@ == nd);
            assert forall|rr: int| 0 <= rr < count implies
                spec_replaced(pre.reqs@[rr], #[trigger] self.reqs@[rr], contexts as int, ni as int, b)
            by {};
            assert(spec_replace(*old(self), *self, arg));
            assert forall|c: int| 0 <= c < self.decls@.len() implies old(self).decl_ok(#[trigger] self.decls@[c]) by {
                assert(self.decls@[c] == nd[c]);
            };
            lemma_replace_preserves(*old(self), *self, arg);
        }
        let ghost mid = *self;
        let ver = self.ver;
        self.emit(Output::Replaced { ver, reset });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_replace);
        }
    }

    /// `Input::Discard`: waiting or running request `request` ends; none of its steps in flight
    /// commits and every position it holds is released. Accepted whenever it is enabled.
    pub(crate) fn discard(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_discard(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
            spec_discard_enabled(*old(self), request) ==> spec_discard(*old(self), *final(self), request),
    {
        if request >= self.reqs.len()
            || !matches!(self.reqs[request].state, RequestState::Running | RequestState::Waiting)
        {
            self.emit(Output::Rejected { reason: "discard: no waiting or running request" });
            return;
        }

        let released = self.release_cells(request);

        // The request ends; none of its steps commits.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.state = RequestState::Done;
        req.n = 0;
        req.steps = Vec::new();
        self.reqs.set_and_swap(request, &mut req);

        proof {
            reveal(spec_discard);
            assert(spec_discard(*old(self), *self, request));
            lemma_end_preserves(*old(self), *self, request as int);
        }
        let ghost mid = *self;
        self.emit(Output::Discarded { request, released });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_discard);
        }
    }

    /// `Input::Preempt`: idle running request `request` gives up every position it holds and
    /// waits with its record. Accepted whenever it is enabled.
    pub(crate) fn preempt(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_preempt(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
            spec_preempt_enabled(*old(self), request) ==> spec_preempt(*old(self), *final(self), request),
    {
        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running)
            || self.reqs[request].steps.len() > 0
        {
            self.emit(Output::Rejected { reason: "preempt: no idle running request" });
            return;
        }

        let released = self.release_cells(request);

        // The request keeps its record and waits to be admitted again.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.state = RequestState::Waiting;
        req.n = 0;
        self.reqs.set_and_swap(request, &mut req);

        proof {
            reveal(spec_preempt);
            assert(spec_preempt(*old(self), *self, request));
            lemma_end_preserves(*old(self), *self, request as int);
        }
        let ghost mid = *self;
        self.emit(Output::Preempted { request, released });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_preempt);
        }
    }
}

} // verus!
