//! Registration, release and the shared-block catalogue: `try_new`, `AddRequest`, `Forget`,
//! `Learned`, `Replace`, `Discard`, `Preempt`.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey};
use crate::key::Key;

use super::keys::chain_of;
#[cfg(verus_keep_ghost)]
use super::keys::*;
use super::ops_reserve::{split_emptied, unplaced_marks, upper_through};
#[cfg(verus_keep_ghost)]
use super::safety::*;
use super::safety::{cells_fit_exec, dec_held_cell, inc_unheld_named};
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
    &&& q.published == if p.state == RequestState::Running { 0 } else { p.published }
    &&& q.steps@.len() == 0
    &&& spec_same_record(q, p)
    &&& spec_req_shape(q, nc, ni, b)
    &&& spec_cells_released(q, b)
}

/// `Learned` updates `by_id` to map `block -> (group, digest)` (removing any replaced
/// identity `old_id`) and preserves `id_index_inv`.
proof fn lemma_learned_by_id(
    pre: Contexts,
    post: Contexts,
    group: usize,
    block: usize,
    digest: Key,
    old_id: Option<usize>,
    entry: Shared,
)
    requires
        pre.config_wf(),
        pre.shared_inv(),
        pre.id_index_inv(),
        (group as int) < pre.shared@.len(),
        post.shared@.len() == pre.shared@.len(),
        forall|gg: int| 0 <= gg < pre.shared@.len() && gg != group as int ==>
            post.shared@[gg] == pre.shared@[gg],
        post.shared@[group as int].wf(),
        post.shared@[group as int].map_view() == pre.shared@[group as int].map_view().insert(digest, entry),
        entry.id == Some(block),
        match old_id {
            Some(pid) => pre.has(group as int, digest) && pre.entry(group as int, digest).id == Some(pid),
            None => !pre.has(group as int, digest) || pre.entry(group as int, digest).id.is_none(),
        },
        forall|gg: int, x: Key| #[trigger] pre.has(gg, x) && pre.entry(gg, x).id == Some(block) ==>
            gg == group as int && x == digest,
        post.by_id.wf(),
        post.by_id.map_view() == match old_id {
            Some(pid) => if pid != block {
                pre.by_id.map_view().remove(pid).insert(block, (group, digest))
            } else {
                pre.by_id.map_view().insert(block, (group, digest))
            },
            None => pre.by_id.map_view().insert(block, (group, digest)),
        },
    ensures
        post.id_index_inv(),
{
    reveal(Contexts::id_index_inv);
    let g = group as int;
    assert forall|id: usize| #[trigger] post.by_id.map_view().contains_key(id) implies {
        let pair = post.by_id.map_view()[id];
        let gg = pair.0 as int;
        let d = pair.1;
        &&& 0 <= gg < post.shared@.len()
        &&& post.has(gg, d)
        &&& post.entry(gg, d).id == Some(id)
    } by {
        if id == block {
            assert(post.by_id.map_view()[id] == (group, digest));
            assert(post.has(g, digest) && post.entry(g, digest).id == Some(block));
        } else {
            assert(old_id != Some(id));
            assert(pre.by_id.map_view().contains_key(id));
            let pair = pre.by_id.map_view()[id];
            let gg = pair.0 as int;
            let d = pair.1;
            assert(pre.has(gg, d) && pre.entry(gg, d).id == Some(id));
            assert(!(gg == g && d == digest)) by {
                if gg == g && d == digest {
                    assert(old_id == Some(id));
                }
            };
            assert(post.has(gg, d) && post.entry(gg, d).id == Some(id));
        }
    };
    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) && post.entry(gg, d).id.is_some() implies {
        let id = post.entry(gg, d).id.unwrap();
        &&& post.by_id.map_view().contains_key(id)
        &&& post.by_id.map_view()[id] == (gg as usize, d)
    } by {
        if gg == g && d == digest {
            assert(post.entry(gg, d).id == Some(block));
            assert(post.by_id.map_view()[block] == (group, digest));
        } else {
            assert(pre.has(gg, d) && pre.entry(gg, d) == post.entry(gg, d));
            let id = pre.entry(gg, d).id.unwrap();
            assert(pre.by_id.map_view().contains_key(id));
            assert(pre.by_id.map_view()[id] == (gg as usize, d));
            assert(id != block) by {
                if id == block {
                    assert(pre.entry(gg, d).id == Some(block));
                }
            };
            assert(old_id != Some(id)) by {
                if old_id == Some(id) {
                    assert(pre.has(g, digest) && pre.entry(g, digest).id == Some(id));
                }
            };
        }
    };
}

/// `Learned` updates `tail_count[group]` iff a fresh `KeyForm::Tail` entry was inserted.
proof fn lemma_learned_tail_count(
    pre: Contexts,
    post: Contexts,
    group: int,
    digest: Key,
    entry: Shared,
    existed: bool,
)
    requires
        pre.tail_count_inv(),
        0 <= group < pre.shared@.len(),
        post.shared@.len() == pre.shared@.len(),
        post.tail_count@.len() == pre.shared@.len(),
        forall|gg: int| 0 <= gg < pre.shared@.len() && gg != group ==>
            #[trigger] post.shared@[gg] == pre.shared@[gg] && post.tail_count@[gg] == pre.tail_count@[gg],
        existed ==> {
            &&& pre.shared@[group].map_view().contains_key(digest)
            &&& pre.shared@[group].map_view()[digest].form == entry.form
            &&& post.shared@[group].map_view() == pre.shared@[group].map_view().insert(digest, entry)
            &&& post.tail_count@[group] == pre.tail_count@[group]
        },
        !existed ==> {
            &&& !pre.shared@[group].map_view().contains_key(digest)
            &&& post.shared@[group].map_view() == pre.shared@[group].map_view().insert(digest, entry)
            &&& post.tail_count@[group] as int
                == pre.tail_count@[group] as int + if entry.form == KeyForm::Tail { 1int } else { 0int }
        },
    ensures
        post.tail_count_inv(),
{
    reveal(Contexts::tail_count_inv);
    assert forall|gg: int| 0 <= gg < post.shared@.len() implies
        #[trigger] post.tail_count@[gg] as nat == Contexts::group_tails_of(post.shared@[gg].map_view()).len()
    by {
        if gg != group {
            assert(post.shared@[gg] == pre.shared@[gg]);
            assert(post.tail_count@[gg] == pre.tail_count@[gg]);
        } else if existed {
            assert forall|d: Key|
                (#[trigger] pre.shared@[group].map_view().contains_key(d) && pre.shared@[group].map_view()[d].form == KeyForm::Tail)
                    <==> (post.shared@[group].map_view().contains_key(d) && post.shared@[group].map_view()[d].form == KeyForm::Tail)
            by {};
            lemma_group_tails_same(pre.shared@[group].map_view(), post.shared@[group].map_view());
        } else {
            lemma_group_tails_insert(
                pre.shared@[group].map_view(),
                post.shared@[group].map_view(),
                digest,
                entry,
            );
        }
    };
}

/// Skipping a prefix of non-`Free` slots does not change `spec_first_free`.
proof fn lemma_first_free_skip(reqs: Seq<Request>, i: int, start: int)
    requires
        0 <= i <= start <= reqs.len(),
        forall|j: int| i <= j < start ==> (#[trigger] reqs[j]).state != RequestState::Free,
    ensures
        spec_first_free(reqs, i) == spec_first_free(reqs, start),
    decreases start - i,
{
    if i < start {
        lemma_first_free_skip(reqs, i + 1, start);
    }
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
        published: 0,
        group: 0,
        chain: Vec::new(),
        digests: None,
        tab: Vec::new(),
        snap_slot: Vec::new(),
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


/// Active-cell bounds of a running request's table: every non-empty cell of an overwritten
/// context lies at `snap_slot[c]`, and every non-empty cell of an appended context lies within
/// its sliding window and reservation.
pub(crate) open spec fn spec_active_bounds(
    decls: Seq<ContextDecl>,
    tab: Seq<Vec<Cell>>,
    snap_slot: Seq<Option<usize>>,
    n: int,
    upper: int,
    has_steps: bool,
    b: int,
    indices: int,
) -> bool {
    &&& snap_slot.len() == decls.len()
    &&& tab.len() == decls.len()
    &&& forall|c: int, k: int|
        0 <= c < decls.len() && 0 <= k < indices && (#[trigger] tab[c]@[k]) != Cell::Empty ==> {
            let d = decls[c];
            if d.kind == Kind::Overwrite {
                snap_slot[c] == Some(k as usize)
            } else {
                let uc = upper + if has_steps { d.ahead as int } else { 0 };
                &&& k * b < uc
                &&& (d.window == 0 || (k + 1) * b + (d.window as int) > n)
            }
        }
}

/// Every well-formed running request satisfies [`spec_active_bounds`].
pub(super) proof fn lemma_wf_active_bounds(s: Contexts, r: int)
    requires
        s.state_wf(),
        s.snap_slot_inv(),
        0 <= r < s.reqs@.len(),
        s.reqs@[r].state == RequestState::Running,
    ensures
        spec_upper(s.reqs@[r]) <= s.max_len as int,
        spec_active_bounds(
            s.decls@,
            s.reqs@[r].tab@,
            s.reqs@[r].snap_slot@,
            s.reqs@[r].n as int,
            spec_upper(s.reqs@[r]),
            s.reqs@[r].steps@.len() > 0,
            s.block_size as int,
            s.num_indices as int,
        ),
{
    reveal(Contexts::snap_slot_inv);
    let req = s.reqs@[r];
    let b = s.block_size as int;
    assert(s.reqs@[r] == req);
    assert(s.req_inv());
    assert(spec_upper(req) <= s.max_len as int);
    assert forall|c: int, k: int|
        0 <= c < s.decls@.len() && 0 <= k < s.num_indices as int && (#[trigger] req.tab@[c]@[k]) != Cell::Empty
    implies {
        let d = s.decls@[c];
        if d.kind == Kind::Overwrite {
            req.snap_slot@[c] == Some(k as usize)
        } else {
            let uc = spec_upper(req) + if req.steps@.len() > 0 { d.ahead as int } else { 0 };
            &&& k * b < uc
            &&& (d.window == 0 || (k + 1) * b + (d.window as int) > req.n as int)
        }
    } by {
        let d = s.decls@[c];
        if d.kind == Kind::Overwrite {
            assert(req.snap_slot@[c] == Some(k as usize));
        } else {
            match req.tab@[c]@[k] {
                Cell::Empty => {},
                Cell::Own => {
                    assert(k * b < spec_upper_c(req, d.ahead as nat));
                    assert(spec_filled_cell(s, req, c, k));
                },
                Cell::Shared(_) => {
                    assert((k + 1) * b <= req.n as int);
                    assert(k * b < (k + 1) * b) by (nonlinear_arith)
                        requires b >= 1;
                    assert(req.n as int <= spec_upper(req));
                    assert(d.window == 0 || (k + 1) * b + (d.window as int) > req.n as int);
                },
            }
        }
    };
}

/// Empties every cell of `tab` in place over only the active cells of each context (`snap_slot[c]`
/// in O(1) for `Kind::Overwrite`, and the active window/reservation range `[lo .. hi)` for
/// `Kind::Append`), releasing each `Cell::Shared` reference from `held` / `unheld_named`, clearing
/// `snap_slot`, and returning every `(row, index)` cell that was not empty.
/// Bounds of the active cells cleared by [`clear_cells`].
#[derive(Clone, Copy)]
struct ClearBounds {
    n: usize,
    upper: usize,
    has_steps: bool,
    b: usize,
    indices: usize,
}

fn clear_cells(
    decls: &Vec<ContextDecl>,
    tab: &mut Vec<Vec<Cell>>,
    snap_slot: &mut Vec<Option<usize>>,
    bounds: ClearBounds,
    group: &mut GroupHeld,
    shared: &DenseMap<Key, Shared>,
    Ghost(slot): Ghost<(int, int)>,
) -> (released: Vec<(usize, usize)>)
    requires
        bounds.b >= 1,
        old(tab)@.len() == decls@.len(),
        old(snap_slot)@.len() == decls@.len(),
        forall|c: int| 0 <= c < decls@.len() ==> (#[trigger] old(tab)@[c])@.len() == bounds.indices,
        forall|c: int| 0 <= c < decls@.len() && (#[trigger] decls@[c]).kind == Kind::Append ==>
            (bounds.upper as int) + (if bounds.has_steps { decls@[c].ahead as int } else { 0 }) + (bounds.b as int) <= usize::MAX as int,
        spec_active_bounds(decls@, old(tab)@, old(snap_slot)@, bounds.n as int, bounds.upper as int, bounds.has_steps, bounds.b as int, bounds.indices as int),
        Contexts::group_held_ok(old(group).held, old(group).holders@, slot.1, old(tab)@.len() as int, bounds.indices as int),
        Contexts::group_unheld_ok(old(group).unheld, shared.map_view(), old(group).held.map_view()),
        shared.wf(),
        forall|c: int, k: int| 0 <= c < old(tab)@.len() && 0 <= k < bounds.indices ==>
            match #[trigger] old(tab)@[c]@[k] {
                Cell::Shared(d) => has_holder(old(group).holders@, d, (slot.0, c, k)),
                _ => true,
            },
        forall|d: Key, cell: (int, int, int)|
            #[trigger] has_holder(old(group).holders@, d, cell) && cell.0 == slot.0 ==>
            0 <= cell.1 < old(tab)@.len() && 0 <= cell.2 < bounds.indices && old(tab)@[cell.1]@[cell.2] == Cell::Shared(d),
    ensures
        final(tab)@.len() == old(tab)@.len(),
        final(snap_slot)@.len() == old(snap_slot)@.len(),
        forall|c: int| 0 <= c < final(tab)@.len() ==> (#[trigger] final(tab)@[c])@.len() == bounds.indices,
        forall|c: int, k: int| 0 <= c < final(tab)@.len() && 0 <= k < bounds.indices ==>
            (#[trigger] final(tab)@[c]@[k]) == Cell::Empty,
        forall|c: int| 0 <= c < final(snap_slot)@.len() ==> (#[trigger] final(snap_slot)@[c]).is_none(),
        Contexts::group_held_ok(final(group).held, final(group).holders@, slot.1, old(tab)@.len() as int, bounds.indices as int),
        Contexts::group_unheld_ok(final(group).unheld, shared.map_view(), final(group).held.map_view()),
        forall|d: Key, cell: (int, int, int)| #[trigger] has_holder(final(group).holders@, d, cell) ==>
            cell.0 != slot.0 && has_holder(old(group).holders@, d, cell),
        forall|d: Key, cell: (int, int, int)| cell.0 != slot.0 && #[trigger] has_holder(old(group).holders@, d, cell) ==>
            has_holder(final(group).holders@, d, cell),
{
    let n = bounds.n;
    let upper = bounds.upper;
    let has_steps = bounds.has_steps;
    let b = bounds.b;
    let indices = bounds.indices;
    let ghost req_idx = slot.0;
    let ghost reqs_len = slot.1;
    let ghost orig_h = group.holders@;
    let rows = tab.len();
    let mut released: Vec<(usize, usize)> = Vec::new();
    let mut c: usize = 0;
    while c < rows
        invariant
            c <= rows,
            b >= 1,
            rows == old(tab)@.len(),
            rows == decls@.len(),
            tab@.len() == rows,
            snap_slot@.len() == rows,
            shared.wf(),
            forall|cc: int| 0 <= cc < rows && (#[trigger] decls@[cc]).kind == Kind::Append ==>
                (upper as int) + (if has_steps { decls@[cc].ahead as int } else { 0 }) + (b as int) <= usize::MAX as int,
            spec_active_bounds(decls@, old(tab)@, old(snap_slot)@, n as int, upper as int, has_steps, b as int, indices as int),
            Contexts::group_held_ok(group.held, group.holders@, reqs_len, rows as int, indices as int),
            Contexts::group_unheld_ok(group.unheld, shared.map_view(), group.held.map_view()),
            forall|cc: int| 0 <= cc < rows ==> (#[trigger] tab@[cc])@.len() == indices,
            forall|cc: int, k: int| 0 <= cc < c && 0 <= k < indices ==> (#[trigger] tab@[cc]@[k]) == Cell::Empty,
            forall|cc: int, k: int| c <= cc < rows && 0 <= k < indices ==> (#[trigger] tab@[cc]@[k]) == old(tab)@[cc]@[k],
            forall|cc: int| 0 <= cc < c ==> (#[trigger] snap_slot@[cc]).is_none(),
            forall|cc: int| c <= cc < rows ==> (#[trigger] snap_slot@[cc]) == old(snap_slot)@[cc],
            forall|d: Key, cell: (int, int, int)| cell.0 != req_idx && #[trigger] has_holder(group.holders@, d, cell) ==>
                has_holder(orig_h, d, cell),
            forall|d: Key, cell: (int, int, int)| cell.0 != req_idx && #[trigger] has_holder(orig_h, d, cell) ==>
                has_holder(group.holders@, d, cell),
            forall|d: Key, cell: (int, int, int)|
                #[trigger] has_holder(group.holders@, d, cell) && cell.0 == req_idx ==>
                c as int <= cell.1 < rows && 0 <= cell.2 < indices && tab@[cell.1]@[cell.2] == Cell::Shared(d),
            forall|cc: int, k: int| c <= cc < rows && 0 <= k < indices ==>
                match #[trigger] tab@[cc]@[k] {
                    Cell::Shared(d) => has_holder(group.holders@, d, (req_idx, cc, k)),
                    _ => true,
                },
        decreases rows - c,
    {
        // Take the row out of the table so its cells change in place.
        let mut row: Vec<Cell> = Vec::new();
        tab.set_and_swap(c, &mut row);
        let ghost orig_row = row@;
        if matches!(decls[c].kind, Kind::Overwrite) {
            if let Some(k) = snap_slot[c] {
                if k < indices {
                    let cell = row[k];
                    if !matches!(cell, Cell::Empty) {
                        if let Cell::Shared(d) = cell {
                            dec_held_cell(
                                group,
                                shared,
                                d,
                                Ghost((req_idx, c as int, k as int)),
                                Ghost((reqs_len, rows as int, indices as int)),
                            );
                        }
                        released.push((c, k));
                        row.set(k, Cell::Empty);
                    }
                }
            }
            proof {
                assert forall|j: int| 0 <= j < indices implies #[trigger] row@[j] == Cell::Empty by {
                    if orig_row[j] != Cell::Empty {
                        assert(old(tab)@[c as int]@[j] == orig_row[j]);
                        assert(old(snap_slot)@[c as int] == Some(j as usize));
                        assert(snap_slot@[c as int] == Some(j as usize));
                    }
                };
            }
        } else {
            let w = decls[c].window;
            let lo_raw = if w == 0 || n < w { 0 } else { (n - w) / b };
            let lo = if lo_raw < indices { lo_raw } else { indices };
            let uc = upper + if has_steps { decls[c].ahead } else { 0 };
            let hi_raw = if uc == 0 { 0 } else { (uc + b - 1) / b };
            let hi = if hi_raw < indices { hi_raw } else { indices };
            proof {
                let bi = b as int;
                assert forall|j: int| 0 <= j < lo as int implies #[trigger] orig_row[j] == Cell::Empty by {
                    if orig_row[j] != Cell::Empty {
                        assert(old(tab)@[c as int]@[j] == orig_row[j]);
                        assert(w > 0 && n >= w);
                        lemma_fundamental_div_mod((n - w) as int, bi);
                        lemma_mod_pos_bound((n - w) as int, bi);
                        assert((j + 1) * bi <= (n - w) as int) by (nonlinear_arith)
                            requires
                                bi >= 1,
                                0 <= j < ((n - w) as int) / bi,
                                ((n - w) as int) == bi * (((n - w) as int) / bi) + ((n - w) as int) % bi,
                                ((n - w) as int) % bi >= 0;
                    }
                };
                assert forall|j: int| hi as int <= j < indices as int implies #[trigger] orig_row[j] == Cell::Empty by {
                    if orig_row[j] != Cell::Empty {
                        assert(old(tab)@[c as int]@[j] == orig_row[j]);
                        assert(j * bi < uc as int);
                        if uc > 0 {
                            lemma_fundamental_div_mod((uc as int) + bi - 1, bi);
                            lemma_mod_pos_bound((uc as int) + bi - 1, bi);
                            assert(j * bi >= uc as int) by (nonlinear_arith)
                                requires
                                    bi >= 1,
                                    j >= ((uc as int) + bi - 1) / bi,
                                    (uc as int) + bi - 1 == bi * (((uc as int) + bi - 1) / bi) + ((uc as int) + bi - 1) % bi,
                                    0 <= ((uc as int) + bi - 1) % bi < bi;
                        }
                    }
                };
            }
            let mut k: usize = lo;
            while k < hi
                invariant
                    lo <= k,
                    k <= hi || k == lo,
                    lo <= indices,
                    hi <= indices,
                    (c as int) < rows,
                    rows == old(tab)@.len(),
                    tab@.len() == rows,
                    row@.len() == indices,
                    orig_row.len() == indices,
                    shared.wf(),
                    Contexts::group_held_ok(group.held, group.holders@, reqs_len, rows as int, indices as int),
                    Contexts::group_unheld_ok(group.unheld, shared.map_view(), group.held.map_view()),
                    forall|j: int| 0 <= j < lo as int ==> orig_row[j] == Cell::Empty,
                    forall|j: int| hi as int <= j < indices as int ==> orig_row[j] == Cell::Empty,
                    forall|j: int| 0 <= j < k ==> row@[j] == Cell::Empty,
                    forall|j: int| k <= j < indices ==> row@[j] == orig_row[j],
                    forall|cc: int| 0 <= cc < rows && cc != c as int ==> (#[trigger] tab@[cc])@.len() == indices,
                    forall|cc: int, j: int| 0 <= cc < c && 0 <= j < indices ==> (#[trigger] tab@[cc]@[j]) == Cell::Empty,
                    forall|cc: int, j: int| c < cc < rows && 0 <= j < indices ==> (#[trigger] tab@[cc]@[j]) == old(tab)@[cc]@[j],
                    forall|d: Key, cell: (int, int, int)| cell.0 != req_idx && #[trigger] has_holder(group.holders@, d, cell) ==>
                        has_holder(orig_h, d, cell),
                    forall|d: Key, cell: (int, int, int)| cell.0 != req_idx && #[trigger] has_holder(orig_h, d, cell) ==>
                        has_holder(group.holders@, d, cell),
                    forall|d: Key, cell: (int, int, int)|
                        #[trigger] has_holder(group.holders@, d, cell) && cell.0 == req_idx ==>
                        (c as int <= cell.1 < rows && 0 <= cell.2 < indices
                            && (cell.1 == c as int ==> k as int <= cell.2 && row@[cell.2] == Cell::Shared(d))
                            && (cell.1 > c as int ==> tab@[cell.1]@[cell.2] == Cell::Shared(d))),
                    forall|j: int| k <= j < indices ==>
                        match #[trigger] row@[j] {
                            Cell::Shared(d) => has_holder(group.holders@, d, (req_idx, c as int, j)),
                            _ => true,
                        },
                    forall|cc: int, j: int| c < cc < rows && 0 <= j < indices ==>
                        match #[trigger] tab@[cc]@[j] {
                            Cell::Shared(d) => has_holder(group.holders@, d, (req_idx, cc, j)),
                            _ => true,
                        },
                decreases hi - k,
            {
                let cell = row[k];
                if !matches!(cell, Cell::Empty) {
                    if let Cell::Shared(d) = cell {
                        dec_held_cell(
                            group,
                            shared,
                            d,
                            Ghost((req_idx, c as int, k as int)),
                            Ghost((reqs_len, rows as int, indices as int)),
                        );
                    }
                    released.push((c, k));
                    row.set(k, Cell::Empty);
                }
                k = k + 1;
            }
            proof {
                assert forall|j: int| 0 <= j < indices implies #[trigger] row@[j] == Cell::Empty by {
                    if j >= k as int {
                        assert(j >= hi as int);
                        assert(row@[j] == orig_row[j]);
                    }
                };
            }
        }
        snap_slot.set(c, None);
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
        forall|j: int| i <= j < spec_first_free(reqs, i) ==> (#[trigger] reqs[j]).state != RequestState::Free,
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
        post.computation == pre.computation,
        post.ever@ == pre.ever@,
        post.pubs@ == pre.pubs@,
        post.skipped@ == pre.skipped@,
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

/// `Replace` preserves the invariant, C7 and C11: no request runs after it. The new
/// declarations' `decl_ok` is a precondition: `spec_replace` states it under a trigger on
/// `match decls` (an `if` term), which the solver cannot instantiate.
proof fn lemma_replace_preserves(pre: Contexts, post: Contexts, computation: Key, decls: Option<Seq<ContextDecl>>)
    requires
        pre.state_wf(),
        spec_replace(pre, post, computation, decls),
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
        computation: Key,
    ) -> (res: Option<Contexts>)
        ensures
            match res {
                Some(s) => spec_init(s, computation) && s.wf() && s.spec_decls() == decls@,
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
        let mut held: Vec<DenseMap<Key, u128>> = Vec::new();
        let mut unheld_named: Vec<DenseMap<(Key, usize), usize>> = Vec::new();
        let mut tail_count: Vec<usize> = Vec::with_capacity(groups);
        let mut g: usize = 0;
        while g < groups
            invariant
                g <= groups,
                shared@.len() == g,
                held@.len() == g,
                unheld_named@.len() == g,
                tail_count@.len() == g,
                forall|gg: int| 0 <= gg < g ==> (#[trigger] shared@[gg]).wf()
                    && shared@[gg].map_view() == Map::<Key, Shared>::empty(),
                forall|gg: int| 0 <= gg < g ==> (#[trigger] held@[gg]).wf()
                    && held@[gg].map_view() == Map::<Key, u128>::empty(),
                forall|gg: int| 0 <= gg < g ==> (#[trigger] unheld_named@[gg]).wf()
                    && unheld_named@[gg].map_view() == Map::<(Key, usize), usize>::empty(),
                forall|gg: int| 0 <= gg < g ==> (#[trigger] tail_count@[gg]) == 0,
            decreases groups - g,
        {
            shared.push(DenseMap::new());
            held.push(DenseMap::new());
            unheld_named.push(DenseMap::new());
            tail_count.push(0);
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
            by_id: DenseMap::new(),
            held,
            unheld_named,
            tail_count,
            holders: Ghost(Seq::new(groups as nat, |_gg: int| Map::<Key, Set<(int, int, int)>>::empty())),
            tier: DenseMap::new(),
            reqs: Vec::new(),
            free_hint: 0,
            computation,
            publishing: true,
            ever: Ghost(Set::empty()),
            pubs: Ghost(Set::empty()),
            skipped: Ghost(Set::empty()),
            outputs: FifoQueue::new(),
        };
        proof {
            reveal(Contexts::step_inv);
            reveal(Contexts::content_inv);
            reveal(Contexts::retained_inv);
            reveal(Contexts::snap_inv);
            reveal(Contexts::id_index_inv);
            reveal(Contexts::held_inv);
            reveal(Contexts::snap_slot_inv);
            reveal(Contexts::digests_inv);
            reveal(Contexts::tail_count_inv);
            reveal(Contexts::free_hint_inv);
            reveal(tier_inv);
            reveal(tier_wf);
            assert forall|gg: int| 0 <= gg < res.shared@.len() implies
                #[trigger] res.tail_count@[gg] as nat == Contexts::group_tails_of(res.shared@[gg].map_view()).len()
            by {
                assert(Contexts::group_tails_of(res.shared@[gg].map_view()) =~= Set::<Key>::empty());
            };
            assert forall|c: int| 0 <= c < res.decls@.len() implies res.decl_ok(#[trigger] res.decls@[c]) by {
                assert(res.decls@[c] == decls@[c]);
            };
            assert(res.config_wf());
            assert(res.shared_inv());
            assert(res.id_index_inv());
            assert(0 * (res.decls@.len() as int) * (res.num_indices as int) == 0) by (nonlinear_arith);
            assert(Contexts::cells_fit(res.reqs@.len() as int, res.decls@.len() as int));
            assert forall|gg: int| 0 <= gg < res.shared@.len() implies {
                &&& Contexts::group_held_ok(
                    #[trigger] res.held@[gg],
                    res.holders@[gg],
                    res.reqs@.len() as int,
                    res.decls@.len() as int,
                    res.num_indices as int,
                )
                &&& res.group_holders_match(gg, res.holders@[gg])
                &&& Contexts::group_unheld_ok(
                    res.unheld_named@[gg],
                    res.shared@[gg].map_view(),
                    res.held@[gg].map_view(),
                )
            } by {
                reveal(Contexts::group_held_ok);
                lemma_group_unheld_empty(
                    res.unheld_named@[gg],
                    res.shared@[gg].map_view(),
                    res.held@[gg].map_view(),
                );
            };
            assert(res.held_inv());
            assert(res.wf());
        }
        Some(res)
    }

    /// `Input::SetPublishing`: toggles whether commits and `KeepTail` publish filled blocks into
    /// the shared catalogue. Always enabled and changes nothing else.
    pub(crate) fn set_publishing(&mut self, publishing: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_set_publishing(*old(self), *final(self), publishing),
    {
        self.publishing = publishing;
        proof {
            reveal(spec_set_publishing);
            assert(self.config_wf());
            lemma_shared_inv_frame(*old(self), *self);
            assert(self.req_inv()) by {
                assert forall|r: int, c: int, k: int|
                    0 <= r < self.reqs@.len() && self.reqs@[r].state == RequestState::Running
                    && 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
                    && (#[trigger] self.reqs@[r].tab@[c]@[k]) == Cell::Own
                    implies spec_filled_cell(*self, self.reqs@[r], c, k)
                by {
                    assert(old(self).reqs@[r].tab@[c]@[k] == Cell::Own);
                    assert(spec_filled_cell(*old(self), old(self).reqs@[r], c, k));
                };
            };
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
            };
            assert(self.snap_inv()) by {
                reveal(Contexts::snap_inv);
            };
            lemma_id_index_frame(*old(self), *self);
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
    }

    proof fn lemma_set_fenced_spec(pre: Contexts, post: Contexts, group: usize, key: Key, fenced: bool)
        requires
            pre.wf(),
            (group as int) < pre.shared@.len(),
            pre.has(group as int, key),
            spec_same_config(pre, post),
            post.computation == pre.computation,
            post.ever@ == pre.ever@,
            post.pubs@ == pre.pubs@,
            post.skipped@ == pre.skipped@,
            post.reqs@ == pre.reqs@,
            post.shared@.len() == pre.shared@.len(),
            forall|gg: int| 0 <= gg < pre.shared@.len() && gg != group as int ==> post.shared@[gg] == pre.shared@[gg],
            post.shared@[group as int].wf(),
            post.shared@[group as int].map_view() == pre.shared@[group as int].map_view().insert(
                key,
                Shared { fenced, ..pre.entry(group as int, key) },
            ),
        ensures
            spec_set_fenced(pre, post, group, key, fenced),
    {
        reveal(spec_set_fenced);
        let g = group as int;
        assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g implies #[trigger] spec_group_same(pre, post, gg) by {};
        assert forall|x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x) by {
            if x == key {
                assert(pre.has(g, key));
                assert(post.has(g, key));
            }
        };
    }

    proof fn lemma_set_fenced_same_meta(
        pre: Contexts,
        post: Contexts,
        group: usize,
        key: Key,
        fenced: bool,
    )
        requires
            spec_set_fenced(pre, post, group, key, fenced),
        ensures
            forall|gg: int, d: Key| #[trigger] post.has(gg, d) <==> pre.has(gg, d),
            forall|gg: int, d: Key| #[trigger] pre.has(gg, d) ==> {
                let pe = pre.entry(gg, d);
                let qe = post.entry(gg, d);
                &&& qe.computation == pe.computation
                &&& qe.ctx == pe.ctx
                &&& qe.form == pe.form
                &&& qe.id == pe.id
                &&& qe.tokens == pe.tokens
                &&& qe.val == pe.val
            },
    {
        reveal(spec_set_fenced);
        let g = group as int;
        assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) <==> pre.has(gg, d) by {
            if 0 <= gg < pre.shared@.len() && gg != g {
                assert(spec_group_same(pre, post, gg));
            }
        };
        assert forall|gg: int, d: Key| #[trigger] pre.has(gg, d) implies {
            let pe = pre.entry(gg, d);
            let qe = post.entry(gg, d);
            &&& qe.computation == pe.computation
            &&& qe.ctx == pe.ctx
            &&& qe.form == pe.form
            &&& qe.id == pe.id
            &&& qe.tokens == pe.tokens
            &&& qe.val == pe.val
        } by {
            if gg != g {
                assert(spec_group_same(pre, post, gg));
            }
        };
    }

    proof fn lemma_set_fenced_state_wf(pre: Contexts, post: Contexts, group: usize, key: Key, fenced: bool)
        requires
            pre.wf(),
            spec_set_fenced(pre, post, group, key, fenced),
        ensures
            post.config_wf(),
            post.shared_inv(),
            post.req_inv(),
            post.step_inv(),
            post.content_inv(),
            post.retained_inv(),
            post.snap_inv(),
    {
        Self::lemma_set_fenced_same_meta(pre, post, group, key, fenced);
        reveal(spec_set_fenced);
        assert(post.config_wf());
        assert(post.shared_inv()) by {
            assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies {
                let e = post.entry(gg, d);
                &&& e.val@.len() == post.block_size as int
                &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
                &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
            } by {
                assert(pre.has(gg, d));
                assert(post.entry(gg, d).spec_key() == pre.entry(gg, d).spec_key());
            };
            assert forall|g1: int, d1: Key, g2: int, d2: Key|
                #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
                && post.entry(g1, d1).id.is_some()
                && post.entry(g1, d1).id == post.entry(g2, d2).id
                implies g1 == g2 && d1 == d2
            by {
                assert(pre.has(g1, d1) && pre.has(g2, d2));
            };
        };
        assert(post.req_inv()) by {
            assert forall|r: int, c: int, k: int|
                0 <= r < post.reqs@.len() && post.reqs@[r].state == RequestState::Running
                && 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                implies match #[trigger] post.reqs@[r].tab@[c]@[k] {
                    Cell::Shared(d) => post.has(post.reqs@[r].group as int, d),
                    _ => true,
                }
            by {
                if let Cell::Shared(d) = pre.reqs@[r].tab@[c]@[k] {
                    assert(pre.has(pre.reqs@[r].group as int, d));
                }
            };
        };
        assert(post.step_inv()) by {
            reveal(Contexts::step_inv);
        };
        assert(post.content_inv()) by {
            reveal(Contexts::content_inv);
            assert forall|r: int, c: int, k: int|
                0 <= r < post.reqs@.len() && post.reqs@[r].state == RequestState::Running
                && 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                implies match #[trigger] post.reqs@[r].tab@[c]@[k] {
                    Cell::Shared(d) => {
                        let gg = post.reqs@[r].group as int;
                        post.has(gg, d) && post.entry(gg, d).val@ == pre.entry(gg, d).val@
                    },
                    _ => true,
                }
            by {
                if let Cell::Shared(d) = pre.reqs@[r].tab@[c]@[k] {
                    let gg = pre.reqs@[r].group as int;
                    assert(pre.has(gg, d));
                }
            };
        };
        assert(post.retained_inv()) by {
            reveal(Contexts::retained_inv);
        };
        assert(post.snap_inv()) by {
            reveal(Contexts::snap_inv);
        };
    }

    #[verifier::rlimit(25)]
    proof fn lemma_set_fenced_aux_inv(pre: Contexts, post: Contexts, group: usize, key: Key, fenced: bool)
        requires
            pre.wf(),
            spec_set_fenced(pre, post, group, key, fenced),
            post.by_id == pre.by_id,
            post.held == pre.held,
            post.holders == pre.holders,
            post.unheld_named == pre.unheld_named,
            post.tail_count == pre.tail_count,
            post.free_hint == pre.free_hint,
        ensures
            post.id_index_inv(),
            post.held_inv(),
            post.snap_slot_inv(),
            post.digests_inv(),
            post.tail_count_inv(),
            post.free_hint_inv(),
    {
        Self::lemma_set_fenced_same_meta(pre, post, group, key, fenced);
        reveal(spec_set_fenced);
        assert(post.id_index_inv()) by {
            reveal(Contexts::id_index_inv);
            assert forall|gg: int, d: Key|
                0 <= gg < post.shared@.len() && #[trigger] post.shared@[gg].map_view().contains_key(d)
                implies {
                    &&& pre.shared@[gg].map_view().contains_key(d)
                    &&& post.shared@[gg].map_view()[d].id == pre.shared@[gg].map_view()[d].id
                }
            by {
                assert(post.has(gg, d));
                assert(pre.has(gg, d));
            };
            assert forall|b: usize| #[trigger] post.by_id.map_view().contains_key(b) implies {
                let (gg, d) = post.by_id.map_view()[b];
                &&& gg < post.shared@.len()
                &&& post.shared@[gg as int].map_view().contains_key(d)
                &&& post.shared@[gg as int].map_view()[d].id == Some(b)
            } by {
                let (gg, d) = pre.by_id.map_view()[b];
                assert(pre.has(gg as int, d));
                assert(post.has(gg as int, d));
            };
        };
        assert(post.held_inv()) by {
            reveal(Contexts::held_inv);
            assert(post.held@ == pre.held@);
            assert(post.holders@ == pre.holders@);
            assert(post.unheld_named@ == pre.unheld_named@);
            assert(post.reqs@ == pre.reqs@);
            assert(post.decls@ == pre.decls@);
            assert forall|gg: int| 0 <= gg < post.shared@.len() implies {
                &&& Contexts::group_held_ok(
                    #[trigger] post.held@[gg],
                    post.holders@[gg],
                    post.reqs@.len() as int,
                    post.decls@.len() as int,
                    post.num_indices as int,
                )
                &&& post.group_holders_match(gg, post.holders@[gg])
            } by {
                assert(Contexts::group_held_ok(
                    pre.held@[gg],
                    pre.holders@[gg],
                    pre.reqs@.len() as int,
                    pre.decls@.len() as int,
                    pre.num_indices as int,
                ));
                assert(pre.group_holders_match(gg, pre.holders@[gg]));
            };
            assert forall|gg: int| 0 <= gg < post.shared@.len() implies {
                &&& Contexts::group_unheld_ok(
                    #[trigger] post.unheld_named@[gg],
                    post.shared@[gg].map_view(),
                    post.held@[gg].map_view(),
                )
            } by {
                assert(Contexts::group_unheld_ok(
                    pre.unheld_named@[gg],
                    pre.shared@[gg].map_view(),
                    pre.held@[gg].map_view(),
                ));
                assert forall|k: (Key, usize)|
                    #[trigger] Contexts::unheld_of(post.shared@[gg].map_view(), post.held@[gg].map_view(), k)
                        =~= Contexts::unheld_of(pre.shared@[gg].map_view(), pre.held@[gg].map_view(), k)
                by {
                    assert forall|d: Key|
                        #[trigger] Contexts::unheld_of(post.shared@[gg].map_view(), post.held@[gg].map_view(), k).contains(d)
                        <==> Contexts::unheld_of(pre.shared@[gg].map_view(), pre.held@[gg].map_view(), k).contains(d)
                    by {
                        if post.shared@[gg].map_view().contains_key(d) {
                            assert(post.has(gg, d));
                            assert(pre.has(gg, d));
                        }
                        if pre.shared@[gg].map_view().contains_key(d) {
                            assert(pre.has(gg, d));
                            assert(post.has(gg, d));
                        }
                    };
                };
                lemma_group_unheld_unchanged(
                    post.unheld_named@[gg],
                    pre.shared@[gg].map_view(),
                    post.shared@[gg].map_view(),
                    pre.held@[gg].map_view(),
                    post.held@[gg].map_view(),
                );
            };
        };
        lemma_snap_slot_same_reqs(pre, post);
        lemma_digests_same_reqs(pre, post);
        assert(post.tail_count_inv()) by {
            reveal(Contexts::tail_count_inv);
            assert forall|gg: int| 0 <= gg < post.shared@.len() implies {
                #[trigger] post.tail_count@[gg] as nat
                    == Contexts::group_tails_of(post.shared@[gg].map_view()).len()
            } by {
                assert(pre.tail_count@[gg] == post.tail_count@[gg]);
                assert(Contexts::group_tails_of(post.shared@[gg].map_view())
                    =~= Contexts::group_tails_of(pre.shared@[gg].map_view())) by {
                    assert forall|d: Key|
                        #[trigger] Contexts::group_tails_of(post.shared@[gg].map_view()).contains(d)
                        <==> Contexts::group_tails_of(pre.shared@[gg].map_view()).contains(d)
                    by {
                        if post.shared@[gg].map_view().contains_key(d) {
                            assert(post.has(gg, d));
                            assert(pre.has(gg, d));
                        }
                        if pre.shared@[gg].map_view().contains_key(d) {
                            assert(pre.has(gg, d));
                            assert(post.has(gg, d));
                        }
                    };
                };
            };
        };
        lemma_free_hint_same_reqs(pre, post);
    }

    /// `Input::SetFenced`: marks (`fenced == true`) or unmarks (`fenced == false`) the shared
    /// block under `key` in `group` so new admissions/resumptions skip fenced blocks without
    /// affecting existing holders or any other block in the prefix cache.
    pub(crate) fn set_fenced(&mut self, group: usize, key: Key, fenced: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_set_fenced(*old(self), *final(self), group, key, fenced)
                || spec_stutter(*old(self), *final(self)),
    {
        if group >= self.shared.len() {
            self.emit(Output::Rejected { reason: "set_fenced: unknown group" });
            return;
        }
        let updated = match self.shared[group].get(&key) {
            Some(e) => {
                if e.fenced == fenced {
                    proof {
                        reveal(spec_set_fenced);
                    }
                    return;
                }
                Shared {
                    computation: e.computation,
                    ctx: e.ctx,
                    form: e.form,
                    id: e.id,
                    fenced,
                    tokens: e.tokens,
                    val: e.val,
                }
            },
            None => {
                proof {
                    reveal(spec_set_fenced);
                }
                return;
            },
        };
        let mut map = DenseMap::new();
        self.shared.set_and_swap(group, &mut map);
        let _ = map.insert(key, updated);
        self.shared.set_and_swap(group, &mut map);

        proof {
            Self::lemma_set_fenced_spec(*old(self), *self, group, key, fenced);
            Self::lemma_set_fenced_state_wf(*old(self), *self, group, key, fenced);
            Self::lemma_set_fenced_aux_inv(*old(self), *self, group, key, fenced);
        }
    }

    /// Releases every cell of request `r` (`Contexts.tla` `ReleaseAll({r})`): its tables become
    /// empty, its private values go, and it no longer holds any shared block. Returns every
    /// `(context, index)` cell it held. Updates `held` / `unheld_named` for `r`'s group.
    #[verifier::rlimit(30)]
    pub(super) fn release_cells(&mut self, r: usize) -> (released: Vec<(usize, usize)>)
        requires
            (r as int) < old(self).reqs@.len(),
            old(self).held_inv(),
            old(self).block_size >= 1,
            (old(self).max_len as int) + (old(self).max_ahead as int) + (old(self).block_size as int) <= usize::MAX as int,
            forall|c: int| 0 <= c < old(self).decls@.len() ==> old(self).decl_ok(#[trigger] old(self).decls@[c]),
            (old(self).reqs@[r as int].group as int) < old(self).shared@.len(),
            old(self).shared@[old(self).reqs@[r as int].group as int].wf(),
            old(self).reqs@[r as int].state == RequestState::Running,
            spec_upper(old(self).reqs@[r as int]) <= old(self).max_len as int,
            spec_active_bounds(
                old(self).decls@,
                old(self).reqs@[r as int].tab@,
                old(self).reqs@[r as int].snap_slot@,
                old(self).reqs@[r as int].n as int,
                spec_upper(old(self).reqs@[r as int]),
                old(self).reqs@[r as int].steps@.len() > 0,
                old(self).block_size as int,
                old(self).num_indices as int,
            ),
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
            final(self).by_id == old(self).by_id,
            final(self).tail_count@ == old(self).tail_count@,
            final(self).free_hint == old(self).free_hint,
            final(self).computation == old(self).computation,
            final(self).publishing == old(self).publishing,
            final(self).ever@ == old(self).ever@,
            final(self).pubs@ == old(self).pubs@,
            final(self).skipped@ == old(self).skipped@,
            final(self).outputs == old(self).outputs,
            final(self).held_inv(),
            final(self).reqs@.len() == old(self).reqs@.len(),
            forall|rr: int| 0 <= rr < old(self).reqs@.len() && rr != r as int ==>
                (#[trigger] final(self).reqs@[rr]) == old(self).reqs@[rr],
            ({
                let p = old(self).reqs@[r as int];
                let q = final(self).reqs@[r as int];
                &&& q.state == p.state
                &&& q.n == p.n
                &&& q.steps@ == p.steps@
                &&& q.digests == p.digests
                &&& spec_same_record(q, p)
                &&& spec_req_shape(q, old(self).decls@.len() as int, old(self).num_indices as int, old(self).block_size as nat)
                &&& spec_cells_released(q, old(self).block_size as nat)
            }),
    {
        let ghost pre = *self;
        let ghost b = self.block_size as nat;
        let ghost nc = self.decls@.len();
        let ghost ni = self.num_indices as nat;
        let indices = self.num_indices;
        let block_size = self.block_size;

        // Take the request out of its slot so its tables change in place.
        let mut req = vacant_request();
        self.reqs.set_and_swap(r, &mut req);
        let g = req.group;
        let upper = upper_through(&req, req.steps.len());
        let has_steps = req.steps.len() > 0;
        proof {
            assert(req.steps@.subrange(0, req.steps@.len() as int) =~= req.steps@);
            assert(upper as int == spec_upper(req));
            reveal(Contexts::held_inv);
            assert(pre.held_inv());
            assert(Contexts::group_held_ok(
                pre.held@[g as int],
                pre.holders@[g as int],
                pre.reqs@.len() as int,
                pre.decls@.len() as int,
                pre.num_indices as int,
            ));
            assert(pre.group_holders_match(g as int, pre.holders@[g as int]));
            assert(Contexts::group_unheld_ok(
                pre.unheld_named@[g as int],
                pre.shared@[g as int].map_view(),
                pre.held@[g as int].map_view(),
            ));
            assert(pre.reqs@[r as int] == req);
        }
        let mut group = GroupHeld {
            held: DenseMap::new(),
            unheld: DenseMap::new(),
            holders: Ghost(self.holders@[g as int]),
        };
        self.held.set_and_swap(g, &mut group.held);
        self.unheld_named.set_and_swap(g, &mut group.unheld);

        proof {
            assert forall|c: int, k: int| 0 <= c < req.tab@.len() && 0 <= k < indices implies
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(d) => has_holder(group.holders@, d, (r as int, c, k)),
                    _ => true,
                }
            by {
                assert(pre.reqs@[r as int].tab@[c]@[k] == req.tab@[c]@[k]);
            };
            assert forall|d: Key, cell: (int, int, int)|
                #[trigger] has_holder(group.holders@, d, cell) && cell.0 == r as int implies
                0 <= cell.1 < req.tab@.len() && 0 <= cell.2 < indices && req.tab@[cell.1]@[cell.2] == Cell::Shared(d)
            by {
                assert(pre.cell_holds_shared(g as int, d, cell.0, cell.1, cell.2));
            };
        }

        let ghost h_before = group.holders@;
        proof {
            assert(h_before == pre.holders@[g as int]);
        }
        let released = clear_cells(
            &self.decls,
            &mut req.tab,
            &mut req.snap_slot,
            ClearBounds { n: req.n, upper, has_steps, b: block_size, indices },
            &mut group,
            &self.shared[g],
            Ghost((r as int, pre.reqs@.len() as int)),
        );
        let ghost h_after = group.holders@;
        clear_live(&mut req.live);
        req.pval = Ghost(blank_cells(nc, ni, b));
        req.lval = Ghost(no_values(nc));

        let ghost g_held = group.held;
        let ghost g_unheld = group.unheld;
        self.held.set_and_swap(g, &mut group.held);
        self.unheld_named.set_and_swap(g, &mut group.unheld);
        self.holders = Ghost(self.holders@.update(g as int, group.holders@));
        self.reqs.set_and_swap(r, &mut req);
        proof {
            assert(self.held@[g as int] == g_held);
            assert(self.unheld_named@[g as int] == g_unheld);
            assert(self.holders@[g as int] == h_after);
        }

        proof {
            reveal(Contexts::held_inv);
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
                if gg == g as int {
                    assert forall|rr: int, c: int, k: int|
                        0 <= rr < self.reqs@.len()
                        && self.reqs@[rr].state == RequestState::Running
                        && self.reqs@[rr].group as int == gg
                        && 0 <= c < self.decls@.len()
                        && 0 <= k < self.num_indices as int implies
                        match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                            Cell::Shared(d) => self.holders@[gg].dom().contains(d) && self.holders@[gg][d].contains((rr, c, k)),
                            _ => true,
                        }
                    by {
                        if rr == r as int {
                            assert(self.reqs@[rr].tab@[c]@[k] == Cell::Empty);
                        } else {
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                            if let Cell::Shared(d) = self.reqs@[rr].tab@[c]@[k] {
                                let cell = (rr, c, k);
                                assert(cell.0 != r as int);
                                assert(has_holder(pre.holders@[g as int], d, cell));
                                assert(has_holder(h_before, d, cell));
                                assert(has_holder(h_after, d, cell));
                                assert(self.holders@[gg] == h_after);
                                assert(has_holder(self.holders@[gg], d, (rr, c, k)));
                            }
                        }
                    };
                    assert forall|d: Key, cell: (int, int, int)|
                        self.holders@[gg].dom().contains(d) && #[trigger] self.holders@[gg][d].contains(cell) implies
                        self.cell_holds_shared(gg, d, cell.0, cell.1, cell.2)
                    by {
                        assert(has_holder(self.holders@[gg], d, cell));
                        assert(cell.0 != r as int);
                        assert(has_holder(pre.holders@[gg], d, cell));
                        assert(pre.cell_holds_shared(gg, d, cell.0, cell.1, cell.2));
                        assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                    };
                } else {
                    assert(self.held@[gg] == pre.held@[gg]);
                    assert(self.holders@[gg] == pre.holders@[gg]);
                    assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                    assert forall|rr: int, c: int, k: int|
                        0 <= rr < self.reqs@.len()
                        && self.reqs@[rr].state == RequestState::Running
                        && self.reqs@[rr].group as int == gg
                        && 0 <= c < self.decls@.len()
                        && 0 <= k < self.num_indices as int implies
                        match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                            Cell::Shared(d) => self.holders@[gg].dom().contains(d) && self.holders@[gg][d].contains((rr, c, k)),
                            _ => true,
                        }
                    by {
                        assert(rr != r as int);
                        assert(self.reqs@[rr] == pre.reqs@[rr]);
                        assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                    };
                    assert forall|d: Key, cell: (int, int, int)|
                        self.holders@[gg].dom().contains(d) && #[trigger] self.holders@[gg][d].contains(cell) implies
                        self.cell_holds_shared(gg, d, cell.0, cell.1, cell.2)
                    by {
                        assert(pre.cell_holds_shared(gg, d, cell.0, cell.1, cell.2));
                        assert(cell.0 != r as int);
                        assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                    };
                }
            };
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                if gg == g as int {
                    assert(self.shared@[gg] == pre.shared@[gg]);
                    assert(self.unheld_named@[gg] == g_unheld);
                    assert(self.held@[gg] == g_held);
                } else {
                    assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                    assert(self.shared@[gg] == pre.shared@[gg]);
                    assert(self.held@[gg] == pre.held@[gg]);
                    assert(Contexts::group_unheld_ok(
                        pre.unheld_named@[gg],
                        pre.shared@[gg].map_view(),
                        pre.held@[gg].map_view(),
                    ));
                }
            };
            assert(self.held@.len() == self.shared@.len());
            assert(self.holders@.len() == self.shared@.len());
            assert(self.unheld_named@.len() == self.shared@.len());
            assert(Contexts::cells_fit(self.reqs@.len() as int, self.decls@.len() as int));
            assert(self.held_inv());
        }
        released
    }

    /// The lowest `Free` slot, or `reqs.len()` when none is free (`spec_first_free`), starting
    /// from `self.free_hint` (O(1) amortized under `free_hint_inv`).
    pub(crate) fn first_free(&self) -> (r: usize)
        requires
            self.free_hint_inv(),
        ensures
            r as int == spec_first_free(self.reqs@, 0),
            r <= self.reqs@.len(),
            r < self.reqs@.len() ==> self.reqs@[r as int].state == RequestState::Free,
    {
        proof {
            reveal(Contexts::free_hint_inv);
            lemma_first_free(self.reqs@, 0);
            lemma_first_free_skip(self.reqs@, 0, self.free_hint as int);
        }
        let len = self.reqs.len();
        let mut i: usize = self.free_hint;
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
    pub(crate) fn add_request(&mut self, new_req: NewRequest)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_add_request(
                *old(self),
                *final(self),
                new_req.home,
                new_req.prompt@,
                new_req.inputs@,
                new_req.salt@,
                new_req.skip_reading_prefix_cache,
                new_req.no_write,
            ) || spec_stutter(*old(self), *final(self)),
    {
        let home = new_req.home;
        let prompt = new_req.prompt;
        let inputs = new_req.inputs;
        let salt = new_req.salt;
        let skip_reading_prefix_cache = new_req.skip_reading_prefix_cache;
        let no_write = new_req.no_write;
        let given = new_req.chain;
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
        if r == self.reqs.len()
            && (r == usize::MAX || !cells_fit_exec(r + 1, self.decls.len()))
        {
            self.emit(Output::Rejected { reason: "add request: no slot" });
            return;
        }

        // The chain starts from the request's isolation key, so every key of its blocks covers it.
        // The chain computed beforehand serves when it is of this record and block size, and its
        // blocks' digests wait with the request for its admission; otherwise every block prefix
        // is hashed here.
        let computed = match given {
            Some(given) => given.take(salt.as_slice(), prompt.as_slice(), inputs.as_slice(), self.block_size),
            None => None,
        };
        let (chain, digests) = match computed {
            Some((chain, digests)) => (chain, Some(digests)),
            None => (chain_of(salt.as_slice(), prompt.as_slice(), inputs.as_slice(), self.block_size), None),
        };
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
            req.published = 0;
            req.chain = chain;
            req.digests = digests;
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
                published: 0,
                group: home,
                chain,
                digests,
                tab,
                snap_slot: Vec::new(),
                live,
                steps: Vec::new(),
                pval: Ghost(blank_cells(contexts as nat, indices as nat, self.block_size as nat)),
                lval: Ghost(no_values(contexts as nat)),
            };
            self.reqs.push(req);
        }
        self.free_hint = r + 1;

        proof {
            reveal(spec_add_request);
            lemma_first_free(old(self).reqs@, 0);
            if (r as int) < old(self).reqs@.len() {
                assert(old(self).reqs@[r as int] == old(self).reqs@[r as int]);
            }
            assert(spec_add_request(*old(self), *self, home, tokens, rows, salt@, skip_reading_prefix_cache, no_write));
            lemma_add_request_preserves(*old(self), *self, home, tokens, rows, salt@, skip_reading_prefix_cache, no_write);
            lemma_id_index_frame(*old(self), *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => old(self).cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                assert(rr != r as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            assert forall|g: int, d: Key, rr: int, c: int, k: int|
                #[trigger] old(self).cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                assert(rr != r as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_held_inv_frame(*old(self), *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < old(self).reqs@.len()
                &&& old(self).reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == old(self).reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == old(self).reqs@[rr].tab@[c]@[k]
            } by {
                assert(rr != r as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_snap_slot_frame(*old(self), *self);
            assert(self.digests_inv()) by {
                reveal(Contexts::digests_inv);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() implies match (#[trigger] self.reqs@[rr]).digests {
                    Some(d) => {
                        &&& (self.reqs@[rr].state == RequestState::Waiting
                            || self.reqs@[rr].state == RequestState::Running)
                        &&& d.spec_for(
                            self.reqs@[rr].salt@,
                            self.reqs@[rr].rec@,
                            self.reqs@[rr].inputs@,
                            self.block_size as nat,
                        )
                    },
                    None => true,
                } by {
                    if rr != r as int {
                        assert(self.reqs@[rr] == old(self).reqs@[rr]);
                    }
                };
            };
            lemma_tail_count_same_shared(*old(self), *self);
            assert(self.free_hint_inv()) by {
                reveal(Contexts::free_hint_inv);
                assert forall|i: int| 0 <= i < self.free_hint as int implies
                    (#[trigger] self.reqs@[i]).state != RequestState::Free
                by {
                    if i < r as int {
                        assert(old(self).reqs@[i].state != RequestState::Free);
                        assert(self.reqs@[i] == old(self).reqs@[i]);
                    }
                };
            };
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

        // The slot keeps its (released) tables for the next request; the record, its inputs,
        // chain, isolation key and any digests hashed beforehand go now, so a free slot retains
        // nothing of the request it held.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.state = RequestState::Free;
        req.rec = Vec::new();
        req.inputs = Vec::new();
        req.salt = Ghost(Seq::empty());
        req.chain = Vec::new();
        req.digests = None;
        self.reqs.set_and_swap(request, &mut req);
        if request < self.free_hint {
            self.free_hint = request;
        }

        proof {
            reveal(spec_forget);
            assert(old(self).reqs@[request as int] == old(self).reqs@[request as int]);
            assert(spec_forget(*old(self), *self, request));
            lemma_forget_preserves(*old(self), *self, request);
            lemma_id_index_frame(*old(self), *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => old(self).cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            assert forall|g: int, d: Key, rr: int, c: int, k: int|
                #[trigger] old(self).cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_held_inv_frame(*old(self), *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < old(self).reqs@.len()
                &&& old(self).reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == old(self).reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == old(self).reqs@[rr].tab@[c]@[k]
            } by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_snap_slot_frame(*old(self), *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < old(self).reqs@.len()
                &&& self.reqs@[rr].digests == old(self).reqs@[rr].digests
                &&& self.reqs@[rr].state == old(self).reqs@[rr].state
                &&& self.reqs@[rr].salt@ == old(self).reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == old(self).reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == old(self).reqs@[rr].inputs@
            } by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_digests_frame(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            assert(self.free_hint_inv()) by {
                reveal(Contexts::free_hint_inv);
                assert forall|i: int| 0 <= i < self.free_hint as int implies
                    (#[trigger] self.reqs@[i]).state != RequestState::Free
                by {
                    assert(i < old(self).free_hint as int);
                    assert(i != request as int);
                    assert(self.reqs@[i] == old(self).reqs@[i]);
                };
            };
        }
        let ghost mid = *self;
        self.emit(Output::Forgotten { request });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_forget);
        }
    }

    /// The group and digest of the shared block the buffer pool names `block`, if the layer knows
    /// one (O(1) via `by_id`).
    pub(crate) fn find_block(&self, block: usize) -> (res: Option<(usize, Key)>)
        requires
            self.config_wf(),
            self.id_index_inv(),
        ensures
            match res {
                Some((g, d)) => {
                    &&& (g as int) < self.shared@.len()
                    &&& self.has(g as int, d)
                    &&& self.entry(g as int, d).id == Some(block)
                },
                None => forall|g: int, x: Key| #[trigger] self.has(g, x) ==> self.entry(g, x).id != Some(block),
            },
    {
        proof {
            reveal(Contexts::id_index_inv);
        }
        match self.by_id.get(&block) {
            Some(&(g, d)) => Some((g, d)),
            None => None,
        }
    }

    /// `Input::Learned`.
    #[verifier::spinoff_prover]
    pub(crate) fn learned(&mut self, group: usize, block: usize, key: BlockKey)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_learned(*old(self), *final(self), group, block, key.spec_view(), key.spec_digest()) || spec_stutter(*old(self), *final(self)),
    {
        if group >= self.shared.len() || key.ctx >= self.decls.len() {
            self.emit(Output::Rejected { reason: "learned: key out of range" });
            return;
        }
        // The buffer pool's identities name one block each: an identity another block holds is
        // refused, while the block under the digest may hold it already (a commit's duplicate
        // learns the identity of the copy the pool kept).
        let digest = key.digest;
        // Fast path: when `(group, digest)` already carries this exact identity and key metadata,
        // `id_index_inv` guarantees no other entry holds `block`, so re-learning only emits
        // `Output::Learned` without rewriting `shared` or `by_id`.
        if let Some(e) = self.shared[group].get(&digest) {
            if e.id == Some(block)
                && e.computation.key_eq(&key.computation)
                && e.ctx == key.ctx
                && key_form_eq(e.form, key.form)
            {
                self.emit(Output::Learned { group, block, digest });
                return;
            }
        }
        match self.find_block(block) {
            Some((g, d)) => {
                if g != group || !d.key_eq(&digest) {
                    self.emit(Output::Rejected { reason: "learned: block already known" });
                    return;
                }
            },
            None => {},
        }

        let mut old_id: Option<usize> = None;
        let mut existed = false;
        let entry = match self.shared[group].get(&digest) {
            Some(e) => {
                // A block the group knows by the digest takes the pool's identity, whether or
                // not it had one; it must be the one the key names.
                if !e.computation.key_eq(&key.computation) || e.ctx != key.ctx || !key_form_eq(e.form, key.form) {
                    self.emit(Output::Rejected { reason: "learned: digest names another block" });
                    return;
                }
                existed = true;
                old_id = e.id;
                Shared { computation: e.computation, ctx: e.ctx, form: e.form, id: Some(block), fenced: e.fenced, tokens: e.tokens, val: e.val }
            },
            None => {
                // A block the layer did not know holds the content its key names; a prefix or a
                // snapshot is of a prefix its publisher committed.
                if !matches!(key.form, KeyForm::Content) {
                    self.ever = Ghost(self.ever@.insert(key.tokens@));
                }
                Shared {
                    computation: key.computation,
                    ctx: key.ctx,
                    form: key.form,
                    id: Some(block),
                    fenced: false,
                    tokens: key.tokens,
                    val: Ghost(key_content(key.spec_view(), self.block_size as nat)),
                }
            },
        };
        let entry_at = (entry.computation, entry.ctx);
        let entry_is_tail = matches!(entry.form, KeyForm::Tail);

        let mut map = DenseMap::new();
        self.shared.set_and_swap(group, &mut map);
        let _ = map.insert(digest, entry);
        self.shared.set_and_swap(group, &mut map);

        if !existed && entry_is_tail {
            let _shared_len = self.shared[group].len();
            proof {
                reveal(Contexts::tail_count_inv);
                lemma_tail_count_can_inc(
                    old(self).shared@[group as int].map_view(),
                    self.shared@[group as int],
                    digest,
                    entry,
                    self.tail_count@[group as int],
                );
            }
            let cur = self.tail_count[group];
            self.tail_count.set(group, cur + 1);
        }

        // Keep reverse block-id index consistent (a re-learned block replacing an older identity
        // removes the previous identity before inserting the new one).
        proof {
            reveal(Contexts::id_index_inv);
            reveal(Contexts::snap_slot_inv);
        }
        if let Some(prev_id) = old_id {
            if prev_id != block {
                let _ = self.by_id.remove(&prev_id);
            }
        }
        let _ = self.by_id.insert(block, (group, digest));

        proof {
            assert(
                self.held@.len() == self.shared@.len()
                    && self.unheld_named@.len() == self.shared@.len()
                    && self.held@[group as int].wf()
            ) by {
                reveal(Contexts::held_inv);
                reveal(Contexts::group_held_ok);
                assert(Contexts::group_held_ok(
                    old(self).held@[group as int],
                    old(self).holders@[group as int],
                    old(self).reqs@.len() as int,
                    old(self).decls@.len() as int,
                    old(self).num_indices as int,
                ));
            };
        }
        if old_id.is_none() && !self.held[group].contains_key(&digest) {
            let _shared_len = self.shared[group].len();
            proof {
                let g = group as int;
                assert(Contexts::group_unheld_ok(
                    old(self).unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    old(self).held@[g].map_view(),
                )) by {
                    reveal(Contexts::held_inv);
                };
                assert(!Contexts::unheld_of(old(self).shared@[g].map_view(), self.held@[g].map_view(), entry_at).contains(digest));
                assert(Contexts::unheld_of(self.shared@[g].map_view(), self.held@[g].map_view(), entry_at)
                    =~= Contexts::unheld_of(old(self).shared@[g].map_view(), self.held@[g].map_view(), entry_at).insert(digest));
                lemma_group_unheld_can_inc(
                    self.unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    self.shared@[g],
                    old(self).held@[g].map_view(),
                    self.held@[g].map_view(),
                    digest,
                    entry_at,
                );
            }
            let mut unheld_map = DenseMap::new();
            self.unheld_named.set_and_swap(group, &mut unheld_map);
            inc_unheld_named(&mut unheld_map, entry_at);
            self.unheld_named.set_and_swap(group, &mut unheld_map);
            proof {
                let g = group as int;
                assert(Contexts::group_unheld_ok(
                    self.unheld_named@[g],
                    self.shared@[g].map_view(),
                    self.held@[g].map_view(),
                )) by {
                    reveal(Contexts::held_inv);
                    assert forall|k: (Key, usize)| k != entry_at implies
                        #[trigger] Contexts::unheld_of(self.shared@[g].map_view(), self.held@[g].map_view(), k)
                            =~= Contexts::unheld_of(old(self).shared@[g].map_view(), old(self).held@[g].map_view(), k)
                    by {};
                    lemma_group_unheld_add_key(
                        old(self).unheld_named@[g],
                        self.unheld_named@[g],
                        old(self).shared@[g].map_view(),
                        self.shared@[g].map_view(),
                        old(self).held@[g].map_view(),
                        self.held@[g].map_view(),
                        digest,
                        entry_at,
                    );
                };
            }
        } else {
            proof {
                let g = group as int;
                assert(Contexts::group_unheld_ok(
                    self.unheld_named@[g],
                    self.shared@[g].map_view(),
                    self.held@[g].map_view(),
                )) by {
                    reveal(Contexts::held_inv);
                    assert(Contexts::group_unheld_ok(
                        old(self).unheld_named@[g],
                        old(self).shared@[g].map_view(),
                        old(self).held@[g].map_view(),
                    ));
                    assert forall|k: (Key, usize)|
                        #[trigger] Contexts::unheld_of(self.shared@[g].map_view(), self.held@[g].map_view(), k)
                            =~= Contexts::unheld_of(old(self).shared@[g].map_view(), old(self).held@[g].map_view(), k)
                    by {
                        if old_id.is_some() {
                            assert(old(self).shared@[g].map_view().contains_key(digest));
                            let old_e = old(self).shared@[g].map_view()[digest];
                            assert(old_e.id.is_some());
                            assert(old_e.computation == entry.computation && old_e.ctx == entry.ctx);
                        }
                    };
                    lemma_group_unheld_unchanged(
                        self.unheld_named@[g],
                        old(self).shared@[g].map_view(),
                        self.shared@[g].map_view(),
                        old(self).held@[g].map_view(),
                        self.held@[g].map_view(),
                    );
                };
            }
        }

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
            assert forall|gg: int, x: Key| #[trigger] old(self).has(gg, x) && old(self).entry(gg, x).id == Some(block) implies
                gg == g && x == digest
            by {
                reveal(Contexts::id_index_inv);
            };
            lemma_learned_by_id(*old(self), *self, group, block, digest, old_id, entry);
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                if gg != g {
                    reveal(Contexts::held_inv);
                    assert(self.unheld_named@[gg] == old(self).unheld_named@[gg]);
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                    assert(self.held@[gg] == old(self).held@[gg]);
                    assert(Contexts::group_unheld_ok(
                        old(self).unheld_named@[gg],
                        old(self).shared@[gg].map_view(),
                        old(self).held@[gg].map_view(),
                    ));
                }
            };
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            assert(self.tail_count@.len() == old(self).shared@.len()) by {
                reveal(Contexts::tail_count_inv);
            };
            lemma_learned_tail_count(*old(self), *self, g, digest, entry, existed);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::Learned { group, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_learned);
        }
    }

    /// Returns `None` iff `Input::Replace` of `decls` is enabled ([`spec_replace_enabled`]);
    /// otherwise returns the rejection reason.
    fn replaceable_reason(&self, decls: &Option<Vec<ContextDecl>>) -> (res: Option<&'static str>)
        requires
            self.wf(),
        ensures
            res.is_none() == spec_replace_enabled(*self, decls_view(*decls)),
    {
        if let Some(ds) = decls {
            let mut c: usize = 0;
            while c < ds.len()
                invariant
                    self.wf(),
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
                    return Some("replace: declaration the layer cannot run");
                }
                c = c + 1;
            }
            if !cells_fit_exec(self.reqs.len(), ds.len()) {
                return Some("replace: declaration the layer cannot run");
            }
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
                return Some("replace: steps in flight");
            }
            r = r + 1;
        }
        None
    }

    /// Whether `Input::Replace` of `decls` is enabled ([`spec_replace_enabled`]): no step is in
    /// flight and every declaration fits the layer's indices.
    pub(crate) fn replaceable(&self, decls: &Option<Vec<ContextDecl>>) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == spec_replace_enabled(*self, decls_view(*decls)),
    {
        self.replaceable_reason(decls).is_none()
    }

    /// `Input::Replace`. Accepted whenever it is enabled.
    pub(crate) fn replace(&mut self, computation: Key, decls: Option<Vec<ContextDecl>>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_replace(*old(self), *final(self), computation, decls_view(decls)) || spec_stutter(*old(self), *final(self)),
            spec_replace_enabled(*old(self), decls_view(decls)) ==> spec_replace(*old(self), *final(self), computation, decls_view(decls)),
    {
        let ghost arg = decls_view(decls);
        let ghost nd = match arg { Some(ds) => ds, None => old(self).decls@ };

        if let Some(reason) = self.replaceable_reason(&decls) {
            self.emit(Output::Rejected { reason });
            return;
        }
        let contexts = match &decls {
            Some(ds) => ds.len(),
            None => self.decls.len(),
        };
        let count = self.reqs.len();
        proof {
            reveal(Contexts::held_inv);
            assert forall|c: int| 0 <= c < nd.len() implies old(self).decl_ok(#[trigger] nd[c]) by {
                if arg.is_none() {
                    assert(nd == old(self).decls@);
                }
            };
            assert(Contexts::cells_fit(count as int, contexts as int)) by {
                if arg.is_none() {
                    assert(contexts == old(self).decls@.len());
                }
            };
        }

        // Every running request gives up its contexts and waits; every slot's tables take the
        // new number of contexts.
        let ghost pre = *self;
        let ghost b = self.block_size as nat;
        let ghost ni = self.num_indices as nat;
        let indices = self.num_indices;
        let mut reset: Vec<usize> = Vec::new();
        proof {
            reveal(Contexts::held_inv);
            assert(pre.held_inv());
            assert forall|rr: int, c: int, k: int|
                0 <= rr < count
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < pre.decls@.len()
                && 0 <= k < pre.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => has_holder(self.holders@[self.reqs@[rr].group as int], d, (rr, c, k)),
                    _ => true,
                }
            by {
                let gg = self.reqs@[rr].group as int;
                assert(pre.reqs@[rr] == self.reqs@[rr]);
                assert(0 <= gg < pre.shared@.len());
                assert(Contexts::group_held_ok(
                    pre.held@[gg],
                    pre.holders@[gg],
                    pre.reqs@.len() as int,
                    pre.decls@.len() as int,
                    pre.num_indices as int,
                ));
                assert(pre.group_holders_match(gg, pre.holders@[gg]));
                assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
            };
            assert forall|gg: int, d: Key, cell: (int, int, int)|
                0 <= gg < pre.shared@.len()
                && #[trigger] has_holder(self.holders@[gg], d, cell) implies
                0 <= cell.0 < count && pre.cell_holds_shared(gg, d, cell.0, cell.1, cell.2)
            by {
                assert(Contexts::group_held_ok(
                    pre.held@[gg],
                    pre.holders@[gg],
                    pre.reqs@.len() as int,
                    pre.decls@.len() as int,
                    pre.num_indices as int,
                ));
                assert(pre.group_holders_match(gg, pre.holders@[gg]));
                assert(pre.holders@[gg].dom().contains(d) && pre.holders@[gg][d].contains(cell));
            };
        }
        let mut r: usize = 0;
        while r < count
            invariant
                pre == *old(self),
                pre.wf(),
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
                self.by_id == pre.by_id,
                self.tail_count@ == pre.tail_count@,
                self.free_hint == pre.free_hint,
                self.tier == pre.tier,
                self.computation == pre.computation,
                self.publishing == pre.publishing,
                self.ever@ == pre.ever@,
                self.pubs@ == pre.pubs@,
                self.skipped@ == pre.skipped@,
                self.outputs == pre.outputs,
                self.reqs@.len() == count,
                self.held@.len() == pre.shared@.len(),
                self.holders@.len() == pre.shared@.len(),
                self.unheld_named@.len() == pre.shared@.len(),
                Contexts::cells_fit(count as int, contexts as int),
                forall|gg: int| 0 <= gg < pre.shared@.len() ==> Contexts::group_unheld_ok(
                    #[trigger] self.unheld_named@[gg],
                    self.shared@[gg].map_view(),
                    self.held@[gg].map_view(),
                ),
                forall|gg: int| 0 <= gg < pre.shared@.len() ==> Contexts::group_held_ok(
                    #[trigger] self.held@[gg],
                    self.holders@[gg],
                    count as int,
                    pre.decls@.len() as int,
                    indices as int,
                ),
                forall|rr: int, c: int, k: int|
                    r <= rr < count
                    && self.reqs@[rr].state == RequestState::Running
                    && 0 <= c < pre.decls@.len()
                    && 0 <= k < pre.num_indices as int ==>
                    match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                        Cell::Shared(d) => has_holder(self.holders@[self.reqs@[rr].group as int], d, (rr, c, k)),
                        _ => true,
                    },
                forall|gg: int, d: Key, cell: (int, int, int)|
                    0 <= gg < pre.shared@.len()
                    && #[trigger] has_holder(self.holders@[gg], d, cell) ==>
                    r <= cell.0 < count && pre.cell_holds_shared(gg, d, cell.0, cell.1, cell.2),
                forall|rr: int| 0 <= rr < r ==>
                    spec_replaced(pre.reqs@[rr], #[trigger] self.reqs@[rr], contexts as int, ni as int, b)
                    && self.reqs@[rr].digests.is_none(),
                forall|rr: int| r <= rr < count ==> (#[trigger] self.reqs@[rr]) == pre.reqs@[rr],
            decreases count - r,
        {
            let mut req = vacant_request();
            self.reqs.set_and_swap(r, &mut req);
            let ghost prev_holders = self.holders@;
            proof {
                assert(pre.reqs@[r as int] == req);
            }
            if matches!(req.state, RequestState::Running) {
                let g = req.group;
                let mut group = GroupHeld {
                    held: DenseMap::new(),
                    unheld: DenseMap::new(),
                    holders: Ghost(self.holders@[g as int]),
                };
                self.held.set_and_swap(g, &mut group.held);
                self.unheld_named.set_and_swap(g, &mut group.unheld);
                proof {
                    lemma_wf_active_bounds(pre, r as int);
                    assert(pre.reqs@[r as int].steps@.len() == 0);
                    assert(spec_upper(pre.reqs@[r as int]) == req.n as int);
                    assert forall|c: int, k: int| 0 <= c < req.tab@.len() && 0 <= k < indices implies
                        match #[trigger] req.tab@[c]@[k] {
                            Cell::Shared(d) => has_holder(group.holders@, d, (r as int, c, k)),
                            _ => true,
                        }
                    by {
                        assert(pre.reqs@[r as int].tab@[c]@[k] == req.tab@[c]@[k]);
                    };
                    assert forall|d: Key, cell: (int, int, int)|
                        #[trigger] has_holder(group.holders@, d, cell) && cell.0 == r as int implies
                        0 <= cell.1 < req.tab@.len() && 0 <= cell.2 < indices && req.tab@[cell.1]@[cell.2] == Cell::Shared(d)
                    by {
                        assert(has_holder(prev_holders[g as int], d, cell));
                        assert(pre.cell_holds_shared(g as int, d, cell.0, cell.1, cell.2));
                    };
                }
                let ghost h_before = group.holders@;
                let _ = clear_cells(
                    &self.decls,
                    &mut req.tab,
                    &mut req.snap_slot,
                    ClearBounds {
                        n: req.n,
                        upper: req.n,
                        has_steps: false,
                        b: self.block_size,
                        indices,
                    },
                    &mut group,
                    &self.shared[g],
                    Ghost((r as int, count as int)),
                );
                let ghost h_after = group.holders@;
                self.held.set_and_swap(g, &mut group.held);
                self.unheld_named.set_and_swap(g, &mut group.unheld);
                self.holders = Ghost(self.holders@.update(g as int, group.holders@));
                proof {
                    assert(h_before == prev_holders[g as int]);
                    assert(self.holders@[g as int] == h_after);
                    assert forall|d: Key, cell: (int, int, int)|
                        cell.0 != r as int && #[trigger] has_holder(prev_holders[g as int], d, cell) implies
                        has_holder(self.holders@[g as int], d, cell)
                    by {
                        assert(has_holder(h_before, d, cell));
                        assert(has_holder(h_after, d, cell));
                    };
                }
                clear_live(&mut req.live);
                req.state = RequestState::Waiting;
                req.n = 0;
                req.published = 0;
                reset.push(r);
            }
            resize_rows(&mut req.tab, contexts, indices);
            resize_live(&mut req.live, contexts);
            // Computation may change, so any precomputed digests under the prior computation are cleared.
            req.digests = None;
            req.pval = Ghost(blank_cells(contexts as nat, ni, b));
            req.lval = Ghost(no_values(contexts as nat));
            self.reqs.set_and_swap(r, &mut req);
            proof {
                assert forall|gg: int| 0 <= gg < pre.shared@.len() implies Contexts::group_unheld_ok(
                    #[trigger] self.unheld_named@[gg],
                    self.shared@[gg].map_view(),
                    self.held@[gg].map_view(),
                ) by {};
                assert forall|gg: int| 0 <= gg < pre.shared@.len() implies Contexts::group_held_ok(
                    #[trigger] self.held@[gg],
                    self.holders@[gg],
                    count as int,
                    pre.decls@.len() as int,
                    indices as int,
                ) by {};
                assert forall|rr: int, c: int, k: int|
                    r + 1 <= rr < count
                    && self.reqs@[rr].state == RequestState::Running
                    && 0 <= c < pre.decls@.len()
                    && 0 <= k < pre.num_indices as int implies
                    match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                        Cell::Shared(d) => has_holder(self.holders@[self.reqs@[rr].group as int], d, (rr, c, k)),
                        _ => true,
                    }
                by {
                    let gg = self.reqs@[rr].group as int;
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                    if let Cell::Shared(d) = self.reqs@[rr].tab@[c]@[k] {
                        assert(has_holder(prev_holders[gg], d, (rr, c, k)));
                        assert(has_holder(self.holders@[gg], d, (rr, c, k)));
                    }
                };
                assert forall|gg: int, d: Key, cell: (int, int, int)|
                    0 <= gg < pre.shared@.len()
                    && #[trigger] has_holder(self.holders@[gg], d, cell) implies
                    r + 1 <= cell.0 < count && pre.cell_holds_shared(gg, d, cell.0, cell.1, cell.2)
                by {
                    assert(has_holder(prev_holders[gg], d, cell));
                    assert(r <= cell.0 < count && pre.cell_holds_shared(gg, d, cell.0, cell.1, cell.2));
                    if cell.0 == r as int {
                        assert(pre.reqs@[r as int].state == RequestState::Running);
                        assert(pre.reqs@[r as int].group as int == gg);
                    }
                };
            }
            r = r + 1;
        }

        if let Some(ds) = decls {
            self.decls = ds;
        }
        self.computation = computation;

        proof {
            reveal(spec_replace);
            reveal(Contexts::held_inv);
            assert(self.decls@ == nd);
            assert forall|rr: int| 0 <= rr < count implies
                spec_replaced(pre.reqs@[rr], #[trigger] self.reqs@[rr], contexts as int, ni as int, b)
            by {};
            assert(spec_replace(*old(self), *self, computation, arg));
            assert forall|c: int| 0 <= c < self.decls@.len() implies old(self).decl_ok(#[trigger] self.decls@[c]) by {
                assert(self.decls@[c] == nd[c]);
            };
            lemma_replace_preserves(*old(self), *self, computation, arg);
            lemma_id_index_frame(*old(self), *self);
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
                reveal(Contexts::group_held_ok);
                assert(Contexts::group_held_ok(
                    self.held@[gg],
                    self.holders@[gg],
                    count as int,
                    pre.decls@.len() as int,
                    indices as int,
                ));
                assert forall|d: Key| #[trigger] self.holders@[gg].dom().contains(d) implies {
                    let s = self.holders@[gg][d];
                    &&& s.finite()
                    &&& self.held@[gg].map_view().contains_key(d)
                    &&& self.held@[gg].map_view()[d] >= 1
                    &&& self.held@[gg].map_view()[d] as nat == s.len()
                    &&& forall|cell: (int, int, int)| #[trigger] s.contains(cell) ==>
                        0 <= cell.0 < self.reqs@.len()
                        && 0 <= cell.1 < self.decls@.len()
                        && 0 <= cell.2 < self.num_indices as int
                } by {
                    assert forall|cell: (int, int, int)| #[trigger] self.holders@[gg][d].contains(cell) implies false by {
                        assert(has_holder(self.holders@[gg], d, cell));
                        assert(count <= cell.0 < count);
                    };
                };
                assert forall|rr: int, c: int, k: int|
                    0 <= rr < self.reqs@.len()
                    && self.reqs@[rr].state == RequestState::Running
                    && self.reqs@[rr].group as int == gg
                    && 0 <= c < self.decls@.len()
                    && 0 <= k < self.num_indices as int implies
                    match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                        Cell::Shared(d) => self.holders@[gg].dom().contains(d) && self.holders@[gg][d].contains((rr, c, k)),
                        _ => true,
                    }
                by {
                    assert(spec_replaced(pre.reqs@[rr], self.reqs@[rr], contexts as int, ni as int, b));
                };
                assert forall|d: Key, cell: (int, int, int)|
                    self.holders@[gg].dom().contains(d) && #[trigger] self.holders@[gg][d].contains(cell) implies
                    self.cell_holds_shared(gg, d, cell.0, cell.1, cell.2)
                by {
                    assert(has_holder(self.holders@[gg], d, cell));
                    assert(count <= cell.0 < count);
                };
            };
            assert(self.held_inv());
            assert(self.snap_slot_inv()) by {
                reveal(Contexts::snap_slot_inv);
                assert forall|rr: int|
                    0 <= rr < self.reqs@.len()
                implies (#[trigger] self.reqs@[rr]).state != RequestState::Running by {
                    assert(spec_replaced(pre.reqs@[rr], self.reqs@[rr], contexts as int, ni as int, b));
                };
            };
            assert(self.digests_inv()) by {
                reveal(Contexts::digests_inv);
            };
            lemma_tail_count_same_shared(*old(self), *self);
            assert forall|i: int| 0 <= i < old(self).reqs@.len() && (#[trigger] old(self).reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                assert(spec_replaced(pre.reqs@[i], self.reqs@[i], contexts as int, ni as int, b));
            };
            lemma_free_hint_frame(*old(self), *self);
        }
        let ghost mid = *self;
        let computation = self.computation;
        self.emit(Output::Replaced { computation, reset });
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

        // A running request's newest steps may be reservations the pool has not answered: the
        // private blocks only they made private (at or past each context's `unplaced_mark`) the
        // pool holds only until it answers, and gives up if it answers short. The discard lists
        // them `dropped`, never `released`: a release of them would name positions the pool no
        // longer holds once it answered short, and the pool frees them, placed or not, with the
        // owner's whole table when the request is forgotten. A waiting request has no step.
        let ghost pre = *self;
        let ghost p = self.reqs@[request as int];
        let running = matches!(self.reqs[request].state, RequestState::Running);
        let marks = if running {
            unplaced_marks(&self.reqs[request], &self.decls, Ghost(*self), Ghost(request as int))
        } else {
            Vec::new()
        };

        // Only a running request holds cells: a waiting one's tables are empty (`req_inv`), so
        // its discard releases nothing and skips the walk over every cell.
        let emptied = if running {
            proof {
                lemma_wf_active_bounds(*self, request as int);
            }
            self.release_cells(request)
        } else {
            Vec::new()
        };
        let ghost after_release = *self;
        proof {
            if !running {
                assert(spec_cells_released(old(self).reqs@[request as int], old(self).block_size as nat));
            }
        }

        // The request ends; none of its steps commits, and the digests a waiting request kept
        // for its admission serve no admission now.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.state = RequestState::Done;
        req.n = 0;
        req.published = 0;
        req.steps = Vec::new();
        req.digests = None;
        self.reqs.set_and_swap(request, &mut req);

        proof {
            reveal(spec_discard);
            assert(spec_discard(*old(self), *self, request));
            lemma_end_preserves(*old(self), *self, request as int);
            lemma_id_index_frame(*old(self), *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => after_release.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == after_release.reqs@[rr]);
            };
            assert forall|g: int, d: Key, rr: int, c: int, k: int|
                #[trigger] after_release.cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                if rr == request as int {
                    assert(after_release.reqs@[rr].tab@[c]@[k] == Cell::Empty);
                } else {
                    assert(self.reqs@[rr] == after_release.reqs@[rr]);
                }
            };
            lemma_held_inv_frame(after_release, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < old(self).reqs@.len()
                &&& old(self).reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == old(self).reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == old(self).reqs@[rr].tab@[c]@[k]
            } by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == after_release.reqs@[rr]);
                assert(after_release.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_snap_slot_frame(*old(self), *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < old(self).reqs@.len()
                &&& self.reqs@[rr].digests == old(self).reqs@[rr].digests
                &&& self.reqs@[rr].state == old(self).reqs@[rr].state
                &&& self.reqs@[rr].salt@ == old(self).reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == old(self).reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == old(self).reqs@[rr].inputs@
            } by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == after_release.reqs@[rr]);
                assert(after_release.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_digests_frame(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            assert(after_release.free_hint == old(self).free_hint);
            assert forall|i: int| 0 <= i < old(self).reqs@.len() && (#[trigger] old(self).reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == after_release.reqs@[i]);
                    assert(after_release.reqs@[i] == old(self).reqs@[i]);
                }
            };
            lemma_free_hint_frame(*old(self), *self);
        }
        let ghost all = emptied@;
        let b = self.block_size;
        let (released, dropped) = if running {
            split_emptied(emptied, &marks, &self.decls, b, Ghost(pre), Ghost(p))
        } else {
            (emptied, Vec::new())
        };
        proof {
            if running {
                assert(unplaced_split(pre, p, all, released@, dropped@));
            }
        }
        let ghost mid = *self;
        self.emit(Output::Discarded { request, released, dropped });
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

        proof {
            lemma_wf_active_bounds(*self, request as int);
        }
        let released = self.release_cells(request);
        let ghost after_release = *self;

        // The request keeps its record and waits to be admitted again.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.state = RequestState::Waiting;
        req.n = 0;
        req.published = 0;
        self.reqs.set_and_swap(request, &mut req);

        proof {
            reveal(spec_preempt);
            assert(spec_preempt(*old(self), *self, request));
            lemma_end_preserves(*old(self), *self, request as int);
            lemma_id_index_frame(*old(self), *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => after_release.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == after_release.reqs@[rr]);
            };
            assert forall|g: int, d: Key, rr: int, c: int, k: int|
                #[trigger] after_release.cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                if rr == request as int {
                    assert(after_release.reqs@[rr].tab@[c]@[k] == Cell::Empty);
                } else {
                    assert(self.reqs@[rr] == after_release.reqs@[rr]);
                }
            };
            lemma_held_inv_frame(after_release, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < old(self).reqs@.len()
                &&& old(self).reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == old(self).reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == old(self).reqs@[rr].tab@[c]@[k]
            } by {
                assert(rr != request as int);
                assert(self.reqs@[rr] == after_release.reqs@[rr]);
                assert(after_release.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_snap_slot_frame(*old(self), *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < old(self).reqs@.len()
                &&& self.reqs@[rr].digests == old(self).reqs@[rr].digests
                &&& (self.reqs@[rr].state == old(self).reqs@[rr].state
                    || self.reqs@[rr].state == RequestState::Waiting
                    || self.reqs@[rr].state == RequestState::Running)
                &&& self.reqs@[rr].salt@ == old(self).reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == old(self).reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == old(self).reqs@[rr].inputs@
            } by {
                if rr == request as int {
                    assert(after_release.reqs@[rr].digests == old(self).reqs@[rr].digests);
                    assert(self.reqs@[rr].state == RequestState::Waiting);
                } else {
                    assert(self.reqs@[rr] == after_release.reqs@[rr]);
                    assert(after_release.reqs@[rr] == old(self).reqs@[rr]);
                }
            };
            lemma_digests_frame(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            assert(after_release.free_hint == old(self).free_hint);
            assert forall|i: int| 0 <= i < old(self).reqs@.len() && (#[trigger] old(self).reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == after_release.reqs@[i]);
                    assert(after_release.reqs@[i] == old(self).reqs@[i]);
                }
            };
            lemma_free_hint_frame(*old(self), *self);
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
