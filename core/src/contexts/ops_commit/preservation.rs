//! The commit refines `Commit` of `Contexts.tla` and keeps every invariant of the machine.

// The commit's imports and its facts.
use super::*;

verus! {

/// The facts the commit establishes are `spec_commit`.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_commit_refines(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        commit_landing(pre, r),
        commit_landed(pre, post, r, snaps, adopted),
        (pre.reqs@[r].no_write || !pre.publishing) ==> snaps.len() == 0,
    ensures
        spec_commit(pre, post, r as usize, snaps, adopted),
{
    reveal(spec_commit);
    reveal(commit_map_at);
    let p = pre.reqs@[r];
    let g = p.group as int;
    lemma_landing(pre, r);
    assert(post.shared@[g].map_view() == post.shared@[g].map_view());
    assert forall|x: Key| #[trigger] post.has(g, x) == post.shared@[g].map_view().contains_key(x) by {};
}

/// C17 WriteAround: a commit of a request that writes nothing, or while publication is suspended,
/// publishes nothing. No block it fills is published (`commit_full` excludes it) and it lists no
/// snapshot, so every group's catalogue is the one before the commit.
pub(crate) proof fn lemma_commit_writes_around(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
        pre.reqs@[r].no_write || !pre.publishing,
    ensures
        forall|g: int, x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g0 = p.group as int;
    lemma_landing(pre, r);
    assert(snaps.len() == 0);
    assert forall|g: int, x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x) by {
        if 0 <= g < pre.shared@.len() && g != g0 {
            assert(spec_group_same(pre, post, g));
        }
        if g == g0 {
            assert forall|c: int, k: int| !#[trigger] commit_fresh(pre, p, c, k) by {};
            assert forall|c: int| !#[trigger] commit_new_snap(pre, p, snaps, c) by {
                assert(!snaps.contains(c as usize));
            };
        }
    };
}

/// The commit of `r` keeps the invariant, and grows the request's record by appending (C11);
/// the request keeps its group (C7).
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_commit_preserves(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    lemma_commit_config(pre, post, r, snaps, adopted);
    lemma_commit_shared_inv(pre, post, r, snaps, adopted);
    lemma_commit_req_inv(pre, post, r, snaps, adopted);
    lemma_commit_step_inv(pre, post, r, snaps, adopted);
    lemma_commit_content_inv(pre, post, r, snaps, adopted);
    lemma_commit_retained_inv(pre, post, r, snaps, adopted);
    lemma_commit_snap_inv(pre, post, r, snaps, adopted);
    reveal(spec_commit);
    lemma_landing(pre, r);
    // The tier is unchanged and the committed prefixes only grow.
    assert(tier_inv(post.tier.map_view(), post.ever@, post.block_size as nat)) by {
        let s = pre.reqs@[r].steps@[0];
        lemma_add_prefixes_props(pre.ever@, s.record@, (s.committed_pos + 1) as nat);
        lemma_tier_ever(pre.tier.map_view(), pre.ever@, post.ever@, pre.block_size as nat);
    };
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        if rr == r {
            let p = pre.reqs@[r];
            let s = p.steps@[0];
            assert(post.reqs@[r].rec@ =~= p.rec@ + s.out@);
        }
    };
}

/// The commit keeps `snap_inv`: a snapshot the landing request held lies below its old
/// committed positions, whose digest the extended record keeps, and the one it takes lies at the
/// boundary it committed, under its own key over the step's record.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_commit_snap_inv(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.snap_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::snap_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let bd = commit_boundary(pre, p);
    assert(bd <= m) by {
        assert((m / b) * b <= m) by (nonlinear_arith) requires b >= 1, m >= 0;
    };
    assert(r2.subrange(0, p.rec@.len() as int) == p.rec@) by {
        assert(r2.subrange(0, p.rec@.len() as int) =~= p.rec@);
    };
    assert((p.n as int) < p.rec@.len());
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Overwrite
            && 0 <= k < post.num_indices as int ==>
            match #[trigger] req.tab@[c]@[k] {
                Cell::Shared(x) => {
                    &&& (k + 1) * (post.block_size as int) <= req.n as int
                    &&& x.0@ == spec_snap_digest(
                        post.computation,
                        c as nat,
                        req.salt@,
                        req.rec@,
                        req.inputs@,
                        (k + 1) * (post.block_size as int),
                        post.block_size as nat,
                    )
                },
                _ => true,
            }
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(pre.reqs@[rr].state == RequestState::Running);
        } else {
            let q = post.reqs@[r];
            assert(q.rec@ == r2);
            assert(q.n as int == m);
            assert forall|c: int, k: int|
                0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite && 0 <= k < ni implies
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Shared(x) => {
                        &&& (k + 1) * b <= m
                        &&& x.0@ == spec_snap_digest(pre.computation, c as nat, q.salt@, r2, q.inputs@, (k + 1) * b, b as nat)
                    },
                    _ => true,
                }
            by {
                let cell = q.tab@[c]@[k];
                assert(commit_cell(pre, p, snaps, adopted, c, k, cell));
                if commit_snap(pre, p, snaps, c) && (k + 1) * b == bd {
                } else if commit_snap(pre, p, snaps, c) {
                    // A snapshot held before is released.
                    assert(cell == Cell::Empty);
                } else {
                    assert(cell == p.tab@[c]@[k]);
                    match p.tab@[c]@[k] {
                        Cell::Shared(x) => {
                            assert((k + 1) * b <= p.n as int);
                            assert(0 <= (k + 1) * b) by (nonlinear_arith) requires k >= 0, b >= 1;
                            lemma_snap_digest_extend(pre.computation, c as nat, p.salt@, p.rec@, r2, p.inputs@, (k + 1) * b, b as nat);
                        },
                        _ => {},
                    }
                }
            };
        }
    };
}

/// The commit keeps the configuration and every request's shape and chain.
pub(super) proof fn lemma_commit_config(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.config_wf(),
{
    reveal(spec_commit);
    lemma_landing(pre, r);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[rr];
        &&& (req.group as int) < post.shared@.len()
        &&& spec_req_shape(req, post.decls@.len() as int, post.num_indices as int, post.block_size as nat)
        &&& req.state != RequestState::Free ==> {
            &&& req.rec@.len() >= 1
            &&& spec_chain_ok(req, post.block_size as nat)
        }
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
}

/// A filled block the commit publishes holds the content its key over `r2` names.
pub(super) proof fn lemma_commit_fresh_val(pre: Contexts, r: int, c: int, k: int)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
        commit_full(pre, pre.reqs@[r], c, k),
    ensures
        ({
            let p = pre.reqs@[r];
            let decl = pre.decls@[c];
            let r2 = p.steps@[0].record@;
            let key = block_key_spec(pre.computation, c as nat, decl.by_content, decl.after as nat, r2, k, pre.block_size as int);
            &&& p.pval@[c][k] =~= key_content(key, pre.block_size as nat)
            &&& (key.form == KeyForm::Prefix ==> {
                &&& 1 <= key.tokens.len() <= p.steps@[0].committed_pos as int + 1
                &&& key.tokens == p.steps@[0].record@.subrange(0, key.tokens.len() as int)
            })
        }),
{
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    lemma_commit_dev(pre, r, p);
    let decl = pre.decls@[c];
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let b = pre.block_size as int;
    let drec = spec_dev_rec(p);
    assert(pre.decl_ok(decl));
    assert((k + 1) * b <= m);
    assert(k * b >= 0 && k * b + b == (k + 1) * b) by (nonlinear_arith)
        requires k >= 0, b >= 1;
    lemma_block_key_content_match(pre.computation, c as nat, decl.by_content, decl.after as nat, r2, k, b);
    let key = block_key_spec(pre.computation, c as nat, decl.by_content, decl.after as nat, r2, k, b);
    assert forall|j: int| 0 <= j < b implies p.pval@[c][k][j] == key_content(key, b as nat)[j] by {
        let i = k * b + j;
        lemma_block_slot_roundtrip(k, j, b);
        assert(p.tab@[c]@[block_of(i, b)] == Cell::Own);
        assert(i < spec_dev_n(p));
        assert(p.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
            pre.computation, c as nat, decl.by_content, decl.after as nat, drec, i)));
        // The device's record extends `r2` past the position and the `after` after it.
        assert(i + 1 + (decl.after as int) <= r2.len());
        if decl.by_content {
            assert(drec[i] == drec.subrange(0, r2.len() as int)[i]);
        } else {
            let e = i + 1 + decl.after as int;
            assert(drec.subrange(0, e) =~= r2.subrange(0, e)) by {
                assert forall|t: int| 0 <= t < i + 1 + decl.after as int implies drec[t] == r2[t] by {
                    assert(drec.subrange(0, r2.len() as int)[t] == drec[t]);
                };
            };
        }
        assert(pos_content(pre.computation, c as nat, decl.by_content, decl.after as nat, drec, i)
            == pos_content(pre.computation, c as nat, decl.by_content, decl.after as nat, r2, i));
    };
    assert(p.pval@[c][k].len() == b);
}

/// A key the commit leaves a cell of the request mapping is in the group's catalogue.
pub(super) proof fn lemma_commit_has(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
    x: Key,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
        (commit_full(pre, pre.reqs@[r], c, k) && x.0@ == commit_pub_bytes(pre, pre.reqs@[r], c, k))
            || (commit_snap(pre, pre.reqs@[r], snaps, c) && x.0@ == commit_snap_bytes(pre, pre.reqs@[r], c)),
    ensures
        post.has(pre.reqs@[r].group as int, x),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g = p.group as int;
    if commit_full(pre, p, c, k) && x.0@ == commit_pub_bytes(pre, p, c, k) {
        if pre.found(g, x.0@) {
            let y = choose|y: Key| y.0@ == x.0@ && #[trigger] pre.has(g, y);
            lemma_key_ext(x, y);
        } else {
            assert(commit_fresh(pre, p, c, k));
        }
    } else {
        if pre.found(g, x.0@) {
            let y = choose|y: Key| y.0@ == x.0@ && #[trigger] pre.has(g, y);
            lemma_key_ext(x, y);
        } else {
            assert(commit_new_snap(pre, p, snaps, c));
        }
    }
}

/// The commit keeps C3, C4, C10 and the uniqueness of the pool's identities.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_commit_shared_inv(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.shared_inv(),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g = p.group as int;
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let b = pre.block_size as int;
    lemma_landing(pre, r);
    lemma_add_prefixes_props(pre.ever@, r2, (m + 1) as nat);

    // An entry the group had keeps what it was; the others are as `pre`.
    assert forall|gg: int, x: Key| #[trigger] post.has(gg, x) && !(gg == g && !pre.has(g, x)) implies
        pre.has(gg, x) && post.entry(gg, x) == pre.entry(gg, x)
    by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };

    assert forall|gg: int, x: Key| #[trigger] post.has(gg, x) implies {
        let e = post.entry(gg, x);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        if gg == g && !pre.has(g, x) {
            let e = post.entry(g, x);
            if exists|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
                && commit_fresh(pre, p, c, k) && x.0@ == commit_pub_bytes(pre, p, c, k)
                && commit_fresh_entry(pre, p, c, k, #[trigger] post.entry(g, x))
            {
                let (c, k) = choose|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
                    && commit_fresh(pre, p, c, k) && x.0@ == commit_pub_bytes(pre, p, c, k)
                    && commit_fresh_entry(pre, p, c, k, #[trigger] post.entry(g, x));
                lemma_commit_fresh_val(pre, r, c, k);
                let decl = pre.decls@[c];
                let key = block_key_spec(pre.computation, c as nat, decl.by_content, decl.after as nat, r2, k, b);
                assert(e.spec_key() == key);
                if e.form == KeyForm::Prefix {
                    assert(post.ever@.contains(r2.subrange(0, key.tokens.len() as int)));
                }
            } else {
                let c = choose|c: int| 0 <= c < pre.decls@.len() && commit_new_snap(pre, p, snaps, c)
                    && x.0@ == commit_snap_bytes(pre, p, c) && commit_snap_entry(pre, p, c, post.entry(g, x));
                let d = commit_boundary(pre, p);
                lemma_div_floor(m, b);
                assert(d == (m / b) * b);
                assert(1 <= d <= m);
                assert(e.val@ =~= key_content(e.spec_key(), b as nat));
                assert(post.ever@.contains(r2.subrange(0, d)));
            }
        } else {
            assert(pre.has(gg, x));
            assert(post.ever@.contains(pre.entry(gg, x).tokens@) || pre.entry(gg, x).form == KeyForm::Content);
        }
    };

    // A new entry has no identity of the pool, so two that share one are entries of `pre`.
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(!(g1 == g && !pre.has(g, d1)));
        assert(!(g2 == g && !pre.has(g, d2)));
        assert(pre.has(g1, d1) && pre.has(g2, d2));
    };
}

/// What the commit leaves in cell `(c, k)` of the request it keeps running.
pub(super) proof fn lemma_commit_cell(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
        pre.reqs@[r].steps@[0].record@.len() < pre.max_len as int,
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
    ensures
        ({
            let p = pre.reqs@[r];
            let q = post.reqs@[r];
            let b = pre.block_size as int;
            let m = p.steps@[0].committed_pos as int;
            let w = pre.decls@[c].window as int;
            let old_cell = p.tab@[c]@[k];
            let cell = q.tab@[c]@[k];
            &&& pre.decls@[c].kind == Kind::Append ==> {
                &&& cell == Cell::Own ==> {
                    &&& old_cell == Cell::Own
                    &&& k * b < commit_reserved(pre, p, c)
                    &&& !commit_passed(pre, p, c, k)
                    &&& ((k + 1) * b > m || p.no_write || !pre.publishing || (k + 1) * b <= p.n as int || commit_dup(pre, p, c, k))
                }
                &&& (old_cell == Cell::Own && k * b < commit_reserved(pre, p, c) && (k + 1) * b > m) ==> cell == Cell::Own
                &&& cell is Shared ==> {
                    &&& (k + 1) * b <= m
                    &&& w == 0 || (k + 1) * b + w > m
                    &&& post.has(p.group as int, cell->0)
                    &&& (old_cell == cell
                        || (commit_full(pre, p, c, k) && (cell->0).0@ == commit_pub_bytes(pre, p, c, k)))
                }
                &&& (old_cell != Cell::Empty && !commit_passed(pre, p, c, k) && k * b < commit_reserved(pre, p, c))
                    ==> cell != Cell::Empty
            }
            &&& pre.decls@[c].kind == Kind::Overwrite ==> {
                &&& cell != Cell::Own
                &&& cell is Shared ==> post.has(p.group as int, cell->0)
            }
        }),
{
    reveal(spec_commit);
    reveal(commit_kept_dup);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    let b = pre.block_size as int;
    let m = p.steps@[0].committed_pos as int;
    let old_cell = p.tab@[c]@[k];
    let cell = q.tab@[c]@[k];
    assert(commit_cell(pre, p, snaps, adopted, c, k, cell));
    assert(commit_reserved(pre, p, c) >= m);
    assert(k * b + b == (k + 1) * b) by (nonlinear_arith);
    if pre.decls@[c].kind == Kind::Append {
        assert(!commit_snap(pre, p, snaps, c));
        if let Cell::Shared(x) = cell {
            if commit_full(pre, p, c, k) {
                lemma_commit_has(pre, post, r, snaps, adopted, c, k, x);
            } else {
                assert(old_cell == cell);
                assert(!commit_passed(pre, p, c, k));
                assert(pre.has(p.group as int, x));
            }
        }
    } else {
        if let Cell::Shared(x) = cell {
            if commit_snap(pre, p, snaps, c) && (k + 1) * b == commit_boundary(pre, p) {
                lemma_commit_has(pre, post, r, snaps, adopted, c, k, x);
            } else {
                assert(pre.has(p.group as int, x));
            }
        }
    }
}

/// C13 Filled and C14 Windowed of a private block the commit leaves the request it keeps
/// running: a block within the committed positions is a duplicate, one this commit handed the
/// pool or one an earlier commit did, whose key over the record is published and stays so as
/// the record grows; or a block of a request that writes nothing.
pub(super) proof fn lemma_commit_filled(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
        pre.reqs@[r].steps@[0].record@.len() < pre.max_len as int,
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Append,
        0 <= k < pre.num_indices as int,
        post.reqs@[r].tab@[c]@[k] == Cell::Own,
    ensures
        spec_filled_cell(post, post.reqs@[r], c, k),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    lemma_commit_cell(pre, post, r, snaps, adopted, c, k);
    lemma_commit_pubs(pre, p, snaps);
    lemma_commit_skipped(pre, p);
    let b = pre.block_size as int;
    let m = p.steps@[0].committed_pos as int;
    let w = pre.decls@[c].window as int;
    let decl = pre.decls@[c];
    let r2 = p.steps@[0].record@;
    assert(q.n as int == m);
    assert(q.rec@ == r2);
    // The window still reads the block.
    assert(w == 0 || (k + 1) * b + w > m);
    if (k + 1) * b > m || p.no_write {
    } else if (k + 1) * b <= p.n as int {
        // A duplicate an earlier commit kept, or a block kept private while publication was
        // suspended: its key over the record then is in `pubs` or `skipped`, and the step's
        // record extends that record.
        assert(p.tab@[c]@[k] == Cell::Own);
        assert(spec_filled_cell(pre, p, c, k));
        assert(pre.decl_ok(decl));
        assert((k + 1) * b + decl.after as int <= p.rec@.len());
        assert(r2.subrange(0, p.rec@.len() as int) =~= p.rec@);
        lemma_block_digest_extend(pre.computation, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, r2, p.inputs@, k, b as nat);
        assert(spec_own_digest(pre, p, c, k) == spec_own_digest(post, q, c, k));
        assert(pre.pubs@.contains(spec_own_digest(pre, p, c, k))
            || pre.skipped@.contains(spec_own_digest(pre, p, c, k)));
        assert(post.pubs@.contains(spec_own_digest(post, q, c, k))
            || post.skipped@.contains(spec_own_digest(post, q, c, k)));
    } else if !pre.publishing {
        // Filled while publication was suspended: kept private and recorded in `skipped`.
        assert(commit_skipped_cell(pre, p, c, k));
        assert(commit_pub_bytes(pre, p, c, k) == spec_own_digest(post, q, c, k));
        assert(post.skipped@.contains(commit_pub_bytes(pre, p, c, k)));
    } else {
        // A duplicate this commit handed the pool under its key.
        assert(commit_dup(pre, p, c, k));
        assert(commit_pub_bytes(pre, p, c, k) == spec_own_digest(post, q, c, k));
        assert(post.pubs@.contains(commit_pub_bytes(pre, p, c, k)));
    }
}

/// The commit keeps `req_inv`, Filled and Windowed included.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_commit_req_inv(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.req_inv(),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g = p.group as int;
    lemma_landing(pre, r);
    lemma_commit_pubs(pre, p, snaps);
    lemma_commit_skipped(pre, p);
    assert(pre.reqs@[r] == p);

    // The group's catalogue only grows.
    assert forall|gg: int, x: Key| #[trigger] pre.has(gg, x) implies post.has(gg, x) by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };

    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[rr];
        let b = post.block_size as int;
        &&& (req.state == RequestState::Waiting || req.state == RequestState::Running)
            ==> req.rec@.len() < post.max_len as int
        &&& req.state != RequestState::Running ==> {
            &&& req.n == 0
            &&& req.steps@.len() == 0
            &&& spec_cells_released(req, post.block_size as nat)
        }
        &&& req.state == RequestState::Running ==> {
            &&& (req.n as int) < req.rec@.len()
            &&& (req.n as int) < post.max_len as int
            &&& req.steps@.len() <= post.max_in_flight as nat
            &&& spec_upper(req) <= post.max_len as int
            &&& forall|c: int| 0 <= c < post.decls@.len() ==> {
                let d = #[trigger] post.decls@[c];
                &&& d.kind == Kind::Append ==> !req.live@[c] && req.lval@[c].is_none()
                &&& d.kind == Kind::Overwrite ==> req.live@[c] && req.lval@[c].is_some()
            }
            &&& forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Empty => true,
                    Cell::Own => post.decls@[c].kind == Kind::Append
                        && k * b < spec_upper_c(req, post.decls@[c].ahead as nat)
                        && spec_filled_cell(post, req, c, k),
                    Cell::Shared(d) => post.has(req.group as int, d)
                        && (post.decls@[c].kind == Kind::Append ==> {
                            &&& (k + 1) * b <= req.n as int
                            &&& post.decls@[c].window == 0
                                || (k + 1) * b + (post.decls@[c].window as int) > req.n as int
                        }),
                }
            &&& forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                && #[trigger] req.tab@[c]@[k] != Cell::Own ==> req.pval@[c][k] =~= blank_val(post.block_size as nat)
        }
    } by {
        if rr != r {
            let req = post.reqs@[rr];
            assert(req == pre.reqs@[rr]);
            if req.state == RequestState::Running {
                assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
                    match #[trigger] req.tab@[c]@[k] {
                        Cell::Empty => true,
                        Cell::Own => post.decls@[c].kind == Kind::Append
                            && k * (post.block_size as int) < spec_upper_c(req, post.decls@[c].ahead as nat)
                            && spec_filled_cell(post, req, c, k),
                        Cell::Shared(d) => post.has(req.group as int, d)
                            && (post.decls@[c].kind == Kind::Append ==> {
                                &&& (k + 1) * (post.block_size as int) <= req.n as int
                                &&& post.decls@[c].window == 0
                                    || (k + 1) * (post.block_size as int) + (post.decls@[c].window as int) > req.n as int
                            }),
                    }
                by {
                    if let Cell::Shared(d) = req.tab@[c]@[k] {
                        assert(pre.has(req.group as int, d));
                    }
                    if req.tab@[c]@[k] == Cell::Own {
                        // The published and skipped keys only grow.
                        assert(spec_filled_cell(pre, req, c, k));
                        assert(spec_own_digest(pre, req, c, k) == spec_own_digest(post, req, c, k));
                        assert(pre.pubs@.contains(spec_own_digest(pre, req, c, k))
                            ==> post.pubs@.contains(spec_own_digest(post, req, c, k)));
                        assert(pre.skipped@.contains(spec_own_digest(pre, req, c, k))
                            ==> post.skipped@.contains(spec_own_digest(post, req, c, k)));
                    }
                };
            }
        } else if p.steps@[0].record@.len() < pre.max_len as int {
            let q = post.reqs@[r];
            let rest = commit_rest(p);
            lemma_sum_bounds_tail(p.steps@);
            assert(spec_upper(q) <= spec_upper(p));
            assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Empty => true,
                    Cell::Own => post.decls@[c].kind == Kind::Append
                        && k * (post.block_size as int) < spec_upper_c(q, post.decls@[c].ahead as nat)
                        && spec_filled_cell(post, q, c, k),
                    Cell::Shared(d) => post.has(q.group as int, d)
                        && (post.decls@[c].kind == Kind::Append ==> {
                            &&& (k + 1) * (post.block_size as int) <= q.n as int
                            &&& post.decls@[c].window == 0
                                || (k + 1) * (post.block_size as int) + (post.decls@[c].window as int) > q.n as int
                        }),
                }
            by {
                lemma_commit_cell(pre, post, r, snaps, adopted, c, k);
                assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == commit_reserved(pre, p, c));
                if q.tab@[c]@[k] == Cell::Own && pre.decls@[c].kind == Kind::Append {
                    lemma_commit_filled(pre, post, r, snaps, adopted, c, k);
                }
            };
            assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                && #[trigger] q.tab@[c]@[k] != Cell::Own implies q.pval@[c][k] =~= blank_val(post.block_size as nat) by {};
        }
    };
}

/// The commit keeps `step_inv`: C9 and the facts of the steps still in flight.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_commit_step_inv(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.step_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let b = post.block_size as int;
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int
            && step_index(k, req.n as int, spec_upper_c(req, post.decls@[c].ahead as nat), b) ==>
            #[trigger] req.tab@[c]@[k] == Cell::Own
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].placed ==> req.steps@[j].placed
        &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
            let s = #[trigger] req.steps@[j];
            let prev_rec = spec_prev_record(req, j);
            &&& 1 <= s.bound <= post.max_len
            &&& !s.placed ==> s.bound <= s.asked && s.asked <= post.max_len
            &&& s.forwarded ==> s.placed
            &&& !s.forwarded ==> s.out@.len() == 0
            &&& s.forwarded ==> {
                &&& s.base as int == spec_prev_n(req, j)
                &&& s.top as int == s.base as int + s.bound as int
                &&& s.base < s.committed_pos
                &&& s.committed_pos <= s.top
                &&& s.inputs@.len() == s.top as int + 1
                &&& s.record@ =~= prev_rec + s.out@
                &&& (s.committed_pos as int) < s.record@.len()
                &&& s.record@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
            }
        }
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            let q = post.reqs@[r];
            let rest = commit_rest(p);
            let b = pre.block_size as int;
            let m = p.steps@[0].committed_pos as int;
            lemma_sum_bounds_tail(p.steps@);
            assert forall|j: int| 0 <= j < rest.len() implies #[trigger] rest[j] == p.steps@[j + 1] by {};
            assert forall|j: int| 0 <= j < q.steps@.len() implies
                spec_prev_record(q, j) == spec_prev_record(p, j + 1) && spec_prev_n(q, j) == spec_prev_n(p, j + 1)
            by {
                if j > 0 {
                    assert(q.steps@[j - 1] == p.steps@[j]);
                }
            };
            assert forall|j: int| 0 <= j < q.steps@.len() implies {
                let s = #[trigger] q.steps@[j];
                let prev_rec = spec_prev_record(q, j);
                &&& 1 <= s.bound <= post.max_len
                &&& !s.placed ==> s.bound <= s.asked && s.asked <= post.max_len
                &&& s.forwarded ==> s.placed
                &&& !s.forwarded ==> s.out@.len() == 0
                &&& s.forwarded ==> {
                    &&& s.base as int == spec_prev_n(q, j)
                    &&& s.top as int == s.base as int + s.bound as int
                    &&& s.base < s.committed_pos
                    &&& s.committed_pos <= s.top
                    &&& s.inputs@.len() == s.top as int + 1
                    &&& s.record@ =~= prev_rec + s.out@
                    &&& (s.committed_pos as int) < s.record@.len()
                    &&& s.record@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
                }
            } by {
                assert(q.steps@[j] == p.steps@[j + 1]);
            };
            assert forall|i: int, j: int| 0 <= j < i < q.steps@.len() && q.steps@[i].forwarded implies q.steps@[j].forwarded by {
                assert(q.steps@[i] == p.steps@[i + 1] && q.steps@[j] == p.steps@[j + 1]);
            };
            assert forall|i: int, j: int| 0 <= j < i < q.steps@.len() && q.steps@[i].placed implies q.steps@[j].placed by {
                assert(q.steps@[i] == p.steps@[i + 1] && q.steps@[j] == p.steps@[j + 1]);
            };
            // C9: a block the steps still in flight reserve past `m` was reserved past `n` and
            // stays private.
            assert forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int
                && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), b) implies
                #[trigger] q.tab@[c]@[k] == Cell::Own
            by {
                let ahead = pre.decls@[c].ahead as nat;
                assert(spec_upper_c(q, ahead) == commit_reserved(pre, p, c));
                assert(commit_reserved(pre, p, c) <= spec_upper_c(p, ahead));
                assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
                assert(p.tab@[c]@[k] == Cell::Own);
                lemma_commit_cell(pre, post, r, snaps, adopted, c, k);
            };
        }
    };
}

/// Private positions through the device's progress keep their recorded content across a commit:
/// every position cleared lies past the device's progress, and any block still private after
/// the commit was already private before it.
#[verifier::spinoff_prover]
proof fn lemma_commit_content_own(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
        post.reqs@[r].state == RequestState::Running,
    ensures
        ({
            let q = post.reqs@[r];
            let dn = spec_dev_n(q);
            let drec = spec_dev_rec(q);
            let b = post.block_size as int;
            forall|c: int, i: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && #[trigger] q.tab@[c]@[block_of(i, b)] == Cell::Own ==>
                q.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                    post.computation,
                    c as nat,
                    post.decls@[c].by_content,
                    post.decls@[c].after as nat,
                    drec,
                    i,
                ))
        }),
{
    reveal(spec_commit);
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let s = p.steps@[0];
    let m = s.committed_pos as int;
    let b = pre.block_size as int;
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    lemma_commit_dev(pre, r, q);
    let dn = spec_dev_n(p);
    let drec = spec_dev_rec(p);
    assert(spec_dev_n(q) == dn && spec_dev_rec(q) == drec);

    assert forall|c: int, i: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= i < dn
        && #[trigger] q.tab@[c]@[block_of(i, b)] == Cell::Own implies
        q.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
            pre.computation,
            c as nat,
            pre.decls@[c].by_content,
            pre.decls@[c].after as nat,
            drec,
            i,
        ))
    by {
        let k = block_of(i, b);
        let j = slot_of(i, b);
        assert(i < pre.max_len as int);
        lemma_div_mod_bounds(i, b, pre.max_len as int, ((pre.max_len as int) + b - 1) / b);
        assert(k < pre.num_indices as int) by (nonlinear_arith)
            requires k * b <= i, i < pre.max_len as int, pre.max_len as int <= pre.num_indices as int * b, b >= 1;
        lemma_commit_cell(pre, post, r, snaps, adopted, c, k);
        assert(p.tab@[c]@[k] == Cell::Own);
        let ahead = pre.decls@[c].ahead as nat;
        assert(spec_written_max(m, commit_rest(p), ahead) >= dn);
        assert(!commit_clear(pre, p, c, k, j));
        assert(q.pval@[c][k][j] == p.pval@[c][k][j]);
    };
}

/// Every shared block held by the landing request after the commit is keyed over `q.rec@` (`r2`),
/// either newly published over `r2` or previously held over `p.rec@` which `r2` extends.
#[verifier::spinoff_prover]
proof fn lemma_commit_content_shared(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
        post.reqs@[r].state == RequestState::Running,
    ensures
        ({
            let q = post.reqs@[r];
            forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int ==>
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == spec_block_digest(
                        post.computation,
                        c as nat,
                        post.decls@[c].by_content,
                        post.decls@[c].after as nat,
                        q.salt@,
                        q.rec@, q.inputs@,
                        k,
                        post.block_size as nat,
                    ),
                    _ => true,
                }
        }),
{
    reveal(spec_commit);
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let r2 = p.steps@[0].record@;
    let b = pre.block_size as int;
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);

    assert forall|c: int, k: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= k < post.num_indices as int implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Shared(d) => d.0@ == spec_block_digest(
                pre.computation,
                c as nat,
                pre.decls@[c].by_content,
                pre.decls@[c].after as nat,
                q.salt@,
                r2,
                p.inputs@,
                k,
                pre.block_size as nat,
            ),
            _ => true,
        }
    by {
        lemma_commit_cell(pre, post, r, snaps, adopted, c, k);
        if let Cell::Shared(d) = q.tab@[c]@[k] {
            if p.tab@[c]@[k] == q.tab@[c]@[k] {
                // A block it held: keyed over the old record, which `r2` extends past it.
                let decl = pre.decls@[c];
                assert(pre.decl_ok(decl));
                assert((k + 1) * b <= p.n as int);
                assert(k >= 0);
                assert(r2.subrange(0, p.rec@.len() as int) =~= p.rec@);
                lemma_block_digest_extend(
                    pre.computation, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, r2, p.inputs@, k, b as nat);
            }
        }
    };
}

/// The commit keeps `content_inv`: the request it keeps running has the same device progress,
/// the positions it clears lie past it, and a block it maps is keyed over `r2`.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_commit_content_inv(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.content_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        let b = post.block_size as int;
        &&& forall|c: int, i: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= i < dn
            && #[trigger] req.tab@[c]@[block_of(i, b)] == Cell::Own ==>
            req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                post.computation,
                c as nat,
                post.decls@[c].by_content,
                post.decls@[c].after as nat,
                drec,
                i,
            ))
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int ==>
            match #[trigger] req.tab@[c]@[k] {
                Cell::Shared(d) => d.0@ == spec_block_digest(
                    post.computation,
                    c as nat,
                    post.decls@[c].by_content,
                    post.decls@[c].after as nat,
                    req.salt@,
                    req.rec@, req.inputs@,
                    k,
                    post.block_size as nat,
                ),
                _ => true,
            }
        &&& forall|c: int|
            0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Overwrite ==>
            #[trigger] req.lval@[c] == Some(state_at(post.computation, c as nat, drec, dn))
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            let q = post.reqs@[r];
            lemma_commit_dev(pre, r, q);
            lemma_commit_content_own(pre, post, r, snaps, adopted);
            lemma_commit_content_shared(pre, post, r, snaps, adopted);
        }
    };
}

/// The commit keeps `retained_inv` (C2): what the window reads at `m` was held at `n`, or
/// reserved past it.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_commit_retained_inv(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps, adopted),
    ensures
        post.retained_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::retained_inv);
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        forall|c: int, i: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= i < req.n as int
            && reads_pos(post.decls@[c].window as nat, req.n as nat, i as nat) ==>
            #[trigger] req.tab@[c]@[block_of(i, post.block_size as int)] != Cell::Empty
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            let q = post.reqs@[r];
            let b = pre.block_size as int;
            let m = p.steps@[0].committed_pos as int;
            assert forall|c: int, i: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= i < q.n as int
                && reads_pos(post.decls@[c].window as nat, q.n as nat, i as nat) implies
                #[trigger] q.tab@[c]@[block_of(i, b)] != Cell::Empty
            by {
                let k = block_of(i, b);
                let w = pre.decls@[c].window as int;
                let ahead = pre.decls@[c].ahead as nat;
                lemma_div_mod_bounds(i, b, pre.max_len as int, ((pre.max_len as int) + b - 1) / b);
                assert(k * b <= i < (k + 1) * b);
                assert(pre.max_len as int <= pre.num_indices as int * b);
                assert(k < pre.num_indices as int) by (nonlinear_arith)
                    requires k * b <= i, i < pre.max_len as int, pre.max_len as int <= pre.num_indices as int * b, b >= 1;
                lemma_commit_cell(pre, post, r, snaps, adopted, c, k);
                assert(!commit_passed(pre, p, c, k));
                assert(commit_reserved(pre, p, c) >= m);
                if i < p.n as int {
                    assert(reads_pos(w as nat, p.n as nat, i as nat));
                    assert(p.tab@[c]@[block_of(i, b)] != Cell::Empty);
                } else {
                    assert(spec_upper_c(p, ahead) >= spec_upper(p));
                    assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
                    assert(p.tab@[c]@[k] == Cell::Own);
                }
            };
        }
    };
}

} // verus!
