//! The group's catalogue as the commit walks the cells: what it maps at each cell, from the
//! walk's start through each advance, publication and snapshot.

// The commit's imports and its facts.
use super::*;

verus! {

/// Before any cell is walked the catalogue is the group's.
pub(super) proof fn lemma_map_at_start(pre: Contexts, p: Request, snaps: Seq<usize>)
    requires
        (p.group as int) < pre.shared@.len(),
    ensures
        commit_map_at(pre, p, snaps, pre.shared@[p.group as int].map_view(), 0, 0),
{
    reveal(commit_map_at);
}

/// A key the catalogue walked so far lacks is no key the group had.
pub(super) proof fn lemma_map_at_absent(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
    d: Key,
)
    requires
        commit_map_at(pre, p, snaps, map, c, k),
        !map.contains_key(d),
    ensures
        !pre.found(p.group as int, d.0@),
{
    reveal(commit_map_at);
    if pre.found(p.group as int, d.0@) {
        let y = choose|y: Key| y.0@ == d.0@ && #[trigger] pre.has(p.group as int, y);
        lemma_key_ext(y, d);
        assert(map.contains_key(y));
    }
}

/// The catalogue is unchanged while the commit walks from `(c, k)` to `(c1, k1)` cells that
/// add no key it lacks.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_map_at_advance(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
    c1: int,
    k1: int,
)
    requires
        commit_map_at(pre, p, snaps, map, c, k),
        c < c1 || (c == c1 && k <= k1),
        forall|c2: int, k2: int|
            0 <= c2 < pre.decls@.len() && 0 <= k2 < pre.num_indices as int
            && !commit_before(c2, k2, c, k) && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) ==>
            exists|y: Key| map.contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2),
        forall|c2: int|
            0 <= c2 < pre.decls@.len() && c <= c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2) ==>
            exists|y: Key| map.contains_key(y) && y.0@ == commit_snap_bytes(pre, p, c2),
    ensures
        commit_map_at(pre, p, snaps, map, c1, k1),
{
    // Only the catalogue's shape matters here: the cells' freshness, digests and entries stay
    // opaque atoms, so the solver does not unfold the request's record behind them.
    hide(commit_fresh);
    hide(commit_new_snap);
    hide(commit_pub_bytes);
    hide(commit_snap_bytes);
    hide(commit_fresh_entry);
    hide(commit_snap_entry);
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    assert forall|x: Key| #[trigger] map.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    by {
        if exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
        {
            let (c2, k2) = choose|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2);
            if !commit_before(c2, k2, c, k) {
                let y = choose|y: Key| map.contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2);
                lemma_key_ext(x, y);
            }
        }
        if exists|c2: int|
            0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)
        {
            let c2 = choose|c2: int|
                0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2);
            if c2 >= c {
                let y = choose|y: Key| map.contains_key(y) && y.0@ == commit_snap_bytes(pre, p, c2);
                lemma_key_ext(x, y);
            }
        }
    };
    assert forall|x: Key| #[trigger] map.contains_key(x) && !pre.has(g, x) implies (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, map[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x])))
    by {
        if exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, map[x])
        {
            let (c2, k2) = choose|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map[x]);
            assert(commit_before(c2, k2, c1, k1));
        } else {
            let c2 = choose|c2: int|
                0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x]);
            assert(c2 < c1);
        }
    };
}

/// Publishing the fresh filled block `(c, k)` under `d` walks it.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_map_at_publish(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, k),
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
        !map.contains_key(d),
        commit_fresh(pre, p, c, k),
        d.0@ == commit_pub_bytes(pre, p, c, k),
        commit_fresh_entry(pre, p, c, k, e),
    ensures
        commit_map_at(pre, p, snaps, map.insert(d, e), c, k + 1),
{
    // Only the catalogue's shape matters here: the cells' freshness, digests and entries stay
    // opaque atoms, so the solver does not unfold the request's record behind them.
    hide(commit_fresh);
    hide(commit_new_snap);
    hide(commit_pub_bytes);
    hide(commit_snap_bytes);
    hide(commit_fresh_entry);
    hide(commit_snap_entry);
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let m2 = map.insert(d, e);

    // A fresh block's digest is one the group lacks (`commit_fresh`), so `d` is no key it has.
    assert(!pre.has(g, d)) by {
        reveal(commit_fresh);
    };
    assert forall|x: Key| #[trigger] m2.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    by {
        if x == d {
            assert(commit_before(c, k, c, k + 1));
        } else if exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
        {
            let (c2, k2) = choose|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2);
            if c2 == c && k2 == k {
                lemma_key_ext(x, d);
            } else {
                assert(commit_before(c2, k2, c, k));
            }
        }
    };
    assert forall|x: Key| pre.has(g, x) implies #[trigger] m2[x] == pre.entry(g, x) by {
        assert(x != d);
    };
    assert forall|x: Key| #[trigger] m2.contains_key(x) && !pre.has(g, x) implies (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, m2[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, m2[x])))
    by {
        if x == d {
            assert(commit_before(c, k, c, k + 1));
            assert(m2[x] == e);
        } else {
            assert(m2[x] == map[x]);
            if exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map[x])
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
                    && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                    && commit_fresh_entry(pre, p, c2, k2, map[x]);
                assert(commit_before(c2, k2, c, k + 1));
            }
        }
    };
}

/// The keys of the catalogue once the new snapshot of overwritten context `c` is taken under
/// `d`: the first conjunct of `commit_map_at` at `(c + 1, 0)`.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_map_at_snapshot_keys(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, 0),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Overwrite,
        !map.contains_key(d),
        commit_new_snap(pre, p, snaps, c),
        d.0@ == commit_snap_bytes(pre, p, c),
        commit_snap_entry(pre, p, c, e),
    ensures
        forall|x: Key| #[trigger] map.insert(d, e).contains_key(x) <==> (
            pre.has(p.group as int, x)
            || (exists|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() as int && 0 <= k2 < pre.num_indices as int
                && commit_before(c2, k2, c + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
            || (exists|c2: int|
                0 <= c2 < pre.decls@.len() as int && c2 < c + 1
                && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2))),
{
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let m2 = map.insert(d, e);
    assert(!pre.has(g, d));
    assert forall|x: Key| #[trigger] m2.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    by {
        if x != d {
            if exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
                    && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2);
                assert(c2 != c);
                assert(commit_before(c2, k2, c, 0));
            }
            if exists|c2: int|
                0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2)
            {
                let c2 = choose|c2: int|
                    0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
                    && x.0@ == commit_snap_bytes(pre, p, c2);
                if c2 == c {
                    lemma_key_ext(x, d);
                }
            }
        }
    };
}

/// The entries the catalogue gains once the new snapshot of overwritten context `c` is taken
/// under `d`: the third conjunct of `commit_map_at` at `(c + 1, 0)`.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_map_at_snapshot_entries(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, 0),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Overwrite,
        !map.contains_key(d),
        commit_new_snap(pre, p, snaps, c),
        d.0@ == commit_snap_bytes(pre, p, c),
        commit_snap_entry(pre, p, c, e),
    ensures
        forall|x: Key| #[trigger] map.insert(d, e).contains_key(x) && !pre.has(p.group as int, x) ==> (
            (exists|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() as int && 0 <= k2 < pre.num_indices as int
                && commit_before(c2, k2, c + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map.insert(d, e)[x]))
            || (exists|c2: int|
                0 <= c2 < pre.decls@.len() as int && c2 < c + 1
                && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2)
                && commit_snap_entry(pre, p, c2, map.insert(d, e)[x]))),
{
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let m2 = map.insert(d, e);
    assert forall|x: Key| #[trigger] m2.contains_key(x) && !pre.has(g, x) implies (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, m2[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, m2[x])))
    by {
        if x == d {
            assert(m2[x] == e);
        } else {
            assert(m2[x] == map[x]);
            if exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map[x])
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, 0)
                    && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                    && commit_fresh_entry(pre, p, c2, k2, map[x]);
                assert(commit_before(c2, k2, c + 1, 0));
            } else {
                let c2 = choose|c2: int|
                    0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
                    && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x]);
                assert(c2 < c + 1);
            }
        }
    };
}

/// Taking the new snapshot of overwritten context `c` under `d` walks the context.
///
/// Each conjunct of `commit_map_at` that needs the walk is proved by its own lemma in its own
/// solver: proved together, the byte comparisons of both conjuncts' keys with the snapshot and
/// fresh-block digests instantiate the sequence and array axioms against each other, a search
/// whose cost depends on the queries the solver ran before it.
pub(super) proof fn lemma_map_at_snapshot(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, 0),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Overwrite,
        !map.contains_key(d),
        commit_new_snap(pre, p, snaps, c),
        d.0@ == commit_snap_bytes(pre, p, c),
        commit_snap_entry(pre, p, c, e),
    ensures
        commit_map_at(pre, p, snaps, map.insert(d, e), c + 1, 0),
{
    lemma_map_at_snapshot_keys(pre, p, snaps, map, c, d, e);
    lemma_map_at_snapshot_entries(pre, p, snaps, map, c, d, e);
    reveal(commit_map_at);
    let g = p.group as int;
    let m2 = map.insert(d, e);
    assert(!pre.has(g, d));
    assert forall|x: Key| pre.has(g, x) implies #[trigger] m2[x] == pre.entry(g, x) by {
        assert(x != d);
    };
}

} // verus!
