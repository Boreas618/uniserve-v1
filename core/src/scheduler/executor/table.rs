//! A rank's device block table: the positions a rank maps, each to the buffer-pool unit it holds,
//! kept sorted by position with each position once, and its map view (`spec_table_map`), which
//! `KvExecutor.tla` states as a function from positions to units.

// The executor's imports and types.
use super::*;

verus! {

/// Sorted unique-key device block table (`Position -> Unit`).
pub(super) open spec fn table_sorted(entries: Seq<(Position, Unit)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < entries.len() ==> entries[i].0 < entries[j].0
}

/// Abstract map view of a rank's device block table.
pub open spec fn spec_table_map(entries: Seq<(Position, Unit)>) -> Map<Position, Unit> {
    Map::new(
        entries.map_values(|p: (Position, Unit)| p.0).to_set(),
        |p: Position| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == p;
            entries[i].1
        },
    )
}

proof fn lemma_table_map_at(entries: Seq<(Position, Unit)>, idx: int)
    requires
        table_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        spec_table_map(entries).dom().contains(entries[idx].0),
        spec_table_map(entries)[entries[idx].0] == entries[idx].1,
{
    let p = entries[idx].0;
    assert(entries.map_values(|e: (Position, Unit)| e.0)[idx] == p);
    assert(spec_table_map(entries).dom().contains(p));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == p;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

proof fn lemma_table_dom_index(entries: Seq<(Position, Unit)>, pos: Position)
    requires
        spec_table_map(entries).dom().contains(pos),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == pos,
{
    let ks = entries.map_values(|e: (Position, Unit)| e.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == pos;
    assert(entries[i].0 == pos);
}

proof fn lemma_table_set_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    idx: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == pos,
        new_e =~= old_e.update(idx, (pos, unit)),
    ensures
        table_sorted(new_e),
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    let target = spec_table_map(old_e).insert(pos, unit);
    assert(table_sorted(new_e));
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == pos {
                lemma_table_map_at(new_e, idx);
            } else {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_table_map_at(new_e, j);
            }
        }
        if spec_table_map(new_e).dom().contains(k) {
            lemma_table_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_table_map_at(old_e, j);
        }
    };
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) implies
        spec_table_map(new_e)[k] == target[k]
    by {
        lemma_table_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_table_map_at(new_e, j);
        lemma_table_map_at(old_e, j);
    };
}

/// Inserting `(pos, unit)` at its sorted index `ins` keeps the table sorted.
proof fn lemma_table_insert_sorted(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    ins: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < pos,
        forall|i: int| ins <= i < old_e.len() ==> pos < old_e[i].0,
        new_e =~= old_e.insert(ins, (pos, unit)),
    ensures
        table_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        if b < ins {
            assert(new_e[a] == old_e[a]);
            assert(new_e[b] == old_e[b]);
        } else if a > ins {
            assert(new_e[a] == old_e[a - 1]);
            assert(new_e[b] == old_e[b - 1]);
        } else if b == ins {
            assert(new_e[a] == old_e[a]);
        } else if a == ins {
            assert(new_e[b] == old_e[b - 1]);
        } else {
            assert(new_e[a] == old_e[a]);
            assert(new_e[b] == old_e[b - 1]);
            assert(old_e[a].0 < pos);
            assert(pos < old_e[b - 1].0);
        }
    };
}

/// Inserting `(pos, unit)` at index `ins` of a table that stays sorted inserts `pos -> unit`
/// into its map view.
///
/// Both tables' order and map view are hidden: every fact the proof uses about them comes from
/// [`lemma_table_map_at`] and [`lemma_table_dom_index`] at the indices named below. Unfolded,
/// the quadratic order quantifier of both tables and the `choose` of each map view instantiate
/// against every index term of the query, a search whose cost depends on the queries the solver
/// ran before it in the module.
proof fn lemma_table_insert_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    ins: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        table_sorted(new_e),
        0 <= ins <= old_e.len(),
        new_e =~= old_e.insert(ins, (pos, unit)),
    ensures
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    hide(table_sorted);
    hide(spec_table_map);
    let n = old_e.len();
    let old_m = spec_table_map(old_e);
    let new_m = spec_table_map(new_e);
    let target = old_m.insert(pos, unit);
    lemma_table_map_at(new_e, ins);
    assert forall|k: Position| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if k != pos {
            if old_m.dom().contains(k) {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                // Entry `j` of `old_e` is entry `j` of `new_e` below `ins` and `j + 1` from it on.
                let nj = if j < ins { j } else { j + 1 };
                assert(new_e[nj] == old_e[j]);
                lemma_table_map_at(new_e, nj);
            }
            if new_m.dom().contains(k) {
                lemma_table_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                // `new_e[ins]` holds `pos`, so `j` maps back to `j` or `j - 1` of `old_e`.
                let oj = if j < ins { j } else { j - 1 };
                assert(new_e[j] == old_e[oj]);
                lemma_table_map_at(old_e, oj);
            }
        }
    };
    assert forall|k: Position| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        if k != pos {
            lemma_table_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
            let oj = if j < ins { j } else { j - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_table_map_at(new_e, j);
            lemma_table_map_at(old_e, oj);
        }
    };
    assert(new_m =~= target);
}

fn table_search(entries: &Vec<(Position, Unit)>, pos: Position) -> (res: Result<usize, usize>)
    requires
        table_sorted(entries@),
    ensures
        match res {
            Ok(idx) => idx < entries@.len() && entries@[idx as int].0 == pos,
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < pos
                &&& forall|i: int| ins <= i < entries@.len() ==> pos < entries@[i].0
                &&& !spec_table_map(entries@).dom().contains(pos)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            table_sorted(entries@),
            forall|i: int| 0 <= i < lo ==> entries@[i].0 < pos,
            forall|i: int| hi <= i < entries@.len() ==> pos < entries@[i].0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = entries[mid].0;
        if k < pos {
            lo = mid + 1;
        } else if k > pos {
            hi = mid;
        } else {
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < entries@.len() implies entries@[i].0 != pos by {
            if i < lo {
                assert(entries@[i].0 < pos);
            } else {
                assert(pos < entries@[i].0);
            }
        };
    }
    Err(lo)
}

pub(super) fn clone_table(src: &Vec<(Position, Unit)>) -> (res: Vec<(Position, Unit)>)
    ensures
        res@ =~= src@,
{
    let n = src.len();
    let mut out: Vec<(Position, Unit)> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases n - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

pub(super) fn table_insert(entries: &mut Vec<(Position, Unit)>, pos: Position, unit: Unit)
    requires
        table_sorted(old(entries)@),
    ensures
        table_sorted(final(entries)@),
        spec_table_map(final(entries)@) =~= spec_table_map(old(entries)@).insert(pos, unit),
{
    match table_search(entries, pos) {
        Ok(idx) => {
            entries.set(idx, (pos, unit));
            proof {
                lemma_table_set_map(old(entries)@, entries@, idx as int, pos, unit);
            }
        }
        Err(ins) => {
            entries.insert(ins, (pos, unit));
            proof {
                lemma_table_insert_sorted(old(entries)@, entries@, ins as int, pos, unit);
                lemma_table_insert_map(old(entries)@, entries@, ins as int, pos, unit);
            }
        }
    }
}

pub(super) fn table_remove(entries: &mut Vec<(Position, Unit)>, pos: Position)
    requires
        table_sorted(old(entries)@),
    ensures
        table_sorted(final(entries)@),
        spec_table_map(final(entries)@) =~= spec_table_map(old(entries)@).remove(pos),
{
    if let Ok(idx) = table_search(entries, pos) {
        let _ = entries.remove(idx);
        proof {
            let n = old(entries)@.len();
            assert(table_sorted(entries@)) by {
                assert forall|a: int, b: int| 0 <= a < b < entries@.len() implies
                    entries@[a].0 < entries@[b].0
                by {
                    let oa = if a < idx as int { a } else { a + 1 };
                    let ob = if b < idx as int { b } else { b + 1 };
                    assert(entries@[a] == old(entries)@[oa]);
                    assert(entries@[b] == old(entries)@[ob]);
                };
            };
            assert forall|k: Position|
                spec_table_map(entries@).dom().contains(k) <==>
                    spec_table_map(old(entries)@).remove(pos).dom().contains(k)
            by {
                if spec_table_map(entries@).dom().contains(k) {
                    let j = choose|j: int| 0 <= j < entries@.len() && entries@[j].0 == k;
                    let oj = if j < idx as int { j } else { j + 1 };
                    assert(old(entries)@[oj].0 == k);
                    if oj < idx as int {
                        assert(old(entries)@[oj].0 < old(entries)@[idx as int].0);
                    } else {
                        assert(old(entries)@[idx as int].0 < old(entries)@[oj].0);
                    }
                    lemma_table_map_at(old(entries)@, oj);
                }
                if spec_table_map(old(entries)@).remove(pos).dom().contains(k) {
                    let oj = choose|oj: int| 0 <= oj < n && old(entries)@[oj].0 == k;
                    assert(oj != idx as int);
                    let j = if oj < idx as int { oj } else { oj - 1 };
                    lemma_table_map_at(entries@, j);
                }
            };
            assert forall|k: Position| spec_table_map(entries@).dom().contains(k) implies
                spec_table_map(entries@)[k] == spec_table_map(old(entries)@).remove(pos)[k]
            by {
                let j = choose|j: int| 0 <= j < entries@.len() && entries@[j].0 == k;
                let oj = if j < idx as int { j } else { j + 1 };
                lemma_table_map_at(entries@, j);
                lemma_table_map_at(old(entries)@, oj);
            };
        }
    } else {
        proof {
            assert(spec_table_map(old(entries)@).remove(pos) =~= spec_table_map(old(entries)@));
        }
    }
}

} // verus!
