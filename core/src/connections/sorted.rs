//! Sorted-`Vec` maps of the machine's listeners, connections and accept flights: lookup,
//! insertion and removal by identity, and the lemmas relating each `Vec` to the map it views.

// The machine's imports, types and specification.
use super::*;

verus! {

pub(super) open spec fn listeners_sorted(s: Seq<ListenerId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i] < s[j]
}

pub(super) open spec fn entries_sorted<V>(s: Seq<(ConnId, V)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i].0 < s[j].0
}

pub(super) open spec fn entries_to_map<V>(entries: Seq<(ConnId, V)>) -> Map<ConnId, V> {
    Map::new(
        entries.map_values(|p: (ConnId, V)| p.0).to_set(),
        |id: ConnId| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
            entries[i].1
        },
    )
}

pub(super) proof fn lemma_entries_map_at<V>(entries: Seq<(ConnId, V)>, idx: int)
    requires
        entries_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        entries_to_map(entries).dom().contains(entries[idx].0),
        entries_to_map(entries)[entries[idx].0] == entries[idx].1,
{
    let id = entries[idx].0;
    assert(entries.map_values(|p: (ConnId, V)| p.0)[idx] == id);
    assert(entries_to_map(entries).dom().contains(id));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

pub(super) proof fn lemma_entries_dom_index<V>(entries: Seq<(ConnId, V)>, id: ConnId)
    requires
        entries_to_map(entries).dom().contains(id),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == id,
{
    let ks = entries.map_values(|p: (ConnId, V)| p.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
    assert(entries[i].0 == id);
}

pub(super) proof fn lemma_entries_map_absent<V>(entries: Seq<(ConnId, V)>, id: ConnId)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 != id,
    ensures
        !entries_to_map(entries).dom().contains(id),
{
    let ks = entries.map_values(|p: (ConnId, V)| p.0);
    if entries_to_map(entries).dom().contains(id) {
        let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
        assert(entries[i].0 == id);
    }
}

pub(super) fn listener_search(items: &Vec<ListenerId>, id: ListenerId) -> (res: Result<usize, usize>)
    requires
        listeners_sorted(items@),
    ensures
        match res {
            Ok(idx) => idx < items@.len() && items@[idx as int] == id && items@.to_set().contains(id),
            Err(ins) => {
                &&& ins <= items@.len()
                &&& forall|i: int| 0 <= i < ins ==> items@[i] < id
                &&& forall|i: int| ins <= i < items@.len() ==> id < items@[i]
                &&& !items@.to_set().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = items.len();
    while lo < hi
        invariant
            lo <= hi <= items@.len(),
            listeners_sorted(items@),
            forall|i: int| 0 <= i < lo ==> items@[i] < id,
            forall|i: int| hi <= i < items@.len() ==> id < items@[i],
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = items[mid];
        if k < id {
            lo = mid + 1;
        } else if k > id {
            hi = mid;
        } else {
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < items@.len() implies items@[i] != id by {
            if i < lo {
                assert(items@[i] < id);
            } else {
                assert(id < items@[i]);
            }
        };
    }
    Err(lo)
}

pub(super) fn listener_insert_sorted(items: &mut Vec<ListenerId>, id: ListenerId)
    requires
        listeners_sorted(old(items)@),
    ensures
        listeners_sorted(final(items)@),
        final(items)@.to_set() =~= old(items)@.to_set().insert(id),
{
    if let Err(ins) = listener_search(items, id) {
        items.insert(ins, id);
        proof {
            let n = old(items)@.len();
            assert(listeners_sorted(items@)) by {
                assert forall|a: int, b: int| 0 <= a < b < items@.len() implies
                    items@[a] < items@[b]
                by {
                    if b < ins as int {
                        assert(items@[a] == old(items)@[a]);
                        assert(items@[b] == old(items)@[b]);
                    } else if a > ins as int {
                        assert(items@[a] == old(items)@[a - 1]);
                        assert(items@[b] == old(items)@[b - 1]);
                    } else if b == ins as int {
                        assert(items@[a] == old(items)@[a]);
                    } else if a == ins as int {
                        assert(items@[b] == old(items)@[b - 1]);
                    } else {
                        assert(items@[a] == old(items)@[a]);
                        assert(items@[b] == old(items)@[b - 1]);
                        assert(old(items)@[a] < id);
                        assert(id < old(items)@[b - 1]);
                    }
                };
            };
            assert forall|x: ListenerId|
                items@.to_set().contains(x) <==> old(items)@.to_set().insert(id).contains(x)
            by {
                if x == id {
                    assert(items@[ins as int] == id);
                } else if old(items)@.to_set().contains(x) {
                    let j = choose|j: int| 0 <= j < n && old(items)@[j] == x;
                    if j < ins as int {
                        assert(items@[j] == x);
                    } else {
                        assert(items@[j + 1] == x);
                    }
                } else if items@.to_set().contains(x) {
                    let j = choose|j: int| 0 <= j < n + 1 && items@[j] == x;
                    if j < ins as int {
                        assert(old(items)@[j] == x);
                    } else {
                        assert(old(items)@[j - 1] == x);
                    }
                }
            };
        }
    }
}

/// Deduplicates and sorts a listener list in strictly ascending order.
pub(super) fn sort_listeners(listeners: Vec<ListenerId>) -> (sorted: Vec<ListenerId>)
    ensures
        listeners_sorted(sorted@),
        sorted@.to_set() =~= listeners@.to_set(),
{
    let mut sorted: Vec<ListenerId> = Vec::with_capacity(listeners.len());
    let mut i: usize = 0;
    while i < listeners.len()
        invariant
            i <= listeners@.len(),
            listeners_sorted(sorted@),
            sorted@.to_set() =~= listeners@.subrange(0, i as int).to_set(),
        decreases listeners@.len() - i,
    {
        let lid = listeners[i];
        listener_insert_sorted(&mut sorted, lid);
        proof {
            let next_sub = listeners@.subrange(0, (i + 1) as int);
            let prev_sub = listeners@.subrange(0, i as int);
            assert(next_sub =~= prev_sub.push(lid));
            assert forall|x: ListenerId|
                next_sub.to_set().contains(x) <==> prev_sub.to_set().insert(lid).contains(x)
            by {
                if next_sub.to_set().contains(x) {
                    let k = choose|k: int| 0 <= k < next_sub.len() && next_sub[k] == x;
                    if k < i as int {
                        assert(prev_sub[k] == x);
                    }
                }
                if prev_sub.to_set().contains(x) {
                    let k = choose|k: int| 0 <= k < prev_sub.len() && prev_sub[k] == x;
                    assert(next_sub[k] == x);
                }
                if x == lid {
                    assert(next_sub[i as int] == lid);
                }
            };
        }
        i += 1;
    }
    proof {
        assert(listeners@.subrange(0, listeners@.len() as int) =~= listeners@);
    }
    sorted
}

/// Checks whether a listener list is strictly ascending.
pub(super) fn listeners_check_sorted(items: &Vec<ListenerId>) -> (ok: bool)
    ensures
        ok <==> listeners_sorted(items@),
{
    let n = items.len();
    if n <= 1 {
        return true;
    }
    let last = n - 1;
    let mut i: usize = 0;
    while i < last
        invariant
            last == n - 1,
            n == items@.len(),
            i <= last,
            forall|a: int, b: int| 0 <= a < b <= i ==> items@[a] < items@[b],
        decreases last - i,
    {
        if items[i] >= items[i + 1] {
            return false;
        }
        i += 1;
    }
    true
}

/// Checks whether a `(ConnId, V)` table is strictly ascending by key.
pub(super) fn entries_check_sorted<V>(entries: &Vec<(ConnId, V)>) -> (ok: bool)
    ensures
        ok <==> entries_sorted(entries@),
{
    let n = entries.len();
    if n <= 1 {
        return true;
    }
    let last = n - 1;
    let mut i: usize = 0;
    while i < last
        invariant
            last == n - 1,
            n == entries@.len(),
            i <= last,
            forall|a: int, b: int| 0 <= a < b <= i ==> entries@[a].0 < entries@[b].0,
        decreases last - i,
    {
        if entries[i].0 >= entries[i + 1].0 {
            return false;
        }
        i += 1;
    }
    true
}

pub(super) fn entries_search<V>(entries: &Vec<(ConnId, V)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        entries_sorted(entries@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < entries@.len()
                &&& entries@[idx as int].0 == id
                &&& entries_to_map(entries@).dom().contains(id)
                &&& entries_to_map(entries@)[id] == entries@[idx as int].1
            }
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < id
                &&& forall|i: int| ins <= i < entries@.len() ==> id < entries@[i].0
                &&& !entries_to_map(entries@).dom().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            entries_sorted(entries@),
            forall|i: int| 0 <= i < lo ==> entries@[i].0 < id,
            forall|i: int| hi <= i < entries@.len() ==> id < entries@[i].0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = entries[mid].0;
        if k < id {
            lo = mid + 1;
        } else if k > id {
            hi = mid;
        } else {
            proof {
                lemma_entries_map_at(entries@, mid as int);
            }
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < entries@.len() implies entries@[i].0 != id by {
            if i < lo {
                assert(entries@[i].0 < id);
            } else {
                assert(id < entries@[i].0);
            }
        };
        lemma_entries_map_absent(entries@, id);
    }
    Err(lo)
}

pub(super) proof fn lemma_entries_set_map<V>(
    old_e: Seq<(ConnId, V)>,
    new_e: Seq<(ConnId, V)>,
    idx: int,
    id: ConnId,
    val: V,
)
    requires
        entries_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, val)),
    ensures
        entries_sorted(new_e),
        entries_to_map(new_e) =~= entries_to_map(old_e).insert(id, val),
{
    assert(entries_sorted(new_e));
    let target = entries_to_map(old_e).insert(id, val);
    assert forall|k: ConnId| entries_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_entries_map_at(new_e, idx);
            } else {
                lemma_entries_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_entries_map_at(new_e, j);
            }
        }
        if entries_to_map(new_e).dom().contains(k) {
            lemma_entries_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_entries_map_at(old_e, j);
        }
    };
    assert forall|k: ConnId| entries_to_map(new_e).dom().contains(k) implies
        entries_to_map(new_e)[k] == target[k]
    by {
        lemma_entries_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_entries_map_at(new_e, j);
        lemma_entries_map_at(old_e, j);
    };
}

pub(super) proof fn lemma_entries_insert_map<V>(
    old_e: Seq<(ConnId, V)>,
    new_e: Seq<(ConnId, V)>,
    ins: int,
    id: ConnId,
    val: V,
)
    requires
        entries_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, val)),
    ensures
        entries_sorted(new_e),
        entries_to_map(new_e) =~= entries_to_map(old_e).insert(id, val),
{
    let n = old_e.len();
    assert(entries_sorted(new_e)) by {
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
                assert(old_e[a].0 < id);
                assert(id < old_e[b - 1].0);
            }
        };
    };
    let target = entries_to_map(old_e).insert(id, val);
    assert forall|k: ConnId| entries_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == id {
            lemma_entries_map_at(new_e, ins);
        } else {
            if entries_to_map(old_e).dom().contains(k) {
                lemma_entries_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_entries_map_at(new_e, j);
                } else {
                    lemma_entries_map_at(new_e, j + 1);
                }
            }
            if entries_to_map(new_e).dom().contains(k) {
                lemma_entries_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_entries_map_at(old_e, j);
                } else {
                    lemma_entries_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: ConnId| entries_to_map(new_e).dom().contains(k) implies
        entries_to_map(new_e)[k] == target[k]
    by {
        if k == id {
            lemma_entries_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(entries_to_map(old_e).dom().contains(k));
            lemma_entries_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_entries_map_at(old_e, j);
            if j < ins {
                lemma_entries_map_at(new_e, j);
            } else {
                lemma_entries_map_at(new_e, j + 1);
            }
        }
    };
}

pub(super) fn entries_upsert<V>(entries: &mut Vec<(ConnId, V)>, id: ConnId, val: V)
    requires
        entries_sorted(old(entries)@),
    ensures
        entries_sorted(final(entries)@),
        entries_to_map(final(entries)@) =~= entries_to_map(old(entries)@).insert(id, val),
{
    match entries_search(entries, id) {
        Ok(idx) => {
            entries.set(idx, (id, val));
            proof {
                lemma_entries_set_map(old(entries)@, entries@, idx as int, id, val);
            }
        }
        Err(ins) => {
            entries.insert(ins, (id, val));
            proof {
                lemma_entries_insert_map(old(entries)@, entries@, ins as int, id, val);
            }
        }
    }
}

/// Inserts `(id, val)` at a precomputed sorted position `ins` without re-searching.
pub(super) fn entries_insert_at<V>(entries: &mut Vec<(ConnId, V)>, ins: usize, id: ConnId, val: V)
    requires
        entries_sorted(old(entries)@),
        ins <= old(entries)@.len(),
        forall|i: int| 0 <= i < ins ==> old(entries)@[i].0 < id,
        forall|i: int| ins <= i < old(entries)@.len() ==> id < old(entries)@[i].0,
    ensures
        entries_sorted(final(entries)@),
        entries_to_map(final(entries)@) =~= entries_to_map(old(entries)@).insert(id, val),
{
    entries.insert(ins, (id, val));
    proof {
        lemma_entries_insert_map(old(entries)@, entries@, ins as int, id, val);
    }
}

/// Removing the entry at `idx` of a sorted table keeps it sorted.
pub(super) proof fn lemma_entries_remove_sorted<V>(
    old_e: Seq<(ConnId, V)>,
    new_e: Seq<(ConnId, V)>,
    idx: int,
)
    requires
        entries_sorted(old_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        entries_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        // Entry `k` of `new_e` is entry `k` of `old_e` below `idx` and `k + 1` from it on.
        let oa = if a < idx { a } else { a + 1 };
        let ob = if b < idx { b } else { b + 1 };
        assert(new_e[a] == old_e[oa]);
        assert(new_e[b] == old_e[ob]);
    };
}

/// Removing the entry at `idx` of a sorted table removes exactly its key from the map view.
///
/// Both tables' order and map view are hidden: the proof uses [`lemma_entries_map_at`] and
/// [`lemma_entries_dom_index`] at the indices it names, and the order only to compare the
/// removed index with one other.
pub(super) proof fn lemma_entries_remove_map<V>(
    old_e: Seq<(ConnId, V)>,
    new_e: Seq<(ConnId, V)>,
    idx: int,
)
    requires
        entries_sorted(old_e),
        entries_sorted(new_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        entries_to_map(new_e) =~= entries_to_map(old_e).remove(old_e[idx].0),
{
    hide(entries_sorted);
    hide(entries_to_map);
    let id = old_e[idx].0;
    let old_m = entries_to_map(old_e);
    let new_m = entries_to_map(new_e);
    let target = old_m.remove(id);
    assert forall|k: ConnId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if new_m.dom().contains(k) {
            lemma_entries_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            let oj = if j < idx { j } else { j + 1 };
            assert(new_e[j] == old_e[oj]);
            assert(k != id) by {
                reveal(entries_sorted);
                if oj < idx {
                    assert(old_e[oj].0 < old_e[idx].0);
                } else {
                    assert(old_e[idx].0 < old_e[oj].0);
                }
            };
            lemma_entries_map_at(old_e, oj);
        }
        if target.dom().contains(k) {
            lemma_entries_dom_index(old_e, k);
            let oj = choose|oj: int| 0 <= oj < old_e.len() && old_e[oj].0 == k;
            let j = if oj < idx { oj } else { oj - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_entries_map_at(new_e, j);
        }
    };
    assert forall|k: ConnId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        lemma_entries_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        let oj = if j < idx { j } else { j + 1 };
        assert(new_e[j] == old_e[oj]);
        lemma_entries_map_at(new_e, j);
        lemma_entries_map_at(old_e, oj);
    };
    assert(new_m =~= target);
}

/// Removes the entry at `idx`, preserving sorted order and map view.
pub(super) fn entries_remove_at<V>(
    entries: &mut Vec<(ConnId, V)>,
    idx: usize,
) -> (removed: (ConnId, V))
    requires
        entries_sorted(old(entries)@),
        idx < old(entries)@.len(),
    ensures
        removed == old(entries)@[idx as int],
        entries_sorted(final(entries)@),
        entries_to_map(final(entries)@) =~= entries_to_map(old(entries)@).remove(removed.0),
{
    let removed = entries.remove(idx);
    proof {
        lemma_entries_remove_sorted(old(entries)@, entries@, idx as int);
        lemma_entries_remove_map(old(entries)@, entries@, idx as int);
    }
    removed
}

/// Removes `id` from a sorted table if present, preserving sorted order and map view.
pub(super) fn entries_remove<V>(entries: &mut Vec<(ConnId, V)>, id: ConnId)
    requires
        entries_sorted(old(entries)@),
    ensures
        entries_sorted(final(entries)@),
        entries_to_map(final(entries)@) =~= entries_to_map(old(entries)@).remove(id),
{
    if let Ok(idx) = entries_search(entries, id) {
        let _ = entries_remove_at(entries, idx);
    }
}

/// Extending a sorted prefix by its next entry inserts that entry into the prefix's map.
pub(super) proof fn lemma_entries_prefix_map<V>(s: Seq<(ConnId, V)>, j: int)
    requires
        entries_sorted(s),
        0 <= j < s.len(),
    ensures
        entries_to_map(s.subrange(0, j + 1)) =~= entries_to_map(s.subrange(0, j)).insert(s[j].0, s[j].1),
{
    let old_e = s.subrange(0, j);
    let new_e = s.subrange(0, j + 1);
    assert(entries_sorted(old_e));
    assert(new_e =~= old_e.insert(j, (s[j].0, s[j].1)));
    lemma_entries_insert_map(old_e, new_e, j, s[j].0, s[j].1);
}

} // verus!
