//! Sorted-`Vec` maps of the machine's listeners, connections and accept flights: lookup,
//! insertion and removal by identity, and the lemmas relating each `Vec` to the map it views.

// The machine's imports, types and specification.
use super::*;

verus! {

pub(super) open spec fn listeners_sorted(s: Seq<ListenerId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i] < s[j]
}

pub(super) open spec fn conns_sorted(s: Seq<(ConnId, ConnectionRecord)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i].0 < s[j].0
}

pub(super) open spec fn flights_sorted(s: Seq<(ConnId, AcceptFlight)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i].0 < s[j].0
}

pub(super) open spec fn conns_to_map(entries: Seq<(ConnId, ConnectionRecord)>) -> Map<ConnId, ConnectionRecord> {
    Map::new(
        entries.map_values(|p: (ConnId, ConnectionRecord)| p.0).to_set(),
        |id: ConnId| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
            entries[i].1
        },
    )
}

pub(super) open spec fn flights_to_map(entries: Seq<(ConnId, AcceptFlight)>) -> Map<ConnId, AcceptFlight> {
    Map::new(
        entries.map_values(|p: (ConnId, AcceptFlight)| p.0).to_set(),
        |id: ConnId| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
            entries[i].1
        },
    )
}

pub(super) proof fn lemma_conns_map_at(entries: Seq<(ConnId, ConnectionRecord)>, idx: int)
    requires
        conns_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        conns_to_map(entries).dom().contains(entries[idx].0),
        conns_to_map(entries)[entries[idx].0] == entries[idx].1,
{
    let id = entries[idx].0;
    assert(entries.map_values(|p: (ConnId, ConnectionRecord)| p.0)[idx] == id);
    assert(conns_to_map(entries).dom().contains(id));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

pub(super) proof fn lemma_conns_dom_index(entries: Seq<(ConnId, ConnectionRecord)>, id: ConnId)
    requires
        conns_to_map(entries).dom().contains(id),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == id,
{
    let ks = entries.map_values(|p: (ConnId, ConnectionRecord)| p.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
    assert(entries[i].0 == id);
}

pub(super) proof fn lemma_flights_dom_index(entries: Seq<(ConnId, AcceptFlight)>, id: ConnId)
    requires
        flights_to_map(entries).dom().contains(id),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == id,
{
    let ks = entries.map_values(|p: (ConnId, AcceptFlight)| p.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
    assert(entries[i].0 == id);
}

pub(super) proof fn lemma_conns_map_absent(entries: Seq<(ConnId, ConnectionRecord)>, id: ConnId)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 != id,
    ensures
        !conns_to_map(entries).dom().contains(id),
{
    let ks = entries.map_values(|p: (ConnId, ConnectionRecord)| p.0);
    if conns_to_map(entries).dom().contains(id) {
        let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
        assert(entries[i].0 == id);
    }
}

pub(super) proof fn lemma_flights_map_at(entries: Seq<(ConnId, AcceptFlight)>, idx: int)
    requires
        flights_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        flights_to_map(entries).dom().contains(entries[idx].0),
        flights_to_map(entries)[entries[idx].0] == entries[idx].1,
{
    let id = entries[idx].0;
    assert(entries.map_values(|p: (ConnId, AcceptFlight)| p.0)[idx] == id);
    assert(flights_to_map(entries).dom().contains(id));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

pub(super) proof fn lemma_flights_map_absent(entries: Seq<(ConnId, AcceptFlight)>, id: ConnId)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 != id,
    ensures
        !flights_to_map(entries).dom().contains(id),
{
    let ks = entries.map_values(|p: (ConnId, AcceptFlight)| p.0);
    if flights_to_map(entries).dom().contains(id) {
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

pub(super) fn conn_search(entries: &Vec<(ConnId, ConnectionRecord)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        conns_sorted(entries@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < entries@.len()
                &&& entries@[idx as int].0 == id
                &&& conns_to_map(entries@).dom().contains(id)
                &&& conns_to_map(entries@)[id] == entries@[idx as int].1
            }
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < id
                &&& forall|i: int| ins <= i < entries@.len() ==> id < entries@[i].0
                &&& !conns_to_map(entries@).dom().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            conns_sorted(entries@),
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
                lemma_conns_map_at(entries@, mid as int);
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
        lemma_conns_map_absent(entries@, id);
    }
    Err(lo)
}

pub(super) fn conn_upsert(entries: &mut Vec<(ConnId, ConnectionRecord)>, id: ConnId, rec: ConnectionRecord)
    requires
        conns_sorted(old(entries)@),
    ensures
        conns_sorted(final(entries)@),
        conns_to_map(final(entries)@) =~= conns_to_map(old(entries)@).insert(id, rec),
{
    match conn_search(entries, id) {
        Ok(idx) => {
            entries.set(idx, (id, rec));
            proof {
                lemma_conns_set_map(old(entries)@, entries@, idx as int, id, rec);
            }
        }
        Err(ins) => {
            entries.insert(ins, (id, rec));
            proof {
                lemma_conns_insert_map(old(entries)@, entries@, ins as int, id, rec);
            }
        }
    }
}

pub(super) proof fn lemma_conns_set_map(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    idx: int,
    id: ConnId,
    rec: ConnectionRecord,
)
    requires
        conns_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, rec)),
    ensures
        conns_sorted(new_e),
        conns_to_map(new_e) =~= conns_to_map(old_e).insert(id, rec),
{
    assert(conns_sorted(new_e));
    let target = conns_to_map(old_e).insert(id, rec);
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_conns_map_at(new_e, idx);
            } else {
                lemma_conns_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_conns_map_at(new_e, j);
            }
        }
        if conns_to_map(new_e).dom().contains(k) {
            lemma_conns_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_conns_map_at(old_e, j);
        }
    };
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) implies
        conns_to_map(new_e)[k] == target[k]
    by {
        lemma_conns_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_conns_map_at(new_e, j);
        lemma_conns_map_at(old_e, j);
    };
}

pub(super) proof fn lemma_conns_insert_map(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    ins: int,
    id: ConnId,
    rec: ConnectionRecord,
)
    requires
        conns_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, rec)),
    ensures
        conns_sorted(new_e),
        conns_to_map(new_e) =~= conns_to_map(old_e).insert(id, rec),
{
    let n = old_e.len();
    assert(conns_sorted(new_e)) by {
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
    let target = conns_to_map(old_e).insert(id, rec);
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == id {
            lemma_conns_map_at(new_e, ins);
        } else {
            if conns_to_map(old_e).dom().contains(k) {
                lemma_conns_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_conns_map_at(new_e, j);
                } else {
                    lemma_conns_map_at(new_e, j + 1);
                }
            }
            if conns_to_map(new_e).dom().contains(k) {
                lemma_conns_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_conns_map_at(old_e, j);
                } else {
                    lemma_conns_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) implies
        conns_to_map(new_e)[k] == target[k]
    by {
        if k == id {
            lemma_conns_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(conns_to_map(old_e).dom().contains(k));
            lemma_conns_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_conns_map_at(old_e, j);
            if j < ins {
                lemma_conns_map_at(new_e, j);
            } else {
                lemma_conns_map_at(new_e, j + 1);
            }
        }
    };
}

/// Removing the entry at `idx` of a sorted connection table keeps it sorted.
pub(super) proof fn lemma_conns_remove_sorted(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    idx: int,
)
    requires
        conns_sorted(old_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        conns_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        // Entry `k` of `new_e` is entry `k` of `old_e` below `idx` and `k + 1` from it on.
        let oa = if a < idx { a } else { a + 1 };
        let ob = if b < idx { b } else { b + 1 };
        assert(new_e[a] == old_e[oa]);
        assert(new_e[b] == old_e[ob]);
    };
}

/// Removing the entry at `idx` of a connection table that stays sorted removes exactly its key
/// from the map view.
///
/// Both tables' order and map view are hidden: the proof uses [`lemma_conns_map_at`] and
/// [`lemma_conns_dom_index`] at the indices it names, and the order only to compare the
/// removed index with one other. Unfolded, the quadratic order quantifier and the `choose` of
/// each map view instantiate against every index term of the query, a search whose cost depends
/// on the queries the solver ran before it in the module.
pub(super) proof fn lemma_conns_remove_map(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    idx: int,
)
    requires
        conns_sorted(old_e),
        conns_sorted(new_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        conns_to_map(new_e) =~= conns_to_map(old_e).remove(old_e[idx].0),
{
    hide(conns_sorted);
    hide(conns_to_map);
    let id = old_e[idx].0;
    let old_m = conns_to_map(old_e);
    let new_m = conns_to_map(new_e);
    let target = old_m.remove(id);
    assert forall|k: ConnId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if new_m.dom().contains(k) {
            lemma_conns_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            // Entry `j` of `new_e` is entry `j` of `old_e` below `idx` and `j + 1` from it on.
            let oj = if j < idx { j } else { j + 1 };
            assert(new_e[j] == old_e[oj]);
            assert(k != id) by {
                reveal(conns_sorted);
                if oj < idx {
                    assert(old_e[oj].0 < old_e[idx].0);
                } else {
                    assert(old_e[idx].0 < old_e[oj].0);
                }
            };
            lemma_conns_map_at(old_e, oj);
        }
        if target.dom().contains(k) {
            lemma_conns_dom_index(old_e, k);
            let oj = choose|oj: int| 0 <= oj < old_e.len() && old_e[oj].0 == k;
            let j = if oj < idx { oj } else { oj - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_conns_map_at(new_e, j);
        }
    };
    assert forall|k: ConnId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        lemma_conns_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        let oj = if j < idx { j } else { j + 1 };
        assert(new_e[j] == old_e[oj]);
        lemma_conns_map_at(new_e, j);
        lemma_conns_map_at(old_e, oj);
    };
    assert(new_m =~= target);
}

/// Removes the connection entry at `idx`, preserving sorted order and map view.
pub(super) fn conn_remove_at(
    entries: &mut Vec<(ConnId, ConnectionRecord)>,
    idx: usize,
) -> (removed: (ConnId, ConnectionRecord))
    requires
        conns_sorted(old(entries)@),
        idx < old(entries)@.len(),
    ensures
        removed == old(entries)@[idx as int],
        conns_sorted(final(entries)@),
        conns_to_map(final(entries)@) =~= conns_to_map(old(entries)@).remove(removed.0),
{
    let removed = entries.remove(idx);
    proof {
        lemma_conns_remove_sorted(old(entries)@, entries@, idx as int);
        lemma_conns_remove_map(old(entries)@, entries@, idx as int);
    }
    removed
}

/// Extending a sorted prefix by its next entry inserts that entry into the prefix's map.
pub(super) proof fn lemma_conns_prefix_map(s: Seq<(ConnId, ConnectionRecord)>, j: int)
    requires
        conns_sorted(s),
        0 <= j < s.len(),
    ensures
        conns_to_map(s.subrange(0, j + 1)) =~= conns_to_map(s.subrange(0, j)).insert(s[j].0, s[j].1),
{
    let old_e = s.subrange(0, j);
    let new_e = s.subrange(0, j + 1);
    assert(conns_sorted(old_e));
    assert(new_e =~= old_e.insert(j, (s[j].0, s[j].1)));
    lemma_conns_insert_map(old_e, new_e, j, s[j].0, s[j].1);
}

pub(super) fn flight_search(entries: &Vec<(ConnId, AcceptFlight)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        flights_sorted(entries@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < entries@.len()
                &&& entries@[idx as int].0 == id
                &&& flights_to_map(entries@).dom().contains(id)
                &&& flights_to_map(entries@)[id] == entries@[idx as int].1
            }
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < id
                &&& forall|i: int| ins <= i < entries@.len() ==> id < entries@[i].0
                &&& !flights_to_map(entries@).dom().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            flights_sorted(entries@),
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
                lemma_flights_map_at(entries@, mid as int);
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
        lemma_flights_map_absent(entries@, id);
    }
    Err(lo)
}

pub(super) proof fn lemma_flights_set_map(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    idx: int,
    id: ConnId,
    flight: AcceptFlight,
)
    requires
        flights_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, flight)),
    ensures
        flights_sorted(new_e),
        flights_to_map(new_e) =~= flights_to_map(old_e).insert(id, flight),
{
    let target = flights_to_map(old_e).insert(id, flight);
    assert(flights_sorted(new_e));
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_flights_map_at(new_e, idx);
            } else {
                lemma_flights_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_flights_map_at(new_e, j);
            }
        }
        if flights_to_map(new_e).dom().contains(k) {
            lemma_flights_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_flights_map_at(old_e, j);
        }
    };
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) implies
        flights_to_map(new_e)[k] == target[k]
    by {
        lemma_flights_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_flights_map_at(new_e, j);
        lemma_flights_map_at(old_e, j);
    };
}

pub(super) proof fn lemma_flights_insert_map(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    ins: int,
    id: ConnId,
    flight: AcceptFlight,
)
    requires
        flights_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, flight)),
    ensures
        flights_sorted(new_e),
        flights_to_map(new_e) =~= flights_to_map(old_e).insert(id, flight),
{
    let n = old_e.len();
    assert(flights_sorted(new_e)) by {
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
    let target = flights_to_map(old_e).insert(id, flight);
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == id {
            lemma_flights_map_at(new_e, ins);
        } else {
            if flights_to_map(old_e).dom().contains(k) {
                lemma_flights_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_flights_map_at(new_e, j);
                } else {
                    lemma_flights_map_at(new_e, j + 1);
                }
            }
            if flights_to_map(new_e).dom().contains(k) {
                lemma_flights_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_flights_map_at(old_e, j);
                } else {
                    lemma_flights_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) implies
        flights_to_map(new_e)[k] == target[k]
    by {
        if k == id {
            lemma_flights_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(flights_to_map(old_e).dom().contains(k));
            lemma_flights_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_flights_map_at(old_e, j);
            if j < ins {
                lemma_flights_map_at(new_e, j);
            } else {
                lemma_flights_map_at(new_e, j + 1);
            }
        }
    };
}

pub(super) fn flight_upsert(entries: &mut Vec<(ConnId, AcceptFlight)>, id: ConnId, flight: AcceptFlight)
    requires
        flights_sorted(old(entries)@),
    ensures
        flights_sorted(final(entries)@),
        flights_to_map(final(entries)@) =~= flights_to_map(old(entries)@).insert(id, flight),
{
    match flight_search(entries, id) {
        Ok(idx) => {
            entries.set(idx, (id, flight));
            proof {
                lemma_flights_set_map(old(entries)@, entries@, idx as int, id, flight);
            }
        }
        Err(ins) => {
            entries.insert(ins, (id, flight));
            proof {
                lemma_flights_insert_map(old(entries)@, entries@, ins as int, id, flight);
            }
        }
    }
}

/// Removing the entry at `idx` of a sorted accept-flight table keeps it sorted.
pub(super) proof fn lemma_flights_remove_sorted(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    idx: int,
)
    requires
        flights_sorted(old_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        flights_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        // Entry `k` of `new_e` is entry `k` of `old_e` below `idx` and `k + 1` from it on.
        let oa = if a < idx { a } else { a + 1 };
        let ob = if b < idx { b } else { b + 1 };
        assert(new_e[a] == old_e[oa]);
        assert(new_e[b] == old_e[ob]);
    };
}

/// Removing the entry at `idx` of an accept-flight table that stays sorted removes exactly its
/// key from the map view.
///
/// Both tables' order and map view are hidden: the proof uses [`lemma_flights_map_at`] and
/// [`lemma_flights_dom_index`] at the indices it names, and the order only to compare the
/// removed index with one other. Unfolded, the quadratic order quantifier and the `choose` of
/// each map view instantiate against every index term of the query, a search whose cost depends
/// on the queries the solver ran before it in the module.
pub(super) proof fn lemma_flights_remove_map(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    idx: int,
)
    requires
        flights_sorted(old_e),
        flights_sorted(new_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        flights_to_map(new_e) =~= flights_to_map(old_e).remove(old_e[idx].0),
{
    hide(flights_sorted);
    hide(flights_to_map);
    let id = old_e[idx].0;
    let old_m = flights_to_map(old_e);
    let new_m = flights_to_map(new_e);
    let target = old_m.remove(id);
    assert forall|k: ConnId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if new_m.dom().contains(k) {
            lemma_flights_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            // Entry `j` of `new_e` is entry `j` of `old_e` below `idx` and `j + 1` from it on.
            let oj = if j < idx { j } else { j + 1 };
            assert(new_e[j] == old_e[oj]);
            assert(k != id) by {
                reveal(flights_sorted);
                if oj < idx {
                    assert(old_e[oj].0 < old_e[idx].0);
                } else {
                    assert(old_e[idx].0 < old_e[oj].0);
                }
            };
            lemma_flights_map_at(old_e, oj);
        }
        if target.dom().contains(k) {
            lemma_flights_dom_index(old_e, k);
            let oj = choose|oj: int| 0 <= oj < old_e.len() && old_e[oj].0 == k;
            let j = if oj < idx { oj } else { oj - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_flights_map_at(new_e, j);
        }
    };
    assert forall|k: ConnId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        lemma_flights_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        let oj = if j < idx { j } else { j + 1 };
        assert(new_e[j] == old_e[oj]);
        lemma_flights_map_at(new_e, j);
        lemma_flights_map_at(old_e, oj);
    };
    assert(new_m =~= target);
}

pub(super) fn flight_remove(entries: &mut Vec<(ConnId, AcceptFlight)>, id: ConnId)
    requires
        flights_sorted(old(entries)@),
    ensures
        flights_sorted(final(entries)@),
        flights_to_map(final(entries)@) =~= flights_to_map(old(entries)@).remove(id),
{
    if let Ok(idx) = flight_search(entries, id) {
        let _ = entries.remove(idx);
        proof {
            lemma_flights_remove_sorted(old(entries)@, entries@, idx as int);
            lemma_flights_remove_map(old(entries)@, entries@, idx as int);
        }
    } else {
        proof {
            assert(flights_to_map(old(entries)@).remove(id) =~= flights_to_map(old(entries)@));
        }
    }
}

} // verus!
