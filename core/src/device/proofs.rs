//! Verus preservation lemmas and the `lemma_inv_implies_device` safety theorem.

use vstd::prelude::*;

use super::invariants::*;
use super::types::{
    DeviceModel, Item, LeaseRecord, Mapping, PointView, RangeRecord, TableSlot, TableWrite,
    UnitRecord, UseRecord,
};
use crate::machine::Machine;

verus! {

pub(super) proof fn lemma_range_uses_push(
    old_first: Seq<Option<(usize, UseRecord)>>,
    old_extra: Seq<Vec<(usize, UseRecord)>>,
    old_active: Seq<usize>,
    old_uses: Seq<UseRecord>,
    new_first: Seq<Option<(usize, UseRecord)>>,
    new_extra: Seq<Vec<(usize, UseRecord)>>,
    new_active: Seq<usize>,
    observed: Seq<usize>,
    ranges_len: nat,
    x: usize,
    number: usize,
    use_: UseRecord,
)
    requires
        range_uses_compacted(old_first, old_extra, old_active, old_uses, observed, ranges_len),
        (x as int) < ranges_len,
        number as nat == old_uses.len(),
        use_.range == x,
        new_first.len() == ranges_len,
        new_extra.len() == ranges_len,
        forall|j: int| 0 <= j < new_active.len() ==> (#[trigger] new_active[j] as int) < ranges_len,
        if old_first[x as int] is None {
            new_first == old_first.update(x as int, Some((number, use_))) && new_extra == old_extra
        } else {
            new_first == old_first
                && new_extra[x as int]@ == old_extra[x as int]@.push((number, use_))
                && forall|rx: int| 0 <= rx < ranges_len && rx != x as int ==> new_extra[rx] == old_extra[rx]
        },
    ensures
        range_uses_compacted(new_first, new_extra, new_active, old_uses.push(use_), observed, ranges_len),
{
    reveal(range_uses_compacted);
    let new_uses = old_uses.push(use_);
    assert forall|rx: int| 0 <= rx < new_first.len() implies match #[trigger] new_first[rx] {
        Some(entry) => (entry.0 as int) < new_uses.len()
            && entry.1 == new_uses[entry.0 as int]
            && entry.1.range == rx,
        None => true,
    } by {
        if !(old_first[x as int] is None && rx == x as int) {
            assert(new_first[rx] == old_first[rx]);
        }
    };
    assert forall|rx: int, k: int|
        0 <= rx < new_extra.len() && 0 <= k < (#[trigger] new_extra[rx])@.len() implies {
            let entry = #[trigger] new_extra[rx]@[k];
            &&& (entry.0 as int) < new_uses.len()
            &&& entry.1 == new_uses[entry.0 as int]
            &&& entry.1.range == rx
        } by {
        if old_first[x as int] is Some && rx == x as int && k == old_extra[x as int]@.len() {
            assert(new_extra[rx]@[k] == (number, use_));
        } else {
            assert(new_extra[rx]@[k] == old_extra[rx]@[k]);
        }
    };
    assert forall|a: int| #![trigger new_uses[a]]
        0 <= a < new_uses.len() && !ended(new_uses, observed, a) implies {
            let rx = new_uses[a].range as int;
            &&& 0 <= rx < new_first.len()
            &&& (match new_first[rx] {
                    Some(entry) => entry.0 == a,
                    None => false,
                }
                || exists|k: int| 0 <= k < new_extra[rx]@.len() && (#[trigger] new_extra[rx]@[k]).0 == a)
        } by {
        if a == number as int {
            if old_first[x as int] is None {
                assert(new_first[x as int] == Some((number, use_)));
            } else {
                let k = old_extra[x as int]@.len() as int;
                assert(new_extra[x as int]@[k].0 == number);
            }
        } else {
            assert(new_uses[a] == old_uses[a]);
            let rx = old_uses[a].range as int;
            if let Some(entry) = old_first[rx] {
                if entry.0 == a {
                    assert(new_first[rx] == old_first[rx]);
                } else {
                    let k = choose|k: int|
                        0 <= k < old_extra[rx]@.len() && (#[trigger] old_extra[rx]@[k]).0 == a;
                    assert(new_extra[rx]@[k] == old_extra[rx]@[k]);
                }
            } else {
                let k = choose|k: int|
                    0 <= k < old_extra[rx]@.len() && (#[trigger] old_extra[rx]@[k]).0 == a;
                assert(new_extra[rx]@[k] == old_extra[rx]@[k]);
            }
        }
    };
}

// ----------------------------------------------------------------------------------------------
// Lemmas.
// ----------------------------------------------------------------------------------------------

pub(super) proof fn lemma_count_unit_bounds(slots: Seq<TableSlot>, u: usize, n: int)
    requires
        0 <= n <= slots.len(),
    ensures
        0 <= count_unit(slots, u, n) <= n,
    decreases n,
{
    if n > 0 {
        lemma_count_unit_bounds(slots, u, n - 1);
    }
}

pub(super) proof fn lemma_count_unit_eq(s1: Seq<TableSlot>, s2: Seq<TableSlot>, u: usize, n: int)
    requires
        0 <= n <= s1.len(),
        n <= s2.len(),
        forall|i: int| 0 <= i < n ==> s1[i] == s2[i],
    ensures
        count_unit(s1, u, n) == count_unit(s2, u, n),
    decreases n,
{
    if n > 0 {
        lemma_count_unit_eq(s1, s2, u, n - 1);
        assert(s1[n - 1] == s2[n - 1]);
    }
}

pub(super) proof fn lemma_count_unit_zero(slots: Seq<TableSlot>, u: usize, n: int)
    requires
        0 <= n <= slots.len(),
    ensures
        (count_unit(slots, u, n) == 0) <==> (forall|e: int| 0 <= e < n ==> (#[trigger] slots[e]).unit != Some(u)),
    decreases n,
{
    if n > 0 {
        lemma_count_unit_bounds(slots, u, n - 1);
        lemma_count_unit_zero(slots, u, n - 1);
    }
}

pub(super) proof fn lemma_count_unit_lt(slots: Seq<TableSlot>, u: usize, e: int, n: int)
    requires
        0 <= e < n <= slots.len(),
        slots[e].unit != Some(u),
    ensures
        count_unit(slots, u, n) < n,
    decreases n,
{
    lemma_count_unit_bounds(slots, u, n - 1);
    if e < n - 1 {
        lemma_count_unit_lt(slots, u, e, n - 1);
    }
}

pub(super) proof fn lemma_count_unit_gt_zero(slots: Seq<TableSlot>, u: usize, e: int, n: int)
    requires
        0 <= e < n <= slots.len(),
        slots[e].unit == Some(u),
    ensures
        count_unit(slots, u, n) >= 1,
    decreases n,
{
    lemma_count_unit_bounds(slots, u, n - 1);
    if e < n - 1 {
        lemma_count_unit_gt_zero(slots, u, e, n - 1);
    }
}

pub(super) proof fn lemma_count_unit_update(slots: Seq<TableSlot>, e: int, val: TableSlot, u: usize, n: int)
    requires
        0 <= e < n <= slots.len(),
    ensures
        count_unit(slots.update(e, val), u, n)
            == count_unit(slots, u, n)
                - (if slots[e].unit == Some(u) { 1int } else { 0int })
                + (if val.unit == Some(u) { 1int } else { 0int }),
    decreases n,
{
    let upd = slots.update(e, val);
    if e == n - 1 {
        assert forall|i: int| 0 <= i < n - 1 implies upd[i] == slots[i] by {};
        lemma_count_unit_eq(upd, slots, u, n - 1);
        assert(upd[n - 1] == val);
    } else {
        lemma_count_unit_update(slots, e, val, u, n - 1);
        assert(upd[n - 1] == slots[n - 1]);
    }
}

/// Every unit named by `tbl_at` is a valid arena unit index.
pub(super) proof fn lemma_tbl_at_unit_bound(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    units: Seq<UnitRecord>,
    s: int,
    e: int,
    i: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        twrites_valid(twrites, entry_streams, units),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
    ensures
        match tbl_at(items, twrites, s, e, i).unit {
            Some(u) => u < units.len(),
            None => true,
        },
    decreases i,
{
    if i > 0 {
        reveal(items_named);
        reveal(twrites_valid);
        match items[s][i - 1] {
            Item::Table(tw) => {
                if twrites[tw as int].entry == e {
                    assert(tw < twrites.len());
                } else {
                    lemma_tbl_at_unit_bound(items, uses, points, twrites, entry_streams, units, s, e, i - 1);
                }
            },
            _ => lemma_tbl_at_unit_bound(items, uses, points, twrites, entry_streams, units, s, e, i - 1),
        }
    }
}

/// An entry index that no issued table write names evaluates to the empty slot at every position.
pub(super) proof fn lemma_tbl_at_absent(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    s: int,
    new_e: int,
    i: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
        new_e >= entry_streams.len(),
    ensures
        tbl_at(items, twrites, s, new_e, i) == (TableSlot { unit: None, grown: 0 }),
    decreases i,
{
    if i > 0 {
        reveal(items_named);
        match items[s][i - 1] {
            Item::Table(tw) => {
                assert(twrites[tw as int].entry < entry_streams.len());
                assert(twrites[tw as int].entry != new_e);
                lemma_tbl_at_absent(items, uses, points, twrites, entry_streams, s, new_e, i - 1);
            },
            _ => lemma_tbl_at_absent(items, uses, points, twrites, entry_streams, s, new_e, i - 1),
        }
    }
}

/// Appending a fresh empty stream and extending every point's cover with `0` preserves `horizon_at`
/// on every existing stream and evaluates to `0` for the new stream index.
pub(super) proof fn lemma_horizon_add_stream(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    i: int,
    t: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        points_placed(points, items),
        items2 == items.push(Seq::<Item>::empty()),
        points2 == points.map_values(|p: PointView| (p.0, p.1, p.2.push(0usize))),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
        0 <= t <= items.len(),
    ensures
        t < items.len() ==> horizon_at(items2, points2, s, i, t) == horizon_at(items, points, s, i, t),
        t == items.len() ==> horizon_at(items2, points2, s, i, t) == 0,
    decreases i,
{
    if i > 0 {
        reveal(items_named);
        reveal(points_placed);
        lemma_horizon_add_stream(items, uses, points, twrites, entry_streams, items2, points2, s, i - 1, t);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Wait(q) => {
                assert(q < points.len());
                assert(points2[q as int] == (points[q as int].0, points[q as int].1, points[q as int].2.push(0usize)));
                if t < items.len() {
                    assert(points2[q as int].2[t] == points[q as int].2[t]);
                } else {
                    assert(points2[q as int].2[t] == 0usize);
                }
            },
            _ => {},
        }
    }
}

/// Appending a fresh empty stream preserves `tbl_at` on every existing stream.
pub(super) proof fn lemma_tbl_add_stream(
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    items2: Seq<Seq<Item>>,
    s: int,
    e: int,
    i: int,
)
    requires
        items2 == items.push(Seq::<Item>::empty()),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
    ensures
        tbl_at(items2, twrites, s, e, i) == tbl_at(items, twrites, s, e, i),
    decreases i,
{
    if i > 0 {
        lemma_tbl_add_stream(items, twrites, items2, s, e, i - 1);
        assert(items2[s][i - 1] == items[s][i - 1]);
    }
}

/// Model-invariant preservation across `add_stream`.
pub(super) proof fn lemma_add_stream(pre: DeviceModel, post: DeviceModel)
    requires
        pre.spec_model_inv(),
        pre.spec_horizon().len() == pre.spec_items().len(),
        post.spec_items() == pre.spec_items().push(Seq::<Item>::empty()),
        post.spec_passed() == pre.spec_passed().push(0usize),
        post.spec_lost() == pre.spec_lost().push(false),
        post.spec_observed() == pre.spec_observed().push(0usize),
        post.spec_stream_has_entries() == pre.spec_stream_has_entries().push(false),
        post.spec_horizon().len() == pre.spec_items().len() + 1,
        forall|s: int| 0 <= s < pre.spec_items().len() ==>
            #[trigger] post.spec_horizon()[s] == pre.spec_horizon()[s].push(0usize),
        post.spec_horizon()[pre.spec_items().len() as int]
            == Seq::new((pre.spec_items().len() + 1) as nat, |_j: int| 0usize),
        post.spec_points() == pre.spec_points().map_values(|p: PointView| (p.0, p.1, p.2.push(0usize))),
        post.spec_uses() == pre.spec_uses(),
        post.spec_reported() == pre.spec_reported(),
        post.spec_leases() == pre.spec_leases(),
        post.spec_ranges() == pre.spec_ranges(),
        post.spec_entry_streams() == pre.spec_entry_streams(),
        post.spec_units() == pre.spec_units(),
        post.spec_tbl() == pre.spec_tbl(),
        post.spec_dtbl() == pre.spec_dtbl(),
        post.spec_twrites() == pre.spec_twrites(),
        post.spec_fault() == pre.spec_fault(),
    ensures
        post.spec_model_inv(),
{
    let items = pre.spec_items();
    let points = pre.spec_points();
    let items2 = post.spec_items();
    let points2 = post.spec_points();
    let passed2 = post.spec_passed();
    let horizon2 = post.spec_horizon();
    let observed2 = post.spec_observed();
    let uses = post.spec_uses();
    let twrites = post.spec_twrites();
    let entry_streams = post.spec_entry_streams();
    let old_n = items.len();
    let new_n = old_n + 1;

    assert(shape(items2, passed2, post.spec_lost(), horizon2, observed2)) by {
        reveal(shape);
        assert forall|s: int| 0 <= s < new_n implies (#[trigger] horizon2[s]).len() == new_n by {};
        assert forall|s: int| 0 <= s < new_n implies #[trigger] passed2[s] <= items2[s].len() by {};
    };
    assert(bounded(items2, uses.len(), points2.len(), post.spec_leases().len(), twrites.len())) by {
        reveal(bounded);
        assert forall|s: int| 0 <= s < new_n implies (#[trigger] items2[s]).len() < usize::MAX by {};
    };
    assert(items_named(items2, uses, points2, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|s: int, i: int| 0 <= s < new_n && 0 <= i < items2[s].len() implies
            match (#[trigger] items2[s][i]) {
                Item::Use(u) => u < uses.len() && uses[u as int].stream == s && uses[u as int].pos == i,
                Item::Record(p) => p < points2.len() && points2[p as int].0 == s && points2[p as int].1 == i,
                Item::Wait(p) => p < points2.len() && points2[p as int].0 != s,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == s,
            } by {
            assert(s < old_n);
            assert(items2[s][i] == items[s][i]);
            match items[s][i] {
                Item::Record(p) => assert(points2[p as int].0 == points[p as int].0 && points2[p as int].1 == points[p as int].1),
                Item::Wait(p) => assert(points2[p as int].0 == points[p as int].0),
                _ => {},
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() implies {
            &&& uses[u].stream < items2.len()
            &&& uses[u].pos < items2[uses[u].stream as int].len()
            &&& items2[uses[u].stream as int][uses[u].pos as int] == Item::Use(u as usize)
        } by {
            assert(items2[uses[u].stream as int] == items[uses[u].stream as int]);
        };
    };
    assert(points_placed(points2, items2)) by {
        reveal(points_placed);
        assert forall|p: int| #![trigger points2[p]] 0 <= p < points2.len() implies {
            &&& points2[p].0 < items2.len()
            &&& points2[p].1 < items2[points2[p].0 as int].len()
            &&& items2[points2[p].0 as int][points2[p].1 as int] == Item::Record(p as usize)
            &&& points2[p].2.len() == items2.len()
            &&& points2[p].2[points2[p].0 as int] == points2[p].1
        } by {
            assert(points2[p] == (points[p].0, points[p].1, points[p].2.push(0usize)));
            assert(items2[points[p].0 as int] == items[points[p].0 as int]);
        };
    };
    assert(covers_recorded(items2, points2)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|p: int, j: int| #![trigger points2[p].2[j]]
            0 <= p < points2.len() && 0 <= j < new_n && j != points2[p].0 implies
            points2[p].2[j] as int == horizon_at(items2, points2, points2[p].0 as int, points2[p].1 as int, j) by {
            assert(points2[p] == (points[p].0, points[p].1, points[p].2.push(0usize)));
            lemma_horizon_add_stream(items, uses, points, twrites, entry_streams, items2, points2, points[p].0 as int, points[p].1 as int, j);
        };
    };
    assert(horizons(items2, points2, horizon2)) by {
        reveal(horizons);
        reveal(shape);
        assert forall|s: int, j: int| #![trigger horizon2[s][j]] 0 <= s < new_n && 0 <= j < new_n implies
            horizon2[s][j] as int == horizon_at(items2, points2, s, items2[s].len() as int, j) by {
            if s < old_n {
                assert(items2[s] == items[s]);
                lemma_horizon_add_stream(items, uses, points, twrites, entry_streams, items2, points2, s, items[s].len() as int, j);
                if j < old_n {
                    assert(horizon2[s][j] == pre.spec_horizon()[s][j]);
                } else {
                    assert(horizon2[s][j] == 0usize);
                }
            } else {
                assert(items2[s].len() == 0);
                assert(horizon2[s][j] == 0usize);
            }
        };
    };
    assert(waits_passed(items2, passed2, points2)) by {
        reveal(waits_passed);
        reveal(items_named);
        reveal(points_placed);
        reveal(shape);
        assert forall|s: int, i: int| 0 <= s < new_n && 0 <= i < passed2[s] implies
            match (#[trigger] items2[s][i]) {
                Item::Wait(q) => point_passed(points2, passed2, q as int),
                _ => true,
            } by {
            assert(s < old_n);
            assert(items2[s][i] == items[s][i]);
            match items[s][i] {
                Item::Wait(q) => {
                    assert(q < points.len());
                    assert(points2[q as int] == (points[q as int].0, points[q as int].1, points[q as int].2.push(0usize)));
                    assert(points[q as int].0 < old_n);
                    assert(passed2[points[q as int].0 as int] == pre.spec_passed()[points[q as int].0 as int]);
                },
                _ => {},
            }
        };
    };
    assert(covers_passed(points2, passed2)) by {
        reveal(covers_passed);
        reveal(points_placed);
        reveal(shape);
        assert forall|p: int, j: int| #![trigger points2[p].2[j]]
            0 <= p < points2.len() && 0 <= j < passed2.len() && point_passed(points2, passed2, p) implies
            points2[p].2[j] <= passed2[j] by {
            assert(points2[p] == (points[p].0, points[p].1, points[p].2.push(0usize)));
            assert(points[p].0 < old_n);
            assert(points[p].2.len() == old_n);
            assert(passed2[points[p].0 as int] == pre.spec_passed()[points[p].0 as int]);
            assert(point_passed(points, pre.spec_passed(), p));
            if j < old_n {
                assert(points2[p].2[j] == points[p].2[j]);
                assert(passed2[j] == pre.spec_passed()[j]);
            } else {
                assert(j == old_n);
                assert(points2[p].2[j] == 0usize);
            }
        };
    };
    assert(truth(observed2, passed2)) by {
        reveal(truth);
        reveal(shape);
        assert forall|t: int| #![trigger observed2[t]] 0 <= t < observed2.len() implies observed2[t] <= passed2[t] by {
            if t < old_n {
                assert(observed2[t] == pre.spec_observed()[t]);
                assert(passed2[t] == pre.spec_passed()[t]);
            }
        };
    };
    assert(ordered(uses, passed2, items2, points2)) by {
        reveal(ordered);
        reveal(uses_placed);
        reveal(shape);
        assert forall|a: int, b: int| #![trigger uses[a], uses[b]]
            0 <= a < b < uses.len() && conflict(uses, a, b) implies
            use_passed(uses, passed2, a) || (uses[a].pos as int) < horizon_at(
                items2, points2, uses[b].stream as int, uses[b].pos as int, uses[a].stream as int) by {
            assert(passed2[uses[a].stream as int] == pre.spec_passed()[uses[a].stream as int]);
            lemma_horizon_add_stream(
                items, uses, points, twrites, entry_streams, items2, points2,
                uses[b].stream as int, uses[b].pos as int, uses[a].stream as int,
            );
        };
    };
    assert(completion(uses, post.spec_reported(), observed2)) by {
        reveal(completion);
        reveal(uses_placed);
        reveal(shape);
        assert forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() implies match uses[u].rank {
            Some(r) => uses[u].batch <= post.spec_reported()[r as int] ==> ended(uses, observed2, u),
            None => true,
        } by {
            assert(observed2[uses[u].stream as int] == pre.spec_observed()[uses[u].stream as int]);
        };
    };
    assert(issued_after_remap(uses, post.spec_ranges(), observed2)) by {
        reveal(issued_after_remap);
        reveal(uses_placed);
        reveal(shape);
        assert forall|u: int| #![trigger uses[u]]
            0 <= u < uses.len() && post.spec_ranges()[uses[u].range as int].direct && !ended(uses, observed2, u) implies
            u >= post.spec_ranges()[uses[u].range as int].remapped by {
            assert(observed2[uses[u].stream as int] == pre.spec_observed()[uses[u].stream as int]);
        };
    };
    assert(table_overwrite_after_leased(uses, post.spec_ranges(), post.spec_passed())) by {
        reveal(table_overwrite_after_leased);
        reveal(uses_placed);
        reveal(shape);
        assert forall|r: int, u: int| #![trigger uses[r], uses[u]]
            0 <= r < u < uses.len()
                && post.spec_ranges()[uses[u].range as int].table_slot
                && uses[u].range == uses[r].range
                && uses[u].write
                && uses[r].lease != uses[u].lease implies
            use_passed(uses, post.spec_passed(), r) by {
            assert(post.spec_passed()[uses[r].stream as int] == pre.spec_passed()[uses[r].stream as int]);
        };
    };
    assert(leased(uses, post.spec_ranges(), post.spec_leases(), observed2)) by {
        reveal(leased);
        reveal(uses_placed);
        reveal(shape);
        assert forall|u: int| #![trigger uses[u]]
            0 <= u < uses.len() && post.spec_ranges()[uses[u].range as int].direct && !ended(uses, observed2, u) implies
            post.spec_leases()[uses[u].lease.unwrap() as int].live by {
            assert(observed2[uses[u].stream as int] == pre.spec_observed()[uses[u].stream as int]);
        };
    };
    assert(tables_shape(items2, entry_streams, post.spec_stream_has_entries(), post.spec_tbl(), post.spec_dtbl())) by {
        reveal(tables_shape);
        assert forall|s: int| 0 <= s < new_n implies
            #[trigger] post.spec_stream_has_entries()[s]
                == (exists|e: int| 0 <= e < entry_streams.len() && entry_streams[e] == s) by {
            if s == old_n {
                assert forall|e: int| 0 <= e < entry_streams.len() implies entry_streams[e] != s by {};
            }
        };
    };
    assert(uses_tables_valid(uses, post.spec_stream_has_entries())) by {
        reveal(uses_tables_valid);
        reveal(uses_placed);
        reveal(tables_shape);
        assert forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() && uses[u].tables implies
            post.spec_stream_has_entries()[uses[u].stream as int] by {};
    };
    assert(tbl_current(items2, twrites, entry_streams, post.spec_tbl())) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger post.spec_tbl()[e]] 0 <= e < entry_streams.len() implies
            post.spec_tbl()[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let s = entry_streams[e] as int;
            assert(items2[s] == items[s]);
            lemma_tbl_add_stream(items, twrites, items2, s, e, items[s].len() as int);
        };
    };
    assert(dtbl_passed(items2, passed2, twrites, entry_streams, post.spec_dtbl())) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger post.spec_dtbl()[e]] 0 <= e < entry_streams.len() implies
            post.spec_dtbl()[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed2[entry_streams[e] as int] as int) by {
            let s = entry_streams[e] as int;
            assert(passed2[s] == pre.spec_passed()[s]);
            lemma_tbl_add_stream(items, twrites, items2, s, e, passed2[s] as int);
        };
    };
    assert(entries_safe(uses, items2, twrites, entry_streams, post.spec_tbl(), post.spec_units(), observed2)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        reveal(shape);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed2, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < post.spec_units().len()
                        && post.spec_units()[unit as int].held
                        && post.spec_units()[unit as int].grown == slot.grown
                        && (post.spec_tbl()[e] == slot || a < post.spec_units()[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(observed2[uses[a].stream as int] == pre.spec_observed()[uses[a].stream as int]);
            lemma_tbl_add_stream(items, twrites, items2, uses[a].stream as int, e, uses[a].pos as int);
        };
    };
}

/// `horizon_at` reads only the first `i` items of `s` and the covers of the points they wait: a
/// state that keeps both keeps it.
pub(super) proof fn lemma_horizon_extend(
    items: Seq<Seq<Item>>,
    points: Seq<PointView>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    i: int,
    t: int,
)
    requires
        0 <= s < items.len(),
        s < items2.len(),
        0 <= i <= items[s].len(),
        i <= items2[s].len(),
        forall|j: int| 0 <= j < i ==> items2[s][j] == items[s][j],
        forall|j: int| 0 <= j < i ==> match #[trigger] items[s][j] {
            Item::Wait(q) => q < points.len(),
            _ => true,
        },
        points.len() <= points2.len(),
        forall|q: int| 0 <= q < points.len() ==> points2[q] == points[q],
    ensures
        horizon_at(items2, points2, s, i, t) == horizon_at(items, points, s, i, t),
    decreases i,
{
    if i > 0 {
        lemma_horizon_extend(items, points, items2, points2, s, i - 1, t);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Wait(q) => assert(points2[q as int] == points[q as int]),
            _ => {},
        }
    }
}

/// `horizon_at` of every stream at every position up to its old length is kept when items are
/// appended to one stream and points to the points.
pub(super) proof fn lemma_horizon_append(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    item: Item,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        0 <= s < items.len(),
        items2 == items.update(s, items[s].push(item)),
        points.len() <= points2.len(),
        forall|q: int| 0 <= q < points.len() ==> points2[q] == points[q],
    ensures
        forall|k: int, i: int, t: int| 0 <= k < items.len() && 0 <= i <= items[k].len() ==>
            #[trigger] horizon_at(items2, points2, k, i, t) == horizon_at(items, points, k, i, t),
{
    reveal(items_named);
    assert forall|k: int, i: int, t: int| 0 <= k < items.len() && 0 <= i <= items[k].len() implies
        #[trigger] horizon_at(items2, points2, k, i, t) == horizon_at(items, points, k, i, t) by {
        assert forall|j: int| 0 <= j < i implies items2[k][j] == items[k][j] by {
            if k == s {
                assert(items2[s] == items[s].push(item));
            }
        };
        assert forall|j: int| 0 <= j < i implies match #[trigger] items[k][j] {
            Item::Wait(q) => q < points.len(),
            _ => true,
        } by {
            match items[k][j] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
        lemma_horizon_extend(items, points, items2, points2, k, i, t);
    };
}

/// `tbl_at` reads only the first `i` items of `s` and the table writes they name: a state that
/// keeps both keeps it.
pub(super) proof fn lemma_tbl_extend(
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    items2: Seq<Seq<Item>>,
    twrites2: Seq<TableWrite>,
    s: int,
    e: int,
    i: int,
)
    requires
        0 <= s < items.len(),
        s < items2.len(),
        0 <= i <= items[s].len(),
        i <= items2[s].len(),
        forall|j: int| 0 <= j < i ==> items2[s][j] == items[s][j],
        forall|j: int| 0 <= j < i ==> match #[trigger] items[s][j] {
            Item::Table(tw) => tw < twrites.len(),
            _ => true,
        },
        twrites.len() <= twrites2.len(),
        forall|tw: int| 0 <= tw < twrites.len() ==> twrites2[tw] == twrites[tw],
    ensures
        tbl_at(items2, twrites2, s, e, i) == tbl_at(items, twrites, s, e, i),
    decreases i,
{
    if i > 0 {
        lemma_tbl_extend(items, twrites, items2, twrites2, s, e, i - 1);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Table(tw) => assert(twrites2[tw as int] == twrites[tw as int]),
            _ => {},
        }
    }
}

/// `tbl_at` of every stream and entry at every position up to the stream's old length is kept
/// when an item is appended to one stream and `twrites` is extended.
pub(super) proof fn lemma_tbl_append(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    items2: Seq<Seq<Item>>,
    twrites2: Seq<TableWrite>,
    s: int,
    item: Item,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        0 <= s < items.len(),
        items2 == items.update(s, items[s].push(item)),
        twrites.len() <= twrites2.len(),
        forall|tw: int| 0 <= tw < twrites.len() ==> twrites2[tw] == twrites[tw],
    ensures
        forall|k: int, e: int, i: int| 0 <= k < items.len() && 0 <= i <= items[k].len() ==>
            #[trigger] tbl_at(items2, twrites2, k, e, i) == tbl_at(items, twrites, k, e, i),
{
    reveal(items_named);
    assert forall|k: int, e: int, i: int| 0 <= k < items.len() && 0 <= i <= items[k].len() implies
        #[trigger] tbl_at(items2, twrites2, k, e, i) == tbl_at(items, twrites, k, e, i) by {
        assert forall|j: int| 0 <= j < i implies items2[k][j] == items[k][j] by {
            if k == s {
                assert(items2[s] == items[s].push(item));
            }
        };
        assert forall|j: int| 0 <= j < i implies match #[trigger] items[k][j] {
            Item::Table(tw) => tw < twrites.len(),
            _ => true,
        } by {
            match items[k][j] {
                Item::Table(tw) => {},
                _ => {},
            }
        };
        lemma_tbl_extend(items, twrites, items2, twrites2, k, e, i);
    };
}

/// Everything a stream waited for before a position it passed was passed.
pub(super) proof fn lemma_horizon_passed(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    passed: Seq<usize>,
    s: int,
    i: int,
    t: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        waits_passed(items, passed, points),
        covers_passed(points, passed),
        passed.len() == items.len(),
        0 <= s < items.len(),
        0 <= t < items.len(),
        0 <= i <= passed[s],
        passed[s] <= items[s].len(),
    ensures
        horizon_at(items, points, s, i, t) <= passed[t],
    decreases i,
{
    if i > 0 {
        lemma_horizon_passed(items, uses, points, twrites, entry_streams, passed, s, i - 1, t);
        reveal(items_named);
        reveal(waits_passed);
        reveal(covers_passed);
        match items[s][i - 1] {
            Item::Wait(q) => {
                assert(point_passed(points, passed, q as int));
                assert(points[q as int].2[t] <= passed[t]);
            },
            _ => {},
        }
    }
}

/// The invariant implies what the device does: `NoUnmappedUse`, `ReportCovers`, `NoRace`,
/// `NoUninitRead` and `NoStaleEntry`.
pub proof fn lemma_inv_implies_device(m: DeviceModel)
    requires
        m.inv(),
    ensures
        m.spec_no_unmapped_use(),
        m.spec_report_covers(),
        m.spec_no_race(),
        m.spec_no_uninit_read(),
        m.spec_no_stale_entry(),
        m.spec_no_write_to_read_only_alias(),
        m.spec_guard_page_isolation(),
        m.spec_no_table_overwrite_while_leased(),
{
    let (items, passed, observed) = (m.spec_items(), m.spec_passed(), m.spec_observed());
    let (uses, points, ranges, leases) = (m.spec_uses(), m.spec_points(), m.spec_ranges(), m.spec_leases());
    let (twrites, entry_streams) = (m.spec_twrites(), m.spec_entry_streams());
    reveal(shape);
    reveal(truth);
    reveal(uses_placed);
    reveal(uses_valid);
    reveal(ranges_valid);
    reveal(no_ro_writes);
    reveal(table_overwrite_after_leased);
    reveal(leased);
    reveal(completion);
    reveal(ordered);
    reveal(issued_after_remap);
    assert forall|u: int| #![trigger m.spec_uses()[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !m.spec_use_passed(u) implies {
            let range = ranges[uses[u].range as int];
            &&& range.mapping != Mapping::Free
            &&& range.epoch == uses[u].epoch
            &&& u >= range.remapped
        } by {
        assert(observed[uses[u].stream as int] <= passed[uses[u].stream as int]);
        assert(!ended(uses, observed, u));
        let l = uses[u].lease.unwrap() as int;
        assert(leases[l].live);
    };
    assert forall|u: int| 0 <= u < uses.len() implies match (#[trigger] m.spec_uses()[u]).rank {
        Some(r) => m.spec_uses()[u].batch <= m.spec_reported()[r as int] ==> m.spec_use_passed(u),
        None => true,
    } by {
        assert(observed[uses[u].stream as int] <= passed[uses[u].stream as int]);
    };
    assert forall|a: int, b: int|
        0 <= a < b < uses.len() && m.spec_conflict(a, b) && m.spec_use_passed(b) implies m.spec_use_passed(a) by {
        lemma_horizon_passed(
            items, uses, points, twrites, entry_streams, passed,
            uses[b].stream as int, uses[b].pos as int, uses[a].stream as int,
        );
    };
    reveal(sourced);
    reveal(stream_ordered);
    assert forall|u: int| #![trigger m.spec_uses()[u]]
        0 <= u < uses.len() && !uses[u].write && m.spec_use_passed(u) implies match uses[u].source {
            Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == uses[u].range
                && uses[w as int].epoch == uses[u].epoch && m.spec_use_passed(w as int),
            None => false,
        } by {
        let w = uses[u].source.unwrap() as int;
        if uses[w].stream == uses[u].stream {
            assert(uses[w].pos < uses[u].pos);
        } else {
            assert(m.spec_conflict(w, u));
        }
    };
}

/// The facts an executable step reads its indices by.
pub(super) proof fn lemma_bounds(m: DeviceModel)
    requires
        m.inv(),
    ensures
        m.pending_items@.len() == m.spec_items().len(),
        m.items_len@.len() == m.spec_items().len(),
        m.passed@.len() == m.spec_items().len(),
        m.lost@.len() == m.spec_items().len(),
        m.horizon@.len() == m.spec_items().len(),
        m.observed@.len() == m.spec_items().len(),
        m.stream_has_entries@.len() == m.spec_items().len(),
        m.tbl@.len() == m.entry_streams@.len(),
        m.dtbl@.len() == m.entry_streams@.len(),
        m.tbl_refs@.len() == m.units@.len(),
        m.dtbl_refs@.len() == m.units@.len(),
        m.uses_len as nat == m.spec_uses().len(),
        m.points_len as nat == m.spec_points().len(),
        m.leases_len as nat == m.spec_leases().len(),
        m.twrites_len as nat == m.spec_twrites().len(),
        m.live_points.wf(),
        m.live_leases.wf(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> (#[trigger] m.pending_items@[s]).wf(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> #[trigger] m.items_len@[s] as nat == m.spec_items()[s].len(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> (#[trigger] m.horizon@[s])@.len() == m.spec_items().len(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> #[trigger] m.passed@[s] <= m.items_len@[s],
        forall|e: int| 0 <= e < m.entry_streams@.len() ==> #[trigger] m.entry_streams@[e] < m.spec_items().len(),
        forall|i: int| #![trigger m.live_uses@[i]] 0 <= i < m.live_uses@.len() ==> {
            &&& (m.live_uses@[i].0 as int) < m.spec_uses().len()
            &&& m.live_uses@[i].1 == m.spec_uses()[m.live_uses@[i].0 as int]
            &&& m.live_uses@[i].1.stream < m.spec_items().len()
            &&& m.live_uses@[i].1.range < m.ranges@.len()
            &&& match m.live_uses@[i].1.rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        },
        m.range_first@.len() == m.ranges@.len(),
        m.range_extra@.len() == m.ranges@.len(),
        forall|x: int| 0 <= x < m.range_first@.len() ==> match #[trigger] m.range_first@[x] {
            Some(entry) => {
                &&& (entry.0 as int) < m.spec_uses().len()
                &&& entry.1 == m.spec_uses()[entry.0 as int]
                &&& entry.1.stream < m.spec_items().len()
                &&& entry.1.range == x
                &&& match entry.1.rank {
                    Some(r) => r < m.reported@.len(),
                    None => true,
                }
            },
            None => true,
        },
        forall|x: int, k: int|
            0 <= x < m.range_extra@.len() && 0 <= k < (#[trigger] m.range_extra@[x])@.len() ==> {
                let entry = #[trigger] m.range_extra@[x]@[k];
                &&& (entry.0 as int) < m.spec_uses().len()
                &&& entry.1 == m.spec_uses()[entry.0 as int]
                &&& entry.1.stream < m.spec_items().len()
                &&& entry.1.range == x
                &&& match entry.1.rank {
                    Some(r) => r < m.reported@.len(),
                    None => true,
                }
            },
        forall|j: int| 0 <= j < m.active_ranges@.len() ==> (#[trigger] m.active_ranges@[j] as int) < m.range_first@.len(),
        forall|p: usize| #[trigger] m.live_points.dom_spec().contains(p) ==> {
            let rec = m.live_points.map_view()[p];
            &&& (p as int) < m.spec_points().len()
            &&& !m.spec_forgotten().contains(p)
            &&& rec.stream < m.spec_items().len()
            &&& rec.cover@.len() == m.spec_items().len()
            &&& m.spec_points()[p as int] == (rec.stream, rec.pos, rec.cover@)
        },
        forall|l: usize| #[trigger] m.live_leases.dom_spec().contains(l) ==> {
            let rec = m.live_leases.map_view()[l];
            &&& (l as int) < m.spec_leases().len()
            &&& rec.live
            &&& rec.range < m.ranges@.len()
            &&& m.spec_leases()[l as int] == rec
        },
        forall|e: int| #![trigger m.tbl@[e]] 0 <= e < m.tbl@.len() ==> match m.tbl@[e].unit {
            Some(u) => u < m.units@.len(),
            None => true,
        },
        forall|e: int| #![trigger m.dtbl@[e]] 0 <= e < m.dtbl@.len() ==> match m.dtbl@[e].unit {
            Some(u) => u < m.units@.len(),
            None => true,
        },
{
    reveal(shape);
    reveal(uses_placed);
    reveal(uses_valid);
    reveal(points_placed);
    reveal(leases_valid);
    reveal(tables_shape);
    reveal(twrites_valid);
    reveal(tbl_held);
    reveal(dtbl_passed);
    reveal(items_compacted);
    reveal(uses_compacted);
    reveal(range_uses_compacted);
    reveal(points_compacted);
    reveal(leases_compacted);
    reveal(table_refs_valid);
    assert forall|s: int| 0 <= s < m.spec_items().len() implies {
        &&& #[trigger] m.items_len@[s] as nat == m.spec_items()[s].len()
        &&& m.passed@[s] <= m.items_len@[s]
    } by {
        assert(m.pending_items@[s].wf());
    };
    assert forall|s: int| 0 <= s < m.spec_items().len() implies (#[trigger] m.horizon@[s])@.len() == m.spec_items().len() by {
        assert(m.spec_horizon()[s] == m.horizon@[s]@);
    };
    assert forall|i: int| #![trigger m.live_uses@[i]] 0 <= i < m.live_uses@.len() implies {
        &&& (m.live_uses@[i].0 as int) < m.spec_uses().len()
        &&& m.live_uses@[i].1 == m.spec_uses()[m.live_uses@[i].0 as int]
        &&& m.live_uses@[i].1.stream < m.spec_items().len()
        &&& m.live_uses@[i].1.range < m.ranges@.len()
        &&& match m.live_uses@[i].1.rank {
            Some(r) => r < m.reported@.len(),
            None => true,
        }
    } by {
        let u = m.live_uses@[i].0 as int;
        assert(m.spec_uses()[u] == m.live_uses@[i].1);
    };
    assert forall|x: int| 0 <= x < m.range_first@.len() implies match #[trigger] m.range_first@[x] {
        Some(entry) => {
            &&& (entry.0 as int) < m.spec_uses().len()
            &&& entry.1 == m.spec_uses()[entry.0 as int]
            &&& entry.1.stream < m.spec_items().len()
            &&& entry.1.range == x
            &&& match entry.1.rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        },
        None => true,
    } by {
        if let Some(entry) = m.range_first@[x] {
            let u = entry.0 as int;
            assert(m.spec_uses()[u] == entry.1);
        }
    };
    assert forall|x: int, k: int|
        0 <= x < m.range_extra@.len() && 0 <= k < (#[trigger] m.range_extra@[x])@.len() implies {
            let entry = #[trigger] m.range_extra@[x]@[k];
            &&& (entry.0 as int) < m.spec_uses().len()
            &&& entry.1 == m.spec_uses()[entry.0 as int]
            &&& entry.1.stream < m.spec_items().len()
            &&& entry.1.range == x
            &&& match entry.1.rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        } by {
        let entry = m.range_extra@[x]@[k];
        let u = entry.0 as int;
        assert(m.spec_uses()[u] == entry.1);
    };
    assert forall|p: usize| #[trigger] m.live_points.dom_spec().contains(p) implies {
        let rec = m.live_points.map_view()[p];
        &&& (p as int) < m.spec_points().len()
        &&& !m.spec_forgotten().contains(p)
        &&& rec.stream < m.spec_items().len()
        &&& rec.cover@.len() == m.spec_items().len()
        &&& m.spec_points()[p as int] == (rec.stream, rec.pos, rec.cover@)
    } by {
        let rec = m.live_points.map_view()[p];
        assert(m.spec_points()[p as int] == (rec.stream, rec.pos, rec.cover@));
    };
    assert forall|l: usize| #[trigger] m.live_leases.dom_spec().contains(l) implies {
        let rec = m.live_leases.map_view()[l];
        &&& (l as int) < m.spec_leases().len()
        &&& rec.live
        &&& rec.range < m.ranges@.len()
        &&& m.spec_leases()[l as int] == rec
    } by {
        assert(m.spec_leases()[l as int] == m.live_leases.map_view()[l]);
    };
    assert forall|e: int| #![trigger m.dtbl@[e]] 0 <= e < m.dtbl@.len() implies match m.dtbl@[e].unit {
        Some(u) => u < m.units@.len(),
        None => true,
    } by {
        let s = m.entry_streams@[e] as int;
        assert(m.dtbl@[e] == tbl_at(m.spec_items(), m.spec_twrites(), s, e, m.passed@[s] as int));
        lemma_tbl_at_unit_bound(
            m.spec_items(),
            m.spec_uses(),
            m.spec_points(),
            m.spec_twrites(),
            m.spec_entry_streams(),
            m.spec_units(),
            s,
            e,
            m.passed@[s] as int,
        );
    };
}

/// The model invariant after a refusal or unchanged step: the `Device.tla` variables are as they were.
pub(super) proof fn lemma_same(pre: DeviceModel, post: DeviceModel)
    requires
        pre.spec_model_inv(),
        DeviceModel::spec_same(pre, post),
    ensures
        post.spec_model_inv(),
{
}

// ----------------------------------------------------------------------------------------------
// The invariant across each action, over the variables the action changes.
// ----------------------------------------------------------------------------------------------

pub(super) proof fn lemma_issue_dual_arena(
    pre: DeviceModel,
    post: DeviceModel,
    s: usize,
    r: Option<usize>,
    b: u64,
    x: usize,
    w: bool,
    f: bool,
    m: bool,
    l: Option<usize>,
    tables: bool,
)
    requires
        pre.spec_model_inv(),
        pre.spec_issue_refusal(s, r, b, x, w, f, l) is None,
        DeviceModel::spec_issue(pre, post, s, r, b, x, w, f, m, l, tables),
    ensures
        ranges_valid(post.spec_ranges()),
        no_ro_writes(post.spec_uses(), post.spec_ranges()),
        table_overwrite_after_leased(post.spec_uses(), post.spec_ranges(), post.spec_passed()),
{
    let (passed, observed) = (pre.spec_passed(), pre.spec_observed());
    let (uses, leases, ranges) = (pre.spec_uses(), pre.spec_leases(), pre.spec_ranges());
    let (uses2, ranges2) = (post.spec_uses(), post.spec_ranges());
    let u = uses.len() as int;
    let use_ = uses2[u];
    assert(use_.range == x && use_.write == w && use_.lease == l);
    assert(ranges2.len() == ranges.len());
    assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges.len() implies {
        &&& ranges2[y].direct == ranges[y].direct
        &&& ranges2[y].read_only == ranges[y].read_only
        &&& ranges2[y].guard == ranges[y].guard
        &&& ranges2[y].table_slot == ranges[y].table_slot
        &&& ranges2[y].mapping == ranges[y].mapping
    } by {};

    assert(ranges_valid(ranges2)) by {
        reveal(ranges_valid);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies {
            &&& (!ranges2[y].direct ==> ranges2[y].mapping == Mapping::Owned)
            &&& (ranges2[y].guard ==> ranges2[y].direct && ranges2[y].mapping == Mapping::Free)
            &&& (ranges2[y].table_slot ==> ranges2[y].direct)
        } by {};
    };
    assert(no_ro_writes(uses2, ranges2)) by {
        reveal(no_ro_writes);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& !ranges2[uses2[v].range as int].guard
            &&& (ranges2[uses2[v].range as int].read_only ==> !uses2[v].write)
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(table_overwrite_after_leased(uses2, ranges2, passed)) by {
        reveal(table_overwrite_after_leased);
        reveal(uses_placed);
        reveal(shape);
        reveal(uses_valid);
        reveal(leased);
        reveal(truth);
        reveal(ranges_valid);
        assert forall|r0: int, v: int| #![trigger uses2[r0], uses2[v]]
            0 <= r0 < v < uses2.len()
                && ranges2[uses2[v].range as int].table_slot
                && uses2[v].range == uses2[r0].range
                && uses2[v].write
                && uses2[r0].lease != uses2[v].lease implies
            use_passed(uses2, passed, r0) by {
            assert(uses2[r0] == uses[r0]);
            if v < u {
                assert(uses2[v] == uses[v]);
                assert(use_passed(uses, passed, r0));
            } else {
                assert(v == u);
                assert(uses2[v].range == x && uses2[v].write && uses2[v].lease == l);
                assert(ranges[x as int].table_slot);
                assert(ranges[x as int].direct);
                let lr = uses[r0].lease.unwrap() as int;
                assert(0 <= lr < leases.len() && leases[lr].range == x);
                assert(Some(lr as usize) != l);
                assert(!leases[lr].live);
                assert(ended(uses, observed, r0));
                assert(observed[uses[r0].stream as int] <= passed[uses[r0].stream as int]);
                assert(use_passed(uses, passed, r0));
            }
        };
    };
}

pub(super) proof fn lemma_issue(
    pre: DeviceModel,
    post: DeviceModel,
    s: usize,
    r: Option<usize>,
    b: u64,
    x: usize,
    w: bool,
    f: bool,
    m: bool,
    l: Option<usize>,
    tables: bool,
)
    requires
        pre.spec_model_inv(),
        pre.spec_issue_refusal(s, r, b, x, w, f, l) is None,
        DeviceModel::spec_issue(pre, post, s, r, b, x, w, f, m, l, tables),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon(), pre.spec_observed());
    let (uses, points, reported, leases, ranges) = (pre.spec_uses(), pre.spec_points(), pre.spec_reported(), pre.spec_leases(), pre.spec_ranges());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, uses2) = (post.spec_items(), post.spec_uses());
    let n = items.len();
    let u = uses.len() as int;
    let len = items[s as int].len() as int;
    reveal(bounded);
    let use_ = uses2[u];
    assert(use_.stream == s && use_.pos == len && use_.range == x && use_.lease == l);
    assert(use_.write == w && use_.fill == f && use_.epoch == ranges[x as int].epoch);
    // A write changes only its range's last write.
    let ranges2 = post.spec_ranges();
    assert(ranges2.len() == ranges.len());
    assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges.len() implies {
        &&& ranges2[y].direct == ranges[y].direct
        &&& ranges2[y].read_only == ranges[y].read_only
        &&& ranges2[y].guard == ranges[y].guard
        &&& ranges2[y].table_slot == ranges[y].table_slot
        &&& ranges2[y].mapping == ranges[y].mapping
        &&& ranges2[y].epoch == ranges[y].epoch
        &&& (y != x as int || !(w && f) ==> ranges2[y].written == ranges[y].written)
        &&& (y == x as int && w && f ==> ranges2[y].written == Some(u as usize))
    } by {};

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points, s as int, Item::Use(u as usize));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites, s as int, Item::Use(u as usize));
    assert(bounded(items2, uses2.len(), points.len(), leases.len(), twrites.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon, observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses2, points, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses2.len() && uses2[v as int].stream == k && uses2[v as int].pos == i,
                Item::Record(p) => p < points.len() && points[p as int].0 == k && points[p as int].1 == i,
                Item::Wait(p) => p < points.len() && points[p as int].0 != k,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Use(v) => assert(uses2[v as int] == uses[v as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses2, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& uses2[v].stream < items2.len()
            &&& uses2[v].pos < items2[uses2[v].stream as int].len()
            &&& items2[uses2[v].stream as int][uses2[v].pos as int] == Item::Use(v as usize)
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
                let k = uses[v].stream as int;
                assert(items2[k][uses[v].pos as int] == items[k][uses[v].pos as int]);
            }
        };
    };
    assert(leases_valid(leases, ranges2)) by {
        reveal(leases_valid);
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() implies
            leases[k].range < ranges2.len() && ranges2[leases[k].range as int].direct by {
            assert(ranges2[leases[k].range as int].direct == ranges[leases[k].range as int].direct);
        };
    };
    lemma_issue_dual_arena(pre, post, s, r, b, x, w, f, m, l, tables);
    assert(sourced(uses2, ranges2)) by {
        reveal(sourced);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies if uses2[v].write {
            uses2[v].source is None
        } else {
            match uses2[v].source {
                Some(k) => k < v && uses2[k as int].write && uses2[k as int].fill
                    && uses2[k as int].range == uses2[v].range
                    && uses2[k as int].epoch == uses2[v].epoch,
                None => false,
            }
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
                match uses[v].source {
                    Some(k) => assert(uses2[k as int] == uses[k as int]),
                    None => {},
                }
            } else if !w {
                let k = ranges[x as int].written.unwrap() as int;
                assert(uses2[k] == uses[k]);
            }
        };
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies match ranges2[y].written {
            Some(k) => k < uses2.len() && uses2[k as int].write && uses2[k as int].fill
                && uses2[k as int].range == y
                && uses2[k as int].epoch == ranges2[y].epoch,
            None => true,
        } by {
            match ranges2[y].written {
                Some(k) => {
                    if k < u {
                        assert(uses2[k as int] == uses[k as int]);
                    }
                },
                None => {},
            }
        };
    };
    assert(stream_ordered(uses2)) by {
        reveal(stream_ordered);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses2[a], uses2[c]]
            0 <= a < c < uses2.len() && uses2[a].stream == uses2[c].stream implies uses2[a].pos < uses2[c].pos by {
            assert(uses2[a] == uses[a]);
            if c < u {
                assert(uses2[c] == uses[c]);
            }
        };
    };
    assert(uses_valid(uses2, ranges2, reported, leases)) by {
        reveal(uses_valid);
        reveal(leases_valid);
        reveal(leased);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& uses2[v].range < ranges.len()
            &&& match uses2[v].rank {
                Some(q) => q < reported.len() && uses2[v].batch >= 1,
                None => uses2[v].batch == 0,
            }
            &&& if ranges[uses2[v].range as int].direct {
                match uses2[v].lease {
                    Some(k) => k < leases.len() && leases[k as int].range == uses2[v].range
                        && leases[k as int].epoch == uses2[v].epoch,
                    None => false,
                }
            } else {
                uses2[v].lease is None
            }
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            } else if ranges[x as int].direct {
                let k = l.unwrap() as int;
                assert(leases[k].live);
                assert(leases_valid(leases, ranges));
            }
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|p: int| #![trigger points[p]] 0 <= p < points.len() implies
            items2[points[p].0 as int][points[p].1 as int] == Item::Record(p as usize) by {
            assert(items2[points[p].0 as int][points[p].1 as int] == items[points[p].0 as int][points[p].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|p: int, t: int| #![trigger points[p].2[t]]
            0 <= p < points.len() && 0 <= t < n && t != points[p].0 implies
            points[p].2[t] as int == horizon_at(items2, points, points[p].0 as int, points[p].1 as int, t) by {
            assert(horizon_at(items2, points, points[p].0 as int, points[p].1 as int, t)
                == horizon_at(items, points, points[p].0 as int, points[p].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Use(u as usize));
                assert(horizon_at(items2, points, k, len + 1, t) == horizon_at(items2, points, k, len, t));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses2, passed, items2, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses2[a], uses2[c]]
            0 <= a < c < uses2.len() && conflict(uses2, a, c) implies
            use_passed(uses2, passed, a) || (uses2[a].pos as int) < horizon_at(
                items2, points, uses2[c].stream as int, uses2[c].pos as int, uses2[a].stream as int) by {
            assert(uses2[a] == uses[a]);
            if c < u {
                assert(uses2[c] == uses[c]);
                assert(conflict(uses, a, c));
                assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                    == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
            } else {
                // The order rule held when the use was issued.
                let ta = uses[a].stream as int;
                assert(c == u);
                assert(uses2[c] == use_);
                assert(uses[a].stream != s && uses[a].range == x && (uses[a].write || w));
                assert(pre.spec_known(s as int, a));
                assert(0 <= ta < n);
                assert(horizon_at(items2, points, s as int, len, ta) == horizon_at(items, points, s as int, len, ta));
                if (uses[a].pos as int) < horizon[s as int][ta] as int {
                    assert(horizon[s as int][ta] as int == horizon_at(items, points, s as int, len, ta));
                } else if ended(uses, observed, a) {
                    reveal(shape);
                    assert(observed[ta] <= passed[ta]);
                } else {
                    match uses[a].rank {
                        Some(q) => {
                            assert(uses[a].batch <= reported[q as int]);
                            assert(ended(uses, observed, a));
                        },
                        None => {},
                    }
                }
            }
        };
    };
    assert(completion(uses2, reported, observed)) by {
        reveal(completion);
        reveal(uses_valid);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies match uses2[v].rank {
            Some(q) => uses2[v].batch <= reported[q as int] ==> ended(uses2, observed, v),
            None => true,
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(issued_after_remap(uses2, ranges2, observed)) by {
        reveal(issued_after_remap);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies
            ranges2[y].remapped <= uses2.len() by {
            assert(ranges2[y].remapped == ranges[y].remapped);
        };
        assert forall|v: int| #![trigger uses2[v]]
            0 <= v < uses2.len() && ranges2[uses2[v].range as int].direct && !ended(uses2, observed, v) implies
            v >= ranges2[uses2[v].range as int].remapped by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
            assert(ranges2[uses2[v].range as int].remapped == ranges[uses2[v].range as int].remapped);
        };
    };
    assert(leased(uses2, ranges2, leases, observed)) by {
        reveal(leased);
        assert forall|v: int| #![trigger uses2[v]]
            0 <= v < uses2.len() && ranges2[uses2[v].range as int].direct && !ended(uses2, observed, v) implies
            leases[uses2[v].lease.unwrap() as int].live by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() && leases[k].live implies
            ranges2[leases[k].range as int].mapping != Mapping::Free
                && ranges2[leases[k].range as int].epoch == leases[k].epoch by {
            reveal(leases_valid);
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl, dtbl)) by {
        reveal(tables_shape);
    };
    assert(uses_tables_valid(uses2, stream_has_entries)) by {
        reveal(uses_tables_valid);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() && uses2[v].tables implies
            stream_has_entries[uses2[v].stream as int] by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(tbl_current(items2, twrites, entry_streams, tbl)) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() implies
            tbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Use(u as usize));
                assert(tbl_at(items2, twrites, k, e, len + 1) == tbl_at(items2, twrites, k, e, len));
                assert(tbl_at(items2, twrites, k, e, len) == tbl_at(items, twrites, k, e, len));
            } else {
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites, k, e, items[k].len() as int)
                    == tbl_at(items, twrites, k, e, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() implies
            dtbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            assert(tbl_at(items2, twrites, k, e, passed[k] as int) == tbl_at(items, twrites, k, e, passed[k] as int));
        };
    };
    assert(entries_safe(uses2, items2, twrites, entry_streams, tbl, units, observed)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        reveal(tables_shape);
        reveal(tbl_current);
        reveal(tbl_held);
        assert forall|a: int, e: int| #![trigger uses2[a], entry_streams[e]]
            0 <= a < uses2.len()
                && uses2[a].tables
                && !ended(uses2, observed, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses2[a].stream implies {
                let slot = tbl_at(items2, twrites, uses2[a].stream as int, e, uses2[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            if a < u {
                assert(uses2[a] == uses[a]);
                assert(tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int)
                    == tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int));
            } else {
                assert(uses2[a] == use_);
                assert(tbl_at(items2, twrites, s as int, e, len) == tbl_at(items, twrites, s as int, e, len));
                assert(tbl_at(items, twrites, s as int, e, len) == tbl[e]);
            }
        };
    };
}

pub(super) proof fn lemma_record(pre: DeviceModel, post: DeviceModel, s: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_record_refusal(s) is None,
        DeviceModel::spec_record(pre, post, s),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, points2) = (post.spec_items(), post.spec_points());
    let n = items.len();
    let p = points.len() as int;
    let len = items[s as int].len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points2, s as int, Item::Record(p as usize));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites, s as int, Item::Record(p as usize));
    assert(bounded(items2, uses.len(), points2.len(), pre.spec_leases().len(), twrites.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon, pre.spec_observed())) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses, points2, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points2.len() && points2[q as int].0 == k && points2[q as int].1 == i,
                Item::Wait(q) => q < points2.len() && points2[q as int].0 != k,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Record(q) => assert(points2[q as int] == points[q as int]),
                    Item::Wait(q) => assert(points2[q as int] == points[q as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points2, items2)) by {
        reveal(points_placed);
        reveal(shape);
        assert forall|q: int| #![trigger points2[q]] 0 <= q < points2.len() implies {
            &&& points2[q].0 < items2.len()
            &&& points2[q].1 < items2[points2[q].0 as int].len()
            &&& items2[points2[q].0 as int][points2[q].1 as int] == Item::Record(q as usize)
            &&& points2[q].2.len() == items2.len()
            &&& points2[q].2[points2[q].0 as int] == points2[q].1
        } by {
            if q < p {
                assert(points2[q] == points[q]);
                assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
            }
        };
    };
    assert(covers_recorded(items2, points2)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        reveal(horizons);
        assert forall|q: int, t: int| #![trigger points2[q].2[t]]
            0 <= q < points2.len() && 0 <= t < n && t != points2[q].0 implies
            points2[q].2[t] as int == horizon_at(items2, points2, points2[q].0 as int, points2[q].1 as int, t) by {
            if q < p {
                assert(points2[q] == points[q]);
                assert(horizon_at(items2, points2, points[q].0 as int, points[q].1 as int, t)
                    == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
            } else {
                assert(points2[q].2[t] == horizon[s as int][t]);
                assert(horizon_at(items2, points2, s as int, len, t) == horizon_at(items, points, s as int, len, t));
            }
        };
    };
    assert(horizons(items2, points2, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points2, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Record(p as usize));
                assert(horizon_at(items2, points2, k, len + 1, t) == horizon_at(items2, points2, k, len, t));
                assert(horizon_at(items2, points2, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points2, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points2)) by {
        reveal(waits_passed);
        reveal(shape);
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points2, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => assert(points2[q as int] == points[q as int]),
                _ => {},
            }
        };
    };
    assert(covers_passed(points2, passed)) by {
        reveal(covers_passed);
        reveal(covers_recorded);
        reveal(points_placed);
        reveal(shape);
        assert forall|q: int, t: int| #![trigger points2[q].2[t]]
            0 <= q < points2.len() && 0 <= t < passed.len() && point_passed(points2, passed, q) implies
            points2[q].2[t] <= passed[t] by {
            if q < p {
                assert(points2[q] == points[q]);
            } else {
                assert(points2[q].0 == s && points2[q].1 as int == len);
                assert(passed[s as int] <= len);
            }
        };
    };
    assert(ordered(uses, passed, items2, points2)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points2, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points2, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl, dtbl)) by {
        reveal(tables_shape);
    };
    assert(tbl_current(items2, twrites, entry_streams, tbl)) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() implies
            tbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Record(p as usize));
                assert(tbl_at(items2, twrites, k, e, len + 1) == tbl_at(items2, twrites, k, e, len));
                assert(tbl_at(items2, twrites, k, e, len) == tbl_at(items, twrites, k, e, len));
            } else {
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites, k, e, items[k].len() as int)
                    == tbl_at(items, twrites, k, e, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() implies
            dtbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            assert(tbl_at(items2, twrites, k, e, passed[k] as int) == tbl_at(items, twrites, k, e, passed[k] as int));
        };
    };
    assert(entries_safe(uses, items2, twrites, entry_streams, tbl, units, pre.spec_observed())) by {
        reveal(entries_safe);
        reveal(uses_placed);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, pre.spec_observed(), a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int)
                == tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int));
        };
    };
}

pub(super) proof fn lemma_wait(pre: DeviceModel, post: DeviceModel, s: usize, p: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_wait_refusal(s, p) is None,
        DeviceModel::spec_wait(pre, post, s, p),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, horizon2) = (post.spec_items(), post.spec_horizon());
    let n = items.len();
    let len = items[s as int].len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points, s as int, Item::Wait(p));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites, s as int, Item::Wait(p));
    assert(bounded(items2, uses.len(), points.len(), pre.spec_leases().len(), twrites.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon2, pre.spec_observed())) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
        assert forall|k: int| 0 <= k < n implies (#[trigger] horizon2[k]).len() == n by {};
    };
    assert(items_named(items2, uses, points, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points.len() && points[q as int].0 == k && points[q as int].1 == i,
                Item::Wait(q) => q < points.len() && points[q as int].0 != k,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|q: int| #![trigger points[q]] 0 <= q < points.len() implies
            items2[points[q].0 as int][points[q].1 as int] == Item::Record(q as usize) by {
            assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < n && t != points[q].0 implies
            points[q].2[t] as int == horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t) by {
            assert(horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t)
                == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon2)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon2[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon2[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Wait(p));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
                let cover = pre.spec_points()[p as int].2;
                let raised = Seq::new(
                    pre.spec_streams() as nat,
                    |j: int| spec_max(pre.spec_horizon()[s as int][j] as int, cover[j] as int) as usize,
                );
                reveal(shape);
                assert(horizon2 == pre.spec_horizon().update(s as int, raised));
                assert(horizon2[k] == raised);
                assert(raised[t] == spec_max(horizon[k][t] as int, points[p as int].2[t] as int) as usize);
                assert(horizon2[k][t] as int == spec_max(horizon[k][t] as int, points[p as int].2[t] as int));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon2[k] == horizon[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses, passed, items2, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl, dtbl)) by {
        reveal(tables_shape);
    };
    assert(tbl_current(items2, twrites, entry_streams, tbl)) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() implies
            tbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Wait(p));
                assert(tbl_at(items2, twrites, k, e, len + 1) == tbl_at(items2, twrites, k, e, len));
                assert(tbl_at(items2, twrites, k, e, len) == tbl_at(items, twrites, k, e, len));
            } else {
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites, k, e, items[k].len() as int)
                    == tbl_at(items, twrites, k, e, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() implies
            dtbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            assert(tbl_at(items2, twrites, k, e, passed[k] as int) == tbl_at(items, twrites, k, e, passed[k] as int));
        };
    };
    assert(entries_safe(uses, items2, twrites, entry_streams, tbl, units, pre.spec_observed())) by {
        reveal(entries_safe);
        reveal(uses_placed);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, pre.spec_observed(), a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int)
                == tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int));
        };
    };
}

pub(super) proof fn lemma_pass(pre: DeviceModel, post: DeviceModel, s: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_pass_refusal(s) is None,
        DeviceModel::spec_pass(pre, post, s),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_observed());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (passed2, dtbl2) = (post.spec_passed(), post.spec_dtbl());
    let n = items.len();
    let at = passed[s as int] as int;
    reveal(bounded);
    reveal(shape);
    assert(at < items[s as int].len() && items[s as int].len() < usize::MAX);
    assert(passed2[s as int] as int == at + 1);
    assert forall|k: int| 0 <= k < n implies #[trigger] passed2[k] >= passed[k] by {};

    assert(shape(items, passed2, pre.spec_lost(), pre.spec_horizon(), observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed2[k] <= items[k].len() by {};
    };
    assert(waits_passed(items, passed2, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed2[k] implies
            match (#[trigger] items[k][i]) {
                Item::Wait(q) => point_passed(points, passed2, q as int),
                _ => true,
            } by {
            match items[k][i] {
                Item::Wait(q) => {
                    if !(k == s as int && i == at) {
                        assert(point_passed(points, passed, q as int));
                    }
                },
                _ => {},
            }
        };
    };
    assert(covers_passed(points, passed2)) by {
        reveal(covers_passed);
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < passed2.len() && point_passed(points, passed2, q) implies
            points[q].2[t] <= passed2[t] by {
            if !point_passed(points, passed, q) {
                // The point passed now: it is the item at `at` of `s`.
                assert(points[q].0 == s && points[q].1 == at);
                if t != s as int {
                    lemma_horizon_passed(items, uses, points, twrites, entry_streams, passed, s as int, at, t);
                }
            }
        };
    };
    assert(truth(observed, passed2)) by {
        reveal(truth);
        assert forall|t: int| #![trigger observed[t]] 0 <= t < observed.len() implies observed[t] <= passed2[t] by {};
    };
    assert(ordered(uses, passed2, items, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed2, a) || (uses[a].pos as int) < horizon_at(
                items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {};
    };
    assert(tables_shape(items, entry_streams, stream_has_entries, tbl, dtbl2)) by {
        reveal(tables_shape);
    };
    assert(dtbl_passed(items, passed2, twrites, entry_streams, dtbl2)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(items_named);
        assert forall|e: int| #![trigger dtbl2[e]] 0 <= e < entry_streams.len() implies
            dtbl2[e] == tbl_at(items, twrites, entry_streams[e] as int, e, passed2[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                match items[s as int][at] {
                    Item::Table(tw) => {
                        let w = twrites[tw as int];
                        assert(dtbl2 == dtbl.update(w.entry as int, TableSlot { unit: w.unit, grown: w.grown }));
                        if w.entry as int == e {
                            assert(dtbl2[e] == TableSlot { unit: w.unit, grown: w.grown });
                        } else {
                            assert(dtbl2[e] == dtbl[e]);
                        }
                    },
                    _ => {
                        assert(dtbl2[e] == dtbl[e]);
                    },
                }
            } else {
                match items[s as int][at] {
                    Item::Table(tw) => {
                        let w = twrites[tw as int];
                        assert(entry_streams[w.entry as int] == s);
                        assert(w.entry as int != e);
                        assert(dtbl2[e] == dtbl[e]);
                    },
                    _ => {
                        assert(dtbl2[e] == dtbl[e]);
                    },
                }
            }
        };
    };
    assert(table_overwrite_after_leased(uses, pre.spec_ranges(), passed2)) by {
        reveal(table_overwrite_after_leased);
        assert forall|r: int, u: int| #![trigger uses[r], uses[u]]
            0 <= r < u < uses.len()
                && pre.spec_ranges()[uses[u].range as int].table_slot
                && uses[u].range == uses[r].range
                && uses[u].write
                && uses[r].lease != uses[u].lease implies
            use_passed(uses, passed2, r) by {
            assert(use_passed(uses, passed, r));
            assert(passed[uses[r].stream as int] <= passed2[uses[r].stream as int]);
        };
    };
    assert(!post.spec_fault()) by {
        reveal(items_named);
        reveal(truth);
        reveal(dtbl_passed);
        reveal(entries_safe);
        match items[s as int][at] {
            Item::Use(u) => {
                if uses[u as int].tables {
                    assert(uses[u as int].stream == s && uses[u as int].pos == at);
                    assert(observed[s as int] <= passed[s as int]);
                    assert(!ended(uses, observed, u as int));
                    assert forall|e: int|
                        0 <= e < entry_streams.len() && entry_streams[e] == s implies
                        match dtbl[e].unit {
                            Some(unit) => units[unit as int].held && units[unit as int].grown == dtbl[e].grown,
                            None => true,
                        } by {
                        assert(dtbl[e] == tbl_at(items, twrites, s as int, e, at));
                    };
                }
            },
            _ => {},
        }
    };
}

pub(super) proof fn lemma_observe(pre: DeviceModel, post: DeviceModel, p: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_observe_refusal(p) is None,
        DeviceModel::spec_observe(pre, post, p),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_observed());
    let (uses, points, ranges, leases) = (pre.spec_uses(), pre.spec_points(), pre.spec_ranges(), pre.spec_leases());
    let (entry_streams, units, tbl, twrites) = (pre.spec_entry_streams(), pre.spec_units(), pre.spec_tbl(), pre.spec_twrites());
    let observed2 = post.spec_observed();
    let n = items.len();
    reveal(shape);
    reveal(points_placed);
    reveal(covers_passed);
    reveal(truth);
    reveal(completion);
    reveal(leased);
    assert(observed2.len() == n);
    assert(truth(observed2, passed)) by {
        assert forall|t: int| #![trigger observed2[t]] 0 <= t < observed2.len() implies observed2[t] <= passed[t] by {
            assert(points[p as int].2[t] <= passed[t]);
        };
    };
    assert(completion(uses, pre.spec_reported(), observed2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies match uses[v].rank {
            Some(q) => uses[v].batch <= pre.spec_reported()[q as int] ==> ended(uses, observed2, v),
            None => true,
        } by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(issued_after_remap(uses, ranges, observed2)) by {
        reveal(issued_after_remap);
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed2, v) implies
            v >= ranges[uses[v].range as int].remapped by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(leased(uses, ranges, leases, observed2)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed2, v) implies
            leases[uses[v].lease.unwrap() as int].live by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(entries_safe(uses, items, twrites, entry_streams, tbl, units, observed2)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed2, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(observed2[uses[a].stream as int] >= observed[uses[a].stream as int]);
            assert(!ended(uses, observed, a));
        };
    };
}

pub(super) proof fn lemma_report(pre: DeviceModel, post: DeviceModel, r: usize, n: u64)
    requires
        pre.spec_model_inv(),
        pre.spec_report_refusal(r, n) is None,
        DeviceModel::spec_report(pre, post, r, n),
    ensures
        post.spec_model_inv(),
{
    let (uses, observed, reported) = (pre.spec_uses(), pre.spec_observed(), pre.spec_reported());
    let reported2 = post.spec_reported();
    reveal(uses_valid);
    reveal(completion);
    assert(uses_valid(uses, pre.spec_ranges(), reported2, pre.spec_leases()));
    assert(completion(uses, reported2, observed)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies match uses[v].rank {
            Some(q) => uses[v].batch <= reported2[q as int] ==> ended(uses, observed, v),
            None => true,
        } by {
            match uses[v].rank {
                Some(q) => {
                    if q == r && uses[v].batch <= reported2[q as int] && uses[v].batch > reported[q as int] {
                        assert(pre.spec_ended(v));
                    }
                },
                None => {},
            }
        };
    };
}

pub(super) proof fn lemma_grant(pre: DeviceModel, post: DeviceModel, x: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_grant_refusal(x) is None,
        DeviceModel::spec_grant(pre, post, x),
    ensures
        post.spec_model_inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let leases2 = post.spec_leases();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(leased);
    assert(bounded(pre.spec_items(), uses.len(), pre.spec_points().len(), leases2.len(), pre.spec_twrites().len())) by {
        reveal(bounded);
    };
    assert(uses_valid(uses, ranges, pre.spec_reported(), leases2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() && ranges[uses[v].range as int].direct implies
            match uses[v].lease {
                Some(k) => k < leases2.len() && leases2[k as int].range == uses[v].range
                    && leases2[k as int].epoch == uses[v].epoch,
                None => false,
            } by {
            match uses[v].lease {
                Some(k) => assert(leases2[k as int] == leases[k as int]),
                None => {},
            }
        };
    };
    assert(leases_valid(leases2, ranges)) by {
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() implies
            leases2[k].range < ranges.len() && ranges[leases2[k].range as int].direct by {
            if k < leases.len() {
                assert(leases2[k] == leases[k]);
            }
        };
    };
    assert(leased(uses, ranges, leases2, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases2[uses[v].lease.unwrap() as int].live by {
            assert(leases2[uses[v].lease.unwrap() as int] == leases[uses[v].lease.unwrap() as int]);
        };
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() && leases2[k].live implies
            ranges[leases2[k].range as int].mapping != Mapping::Free
                && ranges[leases2[k].range as int].epoch == leases2[k].epoch by {
            if k < leases.len() {
                assert(leases2[k] == leases[k]);
            }
        };
    };
}

pub(super) proof fn lemma_return(pre: DeviceModel, post: DeviceModel, l: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_return_refusal(l) is None,
        DeviceModel::spec_return(pre, post, l),
    ensures
        post.spec_model_inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let leases2 = post.spec_leases();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(leased);
    assert(uses_valid(uses, ranges, pre.spec_reported(), leases2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() && ranges[uses[v].range as int].direct implies
            match uses[v].lease {
                Some(k) => k < leases2.len() && leases2[k as int].range == uses[v].range
                    && leases2[k as int].epoch == uses[v].epoch,
                None => false,
            } by {};
    };
    assert(leases_valid(leases2, ranges)) by {
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() implies
            leases2[k].range < ranges.len() && ranges[leases2[k].range as int].direct by {
            assert(leases2[k].range == leases[k].range);
        };
    };
    assert(leased(uses, ranges, leases2, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases2[uses[v].lease.unwrap() as int].live by {
            if uses[v].lease == Some(l) {
                assert(pre.spec_ended(v));
            }
        };
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() && leases2[k].live implies
            ranges[leases2[k].range as int].mapping != Mapping::Free
                && ranges[leases2[k].range as int].epoch == leases2[k].epoch by {
            assert(leases[k].live);
        };
    };
}

/// The invariant after range `x` changed to `mapping` under `epoch`: a change that frees the
/// range or changes its mapping leaves no live lease of it.
/// The invariant after range `x` became `range` (`Map`, `Release`, `Unmap`, `Place`): it keeps
/// whether it is directly addressed; a page stays mapped; a change that frees a direct range or
/// changes its mapping leaves no live lease of it; and a range whose mapping or placement changes
/// is unwritten for it; a range whose backing is replaced in place (`Remap`) has no unended use
/// and records the uses issued so far.
pub(super) proof fn lemma_remap(pre: DeviceModel, post: DeviceModel, x: usize, range: RangeRecord)
    requires
        pre.spec_model_inv(),
        x < pre.spec_ranges().len(),
        range.direct == pre.spec_ranges()[x as int].direct,
        range.read_only == pre.spec_ranges()[x as int].read_only,
        range.guard == pre.spec_ranges()[x as int].guard,
        range.table_slot == pre.spec_ranges()[x as int].table_slot,
        !range.direct ==> range.mapping == Mapping::Owned,
        range.guard ==> range.mapping == Mapping::Free,
        range.epoch == pre.spec_ranges()[x as int].epoch ==> range.written == pre.spec_ranges()[x as int].written,
        range.epoch != pre.spec_ranges()[x as int].epoch ==> range.written is None,
        range.direct && (range.mapping == Mapping::Free || range.epoch != pre.spec_ranges()[x as int].epoch) ==>
            forall|l: int| 0 <= l < pre.spec_leases().len() && pre.spec_leases()[l].range == x ==>
                !pre.spec_leases()[l].live,
        range.remapped == pre.spec_ranges()[x as int].remapped || {
            &&& range.remapped == pre.spec_uses().len()
            &&& forall|u: int| #![trigger pre.spec_uses()[u]]
                0 <= u < pre.spec_uses().len() && pre.spec_uses()[u].range == x ==> pre.spec_ended(u)
        },
        DeviceModel::spec_remapped(pre, post, x, range),
    ensures
        post.spec_model_inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let ranges2 = post.spec_ranges();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(ranges_valid);
    reveal(leased);
    reveal(sourced);
    assert forall|y: int| 0 <= y < ranges.len() implies {
        &&& (#[trigger] ranges2[y]).direct == ranges[y].direct
        &&& ranges2[y].read_only == ranges[y].read_only
        &&& ranges2[y].guard == ranges[y].guard
        &&& ranges2[y].table_slot == ranges[y].table_slot
    } by {};
    assert(uses_valid(uses, ranges2, pre.spec_reported(), leases)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            ranges2[uses[v].range as int].direct == ranges[uses[v].range as int].direct by {};
    };
    assert(leases_valid(leases, ranges2)) by {
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() implies
            ranges2[leases[k].range as int].direct by {};
    };
    assert(ranges_valid(ranges2)) by {
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies {
            &&& (!ranges2[y].direct ==> ranges2[y].mapping == Mapping::Owned)
            &&& (ranges2[y].guard ==> ranges2[y].direct && ranges2[y].mapping == Mapping::Free)
            &&& (ranges2[y].table_slot ==> ranges2[y].direct)
        } by {};
    };
    assert(no_ro_writes(uses, ranges2)) by {
        reveal(no_ro_writes);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies {
            &&& !ranges2[uses[v].range as int].guard
            &&& (ranges2[uses[v].range as int].read_only ==> !uses[v].write)
        } by {};
    };
    assert(table_overwrite_after_leased(uses, ranges2, pre.spec_passed())) by {
        reveal(table_overwrite_after_leased);
        assert forall|r: int, v: int| #![trigger uses[r], uses[v]]
            0 <= r < v < uses.len()
                && ranges2[uses[v].range as int].table_slot
                && uses[v].range == uses[r].range
                && uses[v].write
                && uses[r].lease != uses[v].lease implies
            use_passed(uses, pre.spec_passed(), r) by {};
    };
    assert(leased(uses, ranges2, leases, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges2[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases[uses[v].lease.unwrap() as int].live by {
            assert(ranges[uses[v].range as int].direct);
        };
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() && leases[k].live implies
            ranges2[leases[k].range as int].mapping != Mapping::Free
                && ranges2[leases[k].range as int].epoch == leases[k].epoch by {
            assert(ranges[leases[k].range as int].direct);
        };
    };
    assert(issued_after_remap(uses, ranges2, observed)) by {
        reveal(issued_after_remap);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies
            ranges2[y].remapped <= uses.len() by {};
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges2[uses[v].range as int].direct && !ended(uses, observed, v) implies
            v >= ranges2[uses[v].range as int].remapped by {
            assert(ranges[uses[v].range as int].direct);
        };
    };
    assert(sourced(uses, ranges2)) by {
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies match ranges2[y].written {
            Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == y
                && uses[w as int].epoch == ranges2[y].epoch,
            None => true,
        } by {};
    };
}

pub(super) proof fn lemma_set_entry(pre: DeviceModel, post: DeviceModel, e: usize, u: Option<usize>)
    requires
        pre.spec_model_inv(),
        pre.spec_set_entry_refusal(e, u) is None,
        DeviceModel::spec_set_entry(pre, post, e, u),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon(), pre.spec_observed());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, twrites2, tbl2, units2) = (post.spec_items(), post.spec_twrites(), post.spec_tbl(), post.spec_units());
    let n = items.len();
    reveal(tables_shape);
    let s = entry_streams[e as int];
    let len = items[s as int].len() as int;
    let tw = twrites.len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points, s as int, Item::Table(tw as usize));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites2, s as int, Item::Table(tw as usize));

    assert(bounded(items2, uses.len(), points.len(), pre.spec_leases().len(), twrites2.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };
    assert(shape(items2, passed, pre.spec_lost(), horizon, observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses, points, twrites2, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points.len() && points[q as int].0 == k && points[q as int].1 == i,
                Item::Wait(q) => q < points.len() && points[q as int].0 != k,
                Item::Table(id) => id < twrites2.len()
                    && twrites2[id as int].entry < entry_streams.len()
                    && entry_streams[twrites2[id as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Table(id) => assert(twrites2[id as int] == twrites[id as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|q: int| #![trigger points[q]] 0 <= q < points.len() implies
            items2[points[q].0 as int][points[q].1 as int] == Item::Record(q as usize) by {
            assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < n && t != points[q].0 implies
            points[q].2[t] as int == horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t) by {
            assert(horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t)
                == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Table(tw as usize));
                assert(horizon_at(items2, points, k, len + 1, t) == horizon_at(items2, points, k, len, t));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t)
                    == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses, passed, items2, points)) by {
        reveal(ordered);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl2, dtbl));
    assert(twrites_valid(twrites2, entry_streams, units2)) by {
        reveal(twrites_valid);
        assert forall|id: int| #![trigger twrites2[id]] 0 <= id < twrites2.len() implies {
            &&& twrites2[id].entry < entry_streams.len()
            &&& match twrites2[id].unit {
                Some(unit) => unit < units2.len(),
                None => true,
            }
        } by {
            if id < tw {
                assert(twrites2[id] == twrites[id]);
            }
        };
    };
    assert(tbl_current(items2, twrites2, entry_streams, tbl2)) by {
        reveal(tbl_current);
        assert forall|e2: int| #![trigger tbl2[e2]] 0 <= e2 < entry_streams.len() implies
            tbl2[e2] == tbl_at(items2, twrites2, entry_streams[e2] as int, e2, items2[entry_streams[e2] as int].len() as int) by {
            let k = entry_streams[e2] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Table(tw as usize));
                assert(twrites2[tw].entry == e);
                if e2 == e as int {
                    assert(tbl2[e2] == TableSlot { unit: twrites2[tw].unit, grown: twrites2[tw].grown });
                } else {
                    assert(tbl2[e2] == tbl[e2]);
                    assert(tbl_at(items2, twrites2, k, e2, len + 1) == tbl_at(items2, twrites2, k, e2, len));
                    assert(tbl_at(items2, twrites2, k, e2, len) == tbl_at(items, twrites, k, e2, len));
                }
            } else {
                assert(e2 != e as int);
                assert(tbl2[e2] == tbl[e2]);
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites2, k, e2, items[k].len() as int)
                    == tbl_at(items, twrites, k, e2, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites2, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(shape);
        assert forall|e2: int| #![trigger dtbl[e2]] 0 <= e2 < entry_streams.len() implies
            dtbl[e2] == tbl_at(items2, twrites2, entry_streams[e2] as int, e2, passed[entry_streams[e2] as int] as int) by {
            let k = entry_streams[e2] as int;
            assert(tbl_at(items2, twrites2, k, e2, passed[k] as int)
                == tbl_at(items, twrites, k, e2, passed[k] as int));
        };
    };
    assert(tbl_held(tbl2, units2)) by {
        reveal(tbl_held);
        assert forall|e2: int| #![trigger tbl2[e2]] 0 <= e2 < tbl2.len() implies match tbl2[e2].unit {
            Some(unit) => unit < units2.len() && units2[unit as int].held && units2[unit as int].grown == tbl2[e2].grown,
            None => true,
        } by {
            match tbl2[e2].unit {
                Some(unit) => {
                    assert(units2[unit as int].held == units[unit as int].held);
                    assert(units2[unit as int].grown == units[unit as int].grown);
                },
                None => {},
            }
        };
    };
    assert(entries_safe(uses, items2, twrites2, entry_streams, tbl2, units2, observed)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        reveal(tbl_held);
        assert forall|a: int, e2: int| #![trigger uses[a], entry_streams[e2]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed, a)
                && 0 <= e2 < entry_streams.len()
                && entry_streams[e2] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites2, uses[a].stream as int, e2, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units2.len()
                        && units2[unit as int].held
                        && units2[unit as int].grown == slot.grown
                        && (tbl2[e2] == slot || a < units2[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(tbl_at(items2, twrites2, uses[a].stream as int, e2, uses[a].pos as int)
                == tbl_at(items, twrites, uses[a].stream as int, e2, uses[a].pos as int));
            let slot = tbl_at(items, twrites, uses[a].stream as int, e2, uses[a].pos as int);
            match slot.unit {
                Some(unit) => {
                    assert(units2[unit as int].held == units[unit as int].held);
                    assert(units2[unit as int].grown == units[unit as int].grown);
                    if e2 != e as int {
                        assert(tbl2[e2] == tbl[e2]);
                        if tbl[e2] != slot {
                            assert(a < units[unit as int].stamp);
                            if units2[unit as int].stamp != units[unit as int].stamp {
                                assert(units2[unit as int].stamp == uses.len() as usize);
                            }
                        }
                    } else if tbl[e as int] == slot {
                        if u == Some(unit) {
                            assert(tbl2[e as int] == TableSlot { unit: Some(unit), grown: units[unit as int].grown });
                            assert(tbl2[e as int] == slot);
                        } else {
                            assert(tbl[e as int].unit == Some(unit));
                            assert(units2[unit as int].stamp == uses.len() as usize);
                        }
                    } else {
                        assert(a < units[unit as int].stamp);
                        if units2[unit as int].stamp != units[unit as int].stamp {
                            assert(units2[unit as int].stamp == uses.len() as usize);
                        }
                    }
                },
                None => {},
            }
        };
    };
}

pub(super) proof fn lemma_give_back(pre: DeviceModel, post: DeviceModel, u: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_give_back_refusal(u) is None,
        DeviceModel::spec_give_back(pre, post, u),
    ensures
        post.spec_model_inv(),
{
    let (items, observed, uses) = (pre.spec_items(), pre.spec_observed(), pre.spec_uses());
    let (entry_streams, units, tbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_twrites(),
    );
    let units2 = post.spec_units();
    assert(twrites_valid(twrites, entry_streams, units2)) by {
        reveal(twrites_valid);
        assert(units2.len() == units.len());
    };
    assert(tbl_held(tbl, units2)) by {
        reveal(tbl_held);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < tbl.len() implies match tbl[e].unit {
            Some(unit) => unit < units2.len() && units2[unit as int].held && units2[unit as int].grown == tbl[e].grown,
            None => true,
        } by {
            match tbl[e].unit {
                Some(unit) => {
                    assert(tbl[e].unit != Some(u));
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
    assert(entries_safe(uses, items, twrites, entry_streams, tbl, units2, observed)) by {
        reveal(entries_safe);
        reveal(tables_shape);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units2.len()
                        && units2[unit as int].held
                        && units2[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units2[unit as int].stamp),
                    None => true,
                }
            } by {
            let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
            match slot.unit {
                Some(unit) => {
                    if unit == u {
                        assert(tbl[e].unit != Some(u));
                        assert(tbl[e] != slot);
                        assert(a < units[u as int].stamp);
                        assert(pre.spec_ended(a));
                    }
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
}

pub(super) proof fn lemma_grow(pre: DeviceModel, post: DeviceModel, u: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_grow_refusal(u) is None,
        DeviceModel::spec_grow(pre, post, u),
    ensures
        post.spec_model_inv(),
{
    let (items, observed, uses) = (pre.spec_items(), pre.spec_observed(), pre.spec_uses());
    let (entry_streams, units, tbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_twrites(),
    );
    let units2 = post.spec_units();
    assert(twrites_valid(twrites, entry_streams, units2)) by {
        reveal(twrites_valid);
        assert(units2.len() == units.len());
    };
    assert(tbl_held(tbl, units2)) by {
        reveal(tbl_held);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < tbl.len() implies match tbl[e].unit {
            Some(unit) => unit < units2.len() && units2[unit as int].held && units2[unit as int].grown == tbl[e].grown,
            None => true,
        } by {
            match tbl[e].unit {
                Some(unit) => {
                    assert(units[unit as int].held);
                    assert(!units[u as int].held);
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
    assert(entries_safe(uses, items, twrites, entry_streams, tbl, units2, observed)) by {
        reveal(entries_safe);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units2.len()
                        && units2[unit as int].held
                        && units2[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units2[unit as int].stamp),
                    None => true,
                }
            } by {
            let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
            match slot.unit {
                Some(unit) => {
                    assert(units[unit as int].held);
                    assert(!units[u as int].held);
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
}

} // verus!
