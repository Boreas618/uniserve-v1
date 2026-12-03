//! Verified Vec-backed collections of the machine's state: sets, key-value sequences and slot
//! maps, each with the lemmas its users rely on.

// The parent's imports and state.
use super::*;

verus! {

broadcast use {
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// 4. Verified Vec-Backed Collection Primitives (Zero `BTreeMap`/`BTreeSet` in State)
// ===========================================================================

pub(crate) open spec fn seq_unique<T>(s: Seq<T>) -> bool {
    forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j ==> s[i] != s[j]
}

pub(crate) open spec fn kv_unique<K, V>(s: Seq<(K, V)>) -> bool {
    forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j ==> s[i].0 != s[j].0
}

pub(crate) open spec fn kv_dom<K, V>(s: Seq<(K, V)>) -> Set<K> {
    s.map_values(|p: (K, V)| p.0).to_set()
}

pub(crate) open spec fn kv_map<K, V>(s: Seq<(K, V)>) -> Map<K, V> {
    Map::new(
        kv_dom(s),
        |k: K| {
            let i = choose|i: int| 0 <= i < s.len() && s[i].0 == k;
            s[i].1
        },
    )
}

pub(crate) proof fn lemma_kv_dom_finite<K, V>(s: Seq<(K, V)>)
    ensures
        kv_dom(s).finite(),
        kv_map(s).dom() =~= kv_dom(s),
        forall|i: int| 0 <= i < s.len() ==> kv_dom(s).contains(s[i].0),
        kv_unique(s) ==> forall|i: int| 0 <= i < s.len() ==> kv_map(s)[s[i].0] == s[i].1,
{
    lemma_seq_nodup_to_set_finite(s.map_values(|p: (K, V)| p.0));
    assert forall|i: int| 0 <= i < s.len() implies kv_dom(s).contains(s[i].0) by {
        assert(s.map_values(|p: (K, V)| p.0)[i] == s[i].0);
    };
}

pub(crate) proof fn lemma_kv_push_fresh<K, V>(s: Seq<(K, V)>, k: K, v: V)
    requires
        kv_unique(s),
        !kv_dom(s).contains(k),
    ensures
        kv_unique(s.push((k, v))),
        kv_map(s.push((k, v))) =~= kv_map(s).insert(k, v),
{
    let s1 = s.push((k, v));
    lemma_kv_dom_finite(s);
    lemma_kv_dom_finite(s1);
    assert(kv_unique(s1)) by {
        assert forall|i: int, j: int| 0 <= i < s1.len() && 0 <= j < s1.len() && i != j
        implies s1[i].0 != s1[j].0 by {
            if i == s.len() {
                assert(kv_dom(s).contains(s[j].0));
            } else if j == s.len() {
                assert(kv_dom(s).contains(s[i].0));
            }
        };
    };
    assert(kv_map(s1).dom() =~= kv_map(s).insert(k, v).dom()) by {
        let ks = s.map_values(|p: (K, V)| p.0);
        let ks1 = s1.map_values(|p: (K, V)| p.0);
        assert(ks1 =~= ks.push(k));
        assert forall|x: K| kv_dom(s1).contains(x) <==> kv_dom(s).insert(k).contains(x) by {
            if kv_dom(s1).contains(x) {
                let idx = choose|idx: int| 0 <= idx < ks1.len() && ks1[idx] == x;
                if idx < s.len() {
                    assert(ks[idx] == x);
                    assert(ks.contains(x));
                } else {
                    assert(x == k);
                }
            }
            if kv_dom(s).contains(x) {
                let idx = choose|idx: int| 0 <= idx < ks.len() && ks[idx] == x;
                assert(ks1[idx] == x);
                assert(ks1.contains(x));
            }
            if x == k {
                assert(ks1[s.len() as int] == k);
                assert(ks1.contains(k));
            }
        };
    };
    assert forall|x: K| kv_map(s1).contains_key(x) implies kv_map(s1)[x] == kv_map(s).insert(k, v)[x] by {
        let idx = choose|idx: int| 0 <= idx < s1.len() && s1[idx].0 == x;
        if x == k {
            assert(idx == s.len());
        } else {
            assert(idx < s.len());
            assert(s[idx].0 == x);
            assert(kv_map(s)[x] == s[idx].1);
        }
    };
}

pub(crate) proof fn lemma_kv_update_at<K, V>(s: Seq<(K, V)>, idx: int, v: V)
    requires
        kv_unique(s),
        0 <= idx < s.len(),
    ensures
        kv_unique(s.update(idx, (s[idx].0, v))),
        kv_map(s.update(idx, (s[idx].0, v))) =~= kv_map(s).insert(s[idx].0, v),
{
    let k = s[idx].0;
    let s1 = s.update(idx, (k, v));
    lemma_kv_dom_finite(s);
    lemma_kv_dom_finite(s1);
    assert(s1.map_values(|p: (K, V)| p.0) =~= s.map_values(|p: (K, V)| p.0));
    assert forall|x: K| kv_map(s1).contains_key(x) implies kv_map(s1)[x] == kv_map(s).insert(k, v)[x] by {
        let i = choose|i: int| 0 <= i < s1.len() && s1[i].0 == x;
        if x == k {
            assert(i == idx);
        } else {
            assert(i != idx);
            assert(s[i] == s1[i]);
        }
    };
}

pub(crate) proof fn lemma_kv_field_update<K, V>(s0: Seq<(K, V)>, s1: Seq<(K, V)>, idx: int)
    requires
        kv_unique(s0),
        0 <= idx < s0.len(),
        s1.len() == s0.len(),
        s1[idx].0 == s0[idx].0,
        forall|j: int| 0 <= j < s0.len() && j != idx ==> s1[j] == s0[j],
    ensures
        kv_unique(s1),
        kv_dom(s1) =~= kv_dom(s0),
        kv_map(s1) =~= kv_map(s0).insert(s0[idx].0, s1[idx].1),
{
    assert(s1 =~= s0.update(idx, (s0[idx].0, s1[idx].1)));
    assert(s1.map_values(|p: (K, V)| p.0) =~= s0.map_values(|p: (K, V)| p.0));
    lemma_kv_update_at(s0, idx, s1[idx].1);
}

pub(crate) proof fn lemma_kv_remove_at<K, V>(s: Seq<(K, V)>, idx: int)
    requires
        kv_unique(s),
        0 <= idx < s.len(),
    ensures
        kv_unique(s.remove(idx)),
        kv_map(s.remove(idx)) =~= kv_map(s).remove(s[idx].0),
{
    let k = s[idx].0;
    let s1 = s.remove(idx);
    lemma_kv_dom_finite(s);
    lemma_kv_dom_finite(s1);
    assert(kv_dom(s1) =~= kv_dom(s).remove(k)) by {
        let ks = s.map_values(|p: (K, V)| p.0);
        let ks1 = s1.map_values(|p: (K, V)| p.0);
        assert forall|x: K| kv_dom(s1).contains(x) <==> (kv_dom(s).contains(x) && x != k) by {
            if kv_dom(s1).contains(x) {
                let i = choose|i: int| 0 <= i < ks1.len() && ks1[i] == x;
                let oi = if i < idx { i } else { i + 1 };
                assert(ks[oi] == x && oi != idx);
            }
            if kv_dom(s).contains(x) && x != k {
                let oi = choose|oi: int| 0 <= oi < ks.len() && ks[oi] == x;
                let i = if oi < idx { oi } else { oi - 1 };
                assert(ks1[i] == x);
            }
        };
    };
    assert forall|x: K| kv_map(s1).contains_key(x) implies kv_map(s1)[x] == kv_map(s).remove(k)[x] by {
        let i = choose|i: int| 0 <= i < s1.len() && s1[i].0 == x;
        let oi = if i < idx { i } else { i + 1 };
        assert(s[oi] == s1[i]);
    };
}

// --- u32 set helpers (`ScopeId`, `LocationId`, `ProcId`) ---

pub(crate) fn set_u32_contains(v: &Vec<u32>, x: u32) -> (res: bool)
    ensures
        res <==> v@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) fn set_u32_insert(v: &mut Vec<u32>, x: u32)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
{
    if !set_u32_contains(v, x) {
        v.push(x);
    }
}

pub(crate) fn set_u32_remove(v: &mut Vec<u32>, x: u32)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().remove(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            seq_unique(v@),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            v.remove(i);
            proof {
                assert forall|y: u32| v@.to_set().contains(y) <==> old(v)@.to_set().remove(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let k = choose|k: int| 0 <= k < v@.len() && v@[k] == y;
                        let ok = if k < i as int { k } else { k + 1 };
                        assert(old(v)@[ok] == y && ok != i as int);
                    }
                    if old(v)@.to_set().contains(y) && y != x {
                        let ok = choose|ok: int| 0 <= ok < old(v)@.len() && old(v)@[ok] == y;
                        let k = if ok < i as int { ok } else { ok - 1 };
                        assert(v@[k] == y);
                    }
                };
            }
            return;
        }
        i += 1;
    }
}

pub(crate) fn clone_vec_u32(src: &Vec<u32>) -> (res: Vec<u32>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

pub(crate) fn clone_vec_u64(src: &Vec<u64>) -> (res: Vec<u64>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

// --- u64 set helpers (`EpochId`, `TensorKey`, `StorageId`) ---

pub(crate) fn set_u64_contains(v: &Vec<u64>, x: u64) -> (res: bool)
    ensures
        res <==> v@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) fn set_u64_insert(v: &mut Vec<u64>, x: u64)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
{
    if !set_u64_contains(v, x) {
        v.push(x);
    }
}

// --- Retainer set helpers ---

pub(crate) fn set_ret_contains(v: &Vec<Retainer>, x: Retainer) -> (res: bool)
    ensures
        res <==> v@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        let cur = v[i];
        if cur.0 == x.0 && cur.1 == x.1 && cur.2 == x.2 {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) fn set_ret_insert(v: &mut Vec<Retainer>, x: Retainer)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
{
    if !set_ret_contains(v, x) {
        v.push(x);
    }
}

// --- (DeploymentId, EpochId) set helpers (`weights_only`) ---

pub(crate) fn set_de_contains(v: &Vec<(DeploymentId, EpochId)>, x: (DeploymentId, EpochId)) -> (res: bool)
    ensures
        res <==> v@.to_set().contains(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        let cur = v[i];
        if cur.0 == x.0 && cur.1 == x.1 {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) fn set_de_insert(v: &mut Vec<(DeploymentId, EpochId)>, x: (DeploymentId, EpochId))
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().insert(x),
{
    if !set_de_contains(v, x) {
        v.push(x);
    }
}

pub(crate) fn set_de_remove(v: &mut Vec<(DeploymentId, EpochId)>, x: (DeploymentId, EpochId))
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().remove(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            seq_unique(v@),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        let cur = v[i];
        if cur.0 == x.0 && cur.1 == x.1 {
            v.remove(i);
            proof {
                assert forall|y: (DeploymentId, EpochId)|
                    v@.to_set().contains(y) <==> old(v)@.to_set().remove(x).contains(y)
                by {
                    if v@.to_set().contains(y) {
                        let k = choose|k: int| 0 <= k < v@.len() && v@[k] == y;
                        let ok = if k < i as int { k } else { k + 1 };
                        assert(old(v)@[ok] == y && ok != i as int);
                    }
                    if old(v)@.to_set().contains(y) && y != x {
                        let ok = choose|ok: int| 0 <= ok < old(v)@.len() && old(v)@[ok] == y;
                        let k = if ok < i as int { ok } else { ok - 1 };
                        assert(v@[k] == y);
                    }
                };
            }
            return;
        }
        i += 1;
    }
}

// --- Slot reservation map helpers: `Vec<((LocationId, ItemId), u64)>` (stores only `> 0`) ---

pub(crate) open spec fn slot_map_wf(v: Seq<((LocationId, ItemId), u64)>) -> bool {
    &&& kv_unique(v)
    &&& forall|i: int| 0 <= i < v.len() ==> v[i].1 > 0
}

pub(crate) open spec fn slot_map_view(v: Seq<((LocationId, ItemId), u64)>) -> Map<(LocationId, ItemId), nat> {
    let m = kv_map(v);
    Map::new(m.dom(), |k: (LocationId, ItemId)| m[k] as nat)
}

pub(crate) fn slot_map_find(v: &Vec<((LocationId, ItemId), u64)>, slot: (LocationId, ItemId)) -> (res: Option<usize>)
    requires
        kv_unique(v@),
    ensures
        match res {
            Some(idx) => (idx as int) < v@.len() && v@[idx as int].0 == slot
                && kv_dom(v@).contains(slot) && slot_map_view(v@).contains_key(slot)
                && slot_map_view(v@)[slot] == v@[idx as int].1 as nat,
            None => !kv_dom(v@).contains(slot) && !slot_map_view(v@).contains_key(slot),
        },
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            kv_unique(v@),
            forall|j: int| 0 <= j < i ==> v@[j].0 != slot,
        decreases v@.len() - i,
    {
        let cur = v[i].0;
        if cur.0 == slot.0 && cur.1 == slot.1 {
            proof { lemma_kv_dom_finite(v@); }
            return Some(i);
        }
        i += 1;
    }
    proof { lemma_kv_dom_finite(v@); }
    None
}

pub(crate) fn slot_map_get(v: &Vec<((LocationId, ItemId), u64)>, slot: (LocationId, ItemId)) -> (res: u64)
    requires
        slot_map_wf(v@),
    ensures
        res as nat == map_slot_bytes(slot_map_view(v@), slot),
{
    match slot_map_find(v, slot) {
        Some(idx) => v[idx].1,
        None => 0,
    }
}

pub(crate) fn slot_map_set(v: &mut Vec<((LocationId, ItemId), u64)>, slot: (LocationId, ItemId), bytes: u64)
    requires
        slot_map_wf(old(v)@),
    ensures
        slot_map_wf(final(v)@),
        bytes > 0 ==> slot_map_view(final(v)@) =~= slot_map_view(old(v)@).insert(slot, bytes as nat),
        bytes == 0 ==> slot_map_view(final(v)@) =~= slot_map_view(old(v)@).remove(slot),
{
    match slot_map_find(v, slot) {
        Some(idx) => {
            if bytes > 0 {
                v.set(idx, (slot, bytes));
                proof {
                    lemma_kv_update_at(old(v)@, idx as int, bytes);
                    lemma_kv_dom_finite(old(v)@);
                    lemma_kv_dom_finite(final(v)@);
                }
            } else {
                v.remove(idx);
                proof {
                    lemma_kv_remove_at(old(v)@, idx as int);
                    lemma_kv_dom_finite(old(v)@);
                    lemma_kv_dom_finite(final(v)@);
                }
            }
        }
        None => {
            if bytes > 0 {
                v.push((slot, bytes));
                proof {
                    lemma_kv_push_fresh(old(v)@, slot, bytes);
                    lemma_kv_dom_finite(old(v)@);
                    lemma_kv_dom_finite(final(v)@);
                }
            } else {
                proof {
                    assert(slot_map_view(old(v)@).remove(slot) =~= slot_map_view(old(v)@));
                }
            }
        }
    }
}

pub(crate) fn clone_slot_map(src: &Vec<((LocationId, ItemId), u64)>) -> (res: Vec<((LocationId, ItemId), u64)>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<((LocationId, ItemId), u64)> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

// --- Input lists as sets ---

/// The distinct entries of `v`.
pub(crate) fn unique_u32(v: &Vec<u32>) -> (res: Vec<u32>)
    ensures
        seq_unique(res@),
        res@.to_set() =~= v@.to_set(),
{
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            seq_unique(out@),
            out@.to_set() =~= v@.subrange(0, i as int).to_set(),
        decreases v@.len() - i,
    {
        set_u32_insert(&mut out, v[i]);
        proof {
            assert(v@.subrange(0, i + 1) =~= v@.subrange(0, i as int).push(v@[i as int]));
        }
        i += 1;
    }
    proof {
        assert(v@.subrange(0, v@.len() as int) =~= v@);
    }
    out
}

/// The distinct entries of `v`.
pub(crate) fn unique_u64(v: &Vec<u64>) -> (res: Vec<u64>)
    ensures
        seq_unique(res@),
        res@.to_set() =~= v@.to_set(),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            seq_unique(out@),
            out@.to_set() =~= v@.subrange(0, i as int).to_set(),
        decreases v@.len() - i,
    {
        set_u64_insert(&mut out, v[i]);
        proof {
            assert(v@.subrange(0, i + 1) =~= v@.subrange(0, i as int).push(v@[i as int]));
        }
        i += 1;
    }
    proof {
        assert(v@.subrange(0, v@.len() as int) =~= v@);
    }
    out
}

/// Whether `items` names an item twice.
pub(crate) fn items_repeat(items: &Vec<(ItemId, u64)>) -> (res: bool)
    ensures
        !res ==> kv_unique(items@),
{
    let mut i: usize = 0;
    while i < items.len()
        invariant
            0 <= i <= items@.len(),
            forall|a: int, b: int| 0 <= a < i && 0 <= b < items@.len() && a != b ==> items@[a].0 != items@[b].0,
        decreases items@.len() - i,
    {
        let mut j: usize = 0;
        while j < items.len()
            invariant
                0 <= i < items@.len(),
                0 <= j <= items@.len(),
                forall|b: int| 0 <= b < j && b != i ==> items@[i as int].0 != items@[b].0,
            decreases items@.len() - j,
        {
            if j != i && items[i].0 == items[j].0 {
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

pub(crate) open spec fn item_map_nat_view(v: Seq<(ItemId, u64)>) -> Map<ItemId, nat> {
    let m = kv_map(v);
    Map::new(m.dom(), |k: ItemId| m[k] as nat)
}

pub(crate) fn set_u64_remove(v: &mut Vec<u64>, x: u64)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().remove(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            seq_unique(v@),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        if v[i] == x {
            v.remove(i);
            proof {
                assert forall|y: u64| v@.to_set().contains(y) <==> old(v)@.to_set().remove(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let k = choose|k: int| 0 <= k < v@.len() && v@[k] == y;
                        let ok = if k < i as int { k } else { k + 1 };
                        assert(old(v)@[ok] == y && ok != i as int);
                    }
                    if old(v)@.to_set().contains(y) && y != x {
                        let ok = choose|ok: int| 0 <= ok < old(v)@.len() && old(v)@[ok] == y;
                        let k = if ok < i as int { ok } else { ok - 1 };
                        assert(v@[k] == y);
                    }
                };
            }
            return;
        }
        i += 1;
    }
}

/// Copies a byte string (a tensor's opaque record).
pub(crate) fn clone_bytes(src: &Vec<u8>) -> (res: Vec<u8>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

/// Copies a list of retainers.
pub(crate) fn clone_retainers(src: &Vec<Retainer>) -> (res: Vec<Retainer>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<Retainer> = Vec::new();
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> out@[j] == src@[j],
        decreases src@.len() - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

pub(crate) fn set_ret_remove(v: &mut Vec<Retainer>, x: Retainer)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set().remove(x),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            seq_unique(v@),
            forall|j: int| 0 <= j < i ==> v@[j] != x,
        decreases v@.len() - i,
    {
        let cur = v[i];
        if cur.0 == x.0 && cur.1 == x.1 && cur.2 == x.2 {
            v.remove(i);
            proof {
                assert forall|y: Retainer| v@.to_set().contains(y) <==> old(v)@.to_set().remove(x).contains(y) by {
                    if v@.to_set().contains(y) {
                        let k = choose|k: int| 0 <= k < v@.len() && v@[k] == y;
                        let ok = if k < i as int { k } else { k + 1 };
                        assert(old(v)@[ok] == y && ok != i as int);
                    }
                    if old(v)@.to_set().contains(y) && y != x {
                        let ok = choose|ok: int| 0 <= ok < old(v)@.len() && old(v)@[ok] == y;
                        let k = if ok < i as int { ok } else { ok - 1 };
                        assert(v@[k] == y);
                    }
                };
            }
            return;
        }
        i += 1;
    }
}

} // verus!
