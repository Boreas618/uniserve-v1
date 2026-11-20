use std::collections::{BTreeMap, BTreeSet};

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::std_specs::btree::{btree_map_wf, btree_set_wf, group_btree_axioms};
#[cfg(verus_keep_ghost)]
use vstd::std_specs::iter::IteratorSpec;

use crate::collections::FifoQueue;
use crate::machine::Machine;

use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    group_btree_axioms,
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// 4. Verified Vec-Backed Collection Primitives (Zero `BTreeMap`/`BTreeSet` in State)
// ===========================================================================

pub open spec fn seq_unique<T>(s: Seq<T>) -> bool {
    forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j ==> s[i] != s[j]
}

pub open spec fn kv_unique<K, V>(s: Seq<(K, V)>) -> bool {
    forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j ==> s[i].0 != s[j].0
}

pub open spec fn kv_dom<K, V>(s: Seq<(K, V)>) -> Set<K> {
    s.map_values(|p: (K, V)| p.0).to_set()
}

pub open spec fn kv_map<K, V>(s: Seq<(K, V)>) -> Map<K, V> {
    Map::new(
        kv_dom(s),
        |k: K| {
            let i = choose|i: int| 0 <= i < s.len() && s[i].0 == k;
            s[i].1
        },
    )
}

proof fn lemma_kv_dom_finite<K, V>(s: Seq<(K, V)>)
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

proof fn lemma_kv_push_fresh<K, V>(s: Seq<(K, V)>, k: K, v: V)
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

proof fn lemma_kv_update_at<K, V>(s: Seq<(K, V)>, idx: int, v: V)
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

proof fn lemma_kv_field_update<K, V>(s0: Seq<(K, V)>, s1: Seq<(K, V)>, idx: int)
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

proof fn lemma_kv_remove_at<K, V>(s: Seq<(K, V)>, idx: int)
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

fn set_u32_contains(v: &Vec<u32>, x: u32) -> (res: bool)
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

fn set_u32_insert(v: &mut Vec<u32>, x: u32)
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

fn set_u32_remove(v: &mut Vec<u32>, x: u32)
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

fn clone_vec_u32(src: &Vec<u32>) -> (res: Vec<u32>)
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

fn clone_vec_u64(src: &Vec<u64>) -> (res: Vec<u64>)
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

fn set_u64_contains(v: &Vec<u64>, x: u64) -> (res: bool)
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

fn set_u64_insert(v: &mut Vec<u64>, x: u64)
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

fn set_u64_sort_ascending(v: &mut Vec<u64>)
    requires
        seq_unique(old(v)@),
    ensures
        seq_unique(final(v)@),
        final(v)@.to_set() =~= old(v)@.to_set(),
{
    let n = v.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == v@.len(),
            seq_unique(v@),
            v@.to_set() =~= old(v)@.to_set(),
        decreases n - i,
    {
        let mut min_idx = i;
        let mut j = i + 1;
        while j < n
            invariant
                i <= min_idx < n,
                i < j <= n,
                n == v@.len(),
            decreases n - j,
        {
            if v[j] < v[min_idx] {
                min_idx = j;
            }
            j += 1;
        }
        if min_idx != i {
            let ghost pre_swap = v@;
            let a = v[i];
            let b = v[min_idx];
            v.set(i, b);
            v.set(min_idx, a);
            proof {
                assert(v@.to_set() =~= pre_swap.to_set()) by {
                    assert forall|x: u64| v@.to_set().contains(x) <==> pre_swap.to_set().contains(x) by {
                        if v@.to_set().contains(x) {
                            let idx = choose|idx: int| 0 <= idx < v@.len() && v@[idx] == x;
                            if idx == i as int {
                                assert(pre_swap[min_idx as int] == x);
                            } else if idx == min_idx as int {
                                assert(pre_swap[i as int] == x);
                            } else {
                                assert(pre_swap[idx] == x);
                            }
                        }
                        if pre_swap.to_set().contains(x) {
                            let idx = choose|idx: int| 0 <= idx < pre_swap.len() && pre_swap[idx] == x;
                            if idx == i as int {
                                assert(v@[min_idx as int] == x);
                            } else if idx == min_idx as int {
                                assert(v@[i as int] == x);
                            } else {
                                assert(v@[idx] == x);
                            }
                        }
                    };
                };
            }
        }
        i += 1;
    }
}

// --- Retainer set helpers ---

fn set_ret_contains(v: &Vec<Retainer>, x: Retainer) -> (res: bool)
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

fn set_ret_insert(v: &mut Vec<Retainer>, x: Retainer)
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

fn set_de_contains(v: &Vec<(DeploymentId, EpochId)>, x: (DeploymentId, EpochId)) -> (res: bool)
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

fn set_de_insert(v: &mut Vec<(DeploymentId, EpochId)>, x: (DeploymentId, EpochId))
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

fn set_de_remove(v: &mut Vec<(DeploymentId, EpochId)>, x: (DeploymentId, EpochId))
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

pub open spec fn slot_map_wf(v: Seq<((LocationId, ItemId), u64)>) -> bool {
    &&& kv_unique(v)
    &&& forall|i: int| 0 <= i < v.len() ==> v[i].1 > 0
}

pub open spec fn slot_map_view(v: Seq<((LocationId, ItemId), u64)>) -> Map<(LocationId, ItemId), nat> {
    let m = kv_map(v);
    Map::new(m.dom(), |k: (LocationId, ItemId)| m[k] as nat)
}

fn slot_map_find(v: &Vec<((LocationId, ItemId), u64)>, slot: (LocationId, ItemId)) -> (res: Option<usize>)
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

fn slot_map_get(v: &Vec<((LocationId, ItemId), u64)>, slot: (LocationId, ItemId)) -> (res: u64)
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

fn slot_map_set(v: &mut Vec<((LocationId, ItemId), u64)>, slot: (LocationId, ItemId), bytes: u64)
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

fn clone_slot_map(src: &Vec<((LocationId, ItemId), u64)>) -> (res: Vec<((LocationId, ItemId), u64)>)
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

// --- Input BTreeSet / BTreeMap extractors (zero `assume`, zero `external_body`) ---

#[verifier::exec_allows_no_decreases_clause]
fn btreeset_u32_to_vec(s: &BTreeSet<u32>) -> (res: Vec<u32>)
    ensures
        seq_unique(res@),
        btree_set_wf(s) ==> res@.to_set() =~= s@,
{
    let mut out: Vec<u32> = Vec::new();
    let mut it = s.iter();
    proof {
        if btree_set_wf(s) {
            assert(it.remaining().unref().to_set() == s@);
            assert forall|j: int| 0 <= j < it.remaining().len() implies s@.contains(*it.remaining()[j]) by {
                assert(it.remaining().unref()[j] == *it.remaining()[j]);
                assert(it.remaining().unref().to_set().contains(*it.remaining()[j]));
            };
            assert forall|x: u32| s@.contains(x) implies
                out@.to_set().contains(x)
                || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j] == x
            by {
                assert(it.remaining().unref().to_set().contains(x));
                let j = choose|j: int| 0 <= j < it.remaining().unref().len() && it.remaining().unref()[j] == x;
                assert(*it.remaining()[j] == x);
            };
        }
    }
    loop
        invariant
            seq_unique(out@),
            it.obeys_prophetic_iter_laws(),
            btree_set_wf(s) ==> (
                forall|j: int| 0 <= j < it.remaining().len() ==> s@.contains(*it.remaining()[j])
            ),
            btree_set_wf(s) ==> (
                forall|x: u32| out@.to_set().contains(x) ==> s@.contains(x)
            ),
            btree_set_wf(s) ==> (
                forall|x: u32| s@.contains(x) ==>
                    out@.to_set().contains(x)
                    || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j] == x
            ),
    {
        let ghost pre_rem = it.remaining();
        let ghost pre_out = out@;
        match it.next() {
            Some(x) => {
                let val = *x;
                set_u32_insert(&mut out, val);
                proof {
                    if btree_set_wf(s) {
                        assert(pre_rem[0] == x);
                        assert(s@.contains(val));
                        assert forall|j: int| 0 <= j < it.remaining().len() implies
                            s@.contains(*it.remaining()[j])
                        by {
                            assert(it.remaining()[j] == pre_rem[j + 1]);
                        };
                        assert forall|y: u32| s@.contains(y) implies
                            out@.to_set().contains(y)
                            || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j] == y
                        by {
                            if !pre_out.to_set().contains(y) && y != val {
                                let idx = choose|idx: int| 0 <= idx < pre_rem.len() && *pre_rem[idx] == y;
                                assert(idx > 0);
                                assert(*it.remaining()[idx - 1] == y);
                            }
                        };
                    }
                }
            }
            None => {
                proof {
                    assert(it.remaining().len() == 0);
                    if btree_set_wf(s) {
                        assert(out@.to_set() =~= s@);
                    }
                }
                return out;
            }
        }
    }
}

#[verifier::exec_allows_no_decreases_clause]
fn btreeset_u64_to_vec(s: &BTreeSet<u64>) -> (res: Vec<u64>)
    ensures
        seq_unique(res@),
        btree_set_wf(s) ==> res@.to_set() =~= s@,
{
    let mut out: Vec<u64> = Vec::new();
    let mut it = s.iter();
    proof {
        if btree_set_wf(s) {
            assert(it.remaining().unref().to_set() == s@);
            assert forall|j: int| 0 <= j < it.remaining().len() implies s@.contains(*it.remaining()[j]) by {
                assert(it.remaining().unref()[j] == *it.remaining()[j]);
                assert(it.remaining().unref().to_set().contains(*it.remaining()[j]));
            };
            assert forall|x: u64| s@.contains(x) implies
                out@.to_set().contains(x)
                || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j] == x
            by {
                assert(it.remaining().unref().to_set().contains(x));
                let j = choose|j: int| 0 <= j < it.remaining().unref().len() && it.remaining().unref()[j] == x;
                assert(*it.remaining()[j] == x);
            };
        }
    }
    loop
        invariant
            seq_unique(out@),
            it.obeys_prophetic_iter_laws(),
            btree_set_wf(s) ==> (
                forall|j: int| 0 <= j < it.remaining().len() ==> s@.contains(*it.remaining()[j])
            ),
            btree_set_wf(s) ==> (
                forall|x: u64| out@.to_set().contains(x) ==> s@.contains(x)
            ),
            btree_set_wf(s) ==> (
                forall|x: u64| s@.contains(x) ==>
                    out@.to_set().contains(x)
                    || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j] == x
            ),
    {
        let ghost pre_rem = it.remaining();
        let ghost pre_out = out@;
        match it.next() {
            Some(x) => {
                let val = *x;
                set_u64_insert(&mut out, val);
                proof {
                    if btree_set_wf(s) {
                        assert(pre_rem[0] == x);
                        assert(s@.contains(val));
                        assert forall|j: int| 0 <= j < it.remaining().len() implies
                            s@.contains(*it.remaining()[j])
                        by {
                            assert(it.remaining()[j] == pre_rem[j + 1]);
                        };
                        assert forall|y: u64| s@.contains(y) implies
                            out@.to_set().contains(y)
                            || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j] == y
                        by {
                            if !pre_out.to_set().contains(y) && y != val {
                                let idx = choose|idx: int| 0 <= idx < pre_rem.len() && *pre_rem[idx] == y;
                                assert(idx > 0);
                                assert(*it.remaining()[idx - 1] == y);
                            }
                        };
                    }
                }
            }
            None => {
                proof {
                    assert(it.remaining().len() == 0);
                    if btree_set_wf(s) {
                        assert(out@.to_set() =~= s@);
                    }
                }
                return out;
            }
        }
    }
}

fn item_map_set(v: &mut Vec<(ItemId, u64)>, k: ItemId, val: u64)
    requires
        kv_unique(old(v)@),
    ensures
        kv_unique(final(v)@),
        kv_map(final(v)@) =~= kv_map(old(v)@).insert(k, val),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            v@ == old(v)@,
            kv_unique(v@),
            forall|j: int| 0 <= j < i ==> v@[j].0 != k,
        decreases v@.len() - i,
    {
        if v[i].0 == k {
            v.set(i, (k, val));
            proof { lemma_kv_update_at(old(v)@, i as int, val); }
            return;
        }
        i += 1;
    }
    proof { lemma_kv_dom_finite(v@); }
    v.push((k, val));
    proof { lemma_kv_push_fresh(old(v)@, k, val); }
}

spec fn item_map_nat_view(v: Seq<(ItemId, u64)>) -> Map<ItemId, nat> {
    let m = kv_map(v);
    Map::new(m.dom(), |k: ItemId| m[k] as nat)
}

#[verifier::exec_allows_no_decreases_clause]
fn btreemap_u8_u64_to_vec(m: &BTreeMap<ItemId, u64>) -> (res: Vec<(ItemId, u64)>)
    ensures
        kv_unique(res@),
        btree_map_wf(m) ==> (
            item_map_nat_view(res@).dom() =~= m@.dom()
            && forall|k: ItemId| m@.contains_key(k) ==> item_map_nat_view(res@)[k] == m@[k] as nat
        ),
{
    let mut out: Vec<(ItemId, u64)> = Vec::new();
    let mut it = m.iter();
    loop
        invariant
            kv_unique(out@),
            it.obeys_prophetic_iter_laws(),
            btree_map_wf(m) ==> (
                forall|j: int| 0 <= j < it.remaining().len() ==>
                    m@.contains_key(*it.remaining()[j].0) && m@[*it.remaining()[j].0] == *it.remaining()[j].1
            ),
            btree_map_wf(m) ==> (
                forall|kk: ItemId| #[trigger] kv_map(out@).contains_key(kk) ==>
                    m@.contains_key(kk) && kv_map(out@)[kk] == m@[kk]
            ),
            btree_map_wf(m) ==> (
                forall|kk: ItemId| #[trigger] m@.contains_key(kk) ==>
                    kv_map(out@).contains_key(kk)
                    || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j].0 == kk
            ),
    {
        let ghost pre_rem = it.remaining();
        match it.next() {
            Some((k, v)) => {
                let kk = *k;
                let vv = *v;
                let ghost pre_out = out@;
                item_map_set(&mut out, kk, vv);
                proof {
                    if btree_map_wf(m) {
                        assert(pre_rem[0] == (k, v));
                        assert(m@.contains_key(kk) && m@[kk] == vv);
                        assert(kv_map(out@) =~= kv_map(pre_out).insert(kk, vv));
                        assert forall|x: ItemId| #[trigger] kv_map(out@).contains_key(x) implies
                            m@.contains_key(x) && kv_map(out@)[x] == m@[x]
                        by {
                            if x != kk {
                                assert(kv_map(pre_out).contains_key(x));
                                assert(kv_map(out@)[x] == kv_map(pre_out)[x]);
                            }
                        };
                        assert forall|j: int| 0 <= j < it.remaining().len() implies
                            m@.contains_key(*it.remaining()[j].0) && m@[*it.remaining()[j].0] == *it.remaining()[j].1
                        by {
                            assert(it.remaining()[j] == pre_rem[j + 1]);
                        };
                        assert forall|x: ItemId| #[trigger] m@.contains_key(x) implies
                            kv_map(out@).contains_key(x)
                            || exists|j: int| 0 <= j < it.remaining().len() && *it.remaining()[j].0 == x
                        by {
                            if !kv_map(pre_out).contains_key(x) && x != kk {
                                let idx = choose|idx: int| 0 <= idx < pre_rem.len() && *pre_rem[idx].0 == x;
                                assert(idx > 0);
                                assert(*it.remaining()[idx - 1].0 == x);
                            }
                        };
                    }
                }
            }
            None => {
                proof {
                    assert(it.remaining().len() == 0);
                    lemma_kv_dom_finite(out@);
                    if btree_map_wf(m) {
                        assert forall|x: ItemId| item_map_nat_view(out@).contains_key(x) <==> m@.contains_key(x) by {
                            assert(item_map_nat_view(out@).contains_key(x) <==> kv_map(out@).contains_key(x));
                        };
                        assert(item_map_nat_view(out@).dom() =~= m@.dom());
                    }
                }
                return out;
            }
        }
    }
}

// ===========================================================================
// 5. DeploymentState, DeviceStorage Views, Structural Invariants, & Exec Impl
// ===========================================================================

impl DeploymentState {
    pub open spec fn wf(&self) -> bool {
        &&& seq_unique(self.epochs@)
        &&& seq_unique(self.published@)
        &&& seq_unique(self.discarded@)
        &&& kv_unique(self.named@)
        &&& forall|i: int| 0 <= i < self.named@.len() ==> {
            &&& kv_unique((#[trigger] self.named@[i]).1@)
            &&& forall|j: int| 0 <= j < self.named@[i].1@.len() ==>
                seq_unique((#[trigger] self.named@[i].1@[j]).1@)
        }
    }

    pub open spec fn spec_view(&self) -> SpecDep {
        let nm = kv_map(self.named@);
        SpecDep {
            claim: self.claim as nat,
            head: self.head,
            epochs: self.epochs@.to_set(),
            published: self.published@.to_set(),
            discarded: self.discarded@.to_set(),
            named: Map::new(
                nm.dom(),
                |e: EpochId| {
                    let cm = kv_map(nm[e]@);
                    Map::new(cm.dom(), |cl: ClaimantId| cm[cl]@.to_set())
                },
            ),
        }
    }

    /// Epochs whose outputs remain private to themselves (`(epochs \ pub) U disc`).
    pub fn private_epochs(&self) -> (res: Vec<EpochId>)
        requires
            self.wf(),
        ensures
            seq_unique(res@),
            res@.to_set() =~= self.spec_view().private_epochs(),
    {
        let mut out: Vec<EpochId> = Vec::new();
        let mut i: usize = 0;
        while i < self.epochs.len()
            invariant
                0 <= i <= self.epochs@.len(),
                self.wf(),
                seq_unique(out@),
                forall|e: EpochId| out@.to_set().contains(e) <==>
                    (exists|j: int| 0 <= j < i && self.epochs@[j] == e && !self.published@.to_set().contains(e)),
            decreases self.epochs@.len() - i,
        {
            let e = self.epochs[i];
            if !set_u64_contains(&self.published, e) {
                set_u64_insert(&mut out, e);
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < self.discarded.len()
            invariant
                0 <= k <= self.discarded@.len(),
                self.wf(),
                seq_unique(out@),
                forall|e: EpochId| out@.to_set().contains(e) <==> (
                    (self.epochs@.to_set().contains(e) && !self.published@.to_set().contains(e))
                    || (exists|j: int| 0 <= j < k && self.discarded@[j] == e)
                ),
            decreases self.discarded@.len() - k,
        {
            let e = self.discarded[k];
            set_u64_insert(&mut out, e);
            k += 1;
        }
        out
    }

    fn named_scopes(&self, epoch: EpochId) -> (res: Vec<ScopeId>)
        requires
            self.wf(),
        ensures
            seq_unique(res@),
            res@.to_set() =~= self.spec_view().named_scopes(epoch),
    {
        let mut scopes: Vec<ScopeId> = Vec::new();
        let mut i: usize = 0;
        while i < self.named.len()
            invariant
                0 <= i <= self.named@.len(),
                self.wf(),
                scopes@.len() == 0,
                forall|j: int| 0 <= j < i ==> self.named@[j].0 != epoch,
            decreases self.named@.len() - i,
        {
            if self.named[i].0 == epoch {
                proof { lemma_kv_dom_finite(self.named@); }
                let by_cl = &self.named[i].1;
                let mut c: usize = 0;
                while c < by_cl.len()
                    invariant
                        0 <= c <= by_cl@.len(),
                        self.wf(),
                        seq_unique(scopes@),
                        kv_unique(by_cl@),
                        forall|sc: ScopeId| scopes@.to_set().contains(sc) <==>
                            exists|j: int| 0 <= j < c && by_cl@[j].1@.to_set().contains(sc),
                    decreases by_cl@.len() - c,
                {
                    let sc_vec = &by_cl[c].1;
                    let mut s: usize = 0;
                    while s < sc_vec.len()
                        invariant
                            0 <= c < by_cl@.len(),
                            0 <= s <= sc_vec@.len(),
                            sc_vec@ == by_cl@[c as int].1@,
                            seq_unique(scopes@),
                            forall|sc: ScopeId| scopes@.to_set().contains(sc) <==> (
                                (exists|j: int| 0 <= j < c && by_cl@[j].1@.to_set().contains(sc))
                                || (exists|m: int| 0 <= m < s && sc_vec@[m] == sc)
                            ),
                        decreases sc_vec@.len() - s,
                    {
                        set_u32_insert(&mut scopes, sc_vec[s]);
                        s += 1;
                    }
                    c += 1;
                }
                proof {
                    lemma_kv_dom_finite(by_cl@);
                    assert(scopes@.to_set() =~= self.spec_view().named_scopes(epoch)) by {
                        let sv_by = self.spec_view().named[epoch];
                        assert forall|sc: ScopeId| scopes@.to_set().contains(sc) <==>
                            self.spec_view().named_scopes(epoch).contains(sc)
                        by {
                            if scopes@.to_set().contains(sc) {
                                let j = choose|j: int| 0 <= j < by_cl@.len() && by_cl@[j].1@.to_set().contains(sc);
                                let cl = by_cl@[j].0;
                                assert(sv_by.contains_key(cl) && sv_by[cl].contains(sc));
                                assert(sv_by.dom().map(|cc: ClaimantId| sv_by[cc]).contains(sv_by[cl]));
                            }
                            if self.spec_view().named_scopes(epoch).contains(sc) {
                                let scs = choose|scs: Set<ScopeId>|
                                    sv_by.dom().map(|cc: ClaimantId| sv_by[cc]).contains(scs) && scs.contains(sc);
                                let cl = choose|cl: ClaimantId| sv_by.dom().contains(cl) && sv_by[cl] == scs;
                                let j = choose|j: int| 0 <= j < by_cl@.len() && by_cl@[j].0 == cl;
                                assert(by_cl@[j].1@.to_set().contains(sc));
                            }
                        };
                    };
                }
                return scopes;
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.named@);
            assert(!self.spec_view().named.contains_key(epoch));
        }
        scopes
    }
}

impl ProcState {
    pub open spec fn wf(&self) -> bool {
        slot_map_wf(self.reservations@)
    }

    pub open spec fn spec_view(&self) -> SpecProc {
        SpecProc {
            identity: self.identity,
            lifecycle: self.lifecycle,
            epoch: self.epoch,
            claim: self.claim as nat,
            alive: self.alive,
            shoot: self.shoot,
            reservations: slot_map_view(self.reservations@),
        }
    }
}

impl TensorRecord {
    pub open spec fn wf(&self) -> bool {
        &&& seq_unique(self.retainers@)
        &&& seq_unique(self.standby@)
        &&& seq_unique(self.wrote@)
    }

    pub open spec fn spec_view(&self) -> SpecTensor {
        SpecTensor {
            access: self.access,
            retainers: self.retainers@.to_set(),
            publisher: self.publisher,
            writer: self.writer,
            standby: self.standby@.to_set(),
            storage: self.storage,
            wrote: self.wrote@.to_set(),
        }
    }
}

impl StorageRecord {
    pub open spec fn spec_view(&self) -> SpecStorage {
        SpecStorage {
            location: self.location,
            size: self.size as nat,
        }
    }
}


impl DeviceStorage {
    /// Structural well-formedness of all Vec-backed maps, sets, and the FIFO output queue.
    pub closed spec fn wf_struct(&self) -> bool {
        &&& kv_unique(self.heads@)
        &&& kv_unique(self.deployments@)
        &&& forall|i: int| 0 <= i < self.deployments@.len() ==> self.deployments@[i].1.wf()
        &&& kv_unique(self.procs@)
        &&& forall|i: int| 0 <= i < self.procs@.len() ==> self.procs@[i].1.wf()
        &&& kv_unique(self.tensors@)
        &&& forall|i: int| 0 <= i < self.tensors@.len() ==> self.tensors@[i].1.wf()
        &&& kv_unique(self.storages@)
        &&& kv_unique(self.limits@)
        &&& forall|i: int| 0 <= i < self.limits@.len() ==> self.limits@[i].1 > 0
        &&& kv_unique(self.lost@)
        &&& forall|i: int| 0 <= i < self.lost@.len() ==>
            slot_map_wf(self.lost@[i].1@) && self.lost@[i].1@.len() > 0
        &&& seq_unique(self.weights_only@)
        &&& slot_map_wf(self.ts_reservations@)
        &&& seq_unique(self.gpu_locations@)
        &&& self.outputs.wf()
    }

    /// Abstract mathematical TLA+ state view of `self`.
    pub closed spec fn spec_view(&self) -> DeviceStorageSpec {
        let dm = kv_map(self.deployments@);
        let pm = kv_map(self.procs@);
        let tm = kv_map(self.tensors@);
        let sm = kv_map(self.storages@);
        let lm = kv_map(self.limits@);
        let lostm = kv_map(self.lost@);
        let ts_res = slot_map_view(self.ts_reservations@);
        let ts_active = self.ts_reservations@.len() > 0;
        DeviceStorageSpec {
            heads: kv_map(self.heads@),
            deployments: Map::new(dm.dom(), |d: DeploymentId| dm[d].spec_view()),
            procs: Map::new(pm.dom(), |p: ProcId| pm[p].spec_view()),
            tensors: Map::new(tm.dom(), |id: (TensorKey, LocationId)| tm[id].spec_view()),
            storages: Map::new(sm.dom(), |s: StorageId| sm[s].spec_view()),
            limits: Map::new(lm.dom(), |k: (DeploymentId, LocationId, EpochId)| lm[k] as nat),
            lost: Map::new(lostm.dom(), |r: Retainer| slot_map_view(lostm[r]@)),
            weights_only: self.weights_only@.to_set(),
            ts: SpecTs {
                up: ts_active,
                conn: ts_active,
                alive: ts_active,
                res: ts_res,
            },
            tasks: Map::empty(),
            gpu_locations: self.gpu_locations@.to_set(),
        }
    }

    /// Creates an empty device-storage machine tracking quotas for `gpu_locations`.
    pub fn from_gpus(gpu_locations: Vec<LocationId>) -> (res: Self)
        ensures
            res.inv(),
            spec_init(res.spec_view()),
            res.spec_view().gpu_locations =~= gpu_locations@.to_set(),
    {
        let mut gpus: Vec<LocationId> = Vec::new();
        let mut i: usize = 0;
        while i < gpu_locations.len()
            invariant
                0 <= i <= gpu_locations@.len(),
                seq_unique(gpus@),
                forall|g: LocationId| gpus@.to_set().contains(g) <==>
                    exists|j: int| 0 <= j < i && gpu_locations@[j] == g,
            decreases gpu_locations@.len() - i,
        {
            set_u32_insert(&mut gpus, gpu_locations[i]);
            i += 1;
        }
        let res = Self {
            heads: Vec::new(),
            deployments: Vec::new(),
            procs: Vec::new(),
            tensors: Vec::new(),
            storages: Vec::new(),
            limits: Vec::new(),
            lost: Vec::new(),
            weights_only: Vec::new(),
            ts_reservations: Vec::new(),
            gpu_locations: gpus,
            outputs: FifoQueue::new(),
        };
        proof {
            lemma_kv_dom_finite(res.heads@);
            lemma_kv_dom_finite(res.deployments@);
            lemma_kv_dom_finite(res.procs@);
            lemma_kv_dom_finite(res.tensors@);
            lemma_kv_dom_finite(res.storages@);
            lemma_kv_dom_finite(res.limits@);
            lemma_kv_dom_finite(res.lost@);
            lemma_kv_dom_finite(res.ts_reservations@);
            assert(res.spec_view().heads =~= Map::empty());
            assert(res.spec_view().deployments =~= Map::empty());
            assert(res.spec_view().procs =~= Map::empty());
            assert(res.spec_view().tensors =~= Map::empty());
            assert(res.spec_view().storages =~= Map::empty());
            assert(res.spec_view().limits =~= Map::empty());
            assert(res.spec_view().lost =~= Map::empty());
            assert(res.spec_view().weights_only =~= Set::empty());
            assert(res.spec_view().ts.res =~= Map::empty());
            assert(spec_init(res.spec_view()));
            lemma_spec_init_implies_inv(res.spec_view());
        }
        res
    }

    // -----------------------------------------------------------------------
    // Internal Vec-map index finders
    // -----------------------------------------------------------------------

    fn find_head(&self, h: HeadId) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.heads@.len() && self.heads@[idx as int].0 == h
                    && self.spec_view().heads.contains_key(h)
                    && self.spec_view().heads[h] == self.heads@[idx as int].1,
                None => !self.spec_view().heads.contains_key(h),
            },
    {
        let mut i: usize = 0;
        while i < self.heads.len()
            invariant
                0 <= i <= self.heads@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.heads@[j].0 != h,
            decreases self.heads@.len() - i,
        {
            if self.heads[i].0 == h {
                proof { lemma_kv_dom_finite(self.heads@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.heads@); }
        None
    }

    fn find_dep(&self, d: DeploymentId) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.deployments@.len() && self.deployments@[idx as int].0 == d
                    && self.spec_view().deployments.contains_key(d)
                    && self.spec_view().deployments[d] == self.deployments@[idx as int].1.spec_view(),
                None => !self.spec_view().deployments.contains_key(d),
            },
    {
        let mut i: usize = 0;
        while i < self.deployments.len()
            invariant
                0 <= i <= self.deployments@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.deployments@[j].0 != d,
            decreases self.deployments@.len() - i,
        {
            if self.deployments[i].0 == d {
                proof { lemma_kv_dom_finite(self.deployments@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.deployments@); }
        None
    }

    fn find_proc(&self, p: ProcId) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.procs@.len() && self.procs@[idx as int].0 == p
                    && self.spec_view().procs.contains_key(p)
                    && self.spec_view().procs[p] == self.procs@[idx as int].1.spec_view(),
                None => !self.spec_view().procs.contains_key(p),
            },
    {
        let mut i: usize = 0;
        while i < self.procs.len()
            invariant
                0 <= i <= self.procs@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.procs@[j].0 != p,
            decreases self.procs@.len() - i,
        {
            if self.procs[i].0 == p {
                proof { lemma_kv_dom_finite(self.procs@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.procs@); }
        None
    }

    fn find_tensor(&self, key: TensorKey, loc: LocationId) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.tensors@.len()
                    && self.tensors@[idx as int].0 == (key, loc)
                    && self.spec_view().tensors.contains_key((key, loc))
                    && self.spec_view().tensors[(key, loc)] == self.tensors@[idx as int].1.spec_view(),
                None => !self.spec_view().tensors.contains_key((key, loc)),
            },
    {
        let mut i: usize = 0;
        while i < self.tensors.len()
            invariant
                0 <= i <= self.tensors@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.tensors@[j].0 != (key, loc),
            decreases self.tensors@.len() - i,
        {
            let cur = self.tensors[i].0;
            if cur.0 == key && cur.1 == loc {
                proof { lemma_kv_dom_finite(self.tensors@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.tensors@); }
        None
    }

    fn find_storage(&self, s: StorageId) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.storages@.len()
                    && self.storages@[idx as int].0 == s
                    && self.spec_view().storages.contains_key(s)
                    && self.spec_view().storages[s] == self.storages@[idx as int].1.spec_view(),
                None => !self.spec_view().storages.contains_key(s),
            },
    {
        let mut i: usize = 0;
        while i < self.storages.len()
            invariant
                0 <= i <= self.storages@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.storages@[j].0 != s,
            decreases self.storages@.len() - i,
        {
            if self.storages[i].0 == s {
                proof { lemma_kv_dom_finite(self.storages@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.storages@); }
        None
    }

    fn find_lost(&self, ret: Retainer) -> (res: Option<usize>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(idx) => (idx as int) < self.lost@.len()
                    && self.lost@[idx as int].0 == ret
                    && self.spec_view().lost.contains_key(ret)
                    && self.spec_view().lost[ret] == slot_map_view(self.lost@[idx as int].1@),
                None => !self.spec_view().lost.contains_key(ret),
            },
    {
        let mut i: usize = 0;
        while i < self.lost.len()
            invariant
                0 <= i <= self.lost@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.lost@[j].0 != ret,
            decreases self.lost@.len() - i,
        {
            let cur = self.lost[i].0;
            if cur.0 == ret.0 && cur.1 == ret.1 && cur.2 == ret.2 {
                proof { lemma_kv_dom_finite(self.lost@); }
                return Some(i);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.lost@); }
        None
    }

    /// Public read-only accessors preserving exact API.
    pub fn deployment(&self, id: DeploymentId) -> Option<&DeploymentState>
        requires
            self.wf_struct(),
    {
        match self.find_dep(id) {
            Some(idx) => Some(&self.deployments[idx].1),
            None => None,
        }
    }

    pub fn tensor(&self, key: TensorKey, location: LocationId) -> Option<&TensorRecord>
        requires
            self.wf_struct(),
    {
        match self.find_tensor(key, location) {
            Some(idx) => Some(&self.tensors[idx].1),
            None => None,
        }
    }

    pub fn storage(&self, id: StorageId) -> Option<&StorageRecord>
        requires
            self.wf_struct(),
    {
        match self.find_storage(id) {
            Some(idx) => Some(&self.storages[idx].1),
            None => None,
        }
    }

    fn ensure_deployment(&mut self, d: DeploymentId) -> (idx: usize)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            (idx as int) < final(self).deployments@.len(),
            final(self).deployments@[idx as int].0 == d,
            final(self).spec_view() == (DeviceStorageSpec {
                deployments: if old(self).spec_view().deployments.contains_key(d) {
                    old(self).spec_view().deployments
                } else {
                    old(self).spec_view().deployments.insert(d, SpecDep::empty())
                },
                ..old(self).spec_view()
            }),
            final(self).outputs.view() == old(self).outputs.view(),
    {
        match self.find_dep(d) {
            Some(idx) => idx,
            None => {
                let idx = self.deployments.len();
                let dep = DeploymentState {
                    claim: 0,
                    head: None,
                    epochs: Vec::new(),
                    published: Vec::new(),
                    discarded: Vec::new(),
                    named: Vec::new(),
                };
                self.deployments.push((d, dep));
                proof {
                    lemma_kv_dom_finite(old(self).deployments@);
                    lemma_kv_push_fresh(old(self).deployments@, d, dep);
                    assert(dep.spec_view() == SpecDep::empty()) by {
                        lemma_kv_dom_finite(dep.named@);
                        assert(dep.spec_view().epochs =~= Set::empty());
                        assert(dep.spec_view().published =~= Set::empty());
                        assert(dep.spec_view().discarded =~= Set::empty());
                        assert(dep.spec_view().named =~= Map::empty());
                    };
                    assert(final(self).spec_view().deployments =~= old(self).spec_view().deployments.insert(d, SpecDep::empty()));
                }
                idx
            }
        }
    }

    // -----------------------------------------------------------------------
    // Predicates matching `DeviceStorageSpec`
    // -----------------------------------------------------------------------

    fn is_connected(&self, p: ProcId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res == self.spec_view().is_connected(p),
    {
        match self.find_proc(p) {
            Some(idx) => matches!(self.procs[idx].1.lifecycle, ProcLifecycle::Connected),
            None => false,
        }
    }

    fn is_current(&self, p: ProcId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res == self.spec_view().is_current(p),
    {
        let p_idx = match self.find_proc(p) {
            Some(idx) => idx,
            None => return false,
        };
        let claim = self.procs[p_idx].1.claim;
        let dep_id = self.procs[p_idx].1.identity.deployment;
        let dep_claim = match self.find_dep(dep_id) {
            Some(d_idx) => self.deployments[d_idx].1.claim,
            None => 0,
        };
        claim > 0 && claim == dep_claim
    }

    fn is_held(&self, p: ProcId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res == self.spec_view().is_held(p),
    {
        let p_idx = match self.find_proc(p) {
            Some(idx) => idx,
            None => return false,
        };
        let claim = self.procs[p_idx].1.claim;
        let epoch = self.procs[p_idx].1.epoch;
        let dep_id = self.procs[p_idx].1.identity.deployment;
        let d_idx = match self.find_dep(dep_id) {
            Some(idx) => idx,
            None => return false,
        };
        claim > 0
            && claim == self.deployments[d_idx].1.claim
            && set_u64_contains(&self.deployments[d_idx].1.epochs, epoch)
    }

    fn sees(&self, p: ProcId, t: &TensorRecord) -> (res: bool)
        requires
            self.wf_struct(),
            t.wf(),
        ensures
            res == self.spec_view().sees(p, t.spec_view()),
    {
        let p_idx = match self.find_proc(p) {
            Some(idx) => idx,
            None => return false,
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let ep = self.procs[p_idx].1.epoch;
        if t.publisher.0 != d {
            return false;
        }
        if t.publisher.1 == ep {
            return true;
        }
        let d_idx = match self.find_dep(d) {
            Some(idx) => idx,
            None => {
                proof {
                    assert(self.spec_view().dep_of(d).private_epochs() =~= Set::empty());
                }
                return true;
            }
        };
        let priv_eps = self.deployments[d_idx].1.private_epochs();
        !set_u64_contains(&priv_eps, t.publisher.1)
    }

    fn superseded(&self, writer: ProcId, requester: ProcId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res == self.spec_view().superseded(writer, requester),
    {
        if !self.is_held(writer) || !self.is_connected(writer) {
            return true;
        }
        let w_idx = match self.find_proc(writer) {
            Some(idx) => idx,
            None => return true,
        };
        let r_idx = match self.find_proc(requester) {
            Some(idx) => idx,
            None => return false,
        };
        let w = self.procs[w_idx].1.identity;
        let p = self.procs[r_idx].1.identity;
        w.scope == p.scope && w.generation < p.generation
    }

    // -----------------------------------------------------------------------
    // Quota usage & limit computation (verified exact against `DeviceStorageSpec`)
    // -----------------------------------------------------------------------

    fn storage_bytes_checked(
        &self,
        deployment: DeploymentId,
        gpu: LocationId,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
        ensures
            match res {
                Some(b) => b as nat == self.spec_view().storage_bytes(deployment, gpu),
                None => self.spec_view().storage_bytes(deployment, gpu) > u64::MAX as nat,
            },
    {
        let mut sids: Vec<StorageId> = Vec::new();
        let mut i: usize = 0;
        while i < self.tensors.len()
            invariant
                0 <= i <= self.tensors@.len(),
                self.wf_struct(),
                self.spec_view().tensor_inv(),
                seq_unique(sids@),
                forall|s: StorageId| sids@.to_set().contains(s) <==> (
                    self.spec_view().storages.contains_key(s)
                    && self.spec_view().storages[s].location == gpu
                    && exists|j: int| 0 <= j < i
                        && self.tensors@[j].1.storage == s
                        && exists|r: Retainer| self.tensors@[j].1.retainers@.to_set().contains(r) && r.0 == deployment
                ),
            decreases self.tensors@.len() - i,
        {
            let t = &self.tensors[i].1;
            let mut has_dep = false;
            let mut k: usize = 0;
            while k < t.retainers.len()
                invariant
                    0 <= k <= t.retainers@.len(),
                    has_dep <==> exists|m: int| 0 <= m < k && t.retainers@[m].0 == deployment,
                decreases t.retainers@.len() - k,
            {
                if t.retainers[k].0 == deployment {
                    has_dep = true;
                }
                k += 1;
            }
            if has_dep {
                if let Some(s_idx) = self.find_storage(t.storage) {
                    if self.storages[s_idx].1.location == gpu {
                        set_u64_insert(&mut sids, t.storage);
                    }
                }
            }
            proof {
                lemma_kv_dom_finite(self.tensors@);
                assert forall|s: StorageId| sids@.to_set().contains(s) <==> (
                    self.spec_view().storages.contains_key(s)
                    && self.spec_view().storages[s].location == gpu
                    && exists|j: int| 0 <= j < i + 1
                        && self.tensors@[j].1.storage == s
                        && exists|r: Retainer| self.tensors@[j].1.retainers@.to_set().contains(r) && r.0 == deployment
                ) by {
                    if has_dep {
                        let m = choose|m: int| 0 <= m < t.retainers@.len() && t.retainers@[m].0 == deployment;
                        assert(t.retainers@.to_set().contains(t.retainers@[m]));
                    }
                };
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.tensors@);
            lemma_kv_dom_finite(self.storages@);
            assert(sids@.to_set() =~= self.spec_view().storages_of(deployment, gpu)) by {
                assert forall|s: StorageId| sids@.to_set().contains(s) <==>
                    self.spec_view().storages_of(deployment, gpu).contains(s)
                by {
                    if sids@.to_set().contains(s) {
                        let j = choose|j: int| 0 <= j < self.tensors@.len()
                            && self.tensors@[j].1.storage == s
                            && exists|r: Retainer| self.tensors@[j].1.retainers@.to_set().contains(r) && r.0 == deployment;
                        let id = self.tensors@[j].0;
                        assert(self.spec_view().tensors.contains_key(id));
                        assert(self.spec_view().tensors[id] == self.tensors@[j].1.spec_view());
                    }
                    if self.spec_view().storages_of(deployment, gpu).contains(s) {
                        let id = choose|id: (TensorKey, LocationId)|
                            #[trigger] self.spec_view().tensors.contains_key(id)
                            && self.spec_view().tensors[id].storage == s
                            && exists|r: Retainer| #[trigger] self.spec_view().tensors[id].retainers.contains(r) && r.0 == deployment;
                        let j = choose|j: int| 0 <= j < self.tensors@.len() && self.tensors@[j].0 == id;
                        assert(self.tensors@[j].1.storage == s);
                    }
                };
            };
        }
        let mut total: u64 = 0;
        let mut idx: usize = 0;
        let ghost f = |s: StorageId| self.spec_view().storages[s].size;
        while idx < sids.len()
            invariant
                0 <= idx <= sids@.len(),
                self.wf_struct(),
                seq_unique(sids@),
                sids@.to_set() =~= self.spec_view().storages_of(deployment, gpu),
                forall|s: StorageId| f(s) == self.spec_view().storages[s].size,
                total as nat == set_sum(sids@.take(idx as int).to_set(), f),
            decreases sids@.len() - idx,
        {
            let sid = sids[idx];
            proof {
                assert(sids@.to_set().contains(sid));
                lemma_kv_dom_finite(self.storages@);
            }
            let s_idx = match self.find_storage(sid) {
                Some(i) => i,
                None => {
                    proof { assert(false); }
                    0
                }
            };
            let sz = self.storages[s_idx].1.size;
            let ghost prev_set = sids@.take(idx as int).to_set();
            let ghost next_set = sids@.take(idx as int + 1).to_set();
            proof {
                lemma_kv_dom_finite(self.storages@);
                assert(kv_map(self.storages@)[sid] == self.storages@[s_idx as int].1);
                assert(self.spec_view().storages[sid] == self.storages@[s_idx as int].1.spec_view());
                assert(f(sid) == sz as nat);
                lemma_seq_nodup_to_set_finite(sids@.take(idx as int));
                assert(!prev_set.contains(sid));
                assert(next_set =~= prev_set.insert(sid)) by {
                    assert(sids@.take(idx as int + 1) =~= sids@.take(idx as int).push(sid));
                };
                lemma_set_sum_insert(prev_set, sid, f);
            }
            match total.checked_add(sz) {
                Some(sum) => {
                    total = sum;
                }
                None => {
                    proof {
                        lemma_seq_nodup_to_set_finite(sids@);
                        assert(next_set.subset_of(sids@.to_set()));
                        lemma_set_sum_subset(next_set, sids@.to_set(), f);
                        lemma_set_sum_eq(
                            sids@.to_set(),
                            self.spec_view().storages_of(deployment, gpu),
                            f,
                            |s: StorageId| self.spec_view().storages[s].size,
                        );
                        assert(set_sum(next_set, f) == total as nat + sz as nat);
                    }
                    return None;
                }
            }
            idx += 1;
        }
        proof {
            assert(sids@.take(sids@.len() as int) =~= sids@);
            lemma_set_sum_eq(
                sids@.to_set(),
                self.spec_view().storages_of(deployment, gpu),
                f,
                |s: StorageId| self.spec_view().storages[s].size,
            );
        }
        Some(total)
    }

    proof fn lemma_collect_worker_max_entries_sound(
        procs: Seq<(ProcId, ProcState)>,
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        max_entries: Seq<((ScopeId, EpochId, ItemId), u64)>,
        spec_s: DeviceStorageSpec,
        deployment: DeploymentId,
        gpu: LocationId,
    )
        requires
            kv_unique(procs),
            forall|i: int| 0 <= i < procs.len() ==> procs[i].1.wf(),
            kv_unique(lost),
            forall|i: int| 0 <= i < lost.len() ==> slot_map_wf(lost[i].1@) && lost[i].1@.len() > 0,
            spec_s.procs == Map::new(kv_map(procs).dom(), |p: ProcId| kv_map(procs)[p].spec_view()),
            spec_s.lost == Map::new(kv_map(lost).dom(), |r: Retainer| slot_map_view(kv_map(lost)[r]@)),
            spec_s.proc_inv(),
            spec_s.dep_and_quota_inv(),
            kv_unique(max_entries),
            forall|i: int| 0 <= i < max_entries.len() ==> max_entries[i].1 > 0,
            forall|j: int, item: ItemId| 0 <= j < procs.len()
                && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                && procs[j].1.identity.deployment == deployment
                && (#[trigger] slot_map_view(procs[j].1.reservations@).contains_key((gpu, item))) ==> (
                kv_map(max_entries).contains_key((procs[j].1.identity.scope, procs[j].1.epoch, item))
                && slot_map_view(procs[j].1.reservations@)[(gpu, item)]
                    <= kv_map(max_entries)[(procs[j].1.identity.scope, procs[j].1.epoch, item)] as nat),
            forall|j: int, item: ItemId| 0 <= j < lost.len()
                && (#[trigger] lost[j]).0.0 == deployment
                && (#[trigger] slot_map_view(lost[j].1@).contains_key((gpu, item))) ==> (
                kv_map(max_entries).contains_key((lost[j].0.1, lost[j].0.2, item))
                && slot_map_view(lost[j].1@)[(gpu, item)]
                    <= kv_map(max_entries)[(lost[j].0.1, lost[j].0.2, item)] as nat),
            forall|k: (ScopeId, EpochId, ItemId)| #[trigger] kv_map(max_entries).contains_key(k) ==> (
                (exists|j: int| 0 <= j < procs.len()
                    && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == deployment
                    && procs[j].1.identity.scope == k.0
                    && procs[j].1.epoch == k.1
                    && map_slot_bytes(slot_map_view(procs[j].1.reservations@), (gpu, k.2))
                        == kv_map(max_entries)[k] as nat)
                || (exists|j: int| 0 <= j < lost.len() && (#[trigger] lost[j]).0 == (deployment, k.0, k.1)
                    && map_slot_bytes(slot_map_view(lost[j].1@), (gpu, k.2))
                        == kv_map(max_entries)[k] as nat)
            ),
        ensures
            kv_dom(max_entries) =~= spec_s.worker_keys(deployment, gpu),
            forall|j: int| 0 <= j < max_entries.len() ==>
                max_entries[j].1 as nat == spec_s.worker_res(deployment, gpu, max_entries[j].0.0, max_entries[j].0.1, max_entries[j].0.2),
    {
        lemma_kv_dom_finite(procs);
        lemma_kv_dom_finite(lost);
        lemma_kv_dom_finite(max_entries);
        lemma_finite_product_union_worker_keys(spec_s, deployment, gpu);
        assert forall|k: (ScopeId, EpochId, ItemId)|
            kv_map(max_entries).contains_key(k) <==> spec_s.worker_keys(deployment, gpu).contains(k)
        by {
            lemma_worker_keys_iff(spec_s, deployment, gpu, k);
            let vs = spec_s.worker_res_values(deployment, gpu, k.0, k.1, k.2);
            if kv_map(max_entries).contains_key(k) {
                let cur = kv_map(max_entries)[k] as nat;
                assert(cur > 0);
                if exists|j: int| 0 <= j < procs.len()
                    && procs[j].1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == deployment
                    && procs[j].1.identity.scope == k.0
                    && procs[j].1.epoch == k.1
                    && map_slot_bytes(slot_map_view(procs[j].1.reservations@), (gpu, k.2)) == cur
                {
                    let j = choose|j: int| 0 <= j < procs.len()
                        && procs[j].1.lifecycle == ProcLifecycle::Connected
                        && procs[j].1.identity.deployment == deployment
                        && procs[j].1.identity.scope == k.0
                        && procs[j].1.epoch == k.1
                        && map_slot_bytes(slot_map_view(procs[j].1.reservations@), (gpu, k.2)) == cur;
                    let p = procs[j].0;
                    let filt = spec_s.procs.dom().filter(|pp: ProcId|
                        spec_s.procs[pp].lifecycle == ProcLifecycle::Connected
                        && spec_s.procs[pp].identity.deployment == deployment
                        && spec_s.procs[pp].identity.scope == k.0
                        && spec_s.procs[pp].epoch == k.1
                        && spec_s.procs[pp].reservations.contains_key((gpu, k.2))
                        && spec_s.procs[pp].reservations[(gpu, k.2)] > 0);
                    assert(spec_s.procs.contains_key(p));
                    assert(filt.contains(p));
                    assert(filt.map(|pp: ProcId| spec_s.procs[pp].reservations[(gpu, k.2)]).contains(cur));
                    assert(vs.contains(cur));
                    lemma_set_max_nat_member(vs, cur);
                } else {
                    let j = choose|j: int| 0 <= j < lost.len()
                        && lost[j].0 == (deployment, k.0, k.1)
                        && map_slot_bytes(slot_map_view(lost[j].1@), (gpu, k.2)) == cur;
                    assert(spec_s.lost.contains_key((deployment, k.0, k.1)));
                    assert(vs.contains(cur));
                    lemma_set_max_nat_member(vs, cur);
                }
                assert(spec_s.worker_res(deployment, gpu, k.0, k.1, k.2) >= cur > 0);
            }
            if spec_s.worker_keys(deployment, gpu).contains(k) {
                assert(!vs.is_empty());
                lemma_set_max_nat_in_set(vs);
                let mv = set_max_nat(vs);
                assert(mv > 0);
                let cur: nat = if kv_map(max_entries).contains_key(k) { kv_map(max_entries)[k] as nat } else { 0 };
                let r = (deployment, k.0, k.1);
                let slot = (gpu, k.2);
                if spec_s.lost.contains_key(r) && spec_s.lost[r].contains_key(slot) && spec_s.lost[r][slot] == mv {
                    let j = choose|j: int| 0 <= j < lost.len() && lost[j].0 == r;
                    assert(map_slot_bytes(slot_map_view(lost[j].1@), slot) == mv);
                    assert(mv <= cur);
                } else {
                    let p = choose|p: ProcId|
                        spec_s.procs.dom().contains(p)
                        && spec_s.procs[p].lifecycle == ProcLifecycle::Connected
                        && spec_s.procs[p].identity.deployment == deployment
                        && spec_s.procs[p].identity.scope == k.0
                        && spec_s.procs[p].epoch == k.1
                        && spec_s.procs[p].reservations.contains_key(slot)
                        && spec_s.procs[p].reservations[slot] == mv;
                    let j = choose|j: int| 0 <= j < procs.len() && procs[j].0 == p;
                    assert(map_slot_bytes(slot_map_view(procs[j].1.reservations@), slot) == mv);
                    assert(mv <= cur);
                }
                assert(cur > 0);
                assert(kv_map(max_entries).contains_key(k));
            }
        };
        assert forall|k: (ScopeId, EpochId, ItemId)| kv_map(max_entries).contains_key(k)
        implies kv_map(max_entries)[k] as nat == spec_s.worker_res(deployment, gpu, k.0, k.1, k.2)
        by {
            lemma_worker_res_values_finite(spec_s, deployment, gpu, k.0, k.1, k.2);
            let vs = spec_s.worker_res_values(deployment, gpu, k.0, k.1, k.2);
            let cur = kv_map(max_entries)[k] as nat;
            assert forall|v: nat| vs.contains(v) implies v <= cur by {
                let r = (deployment, k.0, k.1);
                let slot = (gpu, k.2);
                if spec_s.lost.contains_key(r) && spec_s.lost[r].contains_key(slot) && spec_s.lost[r][slot] == v {
                    let j = choose|j: int| 0 <= j < lost.len() && lost[j].0 == r;
                    assert(map_slot_bytes(slot_map_view(lost[j].1@), slot) == v);
                } else {
                    let p = choose|p: ProcId|
                        spec_s.procs.dom().contains(p)
                        && spec_s.procs[p].lifecycle == ProcLifecycle::Connected
                        && spec_s.procs[p].identity.deployment == deployment
                        && spec_s.procs[p].identity.scope == k.0
                        && spec_s.procs[p].epoch == k.1
                        && spec_s.procs[p].reservations.contains_key(slot)
                        && spec_s.procs[p].reservations[slot] == v;
                    let j = choose|j: int| 0 <= j < procs.len() && procs[j].0 == p;
                    assert(map_slot_bytes(slot_map_view(procs[j].1.reservations@), slot) == v);
                }
            };
            lemma_set_max_nat_bound(vs, cur);
            if exists|j: int| 0 <= j < procs.len()
                && procs[j].1.lifecycle == ProcLifecycle::Connected
                && procs[j].1.identity.deployment == deployment
                && procs[j].1.identity.scope == k.0
                && procs[j].1.epoch == k.1
                && map_slot_bytes(slot_map_view(procs[j].1.reservations@), (gpu, k.2)) == cur
            {
                let j = choose|j: int| 0 <= j < procs.len()
                    && procs[j].1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == deployment
                    && procs[j].1.identity.scope == k.0
                    && procs[j].1.epoch == k.1
                    && map_slot_bytes(slot_map_view(procs[j].1.reservations@), (gpu, k.2)) == cur;
                let p = procs[j].0;
                let filt = spec_s.procs.dom().filter(|pp: ProcId|
                    spec_s.procs[pp].lifecycle == ProcLifecycle::Connected
                    && spec_s.procs[pp].identity.deployment == deployment
                    && spec_s.procs[pp].identity.scope == k.0
                    && spec_s.procs[pp].epoch == k.1
                    && spec_s.procs[pp].reservations.contains_key((gpu, k.2))
                    && spec_s.procs[pp].reservations[(gpu, k.2)] > 0);
                assert(spec_s.procs.contains_key(p));
                assert(filt.contains(p));
                assert(filt.map(|pp: ProcId| spec_s.procs[pp].reservations[(gpu, k.2)]).contains(cur));
                assert(vs.contains(cur));
                lemma_set_max_nat_member(vs, cur);
            } else {
                let j = choose|j: int| 0 <= j < lost.len()
                    && lost[j].0 == (deployment, k.0, k.1)
                    && map_slot_bytes(slot_map_view(lost[j].1@), (gpu, k.2)) == cur;
                assert(vs.contains(cur)) by { assert(spec_s.lost.contains_key((deployment, k.0, k.1))); };
                lemma_set_max_nat_member(vs, cur);
            }
        };
        assert forall|j: int| 0 <= j < max_entries.len() implies
            max_entries[j].1 as nat == spec_s.worker_res(deployment, gpu, max_entries[j].0.0, max_entries[j].0.1, max_entries[j].0.2)
        by {
            let k = max_entries[j].0;
            assert(kv_map(max_entries).contains_key(k));
            assert(kv_map(max_entries)[k] == max_entries[j].1);
        };
    }

    fn collect_worker_max_entries(
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        _spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
    ) -> (res: Vec<((ScopeId, EpochId, ItemId), u64)>)
        requires
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            kv_unique(lost@),
            forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
            _spec_s@.procs == Map::new(kv_map(procs@).dom(), |p: ProcId| kv_map(procs@)[p].spec_view()),
            _spec_s@.lost == Map::new(kv_map(lost@).dom(), |r: Retainer| slot_map_view(kv_map(lost@)[r]@)),
            _spec_s@.proc_inv(),
            _spec_s@.dep_and_quota_inv(),
        ensures
            kv_unique(res@),
            kv_dom(res@) =~= _spec_s@.worker_keys(deployment, gpu),
            forall|j: int| 0 <= j < res@.len() ==>
                res@[j].1 as nat == _spec_s@.worker_res(deployment, gpu, res@[j].0.0, res@[j].0.1, res@[j].0.2),
    {
        let mut max_entries: Vec<((ScopeId, EpochId, ItemId), u64)> = Vec::new();
        let mut p_i: usize = 0;
        while p_i < procs.len()
            invariant
                0 <= p_i <= procs@.len(),
                kv_unique(procs@),
                forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                kv_unique(max_entries@),
                forall|i: int| 0 <= i < max_entries@.len() ==> max_entries@[i].1 > 0,
                forall|j: int, item: ItemId| 0 <= j < p_i
                    && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                    && procs@[j].1.identity.deployment == deployment
                    && (#[trigger] slot_map_view(procs@[j].1.reservations@).contains_key((gpu, item))) ==> (
                    kv_map(max_entries@).contains_key((procs@[j].1.identity.scope, procs@[j].1.epoch, item))
                    && slot_map_view(procs@[j].1.reservations@)[(gpu, item)]
                        <= kv_map(max_entries@)[(procs@[j].1.identity.scope, procs@[j].1.epoch, item)] as nat),
                forall|k: (ScopeId, EpochId, ItemId)| #[trigger] kv_map(max_entries@).contains_key(k) ==>
                    exists|j: int| 0 <= j < p_i
                        && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                        && procs@[j].1.identity.deployment == deployment
                        && procs@[j].1.identity.scope == k.0
                        && procs@[j].1.epoch == k.1
                        && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), (gpu, k.2))
                            == kv_map(max_entries@)[k] as nat,
            decreases procs@.len() - p_i,
        {
            let st = &procs[p_i].1;
            if matches!(st.lifecycle, ProcLifecycle::Connected) && st.identity.deployment == deployment {
                let mut r_i: usize = 0;
                while r_i < st.reservations.len()
                    invariant
                        0 <= p_i < procs@.len(),
                        0 <= r_i <= st.reservations@.len(),
                        st == &procs@[p_i as int].1,
                        kv_unique(procs@),
                        forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                        kv_unique(max_entries@),
                        forall|i: int| 0 <= i < max_entries@.len() ==> max_entries@[i].1 > 0,
                        forall|j: int, item: ItemId| 0 <= j < p_i
                            && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                            && procs@[j].1.identity.deployment == deployment
                            && (#[trigger] slot_map_view(procs@[j].1.reservations@).contains_key((gpu, item))) ==> (
                            kv_map(max_entries@).contains_key((procs@[j].1.identity.scope, procs@[j].1.epoch, item))
                            && slot_map_view(procs@[j].1.reservations@)[(gpu, item)]
                                <= kv_map(max_entries@)[(procs@[j].1.identity.scope, procs@[j].1.epoch, item)] as nat),
                        forall|m: int| 0 <= m < r_i && (#[trigger] st.reservations@[m]).0.0 == gpu ==> (
                            kv_map(max_entries@).contains_key((st.identity.scope, st.epoch, st.reservations@[m].0.1))
                            && st.reservations@[m].1 as nat
                                <= kv_map(max_entries@)[(st.identity.scope, st.epoch, st.reservations@[m].0.1)] as nat),
                        forall|k: (ScopeId, EpochId, ItemId)| #[trigger] kv_map(max_entries@).contains_key(k) ==> (
                            (exists|j: int| 0 <= j < p_i
                                && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                                && procs@[j].1.identity.deployment == deployment
                                && procs@[j].1.identity.scope == k.0
                                && procs@[j].1.epoch == k.1
                                && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), (gpu, k.2))
                                    == kv_map(max_entries@)[k] as nat)
                            || (exists|m: int| 0 <= m < r_i
                                && st.identity.scope == k.0 && st.epoch == k.1
                                && (#[trigger] st.reservations@[m]).0 == (gpu, k.2)
                                && st.reservations@[m].1 as nat == kv_map(max_entries@)[k] as nat)
                        ),
                    decreases st.reservations@.len() - r_i,
                {
                    let ((loc, item), bytes) = st.reservations[r_i];
                    if loc == gpu && bytes > 0 {
                        let key = (st.identity.scope, st.epoch, item);
                        Self::update_max_entry(&mut max_entries, key, bytes);
                    }
                    r_i += 1;
                }
                proof {
                    lemma_kv_dom_finite(st.reservations@);
                }
            }
            p_i += 1;
        }

        let mut l_i: usize = 0;
        while l_i < lost.len()
            invariant
                0 <= l_i <= lost@.len(),
                kv_unique(procs@),
                forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                kv_unique(lost@),
                forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
                kv_unique(max_entries@),
                forall|i: int| 0 <= i < max_entries@.len() ==> max_entries@[i].1 > 0,
                forall|j: int, item: ItemId| 0 <= j < procs@.len()
                    && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                    && procs@[j].1.identity.deployment == deployment
                    && (#[trigger] slot_map_view(procs@[j].1.reservations@).contains_key((gpu, item))) ==> (
                    kv_map(max_entries@).contains_key((procs@[j].1.identity.scope, procs@[j].1.epoch, item))
                    && slot_map_view(procs@[j].1.reservations@)[(gpu, item)]
                        <= kv_map(max_entries@)[(procs@[j].1.identity.scope, procs@[j].1.epoch, item)] as nat),
                forall|j: int, item: ItemId| 0 <= j < l_i
                    && (#[trigger] lost@[j]).0.0 == deployment
                    && (#[trigger] slot_map_view(lost@[j].1@).contains_key((gpu, item))) ==> (
                    kv_map(max_entries@).contains_key((lost@[j].0.1, lost@[j].0.2, item))
                    && slot_map_view(lost@[j].1@)[(gpu, item)]
                        <= kv_map(max_entries@)[(lost@[j].0.1, lost@[j].0.2, item)] as nat),
                forall|k: (ScopeId, EpochId, ItemId)| #[trigger] kv_map(max_entries@).contains_key(k) ==> (
                    (exists|j: int| 0 <= j < procs@.len()
                        && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                        && procs@[j].1.identity.deployment == deployment
                        && procs@[j].1.identity.scope == k.0
                        && procs@[j].1.epoch == k.1
                        && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), (gpu, k.2))
                            == kv_map(max_entries@)[k] as nat)
                    || (exists|j: int| 0 <= j < l_i && (#[trigger] lost@[j]).0 == (deployment, k.0, k.1)
                        && map_slot_bytes(slot_map_view(lost@[j].1@), (gpu, k.2))
                            == kv_map(max_entries@)[k] as nat)
                ),
            decreases lost@.len() - l_i,
        {
            let ret = lost[l_i].0;
            if ret.0 == deployment {
                let items = &lost[l_i].1;
                let mut m_i: usize = 0;
                while m_i < items.len()
                    invariant
                        0 <= l_i < lost@.len(),
                        0 <= m_i <= items@.len(),
                        ret == lost@[l_i as int].0,
                        ret.0 == deployment,
                        items@ == lost@[l_i as int].1@,
                        kv_unique(procs@),
                        forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                        kv_unique(lost@),
                        forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
                        kv_unique(max_entries@),
                        forall|i: int| 0 <= i < max_entries@.len() ==> max_entries@[i].1 > 0,
                        forall|j: int, item: ItemId| 0 <= j < procs@.len()
                            && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                            && procs@[j].1.identity.deployment == deployment
                            && (#[trigger] slot_map_view(procs@[j].1.reservations@).contains_key((gpu, item))) ==> (
                            kv_map(max_entries@).contains_key((procs@[j].1.identity.scope, procs@[j].1.epoch, item))
                            && slot_map_view(procs@[j].1.reservations@)[(gpu, item)]
                                <= kv_map(max_entries@)[(procs@[j].1.identity.scope, procs@[j].1.epoch, item)] as nat),
                        forall|j: int, item: ItemId| 0 <= j < l_i
                            && (#[trigger] lost@[j]).0.0 == deployment
                            && (#[trigger] slot_map_view(lost@[j].1@).contains_key((gpu, item))) ==> (
                            kv_map(max_entries@).contains_key((lost@[j].0.1, lost@[j].0.2, item))
                            && slot_map_view(lost@[j].1@)[(gpu, item)]
                                <= kv_map(max_entries@)[(lost@[j].0.1, lost@[j].0.2, item)] as nat),
                        forall|m: int| 0 <= m < m_i && (#[trigger] items@[m]).0.0 == gpu ==> (
                            kv_map(max_entries@).contains_key((ret.1, ret.2, items@[m].0.1))
                            && items@[m].1 as nat
                                <= kv_map(max_entries@)[(ret.1, ret.2, items@[m].0.1)] as nat),
                        forall|k: (ScopeId, EpochId, ItemId)| #[trigger] kv_map(max_entries@).contains_key(k) ==> (
                            (exists|j: int| 0 <= j < procs@.len()
                                && (#[trigger] procs@[j]).1.lifecycle == ProcLifecycle::Connected
                                && procs@[j].1.identity.deployment == deployment
                                && procs@[j].1.identity.scope == k.0
                                && procs@[j].1.epoch == k.1
                                && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), (gpu, k.2))
                                    == kv_map(max_entries@)[k] as nat)
                            || (exists|j: int| 0 <= j < l_i && (#[trigger] lost@[j]).0 == (deployment, k.0, k.1)
                                && map_slot_bytes(slot_map_view(lost@[j].1@), (gpu, k.2))
                                    == kv_map(max_entries@)[k] as nat)
                            || (exists|m: int| 0 <= m < m_i
                                && ret.1 == k.0 && ret.2 == k.1
                                && (#[trigger] items@[m]).0 == (gpu, k.2)
                                && items@[m].1 as nat == kv_map(max_entries@)[k] as nat)
                        ),
                    decreases items@.len() - m_i,
                {
                    let ((loc, item), bytes) = items[m_i];
                    if loc == gpu && bytes > 0 {
                        let key = (ret.1, ret.2, item);
                        Self::update_max_entry(&mut max_entries, key, bytes);
                    }
                    m_i += 1;
                }
                proof {
                    lemma_kv_dom_finite(items@);
                }
            }
            l_i += 1;
        }

        proof {
            Self::lemma_collect_worker_max_entries_sound(
                procs@, lost@, max_entries@, _spec_s@, deployment, gpu,
            );
        }
        max_entries
    }

    fn worker_bytes_checked(
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
    ) -> (res: Option<u64>)
        requires
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            kv_unique(lost@),
            forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
            spec_s@.procs == Map::new(kv_map(procs@).dom(), |p: ProcId| kv_map(procs@)[p].spec_view()),
            spec_s@.lost == Map::new(kv_map(lost@).dom(), |r: Retainer| slot_map_view(kv_map(lost@)[r]@)),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(b) => b as nat == spec_s@.worker_bytes(deployment, gpu),
                None => spec_s@.worker_bytes(deployment, gpu) > u64::MAX as nat,
            },
    {
        let max_entries = Self::collect_worker_max_entries(procs, lost, spec_s, deployment, gpu);
        let mut total: u64 = 0;
        let mut idx: usize = 0;
        let ghost f = |k: (ScopeId, EpochId, ItemId)| spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2);
        while idx < max_entries.len()
            invariant
                0 <= idx <= max_entries@.len(),
                kv_unique(max_entries@),
                kv_dom(max_entries@) =~= spec_s@.worker_keys(deployment, gpu),
                forall|k: (ScopeId, EpochId, ItemId)| f(k) == spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2),
                forall|j: int| 0 <= j < max_entries@.len() ==>
                    max_entries@[j].1 as nat == f(max_entries@[j].0),
                total as nat == set_sum(kv_dom(max_entries@.take(idx as int)), f),
            decreases max_entries@.len() - idx,
        {
            let (_k, b) = max_entries[idx];
            let ghost prev_dom = kv_dom(max_entries@.take(idx as int));
            let ghost next_dom = kv_dom(max_entries@.take(idx as int + 1));
            proof {
                lemma_kv_dom_finite(max_entries@.take(idx as int));
                assert(!prev_dom.contains(_k));
                assert(max_entries@.take(idx as int + 1) =~= max_entries@.take(idx as int).push((_k, b)));
                lemma_kv_push_fresh(max_entries@.take(idx as int), _k, b);
                assert(next_dom =~= prev_dom.insert(_k));
                lemma_set_sum_insert(prev_dom, _k, f);
            }
            match total.checked_add(b) {
                Some(sum) => {
                    total = sum;
                }
                None => {
                    proof {
                        lemma_kv_dom_finite(max_entries@);
                        assert(next_dom.subset_of(kv_dom(max_entries@)));
                        lemma_set_sum_subset(next_dom, kv_dom(max_entries@), f);
                        lemma_set_sum_eq(
                            kv_dom(max_entries@),
                            spec_s@.worker_keys(deployment, gpu),
                            f,
                            |k: (ScopeId, EpochId, ItemId)| spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2),
                        );
                        assert(set_sum(next_dom, f) == total as nat + b as nat);
                    }
                    return None;
                }
            }
            idx += 1;
        }
        proof {
            assert(max_entries@.take(max_entries@.len() as int) =~= max_entries@);
            lemma_set_sum_eq(
                kv_dom(max_entries@),
                spec_s@.worker_keys(deployment, gpu),
                f,
                |k: (ScopeId, EpochId, ItemId)| spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2),
            );
        }
        Some(total)
    }

    fn update_max_entry(
        entries: &mut Vec<((ScopeId, EpochId, ItemId), u64)>,
        key: (ScopeId, EpochId, ItemId),
        bytes: u64,
    )
        requires
            kv_unique(old(entries)@),
            forall|i: int| 0 <= i < old(entries)@.len() ==> old(entries)@[i].1 > 0,
            bytes > 0,
        ensures
            kv_unique(final(entries)@),
            forall|i: int| 0 <= i < final(entries)@.len() ==> final(entries)@[i].1 > 0,
            kv_map(final(entries)@) =~= kv_map(old(entries)@).insert(
                key,
                if kv_map(old(entries)@).contains_key(key) && kv_map(old(entries)@)[key] > bytes {
                    kv_map(old(entries)@)[key]
                } else {
                    bytes
                },
            ),
    {
        let mut i: usize = 0;
        while i < entries.len()
            invariant
                0 <= i <= entries@.len(),
                entries@ == old(entries)@,
                kv_unique(entries@),
                forall|j: int| 0 <= j < entries@.len() ==> entries@[j].1 > 0,
                forall|j: int| 0 <= j < i ==> entries@[j].0 != key,
            decreases entries@.len() - i,
        {
            let cur_k = entries[i].0;
            if cur_k.0 == key.0 && cur_k.1 == key.1 && cur_k.2 == key.2 {
                let cur_v = entries[i].1;
                if bytes > cur_v {
                    entries.set(i, (key, bytes));
                    proof {
                        lemma_kv_update_at(old(entries)@, i as int, bytes);
                        lemma_kv_dom_finite(old(entries)@);
                    }
                } else {
                    proof {
                        lemma_kv_dom_finite(old(entries)@);
                        assert(kv_map(old(entries)@).insert(key, cur_v) =~= kv_map(old(entries)@));
                    }
                }
                return;
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(entries@); }
        entries.push((key, bytes));
        proof { lemma_kv_push_fresh(old(entries)@, key, bytes); }
    }

    fn ts_bytes_checked(
        ts_res: &Vec<((LocationId, ItemId), u64)>,
        _spec_s: Ghost<DeviceStorageSpec>,
        gpu: LocationId,
    ) -> (res: Option<u64>)
        requires
            slot_map_wf(ts_res@),
            _spec_s@.ts.res == slot_map_view(ts_res@),
        ensures
            match res {
                Some(b) => b as nat == _spec_s@.ts_bytes(gpu),
                None => _spec_s@.ts_bytes(gpu) > u64::MAX as nat,
            },
    {
        let mut total: u64 = 0;
        let mut i: usize = 0;
        let ghost f = |it: ItemId| _spec_s@.ts.res[(gpu, it)];
        let ghost mut seen: Set<ItemId> = Set::empty();
        while i < ts_res.len()
            invariant
                0 <= i <= ts_res@.len(),
                slot_map_wf(ts_res@),
                _spec_s@.ts.res == slot_map_view(ts_res@),
                forall|it: ItemId| f(it) == _spec_s@.ts.res[(gpu, it)],
                seen.finite(),
                forall|it: ItemId| seen.contains(it) <==>
                    exists|j: int| 0 <= j < i && ts_res@[j].0 == (gpu, it),
                total as nat == set_sum(seen, f),
            decreases ts_res@.len() - i,
        {
            let ((loc, _it), b) = ts_res[i];
            if loc == gpu {
                proof {
                    lemma_kv_dom_finite(ts_res@);
                    assert(ts_res@[i as int] == ((gpu, _it), b));
                    assert(!seen.contains(_it));
                    assert(_spec_s@.ts.res.contains_key((gpu, _it)));
                    assert(kv_map(ts_res@)[(gpu, _it)] == b);
                    assert(slot_map_view(ts_res@)[(gpu, _it)] == b as nat);
                    assert(f(_it) == b as nat);
                    lemma_set_sum_insert(seen, _it, f);
                }
                match total.checked_add(b) {
                    Some(sum) => {
                        total = sum;
                        proof { seen = seen.insert(_it); }
                    }
                    None => {
                        proof {
                            let all_ts = _spec_s@.ts_keys(gpu);
                            lemma_kv_dom_finite(ts_res@);
                            assert(seen.insert(_it).subset_of(all_ts)) by {
                                assert forall|x: ItemId| seen.insert(_it).contains(x) implies all_ts.contains(x) by {
                                    if x == _it {
                                        assert(_spec_s@.ts_key_slots(gpu).contains((gpu, _it)));
                                    } else {
                                        let j = choose|j: int| 0 <= j < i && ts_res@[j].0 == (gpu, x);
                                        assert(_spec_s@.ts_key_slots(gpu).contains((gpu, x)));
                                    }
                                };
                            };
                            lemma_set_sum_subset(seen.insert(_it), all_ts, f);
                            lemma_set_sum_eq(all_ts, all_ts, f, |item: ItemId| _spec_s@.ts.res[(gpu, item)]);
                            assert(set_sum(seen.insert(_it), f) == total as nat + b as nat);
                        }
                        return None;
                    }
                }
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(ts_res@);
            assert(seen =~= _spec_s@.ts_keys(gpu)) by {
                assert forall|it: ItemId| seen.contains(it) <==> _spec_s@.ts_keys(gpu).contains(it) by {
                    if seen.contains(it) {
                        let j = choose|j: int| 0 <= j < ts_res@.len() && ts_res@[j].0 == (gpu, it);
                        assert(ts_res@[j].1 > 0);
                        assert(_spec_s@.ts_key_slots(gpu).contains((gpu, it)));
                    }
                    if _spec_s@.ts_keys(gpu).contains(it) {
                        let sl = choose|sl: (LocationId, ItemId)| _spec_s@.ts_key_slots(gpu).contains(sl) && sl.1 == it;
                        assert(sl == (gpu, it));
                        let j = choose|j: int| 0 <= j < ts_res@.len() && ts_res@[j].0 == (gpu, it);
                        assert(0 <= j < ts_res@.len());
                    }
                };
            };
            lemma_set_sum_eq(seen, _spec_s@.ts_keys(gpu), f, |item: ItemId| _spec_s@.ts.res[(gpu, item)]);
        }
        Some(total)
    }

    fn usage_checked_with(
        &self,
        deployment: DeploymentId,
        gpu: LocationId,
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        ts_res: &Vec<((LocationId, ItemId), u64)>,
        spec_s: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            kv_unique(lost@),
            forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
            slot_map_wf(ts_res@),
            spec_s@.tensors == self.spec_view().tensors,
            spec_s@.storages == self.spec_view().storages,
            spec_s@.procs == Map::new(kv_map(procs@).dom(), |p: ProcId| kv_map(procs@)[p].spec_view()),
            spec_s@.lost == Map::new(kv_map(lost@).dom(), |r: Retainer| slot_map_view(kv_map(lost@)[r]@)),
            spec_s@.ts.res == slot_map_view(ts_res@),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(u) => u as nat == spec_s@.usage(deployment, gpu),
                None => spec_s@.usage(deployment, gpu) > u64::MAX as nat,
            },
    {
        let sb = match self.storage_bytes_checked(deployment, gpu) {
            Some(v) => v,
            None => return None,
        };
        let wb = match Self::worker_bytes_checked(procs, lost, spec_s, deployment, gpu) {
            Some(v) => v,
            None => return None,
        };
        let tb = match Self::ts_bytes_checked(ts_res, spec_s, gpu) {
            Some(v) => v,
            None => return None,
        };
        proof {
            assert(spec_s@.storages_of(deployment, gpu) =~= self.spec_view().storages_of(deployment, gpu));
            assert(spec_s@.storage_bytes(deployment, gpu) == self.spec_view().storage_bytes(deployment, gpu)) by {
                lemma_set_sum_eq(
                    spec_s@.storages_of(deployment, gpu),
                    self.spec_view().storages_of(deployment, gpu),
                    |s: StorageId| spec_s@.storages[s].size,
                    |s: StorageId| self.spec_view().storages[s].size,
                );
            };
        }
        let s1 = match sb.checked_add(wb) {
            Some(v) => v,
            None => return None,
        };
        s1.checked_add(tb)
    }

    /// Computes total quota usage for `(deployment, gpu)` under current state.
    pub fn usage(&self, deployment: DeploymentId, gpu: LocationId) -> (res: u64)
        requires
            self.inv(),
        ensures
            self.spec_view().usage(deployment, gpu) <= u64::MAX as nat ==> res as nat == self.spec_view().usage(deployment, gpu),
            self.spec_view().usage(deployment, gpu) > u64::MAX as nat ==> res == u64::MAX,
    {
        match self.usage_checked_with(
            deployment,
            gpu,
            &self.procs,
            &self.lost,
            &self.ts_reservations,
            Ghost(self.spec_view()),
        ) {
            Some(u) => u,
            None => u64::MAX,
        }
    }

    fn limit_in(
        limits: &Vec<((DeploymentId, LocationId, EpochId), u64)>,
        deployment: DeploymentId,
        gpu: LocationId,
    ) -> (res: Option<u64>)
        requires
            kv_unique(limits@),
            forall|i: int| 0 <= i < limits@.len() ==> limits@[i].1 > 0,
        ensures
            match res {
                Some(m) => {
                    &&& m > 0
                    &&& exists|e: EpochId| kv_map(limits@).contains_key((deployment, gpu, e))
                        && kv_map(limits@)[(deployment, gpu, e)] == m
                    &&& forall|e: EpochId| kv_map(limits@).contains_key((deployment, gpu, e))
                        ==> m <= kv_map(limits@)[(deployment, gpu, e)]
                }
                None => forall|e: EpochId| !kv_map(limits@).contains_key((deployment, gpu, e)),
            },
    {
        let mut best: Option<u64> = None;
        let mut i: usize = 0;
        while i < limits.len()
            invariant
                0 <= i <= limits@.len(),
                kv_unique(limits@),
                forall|j: int| 0 <= j < limits@.len() ==> limits@[j].1 > 0,
                match best {
                    Some(m) => {
                        &&& m > 0
                        &&& exists|j: int| 0 <= j < i && limits@[j].0.0 == deployment
                            && limits@[j].0.1 == gpu && limits@[j].1 == m
                        &&& forall|j: int| 0 <= j < i && limits@[j].0.0 == deployment
                            && limits@[j].0.1 == gpu ==> m <= limits@[j].1
                    }
                    None => forall|j: int| 0 <= j < i ==>
                        !(limits@[j].0.0 == deployment && limits@[j].0.1 == gpu),
                },
            decreases limits@.len() - i,
        {
            let ((d, g, _e), lim) = limits[i];
            if d == deployment && g == gpu {
                best = match best {
                    None => Some(lim),
                    Some(cur) => Some(if lim < cur { lim } else { cur }),
                };
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(limits@);
            match best {
                Some(m) => {
                    let j = choose|j: int| 0 <= j < limits@.len() && limits@[j].0.0 == deployment
                        && limits@[j].0.1 == gpu && limits@[j].1 == m;
                    let e0 = limits@[j].0.2;
                    assert(kv_map(limits@).contains_key((deployment, gpu, e0)));
                    assert(kv_map(limits@)[(deployment, gpu, e0)] == m);
                    assert forall|e: EpochId| kv_map(limits@).contains_key((deployment, gpu, e))
                    implies m <= kv_map(limits@)[(deployment, gpu, e)] by {
                        let k = choose|k: int| 0 <= k < limits@.len() && limits@[k].0 == (deployment, gpu, e);
                        assert(m <= limits@[k].1);
                    };
                }
                None => {
                    assert forall|e: EpochId| !kv_map(limits@).contains_key((deployment, gpu, e)) by {
                        if kv_map(limits@).contains_key((deployment, gpu, e)) {
                            let k = choose|k: int| 0 <= k < limits@.len() && limits@[k].0 == (deployment, gpu, e);
                            assert(limits@[k].0.0 == deployment && limits@[k].0.1 == gpu);
                        }
                    };
                }
            }
        }
        best
    }

    /// Returns the strictest positive limit stated for `(deployment, gpu)`, if any.
    pub fn limit(&self, deployment: DeploymentId, gpu: LocationId) -> (res: Option<u64>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(m) => {
                    &&& m > 0
                    &&& exists|e: EpochId| self.spec_view().limits.contains_key((deployment, gpu, e))
                        && self.spec_view().limits[(deployment, gpu, e)] == m as nat
                    &&& forall|e: EpochId| self.spec_view().limits.contains_key((deployment, gpu, e))
                        ==> m as nat <= self.spec_view().limits[(deployment, gpu, e)]
                }
                None => forall|e: EpochId| !self.spec_view().limits.contains_key((deployment, gpu, e)),
            },
    {
        let res = Self::limit_in(&self.limits, deployment, gpu);
        proof {
            lemma_kv_dom_finite(self.limits@);
            match res {
                Some(m) => {
                    let e0 = choose|e: EpochId| kv_map(self.limits@).contains_key((deployment, gpu, e))
                        && kv_map(self.limits@)[(deployment, gpu, e)] == m;
                    assert(self.spec_view().limits.contains_key((deployment, gpu, e0)));
                    assert(self.spec_view().limits[(deployment, gpu, e0)] == m as nat);
                    assert forall|e: EpochId| self.spec_view().limits.contains_key((deployment, gpu, e))
                    implies m as nat <= self.spec_view().limits[(deployment, gpu, e)] by {
                        assert(kv_map(self.limits@).contains_key((deployment, gpu, e)));
                    };
                }
                None => {}
            }
        }
        res
    }

    // -----------------------------------------------------------------------
    // Retention settlement & victim discovery
    // -----------------------------------------------------------------------

    fn settle(&mut self)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            spec_settled(old(self).spec_view().storages, old(self).spec_view().tensors, final(self).spec_view().storages),
            final(self).spec_view() == (DeviceStorageSpec {
                storages: final(self).spec_view().storages,
                ..old(self).spec_view()
            }),
    {
        let mut live_storages: Vec<StorageId> = Vec::new();
        let mut i: usize = 0;
        while i < self.tensors.len()
            invariant
                0 <= i <= self.tensors@.len(),
                self.wf_struct(),
                seq_unique(live_storages@),
                forall|s: StorageId| live_storages@.to_set().contains(s) <==>
                    exists|j: int| 0 <= j < i && self.tensors@[j].1.storage == s,
            decreases self.tensors@.len() - i,
        {
            set_u64_insert(&mut live_storages, self.tensors[i].1.storage);
            i += 1;
        }

        let mut kept: Vec<(StorageId, StorageRecord)> = Vec::new();
        let mut released: Vec<StorageId> = Vec::new();
        let mut k: usize = 0;
        while k < self.storages.len()
            invariant
                0 <= k <= self.storages@.len(),
                self.wf_struct(),
                kv_unique(kept@),
                seq_unique(released@),
                forall|s: StorageId| kv_map(kept@).contains_key(s) <==> (
                    exists|j: int| 0 <= j < k && self.storages@[j].0 == s && live_storages@.to_set().contains(s)
                ),
                forall|s: StorageId| kv_map(kept@).contains_key(s) ==>
                    kv_map(kept@)[s] == kv_map(self.storages@)[s],
            decreases self.storages@.len() - k,
        {
            let (sid, rec) = self.storages[k];
            if set_u64_contains(&live_storages, sid) {
                proof {
                    lemma_kv_dom_finite(kept@);
                    lemma_kv_dom_finite(self.storages@);
                    assert(!kv_dom(kept@).contains(sid));
                }
                let ghost pre_kept = kept@;
                kept.push((sid, rec));
                proof {
                    lemma_kv_push_fresh(pre_kept, sid, rec);
                }
            } else {
                set_u64_insert(&mut released, sid);
            }
            k += 1;
        }
        self.storages = kept;
        if !released.is_empty() {
            set_u64_sort_ascending(&mut released);
            self.outputs.push_back(Output::ReleasedStorages { storages: released });
        }
        proof {
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(old(self).storages@);
            lemma_kv_dom_finite(self.storages@);
            assert(spec_settled(old(self).spec_view().storages, old(self).spec_view().tensors, self.spec_view().storages)) by {
                assert forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s) <==> (
                    old(self).spec_view().storages.contains_key(s)
                    && exists|id: (TensorKey, LocationId)|
                        #[trigger] old(self).spec_view().tensors.contains_key(id)
                        && old(self).spec_view().tensors[id].storage == s
                ) by {
                    if self.spec_view().storages.contains_key(s) {
                        let j = choose|j: int| 0 <= j < old(self).tensors@.len() && old(self).tensors@[j].1.storage == s;
                        let id = old(self).tensors@[j].0;
                        assert(old(self).spec_view().tensors.contains_key(id));
                        assert(old(self).spec_view().tensors[id].storage == s);
                    }
                    if old(self).spec_view().storages.contains_key(s)
                        && exists|id: (TensorKey, LocationId)|
                            #[trigger] old(self).spec_view().tensors.contains_key(id)
                            && old(self).spec_view().tensors[id].storage == s
                    {
                        let id = choose|id: (TensorKey, LocationId)|
                            #[trigger] old(self).spec_view().tensors.contains_key(id)
                            && old(self).spec_view().tensors[id].storage == s;
                        let j = choose|j: int| 0 <= j < old(self).tensors@.len() && old(self).tensors@[j].0 == id;
                        assert(live_storages@.to_set().contains(s));
                    }
                };
            };
        }
    }

    fn claim_victims(&self, d: DeploymentId) -> (res: Vec<ProcId>)
        requires
            self.wf_struct(),
        ensures
            seq_unique(res@),
            res@.to_set() =~= self.spec_view().claim_victims(d),
    {
        let claim = match self.find_dep(d) {
            Some(idx) => self.deployments[idx].1.claim,
            None => 0,
        };
        let mut holders: Vec<ProcId> = Vec::new();
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                seq_unique(holders@),
                forall|p: ProcId| holders@.to_set().contains(p) <==>
                    exists|j: int| 0 <= j < ti
                        && (self.tensors@[j].1.writer == Some(p)
                            || self.tensors@[j].1.standby@.to_set().contains(p)),
            decreases self.tensors@.len() - ti,
        {
            if let Some(w) = self.tensors[ti].1.writer {
                set_u32_insert(&mut holders, w);
            }
            let sb = &self.tensors[ti].1.standby;
            let mut si: usize = 0;
            while si < sb.len()
                invariant
                    0 <= ti < self.tensors@.len(),
                    0 <= si <= sb@.len(),
                    sb@ == self.tensors@[ti as int].1.standby@,
                    seq_unique(holders@),
                    forall|p: ProcId| holders@.to_set().contains(p) <==> (
                        (exists|j: int| 0 <= j < ti
                            && (self.tensors@[j].1.writer == Some(p)
                                || self.tensors@[j].1.standby@.to_set().contains(p)))
                        || self.tensors@[ti as int].1.writer == Some(p)
                        || (exists|m: int| 0 <= m < si && sb@[m] == p)
                    ),
                decreases sb@.len() - si,
            {
                set_u32_insert(&mut holders, sb[si]);
                si += 1;
            }
            ti += 1;
        }

        let mut victims: Vec<ProcId> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.procs.len()
            invariant
                0 <= pi <= self.procs@.len(),
                self.wf_struct(),
                seq_unique(victims@),
                forall|p: ProcId| victims@.to_set().contains(p) <==>
                    exists|j: int| 0 <= j < pi
                        && self.procs@[j].0 == p
                        && self.procs@[j].1.shoot != ShootState::Done
                        && self.procs@[j].1.identity.deployment == d
                        && (self.procs@[j].1.lifecycle == ProcLifecycle::Connected
                            || (holders@.to_set().contains(p)
                                && (self.procs@[j].1.claim != claim || claim == 0))),
            decreases self.procs@.len() - pi,
        {
            let pid = self.procs[pi].0;
            let st = &self.procs[pi].1;
            if !matches!(st.shoot, ShootState::Done) && st.identity.deployment == d {
                let connected = matches!(st.lifecycle, ProcLifecycle::Connected);
                let stale_holder = set_u32_contains(&holders, pid) && (st.claim != claim || claim == 0);
                if connected || stale_holder {
                    set_u32_insert(&mut victims, pid);
                }
            }
            pi += 1;
        }
        proof {
            lemma_kv_dom_finite(self.procs@);
            lemma_kv_dom_finite(self.tensors@);
            assert(victims@.to_set() =~= self.spec_view().claim_victims(d)) by {
                assert forall|p: ProcId| victims@.to_set().contains(p) <==>
                    self.spec_view().claim_victims(d).contains(p)
                by {
                    if self.spec_view().procs.contains_key(p) {
                        let j = choose|j: int| 0 <= j < self.procs@.len() && self.procs@[j].0 == p;
                        assert(self.spec_view().is_holder(d, p) <==> (
                            self.procs@[j].1.identity.deployment == d && holders@.to_set().contains(p)
                        )) by {
                            if self.spec_view().is_holder(d, p) {
                                let id = choose|id: (TensorKey, LocationId)|
                                    #[trigger] self.spec_view().tensors.contains_key(id)
                                    && (self.spec_view().tensors[id].writer == Some(p)
                                        || self.spec_view().tensors[id].standby.contains(p));
                                let ti0 = choose|ti0: int| 0 <= ti0 < self.tensors@.len() && self.tensors@[ti0].0 == id;
                                assert(holders@.to_set().contains(p));
                            }
                            if self.procs@[j].1.identity.deployment == d && holders@.to_set().contains(p) {
                                let ti0 = choose|ti0: int| 0 <= ti0 < self.tensors@.len()
                                    && (self.tensors@[ti0].1.writer == Some(p)
                                        || self.tensors@[ti0].1.standby@.to_set().contains(p));
                                let id = self.tensors@[ti0].0;
                                assert(self.spec_view().tensors.contains_key(id));
                            }
                        };
                    }
                };
            };
        }
        victims
    }

    fn mark_shooting(&mut self, victims: &Vec<ProcId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                procs: Map::new(
                    old(self).spec_view().procs.dom(),
                    |q: ProcId| if victims@.to_set().contains(q) && old(self).spec_view().procs[q].shoot == ShootState::None {
                        SpecProc { shoot: ShootState::Killing, ..old(self).spec_view().procs[q] }
                    } else {
                        old(self).spec_view().procs[q]
                    },
                ),
                ..old(self).spec_view()
            }),
    {
        let mut i: usize = 0;
        while i < self.procs.len()
            invariant
                0 <= i <= self.procs@.len(),
                self.wf_struct(),
                self.procs@.len() == old(self).procs@.len(),
                forall|j: int| 0 <= j < self.procs@.len() ==> self.procs@[j].0 == old(self).procs@[j].0,
                forall|j: int| i <= j < self.procs@.len() ==> self.procs@[j] == old(self).procs@[j],
                forall|j: int| 0 <= j < i ==>
                    self.procs@[j].1.spec_view() == (
                        if victims@.to_set().contains(self.procs@[j].0) && old(self).procs@[j].1.shoot == ShootState::None {
                            SpecProc { shoot: ShootState::Killing, ..old(self).procs@[j].1.spec_view() }
                        } else {
                            old(self).procs@[j].1.spec_view()
                        }),
                self.heads@ == old(self).heads@,
                self.deployments@ == old(self).deployments@,
                self.tensors@ == old(self).tensors@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
            decreases self.procs@.len() - i,
        {
            let pid = self.procs[i].0;
            if set_u32_contains(victims, pid) && matches!(self.procs[i].1.shoot, ShootState::None) {
                self.procs[i].1.shoot = ShootState::Killing;
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(old(self).procs@);
            lemma_kv_dom_finite(self.procs@);
            assert(self.spec_view().procs =~= Map::new(
                old(self).spec_view().procs.dom(),
                |q: ProcId| if victims@.to_set().contains(q) && old(self).spec_view().procs[q].shoot == ShootState::None {
                    SpecProc { shoot: ShootState::Killing, ..old(self).spec_view().procs[q] }
                } else {
                    old(self).spec_view().procs[q]
                },
            ));
        }
    }

    // -----------------------------------------------------------------------
    // Executable invariant check (`check`), proved to always return `Ok(())` when `self.inv()`!
    // -----------------------------------------------------------------------

    /// Checks core safety invariants matching `DeviceStorage.tla`:
    /// - D1: Every tensor references a live storage, and every live storage has at least one tensor.
    /// - D2: Every deployment's GPU usage is within its stated limit.
    /// - D3: Every exclusive tensor has at most one live writer, and never grants read-only access
    ///   while exclusive; no cross-deployment retainers share a single tensor.
    /// - D4: Published epochs are a subset of claimed epochs.
    pub fn check(&self) -> (res: Result<(), &'static str>)
        requires
            self.inv(),
        ensures
            res.is_ok(),
    {
        let mut referenced: Vec<StorageId> = Vec::new();
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.inv(),
                seq_unique(referenced@),
                forall|s: StorageId| referenced@.to_set().contains(s) <==>
                    exists|j: int| 0 <= j < ti && self.tensors@[j].1.storage == s,
            decreases self.tensors@.len() - ti,
        {
            let t = &self.tensors[ti].1;
            proof {
                lemma_kv_dom_finite(self.tensors@);
                let id = self.tensors@[ti as int].0;
                assert(self.spec_view().tensors.contains_key(id));
                assert(self.spec_view().tensors[id] == t.spec_view());
            }
            if t.retainers.is_empty() {
                proof { assert(t.retainers@.to_set() =~= Set::empty()); }
                return Err("D1: tensor has zero retainers");
            }
            if self.find_storage(t.storage).is_none() {
                return Err("D1: tensor references missing storage");
            }
            set_u64_insert(&mut referenced, t.storage);
            let mut ri: usize = 0;
            while ri < t.retainers.len()
                invariant
                    0 <= ti < self.tensors@.len(),
                    0 <= ri <= t.retainers@.len(),
                    self.inv(),
                    t == &self.tensors@[ti as int].1,
                decreases t.retainers@.len() - ri,
            {
                if t.retainers[ri].0 != t.publisher.0 {
                    proof {
                        lemma_kv_dom_finite(self.tensors@);
                        let r = t.retainers@[ri as int];
                        assert(t.retainers@.to_set().contains(r));
                    }
                    return Err("D3: foreign deployment retains tensor");
                }
                ri += 1;
            }
            if matches!(t.access, TensorAccess::Shared) && (t.writer.is_some() || !t.standby.is_empty()) {
                proof {
                    lemma_kv_dom_finite(self.tensors@);
                    if t.standby@.len() > 0 {
                        assert(t.standby@.to_set().contains(t.standby@[0]));
                    }
                }
                return Err("D3: shared tensor has writer or standby");
            }
            if let Some(w) = t.writer {
                if set_u32_contains(&t.standby, w) {
                    return Err("D3: writer is also listed in standby");
                }
            }
            ti += 1;
        }
        if referenced.len() != self.storages.len() {
            proof {
                lemma_kv_dom_finite(self.tensors@);
                lemma_kv_dom_finite(self.storages@);
                assert(referenced@.to_set() =~= self.spec_view().storages.dom()) by {
                    assert forall|s: StorageId| referenced@.to_set().contains(s) <==>
                        self.spec_view().storages.dom().contains(s)
                    by {
                        if referenced@.to_set().contains(s) {
                            let j = choose|j: int| 0 <= j < self.tensors@.len() && self.tensors@[j].1.storage == s;
                            assert(self.spec_view().tensors.contains_key(self.tensors@[j].0));
                        }
                        if self.spec_view().storages.dom().contains(s) {
                            let id = choose|id: (TensorKey, LocationId)|
                                #[trigger] self.spec_view().tensors.contains_key(id) && self.spec_view().tensors[id].storage == s;
                            let j = choose|j: int| 0 <= j < self.tensors@.len() && self.tensors@[j].0 == id;
                            assert(self.tensors@[j].1.storage == s);
                        }
                    };
                };
                // Both `referenced` and `self.storages` keys have no duplicates and identical to_set!
                let sto_keys = self.storages@.map_values(|p: (StorageId, StorageRecord)| p.0);
                assert(sto_keys.no_duplicates()) by {
                    assert forall|a: int, b: int| 0 <= a < sto_keys.len() && 0 <= b < sto_keys.len() && a != b
                    implies sto_keys[a] != sto_keys[b] by {};
                };
                assert(referenced@.no_duplicates());
                referenced@.unique_seq_to_set();
                sto_keys.unique_seq_to_set();
                assert(referenced@.len() == sto_keys.len());
            }
            return Err("D1: orphaned storage without retaining tensor");
        }
        let mut di: usize = 0;
        while di < self.deployments.len()
            invariant
                0 <= di <= self.deployments@.len(),
                self.inv(),
            decreases self.deployments@.len() - di,
        {
            let d = self.deployments[di].0;
            let dep = &self.deployments[di].1;
            proof { lemma_kv_dom_finite(self.deployments@); }
            let mut pi: usize = 0;
            while pi < dep.published.len()
                invariant
                    0 <= di < self.deployments@.len(),
                    0 <= pi <= dep.published@.len(),
                    self.inv(),
                    self.deployments@[di as int].0 == d,
                    dep == &self.deployments@[di as int].1,
                decreases dep.published@.len() - pi,
            {
                if !set_u64_contains(&dep.epochs, dep.published[pi]) {
                    proof {
                        lemma_kv_dom_finite(self.deployments@);
                        assert(dep.published@.to_set().contains(dep.published@[pi as int]));
                    }
                    return Err("D4: published epoch not in claimed epochs");
                }
                pi += 1;
            }
            let mut gi: usize = 0;
            while gi < self.gpu_locations.len()
                invariant
                    0 <= gi <= self.gpu_locations@.len(),
                    self.inv(),
                decreases self.gpu_locations@.len() - gi,
            {
                let g = self.gpu_locations[gi];
                if let Some(lim) = self.limit(d, g) {
                    if self.usage(d, g) > lim {
                        proof {
                            assert(self.spec_view().gpu_locations.contains(g)) by {
                                assert(self.gpu_locations@[gi as int] == g);
                            };
                            assert(self.spec_view().fits(d, g));
                            let e = choose|e: EpochId|
                                self.spec_view().limits.contains_key((d, g, e))
                                && self.spec_view().limits[(d, g, e)] == lim as nat;
                            assert(self.spec_view().usage(d, g) <= lim as nat);
                        }
                        return Err("D2: GPU usage exceeds deployment quota limit");
                    }
                }
                gi += 1;
            }
            di += 1;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Transition implementations (each proves refinement to its TLA+ `spec_*` action)
    // -----------------------------------------------------------------------

    fn do_head_connect(&mut self, head: HeadId, deployment: DeploymentId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_head_connect(old(self).spec_view(), final(self).spec_view(), head, deployment)
                || final(self).spec_view() == old(self).spec_view(),
    {
        match self.find_head(head) {
            Some(idx) => {
                let (existing_d, connected) = self.heads[idx].1;
                if existing_d != deployment || connected {
                    return;
                }
                self.heads.set(idx, (head, (deployment, true)));
                proof { lemma_kv_update_at(old(self).heads@, idx as int, (deployment, true)); }
            }
            None => {
                self.heads.push((head, (deployment, true)));
                proof { lemma_kv_push_fresh(old(self).heads@, head, (deployment, true)); }
            }
        }
        let _ = self.ensure_deployment(deployment);
        proof {
            assert(spec_head_connect(old(self).spec_view(), self.spec_view(), head, deployment));
            lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_head_disconnect(&mut self, head: HeadId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_head_disconnect(old(self).spec_view(), final(self).spec_view(), head)
                || final(self).spec_view() == old(self).spec_view(),
    {
        let h_idx = match self.find_head(head) {
            Some(idx) => idx,
            None => return,
        };
        let dep_id = self.heads[h_idx].1.0;
        self.heads.set(h_idx, (head, (dep_id, false)));
        proof { lemma_kv_update_at(old(self).heads@, h_idx as int, (dep_id, false)); }
        if let Some(d_idx) = self.find_dep(dep_id) {
            if self.deployments[d_idx].1.head == Some(head) {
                self.deployments[d_idx].1.head = None;
                proof {
                    lemma_kv_field_update(old(self).deployments@, self.deployments@, d_idx as int);
                    assert(self.spec_view().deployments =~= old(self).spec_view().deployments.insert(
                        dep_id,
                        SpecDep { head: None, ..old(self).spec_view().deployments[dep_id] },
                    ));
                }
            }
        }
        proof {
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(post_s.tasks =~= Map::new(
                pre_s.tasks.dom(),
                |t: u64| if pre_s.tasks[t].owner_head == Some(head)
                    && (pre_s.tasks[t].st == SpecTaskState::Run || pre_s.tasks[t].st == SpecTaskState::Lost)
                {
                    SpecTask { cancel: true, ..pre_s.tasks[t] }
                } else {
                    pre_s.tasks[t]
                }));
            assert(spec_head_disconnect(pre_s, post_s, head));
            lemma_step_misc_preserves(pre_s, post_s);
        }
    }

    fn build_claim_dep(
        dep: &DeploymentState,
        head: HeadId,
        claimant: ClaimantId,
        scopes: Vec<ScopeId>,
        epoch: EpochId,
        retire: &Vec<EpochId>,
        held: bool,
    ) -> (res: (Vec<EpochId>, DeploymentState))
        requires
            dep.wf(),
            seq_unique(scopes@),
            seq_unique(retire@),
            !retire@.to_set().contains(epoch),
            held || dep.claim < u64::MAX,
        ensures
            seq_unique(res.0@),
            res.1.wf(),
            ({
                let dep0 = dep.spec_view();
                let g_trial = dep0.epochs.difference(dep0.published);
                let g_retired = if held { retire@.to_set() } else { retire@.to_set().union(g_trial.remove(epoch)) };
                let g_epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(g_retired);
                let g_pub1 = (if held { dep0.published } else { Set::empty() }).intersect(g_epochs1);
                let g_disc1 = if held { dep0.discarded.union(g_trial.intersect(g_retired)) } else { Set::empty() };
                let g_claim1: nat = if held { dep0.claim } else { dep0.claim + 1 };
                let named0 = if held { dep0.named } else { Map::empty() };
                let ep_named0 = if named0.contains_key(epoch) { named0[epoch] } else { Map::empty() };
                let g_named1 = Map::new(
                    g_epochs1.filter(|e: EpochId| e == epoch || named0.contains_key(e)),
                    |e: EpochId| if e == epoch { ep_named0.insert(claimant, scopes@.to_set()) } else { named0[e] },
                );
                &&& res.0@.to_set() =~= g_retired
                &&& res.1.spec_view() == (SpecDep {
                    claim: g_claim1,
                    head: Some(head),
                    epochs: g_epochs1,
                    published: g_pub1,
                    discarded: g_disc1,
                    named: g_named1,
                })
            }),
    {
        let mut trial: Vec<EpochId> = Vec::new();
        let mut i: usize = 0;
        while i < dep.epochs.len()
            invariant
                0 <= i <= dep.epochs@.len(),
                dep.wf(),
                seq_unique(trial@),
                forall|e: EpochId| trial@.to_set().contains(e) <==>
                    exists|j: int| 0 <= j < i && dep.epochs@[j] == e && !dep.published@.to_set().contains(e),
            decreases dep.epochs@.len() - i,
        {
            let e = dep.epochs[i];
            if !set_u64_contains(&dep.published, e) {
                set_u64_insert(&mut trial, e);
            }
            i += 1;
        }
        let mut retired = clone_vec_u64(retire);
        if !held {
            let mut ti: usize = 0;
            while ti < trial.len()
                invariant
                    0 <= ti <= trial@.len(),
                    seq_unique(retired@),
                    forall|e: EpochId| retired@.to_set().contains(e) <==> (
                        retire@.to_set().contains(e)
                        || exists|j: int| 0 <= j < ti && trial@[j] == e && e != epoch
                    ),
                decreases trial@.len() - ti,
            {
                let t = trial[ti];
                let ghost pre_ret = retired@.to_set();
                if t != epoch {
                    set_u64_insert(&mut retired, t);
                }
                proof {
                    assert forall|e: EpochId| retired@.to_set().contains(e) <==> (
                        retire@.to_set().contains(e)
                        || exists|j: int| 0 <= j < ti + 1 && trial@[j] == e && e != epoch
                    ) by {
                        if retired@.to_set().contains(e) {
                            if !pre_ret.contains(e) {
                                assert(e == t && t != epoch);
                                assert(trial@[ti as int] == e && e != epoch);
                            }
                        }
                        if exists|j: int| 0 <= j < ti + 1 && trial@[j] == e && e != epoch {
                            let j = choose|j: int| 0 <= j < ti + 1 && trial@[j] == e && e != epoch;
                            if j == ti as int {
                                assert(e == t && t != epoch);
                            }
                        }
                    };
                }
                ti += 1;
            }
        }
        let mut epochs1: Vec<EpochId> = Vec::new();
        if held {
            let mut ei: usize = 0;
            while ei < dep.epochs.len()
                invariant
                    0 <= ei <= dep.epochs@.len(),
                    seq_unique(epochs1@),
                    forall|e: EpochId| epochs1@.to_set().contains(e) <==>
                        exists|j: int| 0 <= j < ei && dep.epochs@[j] == e && !retired@.to_set().contains(e),
                decreases dep.epochs@.len() - ei,
            {
                let e = dep.epochs[ei];
                if !set_u64_contains(&retired, e) {
                    set_u64_insert(&mut epochs1, e);
                }
                ei += 1;
            }
        }
        set_u64_insert(&mut epochs1, epoch);

        let mut pub1: Vec<EpochId> = Vec::new();
        let mut disc1: Vec<EpochId> = Vec::new();
        let mut named1: Vec<(EpochId, Vec<(ClaimantId, Vec<ScopeId>)>)> = Vec::new();
        let claim_now: u64;
        if held {
            claim_now = dep.claim;
            let mut pi: usize = 0;
            while pi < dep.published.len()
                invariant
                    0 <= pi <= dep.published@.len(),
                    seq_unique(pub1@),
                    forall|e: EpochId| pub1@.to_set().contains(e) <==>
                        exists|j: int| 0 <= j < pi && dep.published@[j] == e && epochs1@.to_set().contains(e),
                decreases dep.published@.len() - pi,
            {
                let e = dep.published[pi];
                if set_u64_contains(&epochs1, e) {
                    set_u64_insert(&mut pub1, e);
                }
                pi += 1;
            }
            disc1 = clone_vec_u64(&dep.discarded);
            let mut ti: usize = 0;
            while ti < trial.len()
                invariant
                    0 <= ti <= trial@.len(),
                    seq_unique(disc1@),
                    forall|e: EpochId| disc1@.to_set().contains(e) <==> (
                        dep.discarded@.to_set().contains(e)
                        || exists|j: int| 0 <= j < ti && trial@[j] == e && retired@.to_set().contains(e)
                    ),
                decreases trial@.len() - ti,
            {
                let t = trial[ti];
                if set_u64_contains(&retired, t) {
                    set_u64_insert(&mut disc1, t);
                }
                ti += 1;
            }
            let mut ni: usize = 0;
            while ni < dep.named.len()
                invariant
                    0 <= ni <= dep.named@.len(),
                    dep.wf(),
                    kv_unique(named1@),
                    forall|k: int| 0 <= k < named1@.len() ==> {
                        &&& kv_unique(named1@[k].1@)
                        &&& forall|m: int| 0 <= m < named1@[k].1@.len() ==> seq_unique(named1@[k].1@[m].1@)
                    },
                    forall|e: EpochId| kv_dom(named1@).contains(e) <==> (
                        exists|j: int| 0 <= j < ni && dep.named@[j].0 == e && epochs1@.to_set().contains(e)
                    ),
                    forall|e: EpochId| kv_dom(named1@).contains(e) ==>
                        kv_dom(kv_map(named1@)[e]@) =~= kv_dom(kv_map(dep.named@)[e]@)
                        && forall|cl: ClaimantId| kv_dom(kv_map(dep.named@)[e]@).contains(cl) ==>
                            kv_map(kv_map(named1@)[e]@)[cl]@ =~= kv_map(kv_map(dep.named@)[e]@)[cl]@,
                decreases dep.named@.len() - ni,
            {
                let ep = dep.named[ni].0;
                if set_u64_contains(&epochs1, ep) {
                    let by_cl_copy = Self::clone_by_claimant(&dep.named[ni].1);
                    proof {
                        lemma_kv_dom_finite(named1@);
                        lemma_kv_dom_finite(dep.named@);
                        assert(!kv_dom(named1@).contains(ep));
                    }
                    let ghost pre_n = named1@;
                    named1.push((ep, by_cl_copy));
                    proof { lemma_kv_push_fresh(pre_n, ep, by_cl_copy); }
                }
                ni += 1;
            }
        } else {
            claim_now = dep.claim + 1;
        }
        Self::set_named_scopes(&mut named1, epoch, claimant, scopes);
        let new_dep = DeploymentState {
            claim: claim_now,
            head: Some(head),
            epochs: epochs1,
            published: pub1,
            discarded: disc1,
            named: named1,
        };
        proof {
            let dep0 = dep.spec_view();
            let g_trial = dep0.epochs.difference(dep0.published);
            assert(trial@.to_set() =~= g_trial);
            let g_retired = if held { retire@.to_set() } else { retire@.to_set().union(g_trial.remove(epoch)) };
            assert(retired@.to_set() =~= g_retired);
            let g_epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(g_retired);
            assert(new_dep.epochs@.to_set() =~= g_epochs1);
            let g_pub1 = (if held { dep0.published } else { Set::empty() }).intersect(g_epochs1);
            assert(new_dep.published@.to_set() =~= g_pub1);
            let g_disc1 = if held { dep0.discarded.union(g_trial.intersect(g_retired)) } else { Set::empty() };
            assert(new_dep.discarded@.to_set() =~= g_disc1);
            let named0 = if held { dep0.named } else { Map::empty() };
            let ep_named0 = if named0.contains_key(epoch) { named0[epoch] } else { Map::empty() };
            let g_named1 = Map::new(
                g_epochs1.filter(|e: EpochId| e == epoch || named0.contains_key(e)),
                |e: EpochId| if e == epoch { ep_named0.insert(claimant, scopes@.to_set()) } else { named0[e] },
            );
            assert(new_dep.spec_view().named =~= g_named1) by {
                lemma_kv_dom_finite(dep.named@);
                lemma_kv_dom_finite(new_dep.named@);
                let actual = new_dep.spec_view().named;
                assert(actual.dom() =~= g_named1.dom());
                assert forall|e: EpochId| actual.contains_key(e) implies actual[e] =~= g_named1[e] by {};
            };
        }
        (retired, new_dep)
    }

    #[verifier::rlimit(25)]
    fn do_claim(
        &mut self,
        head: HeadId,
        claimant: ClaimantId,
        scopes_set: &BTreeSet<ScopeId>,
        epoch: EpochId,
        retire_set: &BTreeSet<EpochId>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let scopes = btreeset_u32_to_vec(scopes_set);
        let retire = btreeset_u64_to_vec(retire_set);
        let ghost g_scopes = scopes@.to_set();
        let ghost g_retire = retire@.to_set();

        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        if set_u64_contains(&retire, epoch) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnheldEpoch });
            return;
        }

        let cur_head = match self.find_dep(d) {
            Some(idx) => self.deployments[idx].1.head,
            None => None,
        };
        let claimable = match cur_head {
            None => true,
            Some(cur) if cur == head => true,
            Some(cur) => match self.find_head(cur) {
                Some(c_idx) => !self.heads[c_idx].1.1,
                None => true,
            },
        };
        if !claimable {
            self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
            return;
        }
        let held = cur_head == Some(head);
        if !held {
            let cur_claim = match self.find_dep(d) {
                Some(idx) => self.deployments[idx].1.claim,
                None => 0,
            };
            if cur_claim == u64::MAX {
                self.outputs.push_back(Output::Refused { reason: Refusal::StaleClaim });
                return;
            }
            let victims = self.claim_victims(d);
            if !victims.is_empty() {
                proof {
                    assert(victims@.to_set().contains(victims@[0]));
                }
                let _ = self.ensure_deployment(d);
                self.mark_shooting(&victims);
                self.outputs.push_back(Output::ShootDown { victims });
                proof {
                    assert(old(self).spec_view().claimable(head)) by {
                        lemma_kv_dom_finite(old(self).heads@);
                        lemma_kv_dom_finite(old(self).deployments@);
                    };
                    assert(spec_claim_wait(old(self).spec_view(), self.spec_view(), head));
                    lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
                }
                return;
            }
        }

        let d_idx = self.ensure_deployment(d);
        let ghost after_ensure = self.spec_view();
        proof {
            lemma_kv_dom_finite(self.deployments@);
            assert(self.spec_view().deployments[d] == self.deployments@[d_idx as int].1.spec_view());
            if !held {
                if old(self).spec_view().deployments.contains_key(d) {
                    assert(self.deployments@[d_idx as int].1.claim < u64::MAX);
                } else {
                    assert(self.deployments@[d_idx as int].1.claim == 0);
                }
            }
        }
        let (retired, new_dep) = Self::build_claim_dep(
            &self.deployments[d_idx].1,
            head,
            claimant,
            scopes,
            epoch,
            &retire,
            held,
        );
        let claim_now = new_dep.claim;
        let named_now = new_dep.named_scopes(epoch);
        let ghost dep1_view = new_dep.spec_view();
        let ghost pre_deps = self.deployments@;
        self.deployments[d_idx].1 = new_dep;
        proof {
            lemma_kv_field_update(pre_deps, self.deployments@, d_idx as int);
            lemma_kv_dom_finite(pre_deps);
            lemma_kv_dom_finite(self.deployments@);
            assert(self.spec_view().deployments =~= after_ensure.deployments.insert(d, dep1_view)) by {
                assert(self.spec_view().deployments.dom() =~= after_ensure.deployments.insert(d, dep1_view).dom());
                assert forall|dd: DeploymentId| self.spec_view().deployments.contains_key(dd) implies
                    self.spec_view().deployments[dd] == after_ensure.deployments.insert(d, dep1_view)[dd]
                by {
                    if dd == d {
                        assert(kv_map(self.deployments@)[d] == self.deployments@[d_idx as int].1);
                    } else {
                        assert(kv_map(self.deployments@)[dd] == kv_map(pre_deps)[dd]);
                    }
                };
            };
            assert(self.spec_view().deployments =~= old(self).spec_view().deployments.insert(d, dep1_view));
        }

        self.drop_retainers_claim(d, &retired, epoch, &named_now);
        self.prune_limits_claim(d, &retired);
        self.prune_lost_claim(d, held, &retired);
        self.prune_weights_only_claim(d, held, &retired);

        self.outputs.push_back(Output::Claimed {
            deployment: d,
            claim: claim_now,
        });

        proof {
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(pre_s.claimable(head)) by {
                lemma_kv_dom_finite(old(self).heads@);
                lemma_kv_dom_finite(old(self).deployments@);
            };
            let dep0 = pre_s.dep_of(d);
            let g_trial = dep0.epochs.difference(dep0.published);
            let g_retired = if held { g_retire } else { g_retire.union(g_trial.remove(epoch)) };
            let g_epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(g_retired);
            let g_pub1 = (if held { dep0.published } else { Set::empty() }).intersect(g_epochs1);
            let g_disc1 = if held { dep0.discarded.union(g_trial.intersect(g_retired)) } else { Set::empty() };
            let g_claim1: nat = if held { dep0.claim } else { dep0.claim + 1 };
            let named0 = if held { dep0.named } else { Map::empty() };
            let g_named1 = spec_claim_named(g_epochs1, named0, epoch, claimant, g_scopes);
            let expected_dep = SpecDep {
                claim: g_claim1,
                head: Some(head),
                epochs: g_epochs1,
                published: g_pub1,
                discarded: g_disc1,
                named: g_named1,
            };
            assert(dep1_view.named =~= g_named1) by {
                assert(dep1_view.named.dom() =~= g_named1.dom());
                assert forall|e: EpochId| g_named1.contains_key(e) implies dep1_view.named[e] =~= g_named1[e] by {};
            };
            assert(dep1_view == expected_dep);
            assert(post_s.deployments =~= pre_s.deployments.insert(d, expected_dep));
            assert(spec_claim(pre_s, post_s, head, claimant, g_scopes, epoch, g_retire));
            lemma_step_claim_preserves(pre_s, post_s, head, claimant, g_scopes, epoch, g_retire);
        }
    }

    fn clone_by_claimant(src: &Vec<(ClaimantId, Vec<ScopeId>)>) -> (res: Vec<(ClaimantId, Vec<ScopeId>)>)
        requires
            kv_unique(src@),
            forall|i: int| 0 <= i < src@.len() ==> seq_unique(src@[i].1@),
        ensures
            res@.len() == src@.len(),
            kv_unique(res@),
            forall|i: int| 0 <= i < res@.len() ==> res@[i].0 == src@[i].0 && res@[i].1@ =~= src@[i].1@,
            forall|i: int| 0 <= i < res@.len() ==> seq_unique(res@[i].1@),
            kv_dom(res@) =~= kv_dom(src@),
            forall|cl: ClaimantId| kv_dom(src@).contains(cl) ==>
                kv_map(res@)[cl]@ =~= kv_map(src@)[cl]@,
    {
        let mut out: Vec<(ClaimantId, Vec<ScopeId>)> = Vec::new();
        let mut i: usize = 0;
        while i < src.len()
            invariant
                0 <= i <= src@.len(),
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> out@[j].0 == src@[j].0 && out@[j].1@ =~= src@[j].1@,
            decreases src@.len() - i,
        {
            let cl = src[i].0;
            let scs = clone_vec_u32(&src[i].1);
            out.push((cl, scs));
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(src@);
            lemma_kv_dom_finite(out@);
            assert(out@.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0) =~= src@.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0));
        }
        out
    }

    fn set_named_scopes(
        named: &mut Vec<(EpochId, Vec<(ClaimantId, Vec<ScopeId>)>)>,
        epoch: EpochId,
        claimant: ClaimantId,
        scopes: Vec<ScopeId>,
    )
        requires
            kv_unique(old(named)@),
            forall|i: int| 0 <= i < old(named)@.len() ==> {
                &&& kv_unique((#[trigger] old(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < old(named)@[i].1@.len() ==> seq_unique((#[trigger] old(named)@[i].1@[j]).1@)
            },
            seq_unique(scopes@),
        ensures
            kv_unique(final(named)@),
            forall|i: int| 0 <= i < final(named)@.len() ==> {
                &&& kv_unique((#[trigger] final(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < final(named)@[i].1@.len() ==> seq_unique((#[trigger] final(named)@[i].1@[j]).1@)
            },
            kv_dom(final(named)@) =~= kv_dom(old(named)@).insert(epoch),
            forall|e: EpochId| kv_dom(final(named)@).contains(e) && e != epoch ==>
                kv_map(final(named)@)[e] == kv_map(old(named)@)[e],
            kv_dom(kv_map(final(named)@)[epoch]@) =~= (
                if kv_dom(old(named)@).contains(epoch) {
                    kv_dom(kv_map(old(named)@)[epoch]@)
                } else {
                    Set::empty()
                }
            ).insert(claimant),
            kv_map(kv_map(final(named)@)[epoch]@)[claimant]@ =~= scopes@,
            forall|cl: ClaimantId| kv_dom(kv_map(final(named)@)[epoch]@).contains(cl) && cl != claimant ==>
                kv_dom(old(named)@).contains(epoch)
                && kv_dom(kv_map(old(named)@)[epoch]@).contains(cl)
                && kv_map(kv_map(final(named)@)[epoch]@)[cl]@ =~= kv_map(kv_map(old(named)@)[epoch]@)[cl]@,
    {
        let mut i: usize = 0;
        while i < named.len()
            invariant
                0 <= i <= named@.len(),
                named@ == old(named)@,
                seq_unique(scopes@),
                kv_unique(named@),
                forall|a: int| 0 <= a < named@.len() ==> {
                    &&& kv_unique((#[trigger] named@[a]).1@)
                    &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                },
                forall|j: int| 0 <= j < i ==> named@[j].0 != epoch,
            decreases named@.len() - i,
        {
            if named[i].0 == epoch {
                let ghost pre_by = named@[i as int].1@;
                let ghost scopes_v = scopes@;
                let mut found_j: Option<usize> = None;
                let mut j: usize = 0;
                while j < named[i].1.len() && found_j.is_none()
                    invariant
                        0 <= i < named@.len(),
                        0 <= j <= named@[i as int].1@.len(),
                        named@ == old(named)@,
                        named@[i as int].1@ == pre_by,
                        seq_unique(scopes@),
                        scopes_v == scopes@,
                        kv_unique(pre_by),
                        forall|b: int| 0 <= b < pre_by.len() ==> seq_unique((#[trigger] pre_by[b]).1@),
                        match found_j {
                            Some(jj) => 0 <= jj < pre_by.len() && pre_by[jj as int].0 == claimant,
                            None => forall|k: int| 0 <= k < j ==> pre_by[k].0 != claimant,
                        },
                    decreases named@[i as int].1@.len() - j,
                {
                    if named[i].1[j].0 == claimant {
                        found_j = Some(j);
                    }
                    j += 1;
                }
                match found_j {
                    Some(jj) => {
                        named[i].1[jj].1 = scopes;
                        proof {
                            lemma_kv_field_update(pre_by, named@[i as int].1@, jj as int);
                            lemma_kv_field_update(old(named)@, named@, i as int);
                            assert forall|a: int| 0 <= a < named@.len() implies {
                                &&& kv_unique((#[trigger] named@[a]).1@)
                                &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                            } by {
                                if a == i as int {
                                    assert forall|b: int| 0 <= b < named@[a].1@.len() implies seq_unique((#[trigger] named@[a].1@[b]).1@) by {
                                        if b != jj as int {
                                            assert(named@[a].1@[b] == pre_by[b]);
                                        } else {
                                            assert(named@[a].1@[b].1@ == scopes_v);
                                        }
                                    };
                                }
                            };
                        }
                    }
                    None => {
                        proof {
                            lemma_kv_dom_finite(pre_by);
                            assert(!kv_dom(pre_by).contains(claimant)) by {
                                if kv_dom(pre_by).contains(claimant) {
                                    let k = choose|k: int| 0 <= k < pre_by.len() && pre_by[k].0 == claimant;
                                    assert(pre_by[k].0 != claimant);
                                }
                            };
                        }
                        named[i].1.push((claimant, scopes));
                        proof {
                            lemma_kv_push_fresh(pre_by, claimant, scopes);
                            lemma_kv_field_update(old(named)@, named@, i as int);
                            assert forall|a: int| 0 <= a < named@.len() implies {
                                &&& kv_unique((#[trigger] named@[a]).1@)
                                &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                            } by {
                                if a == i as int {
                                    assert forall|b: int| 0 <= b < named@[a].1@.len() implies seq_unique((#[trigger] named@[a].1@[b]).1@) by {
                                        if b < pre_by.len() {
                                            assert(named@[a].1@[b] == pre_by[b]);
                                        } else {
                                            assert(b == pre_by.len());
                                            assert(named@[a].1@[b].1@ == scopes_v);
                                        }
                                    };
                                }
                            };
                        }
                    }
                }
                return;
            }
            i += 1;
        }
        let mut by_cl: Vec<(ClaimantId, Vec<ScopeId>)> = Vec::new();
        by_cl.push((claimant, scopes));
        proof {
            lemma_kv_dom_finite(old(named)@);
            lemma_kv_push_fresh(Seq::empty(), claimant, scopes);
        }
        named.push((epoch, by_cl));
        proof {
            lemma_kv_push_fresh(old(named)@, epoch, by_cl);
            lemma_kv_dom_finite(final(named)@);
        }
    }

    fn drop_retainers_claim(
        &mut self,
        d: DeploymentId,
        retired: &Vec<EpochId>,
        epoch: EpochId,
        named_now: &Vec<ScopeId>,
    )
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            spec_dropped(
                old(self).spec_view().tensors,
                final(self).spec_view().tensors,
                gone_claim(d, retired@.to_set(), epoch, named_now@.to_set()),
            ),
            spec_settled(old(self).spec_view().storages, final(self).spec_view().tensors, final(self).spec_view().storages),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: final(self).spec_view().tensors,
                storages: final(self).spec_view().storages,
                ..old(self).spec_view()
            }),
    {
        let ghost gone = gone_claim(d, retired@.to_set(), epoch, named_now@.to_set());
        let mut next_tensors: Vec<((TensorKey, LocationId), TensorRecord)> = Vec::new();
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                gone == gone_claim(d, retired@.to_set(), epoch, named_now@.to_set()),
                kv_unique(next_tensors@),
                forall|k: int| 0 <= k < next_tensors@.len() ==> next_tensors@[k].1.wf(),
                forall|id: (TensorKey, LocationId)| kv_dom(next_tensors@).contains(id) <==> (
                    exists|j: int| 0 <= j < ti && self.tensors@[j].0 == id
                        && !self.tensors@[j].1.retainers@.to_set().filter(|r: Retainer|
                            !gone(id, self.tensors@[j].1.spec_view(), r)
                        ).is_empty()
                ),
                forall|id: (TensorKey, LocationId)| kv_dom(next_tensors@).contains(id) ==>
                    kv_map(next_tensors@)[id].spec_view() == (SpecTensor {
                        retainers: self.spec_view().tensors[id].retainers.filter(|r: Retainer|
                            !gone(id, self.spec_view().tensors[id], r)),
                        ..self.spec_view().tensors[id]
                    }),
            decreases self.tensors@.len() - ti,
        {
            let id = self.tensors[ti].0;
            let t = &self.tensors[ti].1;
            let mut kept_ret: Vec<Retainer> = Vec::new();
            let mut ri: usize = 0;
            while ri < t.retainers.len()
                invariant
                    0 <= ri <= t.retainers@.len(),
                    t.wf(),
                    gone == gone_claim(d, retired@.to_set(), epoch, named_now@.to_set()),
                    seq_unique(kept_ret@),
                    forall|r: Retainer| kept_ret@.to_set().contains(r) <==> (
                        exists|m: int| 0 <= m < ri && t.retainers@[m] == r
                            && !gone(id, t.spec_view(), r)
                    ),
                decreases t.retainers@.len() - ri,
            {
                let r = t.retainers[ri];
                let in_ret = set_u64_contains(retired, r.2);
                let in_nam = set_u32_contains(named_now, r.1);
                let drop_it = r.0 == d && (in_ret || (r.2 == epoch && !in_nam));
                if !drop_it {
                    set_ret_insert(&mut kept_ret, r);
                }
                proof {
                    assert(t.retainers@[ri as int] == r);
                    assert(drop_it <==> gone(id, t.spec_view(), r));
                }
                ri += 1;
            }
            proof {
                lemma_kv_dom_finite(self.tensors@);
                lemma_kv_dom_finite(next_tensors@);
                assert(kept_ret@.to_set() =~= t.retainers@.to_set().filter(|r: Retainer|
                    !gone(id, t.spec_view(), r)));
            }
            if !kept_ret.is_empty() {
                proof {
                    assert(kept_ret@.to_set().contains(kept_ret@[0]));
                }
                let rec = TensorRecord {
                    access: t.access,
                    retainers: kept_ret,
                    publisher: t.publisher,
                    writer: t.writer,
                    standby: clone_vec_u32(&t.standby),
                    storage: t.storage,
                    wrote: clone_vec_u32(&t.wrote),
                };
                let ghost pre_nt = next_tensors@;
                next_tensors.push((id, rec));
                proof {
                    assert(!kv_dom(pre_nt).contains(id));
                    lemma_kv_push_fresh(pre_nt, id, rec);
                }
            } else {
                proof {
                    assert(kept_ret@.to_set() =~= Set::empty());
                }
            }
            ti += 1;
        }
        self.tensors = next_tensors;
        proof {
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(self.tensors@);
        }
        self.settle();
    }

    fn prune_limits_claim(&mut self, d: DeploymentId, retired: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                limits: old(self).spec_view().limits.remove_keys(
                    old(self).spec_view().limits.dom().filter(|k: (DeploymentId, LocationId, EpochId)|
                        k.0 == d && retired@.to_set().contains(k.2))),
                ..old(self).spec_view()
            }),
    {
        let mut kept: Vec<((DeploymentId, LocationId, EpochId), u64)> = Vec::new();
        let mut i: usize = 0;
        while i < self.limits.len()
            invariant
                0 <= i <= self.limits@.len(),
                self.wf_struct(),
                kv_unique(kept@),
                forall|j: int| 0 <= j < kept@.len() ==> kept@[j].1 > 0,
                forall|k: (DeploymentId, LocationId, EpochId)| kv_dom(kept@).contains(k) <==>
                    exists|j: int| 0 <= j < i && self.limits@[j].0 == k
                        && !(k.0 == d && retired@.to_set().contains(k.2)),
                forall|k: (DeploymentId, LocationId, EpochId)| kv_dom(kept@).contains(k) ==>
                    kv_map(kept@)[k] == kv_map(self.limits@)[k],
            decreases self.limits@.len() - i,
        {
            let (k, v) = self.limits[i];
            if !(k.0 == d && set_u64_contains(retired, k.2)) {
                proof {
                    lemma_kv_dom_finite(kept@);
                    lemma_kv_dom_finite(self.limits@);
                    assert(!kv_dom(kept@).contains(k));
                }
                let ghost pre_k = kept@;
                kept.push((k, v));
                proof { lemma_kv_push_fresh(pre_k, k, v); }
            }
            i += 1;
        }
        self.limits = kept;
        proof {
            lemma_kv_dom_finite(old(self).limits@);
            lemma_kv_dom_finite(self.limits@);
            assert(self.spec_view().limits =~= old(self).spec_view().limits.remove_keys(
                old(self).spec_view().limits.dom().filter(|k: (DeploymentId, LocationId, EpochId)|
                    k.0 == d && retired@.to_set().contains(k.2))));
        }
    }

    fn prune_lost_claim(&mut self, d: DeploymentId, held: bool, retired: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                lost: old(self).spec_view().lost.remove_keys(
                    old(self).spec_view().lost.dom().filter(|r: Retainer|
                        r.0 == d && (!held || retired@.to_set().contains(r.2)))),
                ..old(self).spec_view()
            }),
    {
        let mut kept: Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)> = Vec::new();
        let mut i: usize = 0;
        while i < self.lost.len()
            invariant
                0 <= i <= self.lost@.len(),
                self.wf_struct(),
                kv_unique(kept@),
                forall|j: int| 0 <= j < kept@.len() ==> slot_map_wf(kept@[j].1@) && kept@[j].1@.len() > 0,
                forall|r: Retainer| kv_dom(kept@).contains(r) <==>
                    exists|j: int| 0 <= j < i && self.lost@[j].0 == r
                        && !(r.0 == d && (!held || retired@.to_set().contains(r.2))),
                forall|r: Retainer| kv_dom(kept@).contains(r) ==>
                    kv_map(kept@)[r]@ =~= kv_map(self.lost@)[r]@,
            decreases self.lost@.len() - i,
        {
            let r = self.lost[i].0;
            let drop_it = r.0 == d && (!held || set_u64_contains(retired, r.2));
            if !drop_it {
                let copy = clone_slot_map(&self.lost[i].1);
                proof {
                    lemma_kv_dom_finite(kept@);
                    lemma_kv_dom_finite(self.lost@);
                    assert(!kv_dom(kept@).contains(r));
                }
                let ghost pre_k = kept@;
                kept.push((r, copy));
                proof { lemma_kv_push_fresh(pre_k, r, copy); }
            }
            i += 1;
        }
        self.lost = kept;
        proof {
            lemma_kv_dom_finite(old(self).lost@);
            lemma_kv_dom_finite(self.lost@);
            assert(self.spec_view().lost =~= old(self).spec_view().lost.remove_keys(
                old(self).spec_view().lost.dom().filter(|r: Retainer|
                    r.0 == d && (!held || retired@.to_set().contains(r.2)))));
        }
    }

    fn prune_weights_only_claim(&mut self, d: DeploymentId, held: bool, retired: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                weights_only: old(self).spec_view().weights_only.filter(
                    |x: (DeploymentId, EpochId)| x.0 != d || (held && !retired@.to_set().contains(x.1))),
                ..old(self).spec_view()
            }),
    {
        let mut kept: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.weights_only.len()
            invariant
                0 <= i <= self.weights_only@.len(),
                self.wf_struct(),
                seq_unique(kept@),
                forall|x: (DeploymentId, EpochId)| kept@.to_set().contains(x) <==>
                    exists|j: int| 0 <= j < i && self.weights_only@[j] == x
                        && (x.0 != d || (held && !retired@.to_set().contains(x.1))),
            decreases self.weights_only@.len() - i,
        {
            let x = self.weights_only[i];
            if x.0 != d || (held && !set_u64_contains(retired, x.1)) {
                set_de_insert(&mut kept, x);
            }
            i += 1;
        }
        self.weights_only = kept;
        proof {
            assert(self.spec_view().weights_only =~= old(self).spec_view().weights_only.filter(
                |x: (DeploymentId, EpochId)| x.0 != d || (held && !retired@.to_set().contains(x.1))));
        }
    }

    fn unclaim_named_epoch(
        named: &mut Vec<(EpochId, Vec<(ClaimantId, Vec<ScopeId>)>)>,
        epoch: EpochId,
        scopes: &Vec<ScopeId>,
    )
        requires
            kv_unique(old(named)@),
            forall|i: int| 0 <= i < old(named)@.len() ==> {
                &&& kv_unique((#[trigger] old(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < old(named)@[i].1@.len() ==> seq_unique((#[trigger] old(named)@[i].1@[j]).1@)
            },
        ensures
            kv_unique(final(named)@),
            forall|i: int| 0 <= i < final(named)@.len() ==> {
                &&& kv_unique((#[trigger] final(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < final(named)@[i].1@.len() ==> seq_unique((#[trigger] final(named)@[i].1@[j]).1@)
            },
            kv_dom(final(named)@) =~= kv_dom(old(named)@),
            forall|e: EpochId| kv_dom(old(named)@).contains(e) && e != epoch ==>
                kv_map(final(named)@)[e] == kv_map(old(named)@)[e],
            kv_dom(old(named)@).contains(epoch) ==> (
                kv_dom(kv_map(final(named)@)[epoch]@) =~= kv_dom(kv_map(old(named)@)[epoch]@)
                && forall|cl: ClaimantId| kv_dom(kv_map(old(named)@)[epoch]@).contains(cl) ==>
                    kv_map(kv_map(final(named)@)[epoch]@)[cl]@.to_set()
                        =~= kv_map(kv_map(old(named)@)[epoch]@)[cl]@.to_set().difference(scopes@.to_set())
            ),
    {
        let mut ni: usize = 0;
        while ni < named.len()
            invariant
                0 <= ni <= named@.len(),
                named@ == old(named)@,
                kv_unique(named@),
                forall|a: int| 0 <= a < named@.len() ==> {
                    &&& kv_unique((#[trigger] named@[a]).1@)
                    &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                },
                forall|j: int| 0 <= j < ni ==> named@[j].0 != epoch,
            decreases named@.len() - ni,
        {
            if named[ni].0 == epoch {
                let ghost pre_by = named@[ni as int].1@;
                let mut new_by: Vec<(ClaimantId, Vec<ScopeId>)> = Vec::new();
                let mut ci: usize = 0;
                while ci < named[ni].1.len()
                    invariant
                        0 <= ni < named@.len(),
                        0 <= ci <= pre_by.len(),
                        named@ == old(named)@,
                        named@[ni as int].1@ == pre_by,
                        kv_unique(pre_by),
                        forall|b: int| 0 <= b < pre_by.len() ==> seq_unique((#[trigger] pre_by[b]).1@),
                        new_by@.len() == ci,
                        kv_unique(new_by@),
                        forall|j: int| 0 <= j < ci ==> {
                            &&& new_by@[j].0 == pre_by[j].0
                            &&& seq_unique(new_by@[j].1@)
                            &&& new_by@[j].1@.to_set() =~= pre_by[j].1@.to_set().difference(scopes@.to_set())
                        },
                    decreases pre_by.len() - ci,
                {
                    let cl = named[ni].1[ci].0;
                    let mut cur_sc = clone_vec_u32(&named[ni].1[ci].1);
                    let mut si: usize = 0;
                    while si < scopes.len()
                        invariant
                            0 <= ci < pre_by.len(),
                            0 <= si <= scopes@.len(),
                            cl == pre_by[ci as int].0,
                            seq_unique(cur_sc@),
                            forall|sc: ScopeId| cur_sc@.to_set().contains(sc) <==> (
                                pre_by[ci as int].1@.to_set().contains(sc)
                                && forall|m: int| 0 <= m < si ==> scopes@[m] != sc
                            ),
                        decreases scopes@.len() - si,
                    {
                        let rem_sc = scopes[si];
                        set_u32_remove(&mut cur_sc, rem_sc);
                        proof { assert(scopes@[si as int] == rem_sc); }
                        si += 1;
                    }
                    proof {
                        assert(cur_sc@.to_set() =~= pre_by[ci as int].1@.to_set().difference(scopes@.to_set())) by {
                            assert forall|sc: ScopeId| cur_sc@.to_set().contains(sc) <==>
                                pre_by[ci as int].1@.to_set().difference(scopes@.to_set()).contains(sc)
                            by {
                                if scopes@.to_set().contains(sc) {
                                    let m = choose|m: int| 0 <= m < scopes@.len() && scopes@[m] == sc;
                                    assert(scopes@[m] == sc);
                                }
                            };
                        };
                    }
                    proof {
                        assert forall|j: int| 0 <= j < ci implies new_by@[j].0 != cl by {
                            assert(new_by@[j].0 == pre_by[j].0);
                            assert(pre_by[j].0 != pre_by[ci as int].0);
                        };
                        assert(kv_unique(new_by@.push((cl, cur_sc)))) by {
                            let nxt = new_by@.push((cl, cur_sc));
                            assert forall|a: int, b: int| 0 <= a < nxt.len() && 0 <= b < nxt.len() && a != b
                            implies nxt[a].0 != nxt[b].0 by {
                                if a == ci as int {
                                    assert(nxt[b].0 == new_by@[b].0);
                                } else if b == ci as int {
                                    assert(nxt[a].0 == new_by@[a].0);
                                }
                            };
                        };
                    }
                    new_by.push((cl, cur_sc));
                    ci += 1;
                }
                named[ni].1 = new_by;
                proof {
                    lemma_kv_field_update(old(named)@, named@, ni as int);
                    lemma_kv_dom_finite(pre_by);
                    lemma_kv_dom_finite(named@[ni as int].1@);
                    assert(named@[ni as int].1@.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0)
                        =~= pre_by.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0));
                    assert(kv_dom(named@[ni as int].1@) =~= kv_dom(pre_by));
                    assert forall|cl: ClaimantId| kv_dom(pre_by).contains(cl) implies
                        kv_map(named@[ni as int].1@)[cl]@.to_set()
                            =~= kv_map(pre_by)[cl]@.to_set().difference(scopes@.to_set())
                    by {
                        let j = choose|j: int| 0 <= j < pre_by.len() && pre_by[j].0 == cl;
                        assert(named@[ni as int].1@[j].0 == cl);
                    };
                }
                return;
            }
            ni += 1;
        }
        proof {
            lemma_kv_dom_finite(old(named)@);
            assert(!kv_dom(old(named)@).contains(epoch)) by {
                if kv_dom(old(named)@).contains(epoch) {
                    let j = choose|j: int| 0 <= j < old(named)@.len() && old(named)@[j].0 == epoch;
                    assert(old(named)@[j].0 != epoch);
                }
            };
        }
    }

    fn do_unclaim(&mut self, head: HeadId, epoch: EpochId, scopes_set: &BTreeSet<ScopeId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let scopes = btreeset_u32_to_vec(scopes_set);
        let ghost g_scopes = scopes@.to_set();
        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let d_idx = match self.find_dep(d) {
            Some(idx) if self.deployments[idx].1.head == Some(head) => idx,
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        };
        if set_u64_contains(&self.deployments[d_idx].1.epochs, epoch) {
            let ghost pre_deps = self.deployments@;
            Self::unclaim_named_epoch(&mut self.deployments[d_idx].1.named, epoch, &scopes);
            proof {
                lemma_kv_field_update(pre_deps, self.deployments@, d_idx as int);
            }
        }
        // Drop retainers matching `gone_unclaim(d, epoch, g_scopes)`.
        let ghost gone = gone_unclaim(d, epoch, scopes@.to_set());
        let mut next_tensors: Vec<((TensorKey, LocationId), TensorRecord)> = Vec::new();
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                gone == gone_unclaim(d, epoch, scopes@.to_set()),
                kv_unique(next_tensors@),
                forall|k: int| 0 <= k < next_tensors@.len() ==> next_tensors@[k].1.wf(),
                forall|id: (TensorKey, LocationId)| kv_dom(next_tensors@).contains(id) <==> (
                    exists|j: int| 0 <= j < ti && self.tensors@[j].0 == id
                        && !self.tensors@[j].1.retainers@.to_set().filter(|r: Retainer|
                            !gone(id, self.tensors@[j].1.spec_view(), r)).is_empty()
                ),
                forall|id: (TensorKey, LocationId)| kv_dom(next_tensors@).contains(id) ==>
                    kv_map(next_tensors@)[id].spec_view() == (SpecTensor {
                        retainers: self.spec_view().tensors[id].retainers.filter(|r: Retainer|
                            !gone(id, self.spec_view().tensors[id], r)),
                        ..self.spec_view().tensors[id]
                    }),
            decreases self.tensors@.len() - ti,
        {
            let id = self.tensors[ti].0;
            let t = &self.tensors[ti].1;
            let mut kept_ret: Vec<Retainer> = Vec::new();
            let mut ri: usize = 0;
            while ri < t.retainers.len()
                invariant
                    0 <= ri <= t.retainers@.len(),
                    t.wf(),
                    gone == gone_unclaim(d, epoch, scopes@.to_set()),
                    seq_unique(kept_ret@),
                    forall|r: Retainer| kept_ret@.to_set().contains(r) <==> (
                        exists|m: int| 0 <= m < ri && t.retainers@[m] == r
                            && !gone(id, t.spec_view(), r)
                    ),
                decreases t.retainers@.len() - ri,
            {
                let r = t.retainers[ri];
                let in_sc = set_u32_contains(&scopes, r.1);
                let drop_it = r.0 == d && r.2 == epoch && in_sc;
                if !drop_it {
                    set_ret_insert(&mut kept_ret, r);
                }
                proof {
                    assert(t.retainers@[ri as int] == r);
                    assert(drop_it <==> gone(id, t.spec_view(), r));
                }
                ri += 1;
            }
            proof {
                lemma_kv_dom_finite(self.tensors@);
                lemma_kv_dom_finite(next_tensors@);
                assert(kept_ret@.to_set() =~= t.retainers@.to_set().filter(|r: Retainer|
                    !gone(id, t.spec_view(), r)));
            }
            if !kept_ret.is_empty() {
                proof { assert(kept_ret@.to_set().contains(kept_ret@[0])); }
                let rec = TensorRecord {
                    access: t.access,
                    retainers: kept_ret,
                    publisher: t.publisher,
                    writer: t.writer,
                    standby: clone_vec_u32(&t.standby),
                    storage: t.storage,
                    wrote: clone_vec_u32(&t.wrote),
                };
                let ghost pre_nt = next_tensors@;
                next_tensors.push((id, rec));
                proof {
                    assert(!kv_dom(pre_nt).contains(id));
                    lemma_kv_push_fresh(pre_nt, id, rec);
                }
            } else {
                proof { assert(kept_ret@.to_set() =~= Set::empty()); }
            }
            ti += 1;
        }
        self.tensors = next_tensors;
        self.settle();
        self.outputs.push_back(Output::Admitted);
        proof {
            lemma_kv_dom_finite(old(self).deployments@);
            lemma_kv_dom_finite(self.deployments@);
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(self.tensors@);
            assert(spec_unclaim(old(self).spec_view(), self.spec_view(), head, epoch, g_scopes)) by {
                let pre_s = old(self).spec_view();
                let post_s = self.spec_view();
                let dep0 = pre_s.dep_of(d);
                let named1 = if dep0.epochs.contains(epoch) && dep0.named.contains_key(epoch) {
                    let by_cl = dep0.named[epoch];
                    dep0.named.insert(epoch, Map::new(by_cl.dom(), |cl: ClaimantId| by_cl[cl].difference(g_scopes)))
                } else {
                    dep0.named
                };
                assert(post_s.deployments[d].named =~= named1) by {
                    lemma_kv_dom_finite(old(self).deployments@[d_idx as int].1.named@);
                    lemma_kv_dom_finite(self.deployments@[d_idx as int].1.named@);
                    assert(post_s.deployments[d].named.dom() =~= named1.dom());
                    assert forall|e: EpochId| named1.contains_key(e) implies
                        post_s.deployments[d].named[e] =~= named1[e]
                    by {
                        if e == epoch && dep0.epochs.contains(epoch) {
                            assert(post_s.deployments[d].named[e].dom() =~= named1[e].dom());
                            assert forall|cl: ClaimantId| named1[e].contains_key(cl) implies
                                post_s.deployments[d].named[e][cl] =~= named1[e][cl]
                            by {};
                        }
                    };
                };
                assert(post_s.deployments =~= pre_s.deployments.insert(d, SpecDep { named: named1, ..dep0 }));
            };
            lemma_step_unclaim_or_keep_weights_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_publish(&mut self, head: HeadId, epochs_set: &BTreeSet<EpochId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let epochs = btreeset_u64_to_vec(epochs_set);
        let ghost g_epochs = epochs@.to_set();
        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let d_idx = match self.find_dep(d) {
            Some(idx) if self.deployments[idx].1.head == Some(head) => idx,
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        };
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                self.inv(),
                self.spec_view() == old(self).spec_view(),
                self.deployments@ == old(self).deployments@,
                self.heads@ == old(self).heads@,
                self.procs@ == old(self).procs@,
                self.tensors@ == old(self).tensors@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
                (d_idx as int) < self.deployments@.len(),
                self.deployments@[d_idx as int].0 == d,
                forall|j: int| 0 <= j < i ==> self.deployments@[d_idx as int].1.epochs@.to_set().contains(epochs@[j]),
            decreases epochs@.len() - i,
        {
            if !set_u64_contains(&self.deployments[d_idx].1.epochs, epochs[i]) {
                self.outputs.push_back(Output::Refused { reason: Refusal::UnheldEpoch });
                return;
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < epochs.len()
            invariant
                0 <= k <= epochs@.len(),
                self.wf_struct(),
                (d_idx as int) < self.deployments@.len(),
                self.deployments@[d_idx as int].0 == d,
                forall|e: EpochId| self.deployments@[d_idx as int].1.published@.to_set().contains(e) <==> (
                    old(self).deployments@[d_idx as int].1.published@.to_set().contains(e)
                    || exists|j: int| 0 <= j < k && epochs@[j] == e
                ),
                self.deployments@[d_idx as int].1.claim == old(self).deployments@[d_idx as int].1.claim,
                self.deployments@[d_idx as int].1.head == old(self).deployments@[d_idx as int].1.head,
                self.deployments@[d_idx as int].1.epochs@ == old(self).deployments@[d_idx as int].1.epochs@,
                self.deployments@[d_idx as int].1.discarded@ == old(self).deployments@[d_idx as int].1.discarded@,
                self.deployments@[d_idx as int].1.named@ == old(self).deployments@[d_idx as int].1.named@,
                self.deployments@.len() == old(self).deployments@.len(),
                forall|j: int| 0 <= j < self.deployments@.len() && j != d_idx as int ==>
                    self.deployments@[j] == old(self).deployments@[j],
                self.heads@ == old(self).heads@,
                self.procs@ == old(self).procs@,
                self.tensors@ == old(self).tensors@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
            decreases epochs@.len() - k,
        {
            set_u64_insert(&mut self.deployments[d_idx].1.published, epochs[k]);
            k += 1;
        }
        self.outputs.push_back(Output::Admitted);
        proof {
            lemma_kv_field_update(old(self).deployments@, self.deployments@, d_idx as int);
            assert(self.deployments@[d_idx as int].1.published@.to_set()
                =~= old(self).deployments@[d_idx as int].1.published@.to_set().union(g_epochs));
            assert(self.spec_view().deployments =~= old(self).spec_view().deployments.insert(
                d,
                SpecDep { published: old(self).spec_view().dep_of(d).published.union(g_epochs), ..old(self).spec_view().dep_of(d) },
            ));
            assert(spec_publish(old(self).spec_view(), self.spec_view(), head, g_epochs));
            lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_keep_weights(
        &mut self,
        head: HeadId,
        epochs_set: &BTreeSet<EpochId>,
        keep_ex_set: &BTreeSet<TensorKey>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let epochs = btreeset_u64_to_vec(epochs_set);
        let keep_ex = btreeset_u64_to_vec(keep_ex_set);
        let ghost g_epochs = epochs@.to_set();
        let ghost g_keep_ex = keep_ex@.to_set();

        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        match self.find_dep(d) {
            Some(idx) if self.deployments[idx].1.head == Some(head) => {}
            _ => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotHead });
                return;
            }
        }

        // Drop retainers matching `gone_keep_weights(d, g_epochs, g_keep_ex)`.
        let ghost gone = gone_keep_weights(d, epochs@.to_set(), keep_ex@.to_set());
        let mut next_tensors: Vec<((TensorKey, LocationId), TensorRecord)> = Vec::new();
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                gone == gone_keep_weights(d, epochs@.to_set(), keep_ex@.to_set()),
                kv_unique(next_tensors@),
                forall|k: int| 0 <= k < next_tensors@.len() ==> next_tensors@[k].1.wf(),
                forall|id: (TensorKey, LocationId)| kv_dom(next_tensors@).contains(id) <==> (
                    exists|j: int| 0 <= j < ti && self.tensors@[j].0 == id
                        && !self.tensors@[j].1.retainers@.to_set().filter(|r: Retainer|
                            !gone(id, self.tensors@[j].1.spec_view(), r)).is_empty()
                ),
                forall|id: (TensorKey, LocationId)| kv_dom(next_tensors@).contains(id) ==>
                    kv_map(next_tensors@)[id].spec_view() == (SpecTensor {
                        retainers: self.spec_view().tensors[id].retainers.filter(|r: Retainer|
                            !gone(id, self.spec_view().tensors[id], r)),
                        ..self.spec_view().tensors[id]
                    }),
            decreases self.tensors@.len() - ti,
        {
            let id = self.tensors[ti].0;
            let t = &self.tensors[ti].1;
            let is_priv = match t.access {
                TensorAccess::Private => true,
                TensorAccess::Shared => false,
            };
            let in_keep = set_u64_contains(&keep_ex, id.0);
            let drop_priv = is_priv && !in_keep;
            let mut kept_ret: Vec<Retainer> = Vec::new();
            let mut ri: usize = 0;
            while ri < t.retainers.len()
                invariant
                    0 <= ri <= t.retainers@.len(),
                    t.wf(),
                    gone == gone_keep_weights(d, epochs@.to_set(), keep_ex@.to_set()),
                    seq_unique(kept_ret@),
                    drop_priv <==> (t.access == TensorAccess::Private && !keep_ex@.to_set().contains(id.0)),
                    forall|r: Retainer| kept_ret@.to_set().contains(r) <==> (
                        exists|m: int| 0 <= m < ri && t.retainers@[m] == r
                            && !gone(id, t.spec_view(), r)
                    ),
                decreases t.retainers@.len() - ri,
            {
                let r = t.retainers[ri];
                let in_eps = set_u64_contains(&epochs, r.2);
                let drop_it = r.0 == d && drop_priv && in_eps;
                if !drop_it {
                    set_ret_insert(&mut kept_ret, r);
                }
                proof {
                    assert(t.retainers@[ri as int] == r);
                    assert(drop_it <==> gone(id, t.spec_view(), r));
                }
                ri += 1;
            }
            proof {
                lemma_kv_dom_finite(self.tensors@);
                lemma_kv_dom_finite(next_tensors@);
                assert(kept_ret@.to_set() =~= t.retainers@.to_set().filter(|r: Retainer|
                    !gone(id, t.spec_view(), r)));
            }
            if !kept_ret.is_empty() {
                proof { assert(kept_ret@.to_set().contains(kept_ret@[0])); }
                let rec = TensorRecord {
                    access: t.access,
                    retainers: kept_ret,
                    publisher: t.publisher,
                    writer: t.writer,
                    standby: clone_vec_u32(&t.standby),
                    storage: t.storage,
                    wrote: clone_vec_u32(&t.wrote),
                };
                let ghost pre_nt = next_tensors@;
                next_tensors.push((id, rec));
                proof {
                    assert(!kv_dom(pre_nt).contains(id));
                    lemma_kv_push_fresh(pre_nt, id, rec);
                }
            } else {
                proof { assert(kept_ret@.to_set() =~= Set::empty()); }
            }
            ti += 1;
        }
        self.tensors = next_tensors;
        proof {
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(self.tensors@);
            assert(spec_dropped(old(self).spec_view().tensors, self.spec_view().tensors, gone));
        }
        self.settle();
        self.prune_lost_claim(d, true, &epochs);

        let mut ei: usize = 0;
        while ei < epochs.len()
            invariant
                0 <= ei <= epochs@.len(),
                self.wf_struct(),
                forall|x: (DeploymentId, EpochId)| self.weights_only@.to_set().contains(x) <==> (
                    old(self).weights_only@.to_set().contains(x)
                    || exists|j: int| 0 <= j < ei && x == (d, epochs@[j])
                ),
                self.spec_view().heads == old(self).spec_view().heads,
                self.spec_view().deployments == old(self).spec_view().deployments,
                self.spec_view().procs == old(self).spec_view().procs,
                self.spec_view().limits == old(self).spec_view().limits,
                self.spec_view().ts == old(self).spec_view().ts,
                self.spec_view().gpu_locations == old(self).spec_view().gpu_locations,
                spec_dropped(
                    old(self).spec_view().tensors,
                    self.spec_view().tensors,
                    gone,
                ),
                spec_settled(old(self).spec_view().storages, self.spec_view().tensors, self.spec_view().storages),
                self.spec_view().lost == old(self).spec_view().lost.remove_keys(
                    old(self).spec_view().lost.dom().filter(|r: Retainer| r.0 == d && g_epochs.contains(r.2))),
            decreases epochs@.len() - ei,
        {
            set_de_insert(&mut self.weights_only, (d, epochs[ei]));
            ei += 1;
        }
        self.outputs.push_back(Output::Admitted);
        proof {
            assert(self.spec_view().weights_only =~= old(self).spec_view().weights_only.union(
                g_epochs.map(|ep: EpochId| (d, ep)))) by {
                assert forall|x: (DeploymentId, EpochId)|
                    self.spec_view().weights_only.contains(x)
                    <==> old(self).spec_view().weights_only.union(g_epochs.map(|ep: EpochId| (d, ep))).contains(x)
                by {
                    if exists|j: int| 0 <= j < epochs@.len() && x == (d, epochs@[j]) {
                        let j = choose|j: int| 0 <= j < epochs@.len() && x == (d, epochs@[j]);
                        assert(g_epochs.contains(epochs@[j]));
                    }
                    if g_epochs.map(|ep: EpochId| (d, ep)).contains(x) {
                        let ep = choose|ep: EpochId| g_epochs.contains(ep) && x == (d, ep);
                        let j = choose|j: int| 0 <= j < epochs@.len() && epochs@[j] == ep;
                        assert(x == (d, epochs@[j]));
                    }
                };
            };
            assert(spec_keep_weights(old(self).spec_view(), self.spec_view(), head, g_epochs, g_keep_ex));
            lemma_step_unclaim_or_keep_weights_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_launch_proc(&mut self, proc_id: ProcId, identity: ProcIdentity, epoch: EpochId, claim: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_launch_proc(old(self).spec_view(), final(self).spec_view(), proc_id, identity, epoch, claim as nat)
                || final(self).spec_view() == old(self).spec_view(),
    {
        if self.find_proc(proc_id).is_some() {
            return;
        }
        let dep_claim = match self.find_dep(identity.deployment) {
            Some(idx) => self.deployments[idx].1.claim,
            None => 0,
        };
        if claim > dep_claim {
            return;
        }
        let _ = self.ensure_deployment(identity.deployment);
        let pst = ProcState {
            identity,
            lifecycle: ProcLifecycle::Launched,
            epoch,
            claim,
            alive: true,
            shoot: ShootState::None,
            reservations: Vec::new(),
        };
        let ghost pre_procs = self.procs@;
        self.procs.push((proc_id, pst));
        proof {
            lemma_kv_dom_finite(pre_procs);
            lemma_kv_push_fresh(pre_procs, proc_id, pst);
            lemma_kv_dom_finite(pst.reservations@);
            assert(slot_map_view(pst.reservations@) =~= Map::empty());
            assert(self.spec_view().procs =~= old(self).spec_view().procs.insert(
                proc_id,
                SpecProc {
                    identity,
                    lifecycle: ProcLifecycle::Launched,
                    epoch,
                    claim: claim as nat,
                    alive: true,
                    shoot: ShootState::None,
                    reservations: Map::empty(),
                },
            ));
            assert(spec_launch_proc(old(self).spec_view(), self.spec_view(), proc_id, identity, epoch, claim as nat));
            lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_connect_proc(&mut self, proc_id: ProcId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_connect_proc(old(self).spec_view(), final(self).spec_view(), proc_id)
                || final(self).spec_view() == old(self).spec_view(),
    {
        let idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => return,
        };
        if matches!(self.procs[idx].1.lifecycle, ProcLifecycle::Launched) && self.procs[idx].1.alive {
            self.procs[idx].1.lifecycle = ProcLifecycle::Connected;
            proof {
                lemma_kv_field_update(old(self).procs@, self.procs@, idx as int);
                assert(self.spec_view().procs =~= old(self).spec_view().procs.insert(
                    proc_id,
                    SpecProc { lifecycle: ProcLifecycle::Connected, ..old(self).spec_view().procs[proc_id] },
                ));
                assert(spec_connect_proc(old(self).spec_view(), self.spec_view(), proc_id));
                lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
            }
        }
    }

    fn do_proc_died(&mut self, proc_id: ProcId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_proc_died(old(self).spec_view(), final(self).spec_view(), proc_id)
                || final(self).spec_view() == old(self).spec_view(),
    {
        let idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => return,
        };
        self.procs[idx].1.alive = false;
        proof {
            lemma_kv_field_update(old(self).procs@, self.procs@, idx as int);
            assert(self.spec_view().procs =~= old(self).spec_view().procs.insert(
                proc_id,
                SpecProc { alive: false, ..old(self).spec_view().procs[proc_id] },
            ));
            assert(spec_proc_died(old(self).spec_view(), self.spec_view(), proc_id));
            lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn merge_disconnected_lost(
        procs: &Vec<(ProcId, ProcState)>,
        proc_id: ProcId,
        retainer: Retainer,
        old_res: &Vec<((LocationId, ItemId), u64)>,
        init_lost: Vec<((LocationId, ItemId), u64)>,
        _pre_procs: Ghost<Map<ProcId, SpecProc>>,
    ) -> (res: Vec<((LocationId, ItemId), u64)>)
        requires
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            slot_map_wf(old_res@),
            slot_map_wf(init_lost@),
            _pre_procs@.dom() =~= kv_dom(procs@),
            forall|q: ProcId| _pre_procs@.contains_key(q) && q != proc_id ==>
                _pre_procs@[q] == kv_map(procs@)[q].spec_view(),
        ensures
            slot_map_wf(res@),
            forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(res@), slot) == {
                let another = exists|q: ProcId|
                    #[trigger] _pre_procs@.contains_key(q)
                    && q != proc_id
                    && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                    && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                    && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                let cur = map_slot_bytes(slot_map_view(init_lost@), slot);
                let old_b = map_slot_bytes(slot_map_view(old_res@), slot);
                if !another && old_b > cur { old_b } else { cur }
            },
    {
        let ghost pre_lost_view = slot_map_view(init_lost@);
        let mut new_lost_map = init_lost;
        let mut ri: usize = 0;
        while ri < old_res.len()
            invariant
                0 <= ri <= old_res@.len(),
                kv_unique(procs@),
                forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                slot_map_wf(old_res@),
                slot_map_wf(new_lost_map@),
                _pre_procs@.dom() =~= kv_dom(procs@),
                forall|q: ProcId| _pre_procs@.contains_key(q) && q != proc_id ==>
                    _pre_procs@[q] == kv_map(procs@)[q].spec_view(),
                forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(new_lost_map@), slot) == {
                    let another = exists|q: ProcId|
                        #[trigger] _pre_procs@.contains_key(q)
                        && q != proc_id
                        && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                        && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                        && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                    let cur = map_slot_bytes(pre_lost_view, slot);
                    if exists|m: int| 0 <= m < ri && (#[trigger] old_res@[m]).0 == slot {
                        let old_b = map_slot_bytes(slot_map_view(old_res@), slot);
                        if !another && old_b > cur { old_b } else { cur }
                    } else {
                        cur
                    }
                },
            decreases old_res@.len() - ri,
        {
            let (slot, bytes) = old_res[ri];
            let mut another_holds = false;
            let mut qi: usize = 0;
            while qi < procs.len()
                invariant
                    0 <= qi <= procs@.len(),
                    kv_unique(procs@),
                    forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                    another_holds <==> exists|j: int| 0 <= j < qi
                        && procs@[j].0 != proc_id
                        && procs@[j].1.lifecycle == ProcLifecycle::Connected
                        && (procs@[j].1.identity.deployment, procs@[j].1.identity.scope, procs@[j].1.epoch) == retainer
                        && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), slot) > 0,
                decreases procs@.len() - qi,
            {
                let qid = procs[qi].0;
                let qst = &procs[qi].1;
                if qid != proc_id
                    && matches!(qst.lifecycle, ProcLifecycle::Connected)
                    && qst.identity.deployment == retainer.0
                    && qst.identity.scope == retainer.1
                    && qst.epoch == retainer.2
                    && slot_map_get(&qst.reservations, slot) > 0
                {
                    another_holds = true;
                }
                qi += 1;
            }
            proof {
                lemma_kv_dom_finite(procs@);
                lemma_kv_dom_finite(old_res@);
                assert(another_holds <==> exists|q: ProcId|
                    #[trigger] _pre_procs@.contains_key(q)
                    && q != proc_id
                    && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                    && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                    && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0) by {
                    if another_holds {
                        let j = choose|j: int| 0 <= j < procs@.len()
                            && procs@[j].0 != proc_id
                            && procs@[j].1.lifecycle == ProcLifecycle::Connected
                            && (procs@[j].1.identity.deployment, procs@[j].1.identity.scope, procs@[j].1.epoch) == retainer
                            && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), slot) > 0;
                        let q = procs@[j].0;
                        assert(_pre_procs@.contains_key(q));
                    }
                    if exists|q: ProcId|
                        #[trigger] _pre_procs@.contains_key(q)
                        && q != proc_id
                        && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                        && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                        && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0
                    {
                        let q = choose|q: ProcId|
                            #[trigger] _pre_procs@.contains_key(q)
                            && q != proc_id
                            && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                            && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                            && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                        let j = choose|j: int| 0 <= j < procs@.len() && procs@[j].0 == q;
                        assert(procs@[j].0 == q);
                    }
                };
                assert(forall|m: int| 0 <= m < ri ==> old_res@[m].0 != slot);
                assert(map_slot_bytes(slot_map_view(new_lost_map@), slot) == map_slot_bytes(pre_lost_view, slot));
                assert(map_slot_bytes(slot_map_view(old_res@), slot) == bytes as nat);
            }
            let ghost pre_map_view = slot_map_view(new_lost_map@);
            if !another_holds {
                let cur = slot_map_get(&new_lost_map, slot);
                if bytes > cur {
                    slot_map_set(&mut new_lost_map, slot, bytes);
                }
            }
            proof {
                assert forall|sl: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(new_lost_map@), sl) == {
                    let another = exists|q: ProcId|
                        #[trigger] _pre_procs@.contains_key(q)
                        && q != proc_id
                        && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                        && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                        && map_slot_bytes(_pre_procs@[q].reservations, sl) > 0;
                    let cur = map_slot_bytes(pre_lost_view, sl);
                    if exists|m: int| 0 <= m < ri + 1 && (#[trigger] old_res@[m]).0 == sl {
                        let old_b = map_slot_bytes(slot_map_view(old_res@), sl);
                        if !another && old_b > cur { old_b } else { cur }
                    } else {
                        cur
                    }
                } by {
                    if sl == slot {
                        assert(old_res@[ri as int].0 == sl);
                    } else {
                        assert(map_slot_bytes(slot_map_view(new_lost_map@), sl) == map_slot_bytes(pre_map_view, sl));
                    }
                };
            }
            ri += 1;
        }
        proof {
            lemma_kv_dom_finite(old_res@);
            assert forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(new_lost_map@), slot) == {
                let another = exists|q: ProcId|
                    #[trigger] _pre_procs@.contains_key(q)
                    && q != proc_id
                    && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                    && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                    && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                let cur = map_slot_bytes(pre_lost_view, slot);
                let old_b = map_slot_bytes(slot_map_view(old_res@), slot);
                if !another && old_b > cur { old_b } else { cur }
            } by {
                if !(exists|m: int| 0 <= m < old_res@.len() && (#[trigger] old_res@[m]).0 == slot) {
                    assert(!slot_map_view(old_res@).contains_key(slot));
                    assert(map_slot_bytes(slot_map_view(old_res@), slot) == 0);
                }
            };
        }
        new_lost_map
    }

    fn do_disconnect_proc(&mut self, proc_id: ProcId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_disconnect_proc(old(self).spec_view(), final(self).spec_view(), proc_id)
                || final(self).spec_view() == old(self).spec_view(),
    {
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => return,
        };
        if !matches!(self.procs[p_idx].1.lifecycle, ProcLifecycle::Connected) {
            return;
        }
        let st_id = self.procs[p_idx].1.identity;
        let st_ep = self.procs[p_idx].1.epoch;
        let retainer: Retainer = (st_id.deployment, st_id.scope, st_ep);
        let old_res = clone_slot_map(&self.procs[p_idx].1.reservations);
        self.procs[p_idx].1.lifecycle = ProcLifecycle::Closed;
        self.procs[p_idx].1.reservations = Vec::new();
        proof {
            lemma_kv_field_update(old(self).procs@, self.procs@, p_idx as int);
        }

        let dep_holds_ep = match self.find_dep(retainer.0) {
            Some(d_idx) => set_u64_contains(&self.deployments[d_idx].1.epochs, retainer.2),
            None => false,
        };
        let keep = dep_holds_ep && !set_de_contains(&self.weights_only, (retainer.0, retainer.2));
        let ghost mut final_lost_seq: Seq<((LocationId, ItemId), u64)> = Seq::empty();
        if keep {
            let init_lost: Vec<((LocationId, ItemId), u64)> = match self.find_lost(retainer) {
                Some(l_idx) => clone_slot_map(&self.lost[l_idx].1),
                None => Vec::new(),
            };
            proof {
                lemma_kv_dom_finite(old(self).procs@);
                lemma_kv_dom_finite(self.procs@);
            }
            let new_lost_map = Self::merge_disconnected_lost(
                &self.procs,
                proc_id,
                retainer,
                &old_res,
                init_lost,
                Ghost(old(self).spec_view().procs),
            );
            proof { final_lost_seq = new_lost_map@; }
            if !new_lost_map.is_empty() {
                match self.find_lost(retainer) {
                    Some(l_idx) => {
                        let ghost pre_l = self.lost@;
                        self.lost.set(l_idx, (retainer, new_lost_map));
                        proof { lemma_kv_update_at(pre_l, l_idx as int, new_lost_map); }
                    }
                    None => {
                        let ghost pre_l = self.lost@;
                        self.lost.push((retainer, new_lost_map));
                        proof {
                            lemma_kv_dom_finite(pre_l);
                            lemma_kv_push_fresh(pre_l, retainer, new_lost_map);
                        }
                    }
                }
            } else if let Some(l_idx) = self.find_lost(retainer) {
                let ghost pre_l = self.lost@;
                self.lost.remove(l_idx);
                proof { lemma_kv_remove_at(pre_l, l_idx as int); }
            }
        }
        proof {
            lemma_kv_dom_finite(old(self).procs@);
            lemma_kv_dom_finite(self.procs@);
            lemma_kv_dom_finite(old(self).lost@);
            lemma_kv_dom_finite(self.lost@);
            lemma_kv_dom_finite(old_res@);
            assert(slot_map_view(self.procs@[p_idx as int].1.reservations@) =~= Map::empty()) by {
                lemma_kv_dom_finite(self.procs@[p_idx as int].1.reservations@);
            };
            assert(self.spec_view().procs =~= old(self).spec_view().procs.insert(
                proc_id,
                SpecProc { lifecycle: ProcLifecycle::Closed, reservations: Map::empty(), ..old(self).spec_view().procs[proc_id] },
            ));
            assert(spec_disconnect_proc(old(self).spec_view(), self.spec_view(), proc_id)) by {
                let pre_s = old(self).spec_view();
                let post_s = self.spec_view();
                lemma_kv_dom_finite(old(self).deployments@);
                assert(keep == (pre_s.dep_of(retainer.0).epochs.contains(retainer.2)
                    && !pre_s.weights_only.contains((retainer.0, retainer.2))));
                assert(post_s.tasks =~= Map::new(
                    pre_s.tasks.dom(),
                    |t: u64| if pre_s.tasks[t].owner_proc == Some(proc_id)
                        && (pre_s.tasks[t].st == SpecTaskState::Run || pre_s.tasks[t].st == SpecTaskState::Lost)
                    {
                        SpecTask { cancel: true, ..pre_s.tasks[t] }
                    } else {
                        pre_s.tasks[t]
                    }));
                let st = pre_s.procs[proc_id];
                let old_lost = if pre_s.lost.contains_key(retainer) { pre_s.lost[retainer] } else { Map::empty() };
                let expected = spec_disconnect_lost_entry(pre_s, proc_id);
                if keep {
                    assert(slot_map_view(final_lost_seq) =~= expected) by {
                        assert forall|sl: (LocationId, ItemId)|
                            slot_map_view(final_lost_seq).contains_key(sl) <==> expected.contains_key(sl)
                        by {
                            let v = map_slot_bytes(slot_map_view(final_lost_seq), sl);
                            assert(v == spec_disconnect_lost_slot(pre_s, proc_id, sl));
                            if slot_map_view(final_lost_seq).contains_key(sl) {
                                assert(v > 0);
                                assert(old_lost.dom().contains(sl) || st.reservations.dom().contains(sl));
                            }
                            if expected.contains_key(sl) {
                                assert(v > 0);
                            }
                        };
                        assert forall|sl: (LocationId, ItemId)| expected.contains_key(sl) implies
                            slot_map_view(final_lost_seq)[sl] == expected[sl]
                        by {
                            assert(map_slot_bytes(slot_map_view(final_lost_seq), sl) == spec_disconnect_lost_slot(pre_s, proc_id, sl));
                        };
                    };
                    if expected.dom().is_empty() {
                        assert(final_lost_seq.len() == 0) by {
                            if final_lost_seq.len() > 0 {
                                lemma_kv_dom_finite(final_lost_seq);
                                assert(slot_map_view(final_lost_seq).contains_key(final_lost_seq[0].0));
                            }
                        };
                        assert(!post_s.lost.contains_key(retainer));
                        assert(post_s.lost =~= pre_s.lost.remove(retainer));
                    } else {
                        assert(final_lost_seq.len() > 0) by {
                            let sl = expected.dom().choose();
                            assert(slot_map_view(final_lost_seq).contains_key(sl));
                        };
                        assert(post_s.lost.contains_key(retainer));
                        assert(post_s.lost[retainer] =~= expected);
                        assert(post_s.lost =~= pre_s.lost.insert(retainer, expected));
                    }
                } else {
                    assert(post_s.lost == pre_s.lost);
                }
            };
            lemma_step_disconnect_preserves(old(self).spec_view(), self.spec_view(), proc_id);
        }
    }

    fn do_shoot_done(&mut self, proc_id: ProcId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_shoot_done(old(self).spec_view(), final(self).spec_view(), proc_id)
                || final(self).spec_view() == old(self).spec_view(),
    {
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => return,
        };
        if !matches!(self.procs[p_idx].1.shoot, ShootState::Killing) || self.procs[p_idx].1.alive {
            return;
        }
        self.procs[p_idx].1.shoot = ShootState::Done;
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                self.tensors@.len() == old(self).tensors@.len(),
                forall|j: int| 0 <= j < self.tensors@.len() ==> self.tensors@[j].0 == old(self).tensors@[j].0,
                forall|j: int| ti <= j < self.tensors@.len() ==> self.tensors@[j] == old(self).tensors@[j],
                forall|j: int| 0 <= j < ti ==>
                    self.tensors@[j].1.spec_view() == (SpecTensor {
                        writer: if old(self).tensors@[j].1.writer == Some(proc_id) { None } else { old(self).tensors@[j].1.writer },
                        standby: old(self).tensors@[j].1.standby@.to_set().remove(proc_id),
                        ..old(self).tensors@[j].1.spec_view()
                    }),
                self.procs@.len() == old(self).procs@.len(),
                self.procs@[p_idx as int].0 == proc_id,
                self.procs@[p_idx as int].1.spec_view() == (SpecProc {
                    shoot: ShootState::Done,
                    ..old(self).procs@[p_idx as int].1.spec_view()
                }),
                forall|j: int| 0 <= j < self.procs@.len() && j != p_idx as int ==>
                    self.procs@[j] == old(self).procs@[j],
                self.heads@ == old(self).heads@,
                self.deployments@ == old(self).deployments@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
            decreases self.tensors@.len() - ti,
        {
            if self.tensors[ti].1.writer == Some(proc_id) {
                self.tensors[ti].1.writer = None;
            }
            set_u32_remove(&mut self.tensors[ti].1.standby, proc_id);
            ti += 1;
        }
        proof {
            lemma_kv_dom_finite(old(self).procs@);
            lemma_kv_dom_finite(self.procs@);
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(self.tensors@);
            assert(self.spec_view().procs =~= old(self).spec_view().procs.insert(
                proc_id,
                SpecProc { shoot: ShootState::Done, ..old(self).spec_view().procs[proc_id] },
            ));
            assert(self.spec_view().tensors =~= Map::new(
                old(self).spec_view().tensors.dom(),
                |id: (TensorKey, LocationId)| SpecTensor {
                    writer: if old(self).spec_view().tensors[id].writer == Some(proc_id) { None } else { old(self).spec_view().tensors[id].writer },
                    standby: old(self).spec_view().tensors[id].standby.remove(proc_id),
                    ..old(self).spec_view().tensors[id]
                },
            ));
            assert(spec_shoot_done(old(self).spec_view(), self.spec_view(), proc_id));
            lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    #[verifier::rlimit(25)]
    fn do_put(
        &mut self,
        proc_id: ProcId,
        key: TensorKey,
        access: TensorAccess,
        storage: StorageId,
        location: LocationId,
        size: u64,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_put(old(self).spec_view(), final(self).spec_view(), proc_id, key, access, storage, location, size as nat)
                || final(self).spec_view() == old(self).spec_view(),
    {
        if !self.is_connected(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnknownProcess });
            return;
        }
        if !self.is_held(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnheldEpoch });
            return;
        }
        if self.find_storage(storage).is_some() {
            self.outputs.push_back(Output::Refused { reason: Refusal::StorageExists });
            return;
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let scope = self.procs[p_idx].1.identity.scope;
        let ep = self.procs[p_idx].1.epoch;
        let retainer: Retainer = (d, scope, ep);

        let existing_idx = self.find_tensor(key, location);
        let (creating, replacing) = match existing_idx {
            None => (true, false),
            Some(t_idx) => {
                let ex_acc = self.tensors[t_idx].1.access;
                let ex_pub_d = self.tensors[t_idx].1.publisher.0;
                if !matches!(ex_acc, TensorAccess::Shared) || !matches!(access, TensorAccess::Shared) {
                    self.outputs.push_back(Output::Refused { reason: Refusal::ExclusivePutExists });
                    return;
                }
                if ex_pub_d != d {
                    self.outputs.push_back(Output::Refused { reason: Refusal::ForeignDeployment });
                    return;
                }
                let can_see = self.sees(proc_id, &self.tensors[t_idx].1);
                (false, !can_see)
            }
        };

        if (creating || replacing) && set_u32_contains(&self.gpu_locations, location) {
            if let Some(lim) = self.limit(d, location) {
                let cur_u = match self.usage_checked_with(
                    d,
                    location,
                    &self.procs,
                    &self.lost,
                    &self.ts_reservations,
                    Ghost(self.spec_view()),
                ) {
                    Some(v) => v,
                    None => {
                        self.outputs.push_back(Output::Refused { reason: Refusal::QuotaExceeded });
                        return;
                    }
                };
                match cur_u.checked_add(size) {
                    Some(next_u) if next_u <= lim => {}
                    _ => {
                        self.outputs.push_back(Output::Refused { reason: Refusal::QuotaExceeded });
                        return;
                    }
                }
            }
        }

        if creating {
            let srec = StorageRecord { location, size };
            let ghost pre_sto = self.storages@;
            self.storages.push((storage, srec));
            proof { lemma_kv_push_fresh(pre_sto, storage, srec); }
            let mut retainers: Vec<Retainer> = Vec::new();
            retainers.push(retainer);
            let mut wrote: Vec<ProcId> = Vec::new();
            let writer = if matches!(access, TensorAccess::Private) {
                wrote.push(proc_id);
                Some(proc_id)
            } else {
                None
            };
            let trec = TensorRecord {
                access,
                retainers,
                publisher: (d, ep),
                writer,
                standby: Vec::new(),
                storage,
                wrote,
            };
            let ghost pre_ten = self.tensors@;
            self.tensors.push(((key, location), trec));
            proof {
                lemma_kv_dom_finite(pre_ten);
                lemma_kv_push_fresh(pre_ten, (key, location), trec);
                lemma_kv_dom_finite(self.tensors@);
                lemma_kv_dom_finite(self.storages@);
                assert(trec.retainers@.to_set() =~= Set::empty().insert(retainer));
                assert(trec.standby@.to_set() =~= Set::empty());
                assert(trec.wrote@.to_set() =~= (if access == TensorAccess::Private { Set::empty().insert(proc_id) } else { Set::empty() }));
            }
        } else if replacing {
            let t_idx = match existing_idx {
                Some(i) => i,
                None => {
                    proof { assert(false); }
                    return;
                }
            };
            let srec = StorageRecord { location, size };
            let ghost pre_sto = self.storages@;
            self.storages.push((storage, srec));
            proof { lemma_kv_push_fresh(pre_sto, storage, srec); }
            set_ret_insert(&mut self.tensors[t_idx].1.retainers, retainer);
            self.tensors[t_idx].1.publisher = (d, ep);
            self.tensors[t_idx].1.storage = storage;
            proof {
                lemma_kv_field_update(old(self).tensors@, self.tensors@, t_idx as int);
                lemma_kv_dom_finite(self.storages@);
            }
            self.settle();
        } else {
            let t_idx = match existing_idx {
                Some(i) => i,
                None => {
                    proof { assert(false); }
                    return;
                }
            };
            set_ret_insert(&mut self.tensors[t_idx].1.retainers, retainer);
            proof {
                lemma_kv_field_update(old(self).tensors@, self.tensors@, t_idx as int);
            }
        }
        self.outputs.push_back(Output::Admitted);
        proof {
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(spec_put(pre_s, post_s, proc_id, key, access, storage, location, size as nat)) by {
                if creating {
                    let id = (key, location);
                    let new_t = SpecTensor {
                        access,
                        retainers: Set::empty().insert(retainer),
                        publisher: (d, ep),
                        writer: if access == TensorAccess::Private { Some(proc_id) } else { None },
                        standby: Set::empty(),
                        storage,
                        wrote: if access == TensorAccess::Private { Set::empty().insert(proc_id) } else { Set::empty() },
                    };
                    assert(post_s.tensors =~= pre_s.tensors.insert(id, new_t));
                    assert(post_s.storages =~= pre_s.storages.insert(storage, SpecStorage { location, size: size as nat }));
                } else if replacing {
                    let id = (key, location);
                    let t0 = pre_s.tensors[id];
                    let new_t = SpecTensor {
                        retainers: t0.retainers.insert(retainer),
                        publisher: (d, ep),
                        storage,
                        ..t0
                    };
                    assert(post_s.tensors =~= pre_s.tensors.insert(id, new_t));
                } else {
                    let id = (key, location);
                    let t0 = pre_s.tensors[id];
                    assert(post_s.tensors =~= pre_s.tensors.insert(id, SpecTensor { retainers: t0.retainers.insert(retainer), ..t0 }));
                }
            };
            lemma_step_put_preserves(pre_s, post_s, proc_id, key, access, storage, location, size as nat);
        }
    }

    fn do_get(&mut self, proc_id: ProcId, keys: Vec<(TensorKey, LocationId)>, mode: GetMode)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_get(old(self).spec_view(), final(self).spec_view(), proc_id, keys@.to_set(), mode)
                || spec_get_wait(old(self).spec_view(), final(self).spec_view(), proc_id, keys@.to_set())
                || final(self).spec_view() == old(self).spec_view(),
    {
        if !self.is_connected(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnknownProcess });
            return;
        }
        if !self.is_held(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnheldEpoch });
            return;
        }
        let ghost g_keys = keys@.to_set();
        let ghost g_found = spec_get_found(self.spec_view(), proc_id, g_keys);

        // Collect indices of found tensors.
        let mut found_ids: Vec<(TensorKey, LocationId)> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                0 <= ki <= keys@.len(),
                self.wf_struct(),
                forall|id: (TensorKey, LocationId)| found_ids@.to_set().contains(id) <==> (
                    exists|j: int| 0 <= j < ki && keys@[j] == id
                        && self.spec_view().tensors.contains_key(id)
                        && self.spec_view().sees(proc_id, self.spec_view().tensors[id])
                ),
            decreases keys@.len() - ki,
        {
            let (k, loc) = keys[ki];
            let ghost pre_found_seq = found_ids@;
            let ghost pre_found = found_ids@.to_set();
            let matched = match self.find_tensor(k, loc) {
                Some(t_idx) => {
                    proof {
                        lemma_kv_dom_finite(self.tensors@);
                        assert(self.spec_view().tensors.contains_key((k, loc)));
                        assert(self.spec_view().tensors[(k, loc)] == self.tensors@[t_idx as int].1.spec_view());
                    }
                    self.sees(proc_id, &self.tensors[t_idx].1)
                }
                None => {
                    proof {
                        lemma_kv_dom_finite(self.tensors@);
                        assert(!self.spec_view().tensors.contains_key((k, loc)));
                    }
                    false
                }
            };
            if matched {
                found_ids.push((k, loc));
            }
            proof {
                assert(keys@[ki as int] == (k, loc));
                assert(matched <==> (self.spec_view().tensors.contains_key((k, loc))
                    && self.spec_view().sees(proc_id, self.spec_view().tensors[(k, loc)])));
                assert forall|id: (TensorKey, LocationId)| found_ids@.to_set().contains(id) <==> (
                    exists|j: int| 0 <= j < ki + 1 && keys@[j] == id
                        && self.spec_view().tensors.contains_key(id)
                        && self.spec_view().sees(proc_id, self.spec_view().tensors[id])
                ) by {
                    if found_ids@.to_set().contains(id) {
                        if !pre_found.contains(id) {
                            assert(matched && id == (k, loc));
                            assert(keys@[ki as int] == id);
                        } else {
                            let j = choose|j: int| 0 <= j < ki && keys@[j] == id
                                && self.spec_view().tensors.contains_key(id)
                                && self.spec_view().sees(proc_id, self.spec_view().tensors[id]);
                            assert(0 <= j < ki + 1 && keys@[j] == id);
                        }
                    }
                    if exists|j: int| 0 <= j < ki + 1 && keys@[j] == id
                        && self.spec_view().tensors.contains_key(id)
                        && self.spec_view().sees(proc_id, self.spec_view().tensors[id])
                    {
                        let j = choose|j: int| 0 <= j < ki + 1 && keys@[j] == id
                            && self.spec_view().tensors.contains_key(id)
                            && self.spec_view().sees(proc_id, self.spec_view().tensors[id]);
                        if j == ki as int {
                            assert(id == (k, loc));
                            assert(matched);
                            assert(found_ids@[found_ids@.len() - 1] == id);
                        } else {
                            assert(pre_found.contains(id));
                            let m = choose|m: int| 0 <= m < pre_found_seq.len() && pre_found_seq[m] == id;
                            assert(found_ids@[m] == id);
                        }
                    }
                };
            }
            ki += 1;
        }
        proof {
            assert(found_ids@.to_set() =~= g_found);
        }

        if matches!(mode, GetMode::Read) {
            let mut fi: usize = 0;
            while fi < found_ids.len()
                invariant
                    0 <= fi <= found_ids@.len(),
                    self.inv(),
                    self.spec_view() == old(self).spec_view(),
                    self.tensors@ == old(self).tensors@,
                    self.heads@ == old(self).heads@,
                    self.deployments@ == old(self).deployments@,
                    self.procs@ == old(self).procs@,
                    self.storages@ == old(self).storages@,
                    self.limits@ == old(self).limits@,
                    self.lost@ == old(self).lost@,
                    self.weights_only@ == old(self).weights_only@,
                    self.ts_reservations@ == old(self).ts_reservations@,
                    self.gpu_locations@ == old(self).gpu_locations@,
                    self.outputs == old(self).outputs,
                    found_ids@.to_set() =~= spec_get_found(self.spec_view(), proc_id, keys@.to_set()),
                    forall|j: int| 0 <= j < fi ==>
                        self.spec_view().tensors[found_ids@[j]].access == TensorAccess::Shared,
                decreases found_ids@.len() - fi,
            {
                let (k, loc) = found_ids[fi];
                proof {
                    assert(found_ids@.to_set().contains((k, loc)));
                    assert(spec_get_found(self.spec_view(), proc_id, keys@.to_set()).contains((k, loc)));
                    assert(self.spec_view().tensors.contains_key((k, loc)));
                }
                if let Some(t_idx) = self.find_tensor(k, loc) {
                    match self.tensors[t_idx].1.access {
                        TensorAccess::Shared => {}
                        TensorAccess::Private => {
                            self.outputs.push_back(Output::Refused { reason: Refusal::ExclusiveReadForbidden });
                            return;
                        }
                    }
                }
                fi += 1;
            }
        }

        if matches!(mode, GetMode::Write) {
            let mut victims: Vec<ProcId> = Vec::new();
            let mut fi: usize = 0;
            while fi < found_ids.len()
                invariant
                    0 <= fi <= found_ids@.len(),
                    self.inv(),
                    self.spec_view() == old(self).spec_view(),
                    self.tensors@ == old(self).tensors@,
                    self.heads@ == old(self).heads@,
                    self.deployments@ == old(self).deployments@,
                    self.procs@ == old(self).procs@,
                    self.storages@ == old(self).storages@,
                    self.limits@ == old(self).limits@,
                    self.lost@ == old(self).lost@,
                    self.weights_only@ == old(self).weights_only@,
                    self.ts_reservations@ == old(self).ts_reservations@,
                    self.gpu_locations@ == old(self).gpu_locations@,
                    self.outputs == old(self).outputs,
                    found_ids@.to_set() =~= spec_get_found(self.spec_view(), proc_id, keys@.to_set()),
                    seq_unique(victims@),
                    forall|w: ProcId| victims@.to_set().contains(w) ==> self.spec_view().superseded(w, proc_id),
                    forall|w: ProcId| victims@.to_set().contains(w) <==> (
                        w != proc_id
                        && !(self.spec_view().procs.contains_key(w) && self.spec_view().procs[w].shoot == ShootState::Done)
                        && exists|j: int| 0 <= j < fi
                            && self.spec_view().tensors.contains_key(found_ids@[j])
                            && self.spec_view().tensors[found_ids@[j]].access == TensorAccess::Private
                            && self.spec_view().tensors[found_ids@[j]].writer == Some(w)
                    ),
                decreases found_ids@.len() - fi,
            {
                let (k, loc) = found_ids[fi];
                if let Some(t_idx) = self.find_tensor(k, loc) {
                    if matches!(self.tensors[t_idx].1.access, TensorAccess::Private) {
                        if let Some(w) = self.tensors[t_idx].1.writer {
                            let w_done = match self.find_proc(w) {
                                Some(wi) => matches!(self.procs[wi].1.shoot, ShootState::Done),
                                None => false,
                            };
                            if w != proc_id && !w_done {
                                if !self.superseded(w, proc_id) {
                                    self.outputs.push_back(Output::Refused { reason: Refusal::BlockedByWriter });
                                    return;
                                }
                                set_u32_insert(&mut victims, w);
                            }
                        }
                    }
                }
                fi += 1;
            }
            proof {
                assert(victims@.to_set() =~= self.spec_view().write_victims(proc_id, g_found)) by {
                    let pre_s = self.spec_view();
                    let f_ids = g_found.filter(|id: (TensorKey, LocationId)|
                        pre_s.tensors.contains_key(id)
                        && pre_s.tensors[id].access == TensorAccess::Private
                        && match pre_s.tensors[id].writer {
                            Some(w) => w != proc_id
                                && !(pre_s.procs.contains_key(w) && pre_s.procs[w].shoot == ShootState::Done),
                            None => false,
                        });
                    assert forall|w: ProcId| victims@.to_set().contains(w) <==> pre_s.write_victims(proc_id, g_found).contains(w) by {
                        if victims@.to_set().contains(w) {
                            let j = choose|j: int| 0 <= j < found_ids@.len()
                                && pre_s.tensors.contains_key(found_ids@[j])
                                && pre_s.tensors[found_ids@[j]].access == TensorAccess::Private
                                && pre_s.tensors[found_ids@[j]].writer == Some(w);
                            assert(f_ids.contains(found_ids@[j]));
                        }
                        if pre_s.write_victims(proc_id, g_found).contains(w) {
                            let id = choose|id: (TensorKey, LocationId)| f_ids.contains(id) && pre_s.tensors[id].writer == Some(w);
                            let j = choose|j: int| 0 <= j < found_ids@.len() && found_ids@[j] == id;
                            assert(pre_s.tensors[found_ids@[j]].writer == Some(w));
                        }
                    };
                };
            }
            if !victims.is_empty() {
                proof {
                    assert(victims@.to_set().contains(victims@[0]));
                }
                self.mark_shooting(&victims);
                self.outputs.push_back(Output::ShootDown { victims });
                proof {
                    assert(spec_get_wait(old(self).spec_view(), self.spec_view(), proc_id, g_keys));
                    lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
                }
                return;
            }
        }

        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let st_id = self.procs[p_idx].1.identity;
        let retainer: Retainer = (st_id.deployment, st_id.scope, self.procs[p_idx].1.epoch);

        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                found_ids@.to_set() =~= spec_get_found(old(self).spec_view(), proc_id, keys@.to_set()),
                self.tensors@.len() == old(self).tensors@.len(),
                forall|j: int| 0 <= j < self.tensors@.len() ==> self.tensors@[j].0 == old(self).tensors@[j].0,
                forall|j: int| ti <= j < self.tensors@.len() ==> self.tensors@[j] == old(self).tensors@[j],
                forall|j: int| 0 <= j < ti ==> (#[trigger] self.tensors@[j]).1.spec_view() == (
                    if !spec_get_found(old(self).spec_view(), proc_id, keys@.to_set()).contains(self.tensors@[j].0) {
                        old(self).tensors@[j].1.spec_view()
                    } else {
                        SpecTensor {
                            retainers: old(self).tensors@[j].1.spec_view().retainers.insert(retainer),
                            writer: if mode == GetMode::Write && old(self).tensors@[j].1.spec_view().access == TensorAccess::Private { Some(proc_id) } else { old(self).tensors@[j].1.spec_view().writer },
                            standby: if old(self).tensors@[j].1.spec_view().access == TensorAccess::Private {
                                match mode {
                                    GetMode::Write => old(self).tensors@[j].1.spec_view().standby.remove(proc_id),
                                    GetMode::Standby => if old(self).tensors@[j].1.spec_view().writer != Some(proc_id) { old(self).tensors@[j].1.spec_view().standby.insert(proc_id) } else { old(self).tensors@[j].1.spec_view().standby },
                                    GetMode::Read => old(self).tensors@[j].1.spec_view().standby,
                                }
                            } else {
                                old(self).tensors@[j].1.spec_view().standby
                            },
                            wrote: if mode == GetMode::Write && old(self).tensors@[j].1.spec_view().access == TensorAccess::Private { old(self).tensors@[j].1.spec_view().wrote.insert(proc_id) } else { old(self).tensors@[j].1.spec_view().wrote },
                            ..old(self).tensors@[j].1.spec_view()
                        }
                    }),
                self.heads@ == old(self).heads@,
                self.deployments@ == old(self).deployments@,
                self.procs@ == old(self).procs@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
            decreases self.tensors@.len() - ti,
        {
            let id = self.tensors[ti].0;
            let mut in_found = false;
            let mut fi: usize = 0;
            while fi < found_ids.len()
                invariant
                    0 <= fi <= found_ids@.len(),
                    in_found <==> exists|m: int| 0 <= m < fi && found_ids@[m] == id,
                decreases found_ids@.len() - fi,
            {
                let cur = found_ids[fi];
                if cur.0 == id.0 && cur.1 == id.1 {
                    in_found = true;
                }
                fi += 1;
            }
            if in_found {
                set_ret_insert(&mut self.tensors[ti].1.retainers, retainer);
                match self.tensors[ti].1.access {
                    TensorAccess::Private => {
                        match mode {
                            GetMode::Write => {
                                set_u32_remove(&mut self.tensors[ti].1.standby, proc_id);
                                self.tensors[ti].1.writer = Some(proc_id);
                                set_u32_insert(&mut self.tensors[ti].1.wrote, proc_id);
                            }
                            GetMode::Standby => {
                                if self.tensors[ti].1.writer != Some(proc_id) {
                                    set_u32_insert(&mut self.tensors[ti].1.standby, proc_id);
                                }
                            }
                            GetMode::Read => {}
                        }
                    }
                    TensorAccess::Shared => {}
                }
            }
            proof {
                assert(in_found <==> found_ids@.to_set().contains(id));
            }
            ti += 1;
        }
        self.outputs.push_back(Output::Admitted);
        proof {
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(self.tensors@);
            assert(self.tensors@.map_values(|p: ((TensorKey, LocationId), TensorRecord)| p.0)
                =~= old(self).tensors@.map_values(|p: ((TensorKey, LocationId), TensorRecord)| p.0));
            assert(spec_get(old(self).spec_view(), self.spec_view(), proc_id, g_keys, mode)) by {
                let pre_s = old(self).spec_view();
                let post_s = self.spec_view();
                assert(post_s.tensors.dom() =~= pre_s.tensors.dom());
                assert forall|id: (TensorKey, LocationId)| pre_s.tensors.contains_key(id) implies
                    post_s.tensors[id] == (
                        if !g_found.contains(id) {
                            pre_s.tensors[id]
                        } else {
                            let t = pre_s.tensors[id];
                            SpecTensor {
                                retainers: t.retainers.insert(retainer),
                                writer: if mode == GetMode::Write && t.access == TensorAccess::Private { Some(proc_id) } else { t.writer },
                                standby: if t.access == TensorAccess::Private {
                                    match mode {
                                        GetMode::Write => t.standby.remove(proc_id),
                                        GetMode::Standby => if t.writer != Some(proc_id) { t.standby.insert(proc_id) } else { t.standby },
                                        GetMode::Read => t.standby,
                                    }
                                } else {
                                    t.standby
                                },
                                wrote: if mode == GetMode::Write && t.access == TensorAccess::Private { t.wrote.insert(proc_id) } else { t.wrote },
                                ..t
                            }
                        })
                by {
                    let j = choose|j: int| 0 <= j < self.tensors@.len() && self.tensors@[j].0 == id;
                    assert(self.tensors@[j].1.spec_view() == post_s.tensors[id]);
                    assert(old(self).tensors@[j].1.spec_view() == pre_s.tensors[id]);
                };
                assert(post_s.tensors =~= Map::new(
                    pre_s.tensors.dom(),
                    |id: (TensorKey, LocationId)| {
                        let t = pre_s.tensors[id];
                        if !g_found.contains(id) {
                            t
                        } else {
                            SpecTensor {
                                retainers: t.retainers.insert(retainer),
                                writer: if mode == GetMode::Write && t.access == TensorAccess::Private { Some(proc_id) } else { t.writer },
                                standby: if t.access == TensorAccess::Private {
                                    match mode {
                                        GetMode::Write => t.standby.remove(proc_id),
                                        GetMode::Standby => if t.writer != Some(proc_id) { t.standby.insert(proc_id) } else { t.standby },
                                        GetMode::Read => t.standby,
                                    }
                                } else {
                                    t.standby
                                },
                                wrote: if mode == GetMode::Write && t.access == TensorAccess::Private { t.wrote.insert(proc_id) } else { t.wrote },
                                ..t
                            }
                        }
                    }));
            };
            lemma_step_get_or_promote_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_promote(&mut self, proc_id: ProcId, key: TensorKey, location: LocationId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_promote(old(self).spec_view(), final(self).spec_view(), proc_id, key, location)
                || spec_promote_wait(old(self).spec_view(), final(self).spec_view(), proc_id, key, location)
                || final(self).spec_view() == old(self).spec_view(),
    {
        if !self.is_connected(proc_id) || !self.is_held(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnheldEpoch });
            return;
        }
        let t_idx = match self.find_tensor(key, location) {
            Some(i) => i,
            None => {
                self.outputs.push_back(Output::Refused { reason: Refusal::NotStandby });
                return;
            }
        };
        if !set_u32_contains(&self.tensors[t_idx].1.standby, proc_id)
            || !self.sees(proc_id, &self.tensors[t_idx].1)
        {
            self.outputs.push_back(Output::Refused { reason: Refusal::NotStandby });
            return;
        }
        if let Some(w) = self.tensors[t_idx].1.writer {
            let w_done = match self.find_proc(w) {
                Some(wi) => matches!(self.procs[wi].1.shoot, ShootState::Done),
                None => false,
            };
            if w != proc_id && !w_done {
                let w_scope = match self.find_proc(w) {
                    Some(wi) => Some(self.procs[wi].1.identity.scope),
                    None => None,
                };
                let p_scope = match self.find_proc(proc_id) {
                    Some(pi) => Some(self.procs[pi].1.identity.scope),
                    None => None,
                };
                if self.is_held(w) && self.is_connected(w) && w_scope != p_scope {
                    self.outputs.push_back(Output::Refused { reason: Refusal::BlockedByWriter });
                    return;
                }
                let mut victims: Vec<ProcId> = Vec::new();
                victims.push(w);
                self.mark_shooting(&victims);
                self.outputs.push_back(Output::ShootDown { victims });
                proof {
                    lemma_kv_dom_finite(old(self).procs@);
                    assert(victims@.to_set() =~= Set::empty().insert(w));
                    assert(self.spec_view().procs =~= Map::new(
                        old(self).spec_view().procs.dom(),
                        |q: ProcId| if q == w && old(self).spec_view().procs[q].shoot == ShootState::None {
                            SpecProc { shoot: ShootState::Killing, ..old(self).spec_view().procs[q] }
                        } else {
                            old(self).spec_view().procs[q]
                        }));
                    assert(spec_promote_wait(old(self).spec_view(), self.spec_view(), proc_id, key, location));
                    lemma_step_misc_preserves(old(self).spec_view(), self.spec_view());
                }
                return;
            }
        }
        self.tensors[t_idx].1.writer = Some(proc_id);
        set_u32_remove(&mut self.tensors[t_idx].1.standby, proc_id);
        set_u32_insert(&mut self.tensors[t_idx].1.wrote, proc_id);
        self.outputs.push_back(Output::Admitted);
        proof {
            lemma_kv_field_update(old(self).tensors@, self.tensors@, t_idx as int);
            let id = (key, location);
            let t0 = old(self).spec_view().tensors[id];
            assert(self.spec_view().tensors =~= old(self).spec_view().tensors.insert(
                id,
                SpecTensor {
                    writer: Some(proc_id),
                    standby: t0.standby.remove(proc_id),
                    wrote: t0.wrote.insert(proc_id),
                    ..t0
                },
            ));
            assert(spec_promote(old(self).spec_view(), self.spec_view(), proc_id, key, location));
            lemma_step_get_or_promote_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_release_write(&mut self, proc_id: ProcId, keys_set: &BTreeSet<TensorKey>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let keys = btreeset_u64_to_vec(keys_set);
        let ghost g_keys = keys@.to_set();
        if !self.is_connected(proc_id) {
            return;
        }
        let mut ti: usize = 0;
        while ti < self.tensors.len()
            invariant
                0 <= ti <= self.tensors@.len(),
                self.wf_struct(),
                self.tensors@.len() == old(self).tensors@.len(),
                forall|j: int| 0 <= j < self.tensors@.len() ==> self.tensors@[j].0 == old(self).tensors@[j].0,
                forall|j: int| ti <= j < self.tensors@.len() ==> self.tensors@[j] == old(self).tensors@[j],
                forall|j: int| 0 <= j < ti ==> (#[trigger] self.tensors@[j]).1.spec_view() == (
                    if keys@.to_set().contains(self.tensors@[j].0.0) && old(self).tensors@[j].1.spec_view().writer == Some(proc_id) {
                        SpecTensor { writer: None, wrote: old(self).tensors@[j].1.spec_view().wrote.remove(proc_id), ..old(self).tensors@[j].1.spec_view() }
                    } else {
                        old(self).tensors@[j].1.spec_view()
                    }),
                self.heads@ == old(self).heads@,
                self.deployments@ == old(self).deployments@,
                self.procs@ == old(self).procs@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
            decreases self.tensors@.len() - ti,
        {
            let k = self.tensors[ti].0.0;
            let in_k = set_u64_contains(&keys, k);
            if in_k && self.tensors[ti].1.writer == Some(proc_id) {
                self.tensors[ti].1.writer = None;
                set_u32_remove(&mut self.tensors[ti].1.wrote, proc_id);
            }
            ti += 1;
        }
        proof {
            lemma_kv_dom_finite(old(self).tensors@);
            lemma_kv_dom_finite(self.tensors@);
            assert(self.spec_view().tensors =~= Map::new(
                old(self).spec_view().tensors.dom(),
                |id: (TensorKey, LocationId)| {
                    let t = old(self).spec_view().tensors[id];
                    if g_keys.contains(id.0) && t.writer == Some(proc_id) {
                        SpecTensor { writer: None, wrote: t.wrote.remove(proc_id), ..t }
                    } else {
                        t
                    }
                },
            ));
            assert(spec_release_write(old(self).spec_view(), self.spec_view(), proc_id, g_keys));
            lemma_step_get_or_promote_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn apply_slot_vec(
        base: &Vec<((LocationId, ItemId), u64)>,
        gpu: LocationId,
        items: &Vec<(ItemId, u64)>,
    ) -> (res: Vec<((LocationId, ItemId), u64)>)
        requires
            slot_map_wf(base@),
            kv_unique(items@),
        ensures
            slot_map_wf(res@),
            slot_map_view(res@) =~= apply_slot_updates(slot_map_view(base@), gpu, item_map_nat_view(items@)),
    {
        let mut out = clone_slot_map(base);
        let mut i: usize = 0;
        while i < items.len()
            invariant
                0 <= i <= items@.len(),
                slot_map_wf(base@),
                kv_unique(items@),
                slot_map_wf(out@),
                forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(out@), slot) == (
                    if slot.0 == gpu && exists|j: int| 0 <= j < i && (#[trigger] items@[j]).0 == slot.1 {
                        let j = choose|j: int| 0 <= j < i && items@[j].0 == slot.1;
                        items@[j].1 as nat
                    } else {
                        map_slot_bytes(slot_map_view(base@), slot)
                    }
                ),
            decreases items@.len() - i,
        {
            let (it, b) = items[i];
            let ghost pre_out_view = slot_map_view(out@);
            slot_map_set(&mut out, (gpu, it), b);
            proof {
                assert forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(out@), slot) == (
                    if slot.0 == gpu && exists|j: int| 0 <= j < i + 1 && (#[trigger] items@[j]).0 == slot.1 {
                        let j = choose|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1;
                        items@[j].1 as nat
                    } else {
                        map_slot_bytes(slot_map_view(base@), slot)
                    }
                ) by {
                    if slot == (gpu, it) {
                        assert(items@[i as int].0 == slot.1);
                        let j = choose|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1;
                        assert(j == i as int);
                    } else {
                        assert(map_slot_bytes(slot_map_view(out@), slot) == map_slot_bytes(pre_out_view, slot));
                        if slot.0 == gpu && exists|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1 {
                            let j1 = choose|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1;
                            assert(j1 < i as int);
                            let j2 = choose|j: int| 0 <= j < i && items@[j].0 == slot.1;
                            assert(j1 == j2);
                        }
                    }
                };
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(base@);
            lemma_kv_dom_finite(items@);
            lemma_kv_dom_finite(out@);
            let target = apply_slot_updates(slot_map_view(base@), gpu, item_map_nat_view(items@));
            assert(slot_map_view(out@).dom() =~= target.dom()) by {
                assert forall|slot: (LocationId, ItemId)|
                    slot_map_view(out@).contains_key(slot) <==> target.contains_key(slot)
                by {
                    if slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1) {
                        let j = choose|j: int| 0 <= j < items@.len() && items@[j].0 == slot.1;
                        assert(map_slot_bytes(slot_map_view(out@), slot) == items@[j].1 as nat);
                        assert(item_map_nat_view(items@).dom().map(|x: ItemId| (gpu, x)).contains(slot));
                    }
                };
            };
            assert forall|slot: (LocationId, ItemId)| target.contains_key(slot) implies
                slot_map_view(out@)[slot] == target[slot]
            by {
                if slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1) {
                    let j = choose|j: int| 0 <= j < items@.len() && items@[j].0 == slot.1;
                    assert(map_slot_bytes(slot_map_view(out@), slot) == items@[j].1 as nat);
                } else {
                    assert(!(slot.0 == gpu && exists|j: int| 0 <= j < items@.len() && items@[j].0 == slot.1));
                    assert(map_slot_bytes(slot_map_view(out@), slot) == map_slot_bytes(slot_map_view(base@), slot));
                }
            };
        }
        out
    }

    spec fn spec_procs_map(procs: Seq<(ProcId, ProcState)>) -> Map<ProcId, SpecProc> {
        Map::new(kv_map(procs).dom(), |p: ProcId| kv_map(procs)[p].spec_view())
    }

    spec fn spec_limits_map(
        limits: Seq<((DeploymentId, LocationId, EpochId), u64)>,
    ) -> Map<(DeploymentId, LocationId, EpochId), nat> {
        Map::new(kv_map(limits).dom(), |k: (DeploymentId, LocationId, EpochId)| kv_map(limits)[k] as nat)
    }

    spec fn spec_lost_map(
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
    ) -> Map<Retainer, Map<(LocationId, ItemId), nat>> {
        Map::new(kv_map(lost).dom(), |r: Retainer| slot_map_view(kv_map(lost)[r]@))
    }

    fn clone_procs_with_res(
        procs: &Vec<(ProcId, ProcState)>,
        p_idx: usize,
        new_res: Vec<((LocationId, ItemId), u64)>,
    ) -> (res: Vec<(ProcId, ProcState)>)
        requires
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            (p_idx as int) < procs@.len(),
            slot_map_wf(new_res@),
        ensures
            kv_unique(res@),
            forall|i: int| 0 <= i < res@.len() ==> res@[i].1.wf(),
            Self::spec_procs_map(res@) == Self::spec_procs_map(procs@).insert(
                procs@[p_idx as int].0,
                SpecProc {
                    reservations: slot_map_view(new_res@),
                    ..procs@[p_idx as int].1.spec_view()
                },
            ),
            slot_map_view(new_res@).dom().finite(),
    {
        let mut out: Vec<(ProcId, ProcState)> = Vec::new();
        let mut i: usize = 0;
        let mut opt_res = Some(new_res);
        while i < procs.len()
            invariant
                0 <= i <= procs@.len(),
                kv_unique(procs@),
                forall|j: int| 0 <= j < procs@.len() ==> procs@[j].1.wf(),
                (p_idx as int) < procs@.len(),
                i <= p_idx ==> opt_res.is_some() && slot_map_wf(opt_res.unwrap()@) && opt_res.unwrap()@ == new_res@,
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> out@[j].0 == procs@[j].0,
                forall|j: int| 0 <= j < i && j != p_idx as int ==>
                    out@[j].1.spec_view() == procs@[j].1.spec_view(),
                i > p_idx ==> out@[p_idx as int].1.spec_view() == (SpecProc {
                    reservations: slot_map_view(new_res@),
                    ..procs@[p_idx as int].1.spec_view()
                }),
                forall|j: int| 0 <= j < i ==> out@[j].1.wf(),
            decreases procs@.len() - i,
        {
            let pid = procs[i].0;
            let st = &procs[i].1;
            let r_map = if i == p_idx {
                match opt_res.take() {
                    Some(v) => v,
                    None => {
                        proof { assert(false); }
                        Vec::new()
                    }
                }
            } else {
                clone_slot_map(&st.reservations)
            };
            out.push((pid, ProcState {
                identity: st.identity,
                lifecycle: st.lifecycle,
                epoch: st.epoch,
                claim: st.claim,
                alive: st.alive,
                shoot: st.shoot,
                reservations: r_map,
            }));
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(procs@);
            lemma_kv_dom_finite(out@);
            lemma_kv_dom_finite(new_res@);
            let pre_m = Self::spec_procs_map(procs@);
            let post_m = Self::spec_procs_map(out@);
            let pid0 = procs@[p_idx as int].0;
            let exp_m = pre_m.insert(
                pid0,
                SpecProc {
                    reservations: slot_map_view(new_res@),
                    ..procs@[p_idx as int].1.spec_view()
                },
            );
            assert(post_m =~= exp_m) by {
                assert forall|p: ProcId| post_m.contains_key(p) <==> exp_m.contains_key(p) by {
                    if post_m.contains_key(p) {
                        let j = choose|j: int| 0 <= j < out@.len() && out@[j].0 == p;
                        assert(procs@[j].0 == p);
                    }
                    if exp_m.contains_key(p) {
                        if p == pid0 {
                            assert(out@[p_idx as int].0 == p);
                        } else {
                            let j = choose|j: int| 0 <= j < procs@.len() && procs@[j].0 == p;
                            assert(out@[j].0 == p);
                        }
                    }
                };
                assert forall|p: ProcId| post_m.contains_key(p) implies post_m[p] == exp_m[p] by {
                    let j = choose|j: int| 0 <= j < out@.len() && out@[j].0 == p;
                    assert(kv_map(out@)[p] == out@[j].1);
                    assert(kv_map(procs@)[p] == procs@[j].1);
                    if p == pid0 {
                        assert(j == p_idx as int);
                    } else {
                        assert(j != p_idx as int);
                    }
                };
            };
        }
        out
    }

    fn build_reserve_limits(
        limits: &Vec<((DeploymentId, LocationId, EpochId), u64)>,
        d: DeploymentId,
        gpu: LocationId,
        ep: EpochId,
        limit: Option<u64>,
    ) -> (res: Vec<((DeploymentId, LocationId, EpochId), u64)>)
        requires
            kv_unique(limits@),
            forall|j: int| 0 <= j < limits@.len() ==> limits@[j].1 > 0,
        ensures
            kv_unique(res@),
            forall|j: int| 0 <= j < res@.len() ==> res@[j].1 > 0,
            Self::spec_limits_map(res@) == match limit {
                Some(nv) if nv > 0 => Self::spec_limits_map(limits@).insert((d, gpu, ep), nv as nat),
                _ => Self::spec_limits_map(limits@),
            },
    {
        let mut limits1: Vec<((DeploymentId, LocationId, EpochId), u64)> = Vec::new();
        let mut li: usize = 0;
        let mut lim_found = false;
        while li < limits.len()
            invariant
                0 <= li <= limits@.len(),
                kv_unique(limits@),
                forall|j: int| 0 <= j < limits@.len() ==> limits@[j].1 > 0,
                kv_unique(limits1@),
                forall|j: int| 0 <= j < limits1@.len() ==> limits1@[j].1 > 0,
                lim_found <==> exists|j: int| 0 <= j < li && limits@[j].0 == (d, gpu, ep),
                forall|k: (DeploymentId, LocationId, EpochId)| kv_dom(limits1@).contains(k) <==>
                    exists|j: int| 0 <= j < li && limits@[j].0 == k,
                forall|k: (DeploymentId, LocationId, EpochId)| kv_dom(limits1@).contains(k) ==>
                    kv_map(limits1@)[k] == (
                        if k == (d, gpu, ep) && matches!(limit, Some(v) if v > 0) {
                            limit.unwrap()
                        } else {
                            kv_map(limits@)[k]
                        }),
            decreases limits@.len() - li,
        {
            let (k, v) = limits[li];
            let next_v = if k.0 == d && k.1 == gpu && k.2 == ep {
                lim_found = true;
                match limit {
                    Some(nv) if nv > 0 => nv,
                    _ => v,
                }
            } else {
                v
            };
            proof {
                lemma_kv_dom_finite(limits1@);
                lemma_kv_dom_finite(limits@);
                assert(!kv_dom(limits1@).contains(k));
            }
            let ghost pre_l = limits1@;
            limits1.push((k, next_v));
            proof { lemma_kv_push_fresh(pre_l, k, next_v); }
            li += 1;
        }
        if !lim_found {
            if let Some(nv) = limit {
                if nv > 0 {
                    proof { lemma_kv_dom_finite(limits1@); }
                    let ghost pre_l = limits1@;
                    limits1.push(((d, gpu, ep), nv));
                    proof { lemma_kv_push_fresh(pre_l, (d, gpu, ep), nv); }
                }
            }
        }
        proof {
            lemma_kv_dom_finite(limits@);
            lemma_kv_dom_finite(limits1@);
            assert(Self::spec_limits_map(limits1@) =~= match limit {
                Some(nv) if nv > 0 => Self::spec_limits_map(limits@).insert((d, gpu, ep), nv as nat),
                _ => Self::spec_limits_map(limits@),
            });
        }
        limits1
    }

    fn build_reserve_lost(
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        retainer: Retainer,
        gpu: LocationId,
        items: &Vec<(ItemId, u64)>,
    ) -> (res: Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>)
        requires
            kv_unique(lost@),
            forall|j: int| 0 <= j < lost@.len() ==> slot_map_wf(lost@[j].1@) && lost@[j].1@.len() > 0,
            kv_unique(items@),
        ensures
            kv_unique(res@),
            forall|j: int| 0 <= j < res@.len() ==> slot_map_wf(res@[j].1@) && res@[j].1@.len() > 0,
            Self::spec_lost_map(res@) == {
                let pre_m = Self::spec_lost_map(lost@);
                if pre_m.contains_key(retainer) {
                    let kept = spec_reserve_lost_kept(pre_m[retainer], gpu, item_map_nat_view(items@));
                    if kept.dom().is_empty() { pre_m.remove(retainer) } else { pre_m.insert(retainer, kept) }
                } else {
                    pre_m
                }
            },
            forall|r: Retainer| #[trigger] Self::spec_lost_map(res@).contains_key(r) ==> {
                &&& Self::spec_lost_map(res@)[r].dom().finite()
                &&& forall|slot: (LocationId, ItemId)|
                    #[trigger] Self::spec_lost_map(res@)[r].contains_key(slot)
                        ==> Self::spec_lost_map(res@)[r][slot] > 0
            },
    {
        let mut lost1: Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)> = Vec::new();
        let mut oi: usize = 0;
        while oi < lost.len()
            invariant
                0 <= oi <= lost@.len(),
                kv_unique(lost@),
                forall|j: int| 0 <= j < lost@.len() ==> slot_map_wf(lost@[j].1@) && lost@[j].1@.len() > 0,
                kv_unique(items@),
                kv_unique(lost1@),
                forall|j: int| 0 <= j < lost1@.len() ==> slot_map_wf(lost1@[j].1@) && lost1@[j].1@.len() > 0,
                forall|r: Retainer| kv_dom(lost1@).contains(r) <==> (
                    exists|j: int| 0 <= j < oi && lost@[j].0 == r && (
                        r != retainer
                        || !spec_reserve_lost_kept(slot_map_view(lost@[j].1@), gpu, item_map_nat_view(items@)).dom().is_empty()
                    )
                ),
                forall|r: Retainer| kv_dom(lost1@).contains(r) ==>
                    slot_map_view(kv_map(lost1@)[r]@) =~= (
                        if r == retainer {
                            spec_reserve_lost_kept(slot_map_view(kv_map(lost@)[r]@), gpu, item_map_nat_view(items@))
                        } else {
                            slot_map_view(kv_map(lost@)[r]@)
                        }),
            decreases lost@.len() - oi,
        {
            let r = lost[oi].0;
            if r.0 == retainer.0 && r.1 == retainer.1 && r.2 == retainer.2 {
                let src = &lost[oi].1;
                let mut kept_slots: Vec<((LocationId, ItemId), u64)> = Vec::new();
                let mut si: usize = 0;
                while si < src.len()
                    invariant
                        0 <= si <= src@.len(),
                        slot_map_wf(src@),
                        kv_unique(items@),
                        slot_map_wf(kept_slots@),
                        forall|slot: (LocationId, ItemId)| kv_dom(kept_slots@).contains(slot) <==> (
                            exists|m: int| 0 <= m < si && src@[m].0 == slot
                                && !(slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1))
                        ),
                        forall|slot: (LocationId, ItemId)| kv_dom(kept_slots@).contains(slot) ==>
                            kv_map(kept_slots@)[slot] == kv_map(src@)[slot],
                    decreases src@.len() - si,
                {
                    let (slot, b) = src[si];
                    let mut in_items = false;
                    let mut ii: usize = 0;
                    while ii < items.len()
                        invariant
                            0 <= ii <= items@.len(),
                            in_items <==> exists|m: int| 0 <= m < ii && items@[m].0 == slot.1,
                        decreases items@.len() - ii,
                    {
                        if items[ii].0 == slot.1 {
                            in_items = true;
                        }
                        ii += 1;
                    }
                    proof {
                        lemma_kv_dom_finite(items@);
                        if in_items {
                            let m = choose|m: int| 0 <= m < items@.len() && items@[m].0 == slot.1;
                            assert(kv_dom(items@).contains(slot.1));
                        }
                        if item_map_nat_view(items@).contains_key(slot.1) {
                            let m = choose|m: int| 0 <= m < items@.len() && items@[m].0 == slot.1;
                            assert(in_items);
                        }
                        assert(in_items <==> item_map_nat_view(items@).contains_key(slot.1));
                    }
                    if !(slot.0 == gpu && in_items) {
                        proof {
                            lemma_kv_dom_finite(kept_slots@);
                            lemma_kv_dom_finite(src@);
                            assert(!kv_dom(kept_slots@).contains(slot));
                        }
                        let ghost pre_ks = kept_slots@;
                        kept_slots.push((slot, b));
                        proof { lemma_kv_push_fresh(pre_ks, slot, b); }
                    }
                    si += 1;
                }
                proof {
                    lemma_kv_dom_finite(src@);
                    lemma_kv_dom_finite(kept_slots@);
                    lemma_kv_dom_finite(lost@);
                    lemma_kv_dom_finite(lost1@);
                    assert(slot_map_view(kept_slots@) =~= spec_reserve_lost_kept(slot_map_view(src@), gpu, item_map_nat_view(items@)));
                }
                if !kept_slots.is_empty() {
                    proof {
                        lemma_kv_dom_finite(kept_slots@);
                        assert(slot_map_view(kept_slots@).contains_key(kept_slots@[0].0));
                    }
                    let ghost pre_l = lost1@;
                    lost1.push((r, kept_slots));
                    proof { lemma_kv_push_fresh(pre_l, r, kept_slots); }
                } else {
                    proof {
                        assert(slot_map_view(kept_slots@).dom() =~= Set::empty());
                    }
                }
            } else {
                let copy = clone_slot_map(&lost[oi].1);
                proof {
                    lemma_kv_dom_finite(lost@);
                    lemma_kv_dom_finite(lost1@);
                    assert(!kv_dom(lost1@).contains(r));
                }
                let ghost pre_l = lost1@;
                lost1.push((r, copy));
                proof { lemma_kv_push_fresh(pre_l, r, copy); }
            }
            oi += 1;
        }
        proof {
            lemma_kv_dom_finite(lost@);
            lemma_kv_dom_finite(lost1@);
            let pre_m = Self::spec_lost_map(lost@);
            let exp_m = if pre_m.contains_key(retainer) {
                let kept = spec_reserve_lost_kept(pre_m[retainer], gpu, item_map_nat_view(items@));
                if kept.dom().is_empty() { pre_m.remove(retainer) } else { pre_m.insert(retainer, kept) }
            } else {
                pre_m
            };
            assert(Self::spec_lost_map(lost1@) =~= exp_m);
            assert forall|r: Retainer| #[trigger] Self::spec_lost_map(lost1@).contains_key(r) implies {
                &&& Self::spec_lost_map(lost1@)[r].dom().finite()
                &&& forall|slot: (LocationId, ItemId)|
                    #[trigger] Self::spec_lost_map(lost1@)[r].contains_key(slot)
                        ==> Self::spec_lost_map(lost1@)[r][slot] > 0
            } by {
                let j = choose|j: int| 0 <= j < lost1@.len() && lost1@[j].0 == r;
                lemma_kv_dom_finite(lost1@[j].1@);
            };
        }
        lost1
    }

    fn has_positive_item(items: &Vec<(ItemId, u64)>) -> (res: bool)
        requires
            kv_unique(items@),
        ensures
            res <==> exists|it: ItemId|
                #[trigger] item_map_nat_view(items@).contains_key(it)
                && item_map_nat_view(items@)[it] > 0,
            item_map_nat_view(items@).dom().finite(),
    {
        let mut any_pos = false;
        let mut ii: usize = 0;
        while ii < items.len()
            invariant
                0 <= ii <= items@.len(),
                any_pos <==> exists|m: int| 0 <= m < ii && items@[m].1 > 0,
            decreases items@.len() - ii,
        {
            if items[ii].1 > 0 {
                any_pos = true;
            }
            ii += 1;
        }
        proof {
            lemma_kv_dom_finite(items@);
            let g_items = item_map_nat_view(items@);
            if any_pos {
                let m = choose|m: int| 0 <= m < items@.len() && items@[m].1 > 0;
                assert(g_items.contains_key(items@[m].0) && g_items[items@[m].0] == items@[m].1 as nat);
            }
            if exists|it: ItemId| #[trigger] g_items.contains_key(it) && g_items[it] > 0 {
                let it = choose|it: ItemId| #[trigger] g_items.contains_key(it) && g_items[it] > 0;
                let m = choose|m: int| 0 <= m < items@.len() && items@[m].0 == it;
                assert(items@[m].1 > 0);
            }
        }
        any_pos
    }

    fn do_reserve(
        &mut self,
        proc_id: ProcId,
        gpu: LocationId,
        limit: Option<u64>,
        items_map: &BTreeMap<ItemId, u64>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let items = btreemap_u8_u64_to_vec(items_map);
        let ghost g_items = item_map_nat_view(items@);
        let ghost g_lim = match limit { Some(v) => Some(v as nat), None => None };

        if !self.is_connected(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::UnknownProcess });
            return;
        }
        if !self.is_current(proc_id) {
            self.outputs.push_back(Output::Refused { reason: Refusal::StaleClaim });
            return;
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let scope = self.procs[p_idx].1.identity.scope;
        let ep = self.procs[p_idx].1.epoch;
        let retainer: Retainer = (d, scope, ep);

        let limits1 = Self::build_reserve_limits(&self.limits, d, gpu, ep, limit);
        let new_res = Self::apply_slot_vec(&self.procs[p_idx].1.reservations, gpu, &items);
        let procs1 = Self::clone_procs_with_res(&self.procs, p_idx, new_res);
        let lost1 = Self::build_reserve_lost(&self.lost, retainer, gpu, &items);

        let ghost cand_spec = DeviceStorageSpec {
            limits: Self::spec_limits_map(limits1@),
            procs: Self::spec_procs_map(procs1@),
            lost: Self::spec_lost_map(lost1@),
            ..self.spec_view()
        };
        proof {
            let pre_s = self.spec_view();
            assert(Self::spec_limits_map(self.limits@) =~= pre_s.limits);
            assert(Self::spec_procs_map(self.procs@) =~= pre_s.procs);
            assert(Self::spec_lost_map(self.lost@) =~= pre_s.lost);
            assert(pre_s.deployments.contains_key(d)) by {
                if !pre_s.deployments.contains_key(d) {
                    assert(pre_s.dep_of(d).claim == 0);
                }
            };
            assert(cand_spec.proc_inv());
            assert(cand_spec.dep_and_quota_inv());
        }

        if let Some(lim) = Self::limit_in(&limits1, d, gpu) {
            match self.usage_checked_with(d, gpu, &procs1, &lost1, &self.ts_reservations, Ghost(cand_spec)) {
                Some(u1) if u1 <= lim => {}
                _ => {
                    self.outputs.push_back(Output::Refused { reason: Refusal::QuotaExceeded });
                    return;
                }
            }
        }

        self.limits = limits1;
        self.procs = procs1;
        self.lost = lost1;
        let any_pos = Self::has_positive_item(&items);
        if any_pos {
            set_de_remove(&mut self.weights_only, (d, ep));
        }
        self.outputs.push_back(Output::Admitted);
        proof {
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(post_s.limits =~= cand_spec.limits);
            assert(post_s.procs =~= cand_spec.procs);
            assert(post_s.lost =~= cand_spec.lost);
            assert(post_s.usage(d, gpu) == cand_spec.usage(d, gpu)) by {
                assert(post_s.storages_of(d, gpu) =~= cand_spec.storages_of(d, gpu));
                assert forall|sc: ScopeId, e0: EpochId, it: ItemId|
                    post_s.worker_res_values(d, gpu, sc, e0, it) =~= cand_spec.worker_res_values(d, gpu, sc, e0, it)
                by {};
                lemma_same_usage_if_same_res_and_sto(cand_spec, post_s, d, gpu);
            };
            assert(post_s.fits(d, gpu));
            assert(spec_reserve(pre_s, post_s, proc_id, gpu, g_lim, g_items));
            lemma_step_reserve_preserves(pre_s, post_s, proc_id, gpu, g_lim, g_items);
        }
    }

    fn do_ts_reserve(&mut self, gpu: LocationId, items_map: &BTreeMap<ItemId, u64>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_view() == old(self).spec_view()
                || spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        let items = btreemap_u8_u64_to_vec(items_map);
        let ghost g_items = item_map_nat_view(items@);
        let ts1 = Self::apply_slot_vec(&self.ts_reservations, gpu, &items);

        let ghost res1_map = slot_map_view(ts1@);
        let ghost cand_spec = DeviceStorageSpec {
            ts: SpecTs {
                up: ts1@.len() > 0,
                conn: ts1@.len() > 0,
                alive: ts1@.len() > 0,
                res: res1_map,
            },
            ..self.spec_view()
        };
        proof {
            lemma_kv_dom_finite(ts1@);
            assert(cand_spec.proc_inv());
            assert(cand_spec.dep_and_quota_inv());
        }

        let mut di: usize = 0;
        while di < self.deployments.len()
            invariant
                0 <= di <= self.deployments@.len(),
                self.inv(),
                self.spec_view() == old(self).spec_view(),
                self.deployments@ == old(self).deployments@,
                self.procs@ == old(self).procs@,
                self.lost@ == old(self).lost@,
                self.tensors@ == old(self).tensors@,
                self.storages@ == old(self).storages@,
                self.limits@ == old(self).limits@,
                self.heads@ == old(self).heads@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.outputs == old(self).outputs,
                slot_map_wf(ts1@),
                cand_spec == (DeviceStorageSpec {
                    ts: SpecTs {
                        up: ts1@.len() > 0,
                        conn: ts1@.len() > 0,
                        alive: ts1@.len() > 0,
                        res: res1_map,
                    },
                    ..old(self).spec_view()
                }),
                res1_map == slot_map_view(ts1@),
                res1_map == apply_slot_updates(old(self).spec_view().ts.res, gpu, item_map_nat_view(items@)),
                cand_spec.proc_inv(),
                cand_spec.dep_and_quota_inv(),
                forall|j: int| 0 <= j < di ==> cand_spec.fits(self.deployments@[j].0, gpu),
            decreases self.deployments@.len() - di,
        {
            let d = self.deployments[di].0;
            if let Some(lim) = self.limit(d, gpu) {
                match self.usage_checked_with(d, gpu, &self.procs, &self.lost, &ts1, Ghost(cand_spec)) {
                    Some(u1) if u1 <= lim => {}
                    _ => {
                        self.outputs.push_back(Output::Refused { reason: Refusal::QuotaExceeded });
                        return;
                    }
                }
            }
            di += 1;
        }
        self.ts_reservations = ts1;
        self.outputs.push_back(Output::Admitted);
        proof {
            lemma_kv_dom_finite(self.deployments@);
            lemma_kv_dom_finite(self.ts_reservations@);
            lemma_kv_dom_finite(items@);
            assert(self.spec_view() == cand_spec);
            assert forall|d: DeploymentId| self.spec_view().fits(d, gpu) by {
                assert forall|e: EpochId|
                    #[trigger] self.spec_view().limits.contains_key((d, gpu, e))
                    && self.spec_view().limits[(d, gpu, e)] > 0
                implies self.spec_view().usage(d, gpu) <= self.spec_view().limits[(d, gpu, e)] by {
                    assert(self.spec_view().deployments.contains_key(d));
                    let j = choose|j: int| 0 <= j < self.deployments@.len() && self.deployments@[j].0 == d;
                    assert(cand_spec.fits(self.deployments@[j].0, gpu));
                };
            };
            assert(res1_map.dom().is_empty() <==> self.ts_reservations@.len() == 0) by {
                if self.ts_reservations@.len() > 0 {
                    assert(res1_map.dom().contains(self.ts_reservations@[0].0));
                }
            };
            assert(spec_ts_reserve(old(self).spec_view(), self.spec_view(), gpu, g_items));
            lemma_step_ts_reserve_or_reset_preserves(old(self).spec_view(), self.spec_view());
        }
    }

    fn do_ts_reset(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_ts_reset(old(self).spec_view(), final(self).spec_view()),
    {
        self.ts_reservations.clear();
        proof {
            lemma_kv_dom_finite(self.ts_reservations@);
            assert(slot_map_view(self.ts_reservations@) =~= Map::empty());
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(post_s.tasks =~= Map::new(
                pre_s.tasks.dom(),
                |t: u64| SpecTask {
                    inflight: false,
                    st: if pre_s.tasks[t].st == SpecTaskState::Run || pre_s.tasks[t].st == SpecTaskState::Lost {
                        SpecTaskState::Done
                    } else {
                        pre_s.tasks[t].st
                    },
                    ..pre_s.tasks[t]
                },
            ));
            assert(spec_ts_reset(pre_s, post_s));
            lemma_step_ts_reserve_or_reset_preserves(pre_s, post_s);
        }
    }
}

impl Machine for DeviceStorage {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf_struct() && self.spec_view().spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        let s0 = pre.spec_view();
        let s1 = post.spec_view();
        s1 == s0 || spec_next(s0, s1)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            Input::HeadConnect { head, deployment } => self.do_head_connect(head, deployment),
            Input::HeadDisconnect { head } => self.do_head_disconnect(head),
            Input::Claim {
                head,
                claimant,
                scopes,
                epoch,
                retire,
            } => self.do_claim(head, claimant, &scopes, epoch, &retire),
            Input::Unclaim {
                head,
                epoch,
                scopes,
            } => self.do_unclaim(head, epoch, &scopes),
            Input::Publish { head, epochs } => self.do_publish(head, &epochs),
            Input::KeepWeights {
                head,
                epochs,
                keep_exclusive,
            } => self.do_keep_weights(head, &epochs, &keep_exclusive),
            Input::LaunchProc {
                proc_id,
                identity,
                epoch,
                claim,
            } => self.do_launch_proc(proc_id, identity, epoch, claim),
            Input::ConnectProc { proc_id } => self.do_connect_proc(proc_id),
            Input::ProcDied { proc_id } => self.do_proc_died(proc_id),
            Input::DisconnectProc { proc_id } => self.do_disconnect_proc(proc_id),
            Input::ShootDone { proc_id } => self.do_shoot_done(proc_id),
            Input::Put {
                proc_id,
                key,
                access,
                storage,
                location,
                size,
            } => self.do_put(proc_id, key, access, storage, location, size),
            Input::Get {
                proc_id,
                keys,
                mode,
            } => self.do_get(proc_id, keys, mode),
            Input::Promote {
                proc_id,
                key,
                location,
            } => self.do_promote(proc_id, key, location),
            Input::ReleaseWrite { proc_id, keys } => self.do_release_write(proc_id, &keys),
            Input::Reserve {
                proc_id,
                gpu,
                limit,
                items,
            } => self.do_reserve(proc_id, gpu, limit, &items),
            Input::TransferServerReserve { gpu, items } => self.do_ts_reserve(gpu, &items),
            Input::TransferServerReset => self.do_ts_reset(),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!
