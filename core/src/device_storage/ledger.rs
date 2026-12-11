//! The ledger's representation: tensors and storages in hash maps, with the indexes that keep
//! every input of the machine O(1) amortized in the number of tensors.
//!
//! - `members[s]`: the tensors that lie in storage `s`, so a storage is released with its last
//!   tensor without a scan.
//! - `retained[(d, ep)][(sc, a)]`: the tensors retainer `(d, sc, ep)` retains, by access `a` (0
//!   read-only, 1 exclusive), grouped by `(deployment, epoch)` so an epoch's retirement, an
//!   unclaim, a weights-only retention, a worker's `Retain`, or move planning visits only the
//!   relevant `(deployment, epoch)` bucket without scanning unrelated deployments or epochs.
//! - `refs[p]`: the tensors that name process `p` as writer, standby or past writer, so a fence's
//!   end, a claim's victims and a prune visit only those.
//! - `bytes[(d, g)]`: the bytes of the storages `d` owns at `g`, the storage part of a quota.
//! - `pending`: the allocations no tensor lies in yet.
//!
//! Each index is stated against the spec's maps (`ledger_ok`), and every change of a tensor or
//! a storage goes through one of the helpers here, which keep `ledger_ok`. While a backend
//! tracks changes (`tracking`), each helper also notes the storage it changed, or the storage of
//! the tensor it changed, in `changed`: the backend's own figures derived from storages and
//! their tensors (the Storage Server's quota entries) are recounted from those alone.

use vstd::prelude::*;

use crate::collections::{DenseMap, TableKey};

use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// The access bit a tensor is indexed under in `retained`.
pub(crate) open spec fn access_bit(a: TensorAccess) -> u8 {
    match a {
        TensorAccess::Shared => 0u8,
        TensorAccess::Private => 1u8,
    }
}

pub(crate) fn access_bit_of(a: TensorAccess) -> (res: u8)
    ensures
        res == access_bit(a),
{
    match a {
        TensorAccess::Shared => 0,
        TensorAccess::Private => 1,
    }
}

/// The sets an index holds, by key.
pub(crate) open spec fn index_view<K: TableKey>(m: DenseMap<K, DenseMap<TensorId, ()>>) -> Map<K, Set<TensorId>> {
    Map::new(m.dom_spec(), |k: K| m.map_view()[k].dom_spec())
}

/// Every set of an index is a well-formed map.
pub(crate) open spec fn index_wf<K: TableKey>(m: DenseMap<K, DenseMap<TensorId, ()>>) -> bool {
    &&& m.wf()
    &&& forall|k: K| #[trigger] m.dom_spec().contains(k) ==> m.map_view()[k].wf()
}

/// Whether index `ix` holds `x` under `k`.
pub(crate) open spec fn index_has<K>(ix: Map<K, Set<TensorId>>, k: K, x: TensorId) -> bool {
    ix.contains_key(k) && ix[k].contains(x)
}

/// Every bucket of the two-level `retained` index is a well-formed scope/access index.
pub(crate) open spec fn retained_wf(
    m: RetainedIndex,
) -> bool {
    &&& m.wf()
    &&& forall|de: (DeploymentId, EpochId)| #[trigger] m.dom_spec().contains(de) ==>
        index_wf(m.map_view()[de])
}

/// The finite set of flattened `(retainer, access_bit)` keys present in two-level `retained`.
#[verifier::opaque]
pub(crate) open spec fn retained_dom(
    m: RetainedIndex,
) -> Set<(Retainer, u8)> {
    m.dom_spec().map(|de: (DeploymentId, EpochId)|
        m.map_view()[de].dom_spec().map(|sa: (ScopeId, u8)| ((de.0, sa.0, de.1), sa.1))
    ).flatten()
}

/// The flattened retainer/access view of the two-level `retained` index.
pub(crate) open spec fn retained_view(
    m: RetainedIndex,
) -> Map<(Retainer, u8), Set<TensorId>> {
    Map::new(
        retained_dom(m),
        |k: (Retainer, u8)| m.map_view()[(k.0.0, k.0.2)].map_view()[(k.0.1, k.1)].dom_spec(),
    )
}

/// Membership in `retained_dom(m)` is equivalent to two-level membership in `m`.
pub(crate) proof fn lemma_retained_dom_iff(
    m: RetainedIndex,
    k: (Retainer, u8),
)
    ensures
        retained_view(m).contains_key(k) <==> (
            m.dom_spec().contains((k.0.0, k.0.2))
            && m.map_view()[(k.0.0, k.0.2)].dom_spec().contains((k.0.1, k.1))
        ),
{
    reveal(retained_dom);
    let de = (k.0.0, k.0.2);
    let sa = (k.0.1, k.1);
    let outer = m.dom_spec().map(|d: (DeploymentId, EpochId)|
        m.map_view()[d].dom_spec().map(|s: (ScopeId, u8)| ((d.0, s.0, d.1), s.1))
    );
    if retained_dom(m).contains(k) {
        let inner = choose|inner: Set<(Retainer, u8)>| outer.contains(inner) && inner.contains(k);
        let d = choose|d: (DeploymentId, EpochId)| m.dom_spec().contains(d)
            && inner == m.map_view()[d].dom_spec().map(|s: (ScopeId, u8)| ((d.0, s.0, d.1), s.1));
        let s = choose|s: (ScopeId, u8)| m.map_view()[d].dom_spec().contains(s) && ((d.0, s.0, d.1), s.1) == k;
        assert(d == de && s == sa);
    }
    if m.dom_spec().contains(de) && m.map_view()[de].dom_spec().contains(sa) {
        let inner = m.map_view()[de].dom_spec().map(|s: (ScopeId, u8)| ((de.0, s.0, de.1), s.1));
        assert(outer.contains(inner));
        assert(inner.contains(k));
        assert(retained_dom(m).contains(k));
    }
}

/// The tensors that lie in each storage, as [`LedgerIndexes::members`] indexes them.
pub(crate) open spec fn members_view(
    m: DenseMap<StorageId, DenseMap<TensorId, ()>>,
) -> Map<StorageId, Set<TensorId>> {
    index_view(m)
}

/// A counter's value, 0 when absent.
pub(crate) open spec fn count_of(m: Map<(DeploymentId, LocationId), u64>, k: (DeploymentId, LocationId)) -> nat {
    if m.contains_key(k) { m[k] as nat } else { 0 }
}

/// The storages `d` owns at `g` (`storages_of` of the spec, over a map of storages).
pub(crate) open spec fn owned(stos: Map<StorageId, SpecStorage>, d: DeploymentId, g: LocationId) -> Set<StorageId> {
    stos.dom().filter(|s: StorageId| stos[s].location == g && stos[s].owner == d)
}

/// The bytes of the storages `d` owns at `g` (`storage_bytes` of the spec).
pub(crate) open spec fn owned_bytes(stos: Map<StorageId, SpecStorage>, d: DeploymentId, g: LocationId) -> nat {
    set_sum(owned(stos, d, g), |s: StorageId| stos[s].size)
}

/// The indexes agree with the tensors and storages they index.
pub(crate) open spec fn ledger_ok(
    tens: Map<TensorId, SpecTensor>,
    stos: Map<StorageId, SpecStorage>,
    members: Map<StorageId, Set<TensorId>>,
    retained: Map<(Retainer, u8), Set<TensorId>>,
    refs: Map<ProcId, Set<TensorId>>,
    bytes: Map<(DeploymentId, LocationId), u64>,
    pending: Set<StorageId>,
    locations: Seq<LocationId>,
    next: u64,
) -> bool {
    &&& members.dom() == stos.dom()
    &&& forall|id: TensorId| #[trigger] tens.contains_key(id) ==> {
        &&& stos.contains_key(tens[id].storage)
        &&& members[tens[id].storage].contains(id)
        &&& locations.contains(id.1)
    }
    &&& forall|s: StorageId, x: TensorId| #[trigger] members[s].contains(x) && members.contains_key(s) ==>
        tens.contains_key(x) && tens[x].storage == s
    &&& forall|k: (Retainer, u8), x: TensorId| #[trigger] index_has(retained, k, x) ==>
        tens.contains_key(x) && tens[x].retainers.contains(k.0) && access_bit(tens[x].access) == k.1
    &&& forall|x: TensorId, r: Retainer| tens.contains_key(x) && #[trigger] tens[x].retainers.contains(r) ==>
        index_has(retained, (r, access_bit(tens[x].access)), x)
    &&& forall|p: ProcId, x: TensorId| #[trigger] index_has(refs, p, x) ==>
        tens.contains_key(x) && tensor_refers(tens[x], p)
    &&& forall|x: TensorId, p: ProcId| tens.contains_key(x) && #[trigger] tensor_refers(tens[x], p) ==>
        index_has(refs, p, x)
    &&& forall|k: (DeploymentId, LocationId)| #[trigger] bytes.contains_key(k) ==> bytes[k] > 0
    &&& forall|d: DeploymentId, g: LocationId|
        #![trigger count_of(bytes, (d, g))]
        #![trigger owned_bytes(stos, d, g)]
        count_of(bytes, (d, g)) == owned_bytes(stos, d, g)
    &&& forall|s: StorageId| #[trigger] pending.contains(s) ==> stos.contains_key(s) && stos[s].pending()
    &&& forall|s: StorageId| #[trigger] stos.contains_key(s) && stos[s].pending() ==> pending.contains(s)
    &&& forall|s: StorageId| #[trigger] stos.contains_key(s) ==> s < next
}

impl LedgerIndexes {
    pub(crate) open spec fn wf(&self) -> bool {
        &&& retained_wf(self.retained)
        &&& index_wf(self.refs)
        &&& index_wf(self.members)
        &&& self.bytes.wf()
        &&& self.pending.wf()
    }
}

impl DeviceStorage {
    /// The ledger's maps and indexes are well formed and agree (`ledger_ok`).
    pub(crate) open spec fn wf_ledger(&self) -> bool {
        &&& self.tensors.wf()
        &&& forall|id: TensorId| #[trigger] self.tensors.dom_spec().contains(id) ==> self.tensors.map_view()[id].wf()
        &&& self.storages.wf()
        &&& self.indexes.wf()
        &&& self.changes.wf()
        &&& ledger_ok(
            tensors_view(self.tensors),
            storages_view(self.storages),
            members_view(self.indexes.members),
            retained_view(self.indexes.retained),
            index_view(self.indexes.refs),
            self.indexes.bytes.map_view(),
            self.indexes.pending.dom_spec(),
            self.devices.locations@,
            self.next_storage,
        )
    }

    /// Every field but the ledger and the output queue is as in `other`.
    pub(crate) open spec fn same_small_but_outputs(&self, other: &DeviceStorage) -> bool {
        &&& self.heads@ == other.heads@
        &&& self.deployments@ == other.deployments@
        &&& self.procs@ == other.procs@
        &&& self.limits@ == other.limits@
        &&& self.lost@ == other.lost@
        &&& self.weights_only@ == other.weights_only@
        &&& self.ts_reservations@ == other.ts_reservations@
        &&& self.devices.same(&other.devices)
        &&& self.sessions@ == other.sessions@
    }

    /// The ledger and the outputs are as in `other`.
    pub(crate) open spec fn same_small_but_lists(&self, other: &DeviceStorage) -> bool {
        &&& self.tensors == other.tensors
        &&& self.storages == other.storages
        &&& self.indexes == other.indexes
        &&& self.changes == other.changes
        &&& self.next_storage == other.next_storage
        &&& self.devices.same(&other.devices)
        &&& self.sessions@ == other.sessions@
    }

    /// Every field but the ledger and the processes is as in `other`.
    pub(crate) open spec fn same_small_but_procs(&self, other: &DeviceStorage) -> bool {
        &&& self.heads@ == other.heads@
        &&& self.deployments@ == other.deployments@
        &&& self.limits@ == other.limits@
        &&& self.lost@ == other.lost@
        &&& self.weights_only@ == other.weights_only@
        &&& self.ts_reservations@ == other.ts_reservations@
        &&& self.devices.same(&other.devices)
        &&& self.sessions@ == other.sessions@
        &&& self.outputs.view() == other.outputs.view()
        &&& self.outputs.wf() == other.outputs.wf()
    }

    /// Every field but the ledger is as in `other`.
    pub(crate) open spec fn same_small(&self, other: &DeviceStorage) -> bool {
        &&& self.heads@ == other.heads@
        &&& self.deployments@ == other.deployments@
        &&& self.procs@ == other.procs@
        &&& self.limits@ == other.limits@
        &&& self.lost@ == other.lost@
        &&& self.weights_only@ == other.weights_only@
        &&& self.ts_reservations@ == other.ts_reservations@
        &&& self.devices.same(&other.devices)
        &&& self.sessions@ == other.sessions@
        &&& self.outputs.view() == other.outputs.view()
        &&& self.outputs.wf() == other.outputs.wf()
    }
}

// ===========================================================================
// Index sets
// ===========================================================================

/// Adds `x` to the set `ix` holds under `k` in place without leaving hash tombstones.
pub(crate) fn index_add<K: TableKey + Copy>(ix: &mut DenseMap<K, DenseMap<TensorId, ()>>, k: K, x: TensorId)
    requires
        index_wf(*old(ix)),
    ensures
        index_wf(*final(ix)),
        forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*final(ix)), kk, y) <==> (
            index_has(index_view(*old(ix)), kk, y) || (kk == k && y == x)),
{
    let ghost pre = *ix;
    match ix.find(&k) {
        Some(idx) => {
            let mut inner: DenseMap<TensorId, ()> = DenseMap::new();
            ix.swap_val(idx, &mut inner);
            let ghost inner0 = inner;
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(pre.dom_spec().contains(k));
                assert(inner0 == pre.map_view()[k]);
                assert(inner0.wf());
            }
            inner.insert(x, ());
            let ghost inner1 = inner;
            ix.swap_val(idx, &mut inner);
            proof {
                assert(ix.map_view() =~= pre.map_view().insert(k, inner1));
                assert(ix.map_view().dom() =~= ix.dom_spec());
                assert(inner1.map_view().dom() =~= inner1.dom_spec());
                assert(inner0.map_view().dom() =~= inner0.dom_spec());
                assert(inner1.dom_spec() =~= inner0.dom_spec().insert(x));
                assert forall|kk: K| #[trigger] ix.dom_spec().contains(kk) implies ix.map_view()[kk].wf() by {
                    if kk != k {
                        assert(pre.dom_spec().contains(kk));
                    }
                };
                assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                    index_has(index_view(pre), kk, y) || (kk == k && y == x)) by {
                    if kk == k {
                        assert(index_view(*ix)[k] == inner1.dom_spec());
                        assert(index_view(pre)[k] == inner0.dom_spec());
                    }
                };
            }
        }
        None => {
            let mut inner: DenseMap<TensorId, ()> = DenseMap::new();
            inner.insert(x, ());
            let ghost inner1 = inner;
            ix.insert(k, inner);
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(ix.map_view() =~= pre.map_view().insert(k, inner1));
                assert(ix.map_view().dom() =~= ix.dom_spec());
                assert(inner1.map_view().dom() =~= inner1.dom_spec());
                assert(inner1.dom_spec() =~= Set::<TensorId>::empty().insert(x));
                assert forall|kk: K| #[trigger] ix.dom_spec().contains(kk) implies ix.map_view()[kk].wf() by {
                    if kk != k {
                        assert(pre.dom_spec().contains(kk));
                    }
                };
                assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                    index_has(index_view(pre), kk, y) || (kk == k && y == x)) by {
                    if kk == k {
                        assert(index_view(*ix)[k] == inner1.dom_spec());
                    }
                };
            }
        }
    }
}

/// Takes `x` out of the set `ix` holds under `k` in place; a set left empty goes with its key.
pub(crate) fn index_del<K: TableKey + Copy>(ix: &mut DenseMap<K, DenseMap<TensorId, ()>>, k: K, x: TensorId)
    requires
        index_wf(*old(ix)),
    ensures
        index_wf(*final(ix)),
        forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*final(ix)), kk, y) <==> (
            index_has(index_view(*old(ix)), kk, y) && !(kk == k && y == x)),
{
    let ghost pre = *ix;
    match ix.find(&k) {
        Some(idx) => {
            let mut inner: DenseMap<TensorId, ()> = DenseMap::new();
            ix.swap_val(idx, &mut inner);
            let ghost inner0 = inner;
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(pre.dom_spec().contains(k));
                assert(inner0 == pre.map_view()[k]);
                assert(inner0.wf());
            }
            inner.remove(&x);
            let ghost inner1 = inner;
            proof {
                assert(inner1.map_view().dom() =~= inner1.dom_spec());
                assert(inner0.map_view().dom() =~= inner0.dom_spec());
                assert(inner1.dom_spec() =~= inner0.dom_spec().remove(x));
            }
            if !inner.is_empty() {
                ix.swap_val(idx, &mut inner);
                proof {
                    assert(ix.map_view() =~= pre.map_view().insert(k, inner1));
                    assert(ix.map_view().dom() =~= ix.dom_spec());
                    assert forall|kk: K| #[trigger] ix.dom_spec().contains(kk) implies ix.map_view()[kk].wf() by {
                        if kk != k {
                            assert(pre.dom_spec().contains(kk));
                        }
                    };
                    assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                        index_has(index_view(pre), kk, y) && !(kk == k && y == x)) by {
                        if kk == k {
                            assert(index_view(*ix)[k] == inner1.dom_spec());
                            assert(index_view(pre)[k] == inner0.dom_spec());
                        }
                    };
                }
            } else {
                let _ = ix.remove_at(idx);
                proof {
                    assert(ix.map_view() =~= pre.map_view().remove(k));
                    assert(inner1.dom_spec() =~= Set::empty());
                    assert(ix.map_view().dom() =~= ix.dom_spec());
                    assert forall|kk: K| #[trigger] ix.dom_spec().contains(kk) implies ix.map_view()[kk].wf() by {
                        assert(pre.dom_spec().contains(kk));
                    };
                    assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                        index_has(index_view(pre), kk, y) && !(kk == k && y == x)) by {
                        if kk == k {
                            assert(index_view(pre)[k] == inner0.dom_spec());
                            assert(!inner1.dom_spec().contains(y));
                        }
                    };
                }
            }
        }
        None => {
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                    index_has(index_view(pre), kk, y) && !(kk == k && y == x)) by {};
            }
        }
    }
}

/// Adds `x` to the two-level `retained` index under `k = ((d, sc, ep), bit)` in place.
pub(crate) fn retained_add(
    m: &mut RetainedIndex,
    k: (Retainer, u8),
    x: TensorId,
)
    requires
        retained_wf(*old(m)),
    ensures
        retained_wf(*final(m)),
        forall|kk: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(*final(m)), kk, y) <==> (
            index_has(retained_view(*old(m)), kk, y) || (kk == k && y == x)),
{
    let ghost pre = *m;
    let de = (k.0.0, k.0.2);
    let sa = (k.0.1, k.1);
    match m.find(&de) {
        Some(idx) => {
            let mut ep_map: DenseMap<(ScopeId, u8), DenseMap<TensorId, ()>> = DenseMap::new();
            m.swap_val(idx, &mut ep_map);
            let ghost ep0 = ep_map;
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(pre.dom_spec().contains(de));
                assert(ep0 == pre.map_view()[de]);
                assert(index_wf(ep0));
            }
            index_add(&mut ep_map, sa, x);
            let ghost ep1 = ep_map;
            m.swap_val(idx, &mut ep_map);
            proof {
                assert(m.map_view() =~= pre.map_view().insert(de, ep1));
                assert(m.map_view().dom() =~= m.dom_spec());
                assert forall|d2: (DeploymentId, EpochId)| #[trigger] m.dom_spec().contains(d2) implies
                    index_wf(m.map_view()[d2]) by {
                    if d2 != de {
                        assert(pre.dom_spec().contains(d2));
                    }
                };
                assert forall|kk: (Retainer, u8), y: TensorId|
                    #[trigger] index_has(retained_view(*m), kk, y) <==> (
                        index_has(retained_view(pre), kk, y) || (kk == k && y == x))
                by {
                    let kk_de = (kk.0.0, kk.0.2);
                    let kk_sa = (kk.0.1, kk.1);
                    lemma_retained_dom_iff(*m, kk);
                    lemma_retained_dom_iff(pre, kk);
                    if kk_de == de {
                        assert(index_has(retained_view(*m), kk, y) == index_has(index_view(ep1), kk_sa, y));
                        assert(index_has(retained_view(pre), kk, y) == index_has(index_view(ep0), kk_sa, y));
                        assert((kk == k) <==> (kk_sa == sa));
                    } else {
                        assert(m.dom_spec().contains(kk_de) == pre.dom_spec().contains(kk_de));
                        if m.dom_spec().contains(kk_de) {
                            assert(m.map_view()[kk_de] == pre.map_view()[kk_de]);
                        }
                    }
                };
            }
        }
        None => {
            let mut ep_map: DenseMap<(ScopeId, u8), DenseMap<TensorId, ()>> = DenseMap::new();
            index_add(&mut ep_map, sa, x);
            let ghost ep1 = ep_map;
            m.insert(de, ep_map);
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(m.map_view() =~= pre.map_view().insert(de, ep1));
                assert(m.map_view().dom() =~= m.dom_spec());
                assert forall|d2: (DeploymentId, EpochId)| #[trigger] m.dom_spec().contains(d2) implies
                    index_wf(m.map_view()[d2]) by {
                    if d2 != de {
                        assert(pre.dom_spec().contains(d2));
                    }
                };
                assert forall|kk: (Retainer, u8), y: TensorId|
                    #[trigger] index_has(retained_view(*m), kk, y) <==> (
                        index_has(retained_view(pre), kk, y) || (kk == k && y == x))
                by {
                    let kk_de = (kk.0.0, kk.0.2);
                    let kk_sa = (kk.0.1, kk.1);
                    lemma_retained_dom_iff(*m, kk);
                    lemma_retained_dom_iff(pre, kk);
                    if kk_de == de {
                        assert(index_has(retained_view(*m), kk, y) == index_has(index_view(ep1), kk_sa, y));
                        assert(!index_has(retained_view(pre), kk, y));
                        assert((kk == k) <==> (kk_sa == sa));
                    } else {
                        assert(m.dom_spec().contains(kk_de) == pre.dom_spec().contains(kk_de));
                        if m.dom_spec().contains(kk_de) {
                            assert(m.map_view()[kk_de] == pre.map_view()[kk_de]);
                        }
                    }
                };
            }
        }
    }
}

/// Removes `x` from the two-level `retained` index under `k = ((d, sc, ep), bit)` in place;
/// removes an empty `(scope, access)` or `(deployment, epoch)` bucket when its last tensor goes.
pub(crate) fn retained_del(
    m: &mut RetainedIndex,
    k: (Retainer, u8),
    x: TensorId,
)
    requires
        retained_wf(*old(m)),
    ensures
        retained_wf(*final(m)),
        forall|kk: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(*final(m)), kk, y) <==> (
            index_has(retained_view(*old(m)), kk, y) && !(kk == k && y == x)),
{
    let ghost pre = *m;
    let de = (k.0.0, k.0.2);
    let sa = (k.0.1, k.1);
    match m.find(&de) {
        Some(idx) => {
            let mut ep_map: DenseMap<(ScopeId, u8), DenseMap<TensorId, ()>> = DenseMap::new();
            m.swap_val(idx, &mut ep_map);
            let ghost ep0 = ep_map;
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(pre.dom_spec().contains(de));
                assert(ep0 == pre.map_view()[de]);
                assert(index_wf(ep0));
            }
            index_del(&mut ep_map, sa, x);
            let ghost ep1 = ep_map;
            if !ep_map.is_empty() {
                m.swap_val(idx, &mut ep_map);
                proof {
                    assert(m.map_view() =~= pre.map_view().insert(de, ep1));
                    assert(m.map_view().dom() =~= m.dom_spec());
                    assert forall|d2: (DeploymentId, EpochId)| #[trigger] m.dom_spec().contains(d2) implies
                        index_wf(m.map_view()[d2]) by {
                        if d2 != de {
                            assert(pre.dom_spec().contains(d2));
                        }
                    };
                    assert forall|kk: (Retainer, u8), y: TensorId|
                        #[trigger] index_has(retained_view(*m), kk, y) <==> (
                            index_has(retained_view(pre), kk, y) && !(kk == k && y == x))
                    by {
                        let kk_de = (kk.0.0, kk.0.2);
                        let kk_sa = (kk.0.1, kk.1);
                        lemma_retained_dom_iff(*m, kk);
                        lemma_retained_dom_iff(pre, kk);
                        if kk_de == de {
                            assert(index_has(retained_view(*m), kk, y) == index_has(index_view(ep1), kk_sa, y));
                            assert(index_has(retained_view(pre), kk, y) == index_has(index_view(ep0), kk_sa, y));
                            assert((kk == k) <==> (kk_sa == sa));
                        } else {
                            assert(m.dom_spec().contains(kk_de) == pre.dom_spec().contains(kk_de));
                            if m.dom_spec().contains(kk_de) {
                                assert(m.map_view()[kk_de] == pre.map_view()[kk_de]);
                            }
                        }
                    };
                }
            } else {
                let _ = m.remove_at(idx);
                proof {
                    assert(m.map_view() =~= pre.map_view().remove(de));
                    assert(ep1.dom_spec() =~= Set::empty()) by {
                        ep1.lemma_wf_facts();
                    };
                    assert(m.map_view().dom() =~= m.dom_spec());
                    assert forall|d2: (DeploymentId, EpochId)| #[trigger] m.dom_spec().contains(d2) implies
                        index_wf(m.map_view()[d2]) by {
                        assert(pre.dom_spec().contains(d2));
                    };
                    assert forall|kk: (Retainer, u8), y: TensorId|
                        #[trigger] index_has(retained_view(*m), kk, y) <==> (
                            index_has(retained_view(pre), kk, y) && !(kk == k && y == x))
                    by {
                        let kk_de = (kk.0.0, kk.0.2);
                        let kk_sa = (kk.0.1, kk.1);
                        lemma_retained_dom_iff(*m, kk);
                        lemma_retained_dom_iff(pre, kk);
                        if kk_de == de {
                            assert(!index_has(retained_view(*m), kk, y));
                            assert(index_has(retained_view(pre), kk, y) == index_has(index_view(ep0), kk_sa, y));
                            assert(!index_has(index_view(ep1), kk_sa, y));
                            assert((kk == k) <==> (kk_sa == sa));
                        } else {
                            assert(m.dom_spec().contains(kk_de) == pre.dom_spec().contains(kk_de));
                            if m.dom_spec().contains(kk_de) {
                                assert(m.map_view()[kk_de] == pre.map_view()[kk_de]);
                            }
                        }
                    };
                }
            }
        }
        None => {
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert forall|kk: (Retainer, u8), y: TensorId|
                    #[trigger] index_has(retained_view(*m), kk, y) <==> (
                        index_has(retained_view(pre), kk, y) && !(kk == k && y == x))
                by {
                    lemma_retained_dom_iff(*m, kk);
                };
            }
        }
    }
}

// ===========================================================================
// Abstract lemmas: each change of the ledger keeps `ledger_ok`
// ===========================================================================

/// The storages of a deployment at a location once a storage of another deployment or location
/// changes are the same, with the same sizes.
pub(crate) proof fn lemma_owned_bytes_frame(
    s0: Map<StorageId, SpecStorage>,
    s1: Map<StorageId, SpecStorage>,
    d: DeploymentId,
    g: LocationId,
)
    requires
        forall|s: StorageId| #[trigger] s1.contains_key(s) && s1[s].owner == d && s1[s].location == g
            ==> s0.contains_key(s) && s0[s].size == s1[s].size && s0[s].owner == d && s0[s].location == g,
        forall|s: StorageId| #[trigger] s0.contains_key(s) && s0[s].owner == d && s0[s].location == g
            ==> s1.contains_key(s) && s1[s].owner == d && s1[s].location == g,
    ensures
        owned_bytes(s1, d, g) == owned_bytes(s0, d, g),
{
    assert(owned(s1, d, g) =~= owned(s0, d, g));
    lemma_set_sum_eq(owned(s0, d, g), owned(s1, d, g), |s: StorageId| s0[s].size, |s: StorageId| s1[s].size);
}

/// A storage added: its owner's bytes at its location grow by its size.
pub(crate) proof fn lemma_owned_bytes_insert(
    s0: Map<StorageId, SpecStorage>,
    s: StorageId,
    st: SpecStorage,
    d: DeploymentId,
    g: LocationId,
)
    requires
        !s0.contains_key(s),
    ensures
        owned_bytes(s0.insert(s, st), d, g) == owned_bytes(s0, d, g) + (if st.owner == d && st.location == g { st.size } else { 0 }),
{
    let s1 = s0.insert(s, st);
    if st.owner == d && st.location == g {
        assert(owned(s1, d, g) =~= owned(s0, d, g).insert(s));
        lemma_set_sum_insert(owned(s0, d, g), s, |x: StorageId| s1[x].size);
        lemma_set_sum_eq(owned(s0, d, g), owned(s0, d, g), |x: StorageId| s1[x].size, |x: StorageId| s0[x].size);
    } else {
        lemma_owned_bytes_frame(s0, s1, d, g);
    }
}

/// A storage removed: its owner's bytes at its location shrink by its size.
pub(crate) proof fn lemma_owned_bytes_remove(
    s0: Map<StorageId, SpecStorage>,
    s: StorageId,
    d: DeploymentId,
    g: LocationId,
)
    requires
        s0.contains_key(s),
    ensures
        owned_bytes(s0, d, g) == owned_bytes(s0.remove(s), d, g) + (if s0[s].owner == d && s0[s].location == g { s0[s].size } else { 0 }),
{
    let s1 = s0.remove(s);
    assert(s1.insert(s, s0[s]) =~= s0);
    lemma_owned_bytes_insert(s1, s, s0[s], d, g);
}

/// A tensor record that stands in for one taken out of its map while it is updated in place.
pub(crate) fn placeholder_tensor() -> (res: TensorRecord) {
    TensorRecord {
        access: TensorAccess::Shared,
        retainers: Vec::new(),
        publisher: (0, 0),
        writer: None,
        standby: Vec::new(),
        storage: 0,
        wrote: Vec::new(),
        offset: 0,
        len: 0,
        meta: Vec::new(),
    }
}

/// A storage record that stands in for one taken out of its map while it is updated.
pub(crate) fn placeholder_record() -> (res: StorageRecord) {
    StorageRecord {
        location: 0,
        size: 0,
        owner: 0,
        state: StorageState::Retained,
        origin: None,
        derivation: None,
    }
}

/// A dense map whose value at index `idx` was replaced by `v`, its keys kept, maps that index's
/// key to `v`.
pub(crate) proof fn lemma_dense_update<K: TableKey, V>(m0: DenseMap<K, V>, m1: DenseMap<K, V>, idx: int, v: V)
    requires
        m0.wf(),
        0 <= idx < m0.keys_spec().len(),
        m1.keys_spec() == m0.keys_spec(),
        m1.vals_spec() =~= m0.vals_spec().update(idx, v),
    ensures
        m1.map_view() =~= m0.map_view().insert(m0.keys_spec()[idx], v),
        m1.dom_spec() == m0.dom_spec(),
{
    m0.lemma_wf_facts();
    let keys = m0.keys_spec();
    assert(keys.contains(keys[idx]));
    assert forall|k: K| #[trigger] m1.map_view().contains_key(k) implies
        m1.map_view()[k] == m0.map_view().insert(keys[idx], v)[k] by {
        let i = choose|i: int| 0 <= i < keys.len() && keys[i] == k;
        if k == keys[idx] {
            assert(i == idx);
        }
    };
}

impl DeviceStorage {
    /// The view of the ledger's indexes in `ledger_ok` order.
    pub(crate) open spec fn ledger_view_ok(&self) -> bool {
        ledger_ok(
            tensors_view(self.tensors),
            storages_view(self.storages),
            members_view(self.indexes.members),
            retained_view(self.indexes.retained),
            index_view(self.indexes.refs),
            self.indexes.bytes.map_view(),
            self.indexes.pending.dom_spec(),
            self.devices.locations@,
            self.next_storage,
        )
    }
}

// ===========================================================================
// Exec helpers: every change of a tensor or a storage
// ===========================================================================

impl DeviceStorage {
    /// The bytes of the storages `d` owns at `g`, in O(1).
    pub(crate) fn storage_bytes_of(&self, d: DeploymentId, g: LocationId) -> (res: u64)
        requires
            self.wf_ledger(),
        ensures
            res as nat == self.spec_view().storage_bytes(d, g),
    {
        proof {
            assert(count_of(self.indexes.bytes.map_view(), (d, g)) == owned_bytes(storages_view(self.storages), d, g));
            assert(self.spec_view().storages_of(d, g) =~= owned(storages_view(self.storages), d, g));
        }
        match self.indexes.bytes.get(&(d, g)) {
            Some(b) => *b,
            None => 0,
        }
    }

    /// Indexes tensor `x`, of record `t`, under its retainers and the processes it names.
    pub(crate) fn index_tensor(&mut self, x: TensorId, t: &TensorRecord)
        requires
            retained_wf(old(self).indexes.retained),
            index_wf(old(self).indexes.refs),
            t.wf(),
        ensures
            retained_wf(final(self).indexes.retained),
            index_wf(final(self).indexes.refs),
            forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(final(self).indexes.retained), k, y) <==> (
                index_has(retained_view(old(self).indexes.retained), k, y)
                || (y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))),
            forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(final(self).indexes.refs), p, y) <==> (
                index_has(index_view(old(self).indexes.refs), p, y) || (y == x && tensor_refers(t.spec_view(), p))),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).indexes.members == old(self).indexes.members,
            final(self).indexes.bytes == old(self).indexes.bytes,
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).changes == old(self).changes,
            final(self).same_small(old(self)),
    {
        let bit = access_bit_of(t.access);
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                0 <= i <= t.retainers@.len(),
                retained_wf(self.indexes.retained),
                index_wf(self.indexes.refs),
                index_view(self.indexes.refs) == index_view(old(self).indexes.refs),
                self.indexes.refs == old(self).indexes.refs,
                forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) <==> (
                    index_has(retained_view(old(self).indexes.retained), k, y)
                    || (y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.indexes.members == old(self).indexes.members,
                self.indexes.bytes == old(self).indexes.bytes,
                self.indexes.pending == old(self).indexes.pending,
                self.next_storage == old(self).next_storage,
                self.changes == old(self).changes,
                self.same_small(old(self)),
            decreases t.retainers@.len() - i,
        {
            let r = t.retainers[i];
            let ghost before = retained_view(self.indexes.retained);
            retained_add(&mut self.indexes.retained, (r, bit), x);
            proof {
                assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) <==> (
                    index_has(retained_view(old(self).indexes.retained), k, y)
                    || (y == x && k.1 == bit && exists|j: int| 0 <= j < i + 1 && t.retainers@[j] == k.0)) by {
                    if y == x && k.1 == bit && k.0 == r {
                        assert(t.retainers@[i as int] == k.0);
                    }
                    if exists|j: int| 0 <= j < i + 1 && t.retainers@[j] == k.0 {
                        let j = choose|j: int| 0 <= j < i + 1 && t.retainers@[j] == k.0;
                        if j < i {
                        } else {
                            assert(k.0 == r);
                        }
                    }
                    assert(index_has(before, k, y) <==> (
                        index_has(retained_view(old(self).indexes.retained), k, y)
                        || (y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)));
                };
            }
            i += 1;
        }
        proof {
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) <==> (
                index_has(retained_view(old(self).indexes.retained), k, y)
                || (y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))) by {
                if t.spec_view().retainers.contains(k.0) {
                    let j = choose|j: int| 0 <= j < t.retainers@.len() && t.retainers@[j] == k.0;
                }
            };
        }
        let ghost after_retained = self.indexes.retained;
        // The processes the tensor names: its writer, its standbys and its past writers.
        let ghost refs0 = index_view(self.indexes.refs);
        match t.writer {
            Some(w) => index_add(&mut self.indexes.refs, w, x),
            None => {}
        }
        let ghost refs1 = index_view(self.indexes.refs);
        proof {
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(refs1, p, y) <==> (
                index_has(refs0, p, y) || (y == x && t.writer == Some(p))) by {};
        }
        let mut j: usize = 0;
        while j < t.standby.len()
            invariant
                0 <= j <= t.standby@.len(),
                index_wf(self.indexes.refs),
                self.indexes.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs1, p, y) || (y == x && exists|m: int| 0 <= m < j && t.standby@[m] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.indexes.members == old(self).indexes.members,
                self.indexes.bytes == old(self).indexes.bytes,
                self.indexes.pending == old(self).indexes.pending,
                self.next_storage == old(self).next_storage,
                self.changes == old(self).changes,
                self.same_small(old(self)),
            decreases t.standby@.len() - j,
        {
            let q = t.standby[j];
            let ghost before = index_view(self.indexes.refs);
            index_add(&mut self.indexes.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs1, p, y) || (y == x && exists|m: int| 0 <= m < j + 1 && t.standby@[m] == p)) by {
                    if y == x && p == q {
                        assert(t.standby@[j as int] == p);
                    }
                    if exists|m: int| 0 <= m < j + 1 && t.standby@[m] == p {
                        let m = choose|m: int| 0 <= m < j + 1 && t.standby@[m] == p;
                        if m == j {
                            assert(p == q);
                        }
                    }
                    assert(index_has(before, p, y) <==> (
                        index_has(refs1, p, y) || (y == x && exists|m: int| 0 <= m < j && t.standby@[m] == p)));
                };
            }
            j += 1;
        }
        let ghost refs2 = index_view(self.indexes.refs);
        let mut m: usize = 0;
        while m < t.wrote.len()
            invariant
                0 <= m <= t.wrote@.len(),
                index_wf(self.indexes.refs),
                self.indexes.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs2, p, y) || (y == x && exists|n: int| 0 <= n < m && t.wrote@[n] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.indexes.members == old(self).indexes.members,
                self.indexes.bytes == old(self).indexes.bytes,
                self.indexes.pending == old(self).indexes.pending,
                self.next_storage == old(self).next_storage,
                self.changes == old(self).changes,
                self.same_small(old(self)),
            decreases t.wrote@.len() - m,
        {
            let q = t.wrote[m];
            let ghost before = index_view(self.indexes.refs);
            index_add(&mut self.indexes.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs2, p, y) || (y == x && exists|n: int| 0 <= n < m + 1 && t.wrote@[n] == p)) by {
                    if y == x && p == q {
                        assert(t.wrote@[m as int] == p);
                    }
                    if exists|n: int| 0 <= n < m + 1 && t.wrote@[n] == p {
                        let n = choose|n: int| 0 <= n < m + 1 && t.wrote@[n] == p;
                        if n == m {
                            assert(p == q);
                        }
                    }
                    assert(index_has(before, p, y) <==> (
                        index_has(refs2, p, y) || (y == x && exists|n: int| 0 <= n < m && t.wrote@[n] == p)));
                };
            }
            m += 1;
        }
        proof {
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                index_has(index_view(old(self).indexes.refs), p, y) || (y == x && tensor_refers(t.spec_view(), p))) by {
                if t.spec_view().standby.contains(p) {
                    let n = choose|n: int| 0 <= n < t.standby@.len() && t.standby@[n] == p;
                }
                if t.spec_view().wrote.contains(p) {
                    let n = choose|n: int| 0 <= n < t.wrote@.len() && t.wrote@[n] == p;
                }
            };
        }
    }

    /// Takes tensor `x`, of record `t`, out of the indexes of its retainers and processes.
    pub(crate) fn unindex_tensor(&mut self, x: TensorId, t: &TensorRecord)
        requires
            retained_wf(old(self).indexes.retained),
            index_wf(old(self).indexes.refs),
            t.wf(),
        ensures
            retained_wf(final(self).indexes.retained),
            index_wf(final(self).indexes.refs),
            forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(final(self).indexes.retained), k, y) <==> (
                index_has(retained_view(old(self).indexes.retained), k, y)
                && !(y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))),
            forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(final(self).indexes.refs), p, y) <==> (
                index_has(index_view(old(self).indexes.refs), p, y) && !(y == x && tensor_refers(t.spec_view(), p))),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).indexes.members == old(self).indexes.members,
            final(self).indexes.bytes == old(self).indexes.bytes,
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).changes == old(self).changes,
            final(self).same_small(old(self)),
    {
        let bit = access_bit_of(t.access);
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                0 <= i <= t.retainers@.len(),
                retained_wf(self.indexes.retained),
                index_wf(self.indexes.refs),
                self.indexes.refs == old(self).indexes.refs,
                forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) <==> (
                    index_has(retained_view(old(self).indexes.retained), k, y)
                    && !(y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.indexes.members == old(self).indexes.members,
                self.indexes.bytes == old(self).indexes.bytes,
                self.indexes.pending == old(self).indexes.pending,
                self.next_storage == old(self).next_storage,
                self.changes == old(self).changes,
                self.same_small(old(self)),
            decreases t.retainers@.len() - i,
        {
            let r = t.retainers[i];
            let ghost before = retained_view(self.indexes.retained);
            retained_del(&mut self.indexes.retained, (r, bit), x);
            proof {
                assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) <==> (
                    index_has(retained_view(old(self).indexes.retained), k, y)
                    && !(y == x && k.1 == bit && exists|j: int| 0 <= j < i + 1 && t.retainers@[j] == k.0)) by {
                    if y == x && k.1 == bit && k.0 == r {
                        assert(t.retainers@[i as int] == k.0);
                    }
                    if exists|j: int| 0 <= j < i + 1 && t.retainers@[j] == k.0 {
                        let j = choose|j: int| 0 <= j < i + 1 && t.retainers@[j] == k.0;
                        if j == i {
                            assert(k.0 == r);
                        }
                    }
                    assert(index_has(before, k, y) <==> (
                        index_has(retained_view(old(self).indexes.retained), k, y)
                        && !(y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)));
                };
            }
            i += 1;
        }
        proof {
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) <==> (
                index_has(retained_view(old(self).indexes.retained), k, y)
                && !(y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))) by {
                if t.spec_view().retainers.contains(k.0) {
                    let j = choose|j: int| 0 <= j < t.retainers@.len() && t.retainers@[j] == k.0;
                }
            };
        }
        let ghost after_retained = self.indexes.retained;
        let ghost refs0 = index_view(self.indexes.refs);
        match t.writer {
            Some(w) => index_del(&mut self.indexes.refs, w, x),
            None => {}
        }
        let ghost refs1 = index_view(self.indexes.refs);
        proof {
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(refs1, p, y) <==> (
                index_has(refs0, p, y) && !(y == x && t.writer == Some(p))) by {};
        }
        let mut j: usize = 0;
        while j < t.standby.len()
            invariant
                0 <= j <= t.standby@.len(),
                index_wf(self.indexes.refs),
                self.indexes.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs1, p, y) && !(y == x && exists|m: int| 0 <= m < j && t.standby@[m] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.indexes.members == old(self).indexes.members,
                self.indexes.bytes == old(self).indexes.bytes,
                self.indexes.pending == old(self).indexes.pending,
                self.next_storage == old(self).next_storage,
                self.changes == old(self).changes,
                self.same_small(old(self)),
            decreases t.standby@.len() - j,
        {
            let q = t.standby[j];
            let ghost before = index_view(self.indexes.refs);
            index_del(&mut self.indexes.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs1, p, y) && !(y == x && exists|m: int| 0 <= m < j + 1 && t.standby@[m] == p)) by {
                    if y == x && p == q {
                        assert(t.standby@[j as int] == p);
                    }
                    if exists|m: int| 0 <= m < j + 1 && t.standby@[m] == p {
                        let m = choose|m: int| 0 <= m < j + 1 && t.standby@[m] == p;
                        if m == j {
                            assert(p == q);
                        }
                    }
                    assert(index_has(before, p, y) <==> (
                        index_has(refs1, p, y) && !(y == x && exists|m: int| 0 <= m < j && t.standby@[m] == p)));
                };
            }
            j += 1;
        }
        let ghost refs2 = index_view(self.indexes.refs);
        let mut m: usize = 0;
        while m < t.wrote.len()
            invariant
                0 <= m <= t.wrote@.len(),
                index_wf(self.indexes.refs),
                self.indexes.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs2, p, y) && !(y == x && exists|n: int| 0 <= n < m && t.wrote@[n] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.indexes.members == old(self).indexes.members,
                self.indexes.bytes == old(self).indexes.bytes,
                self.indexes.pending == old(self).indexes.pending,
                self.next_storage == old(self).next_storage,
                self.changes == old(self).changes,
                self.same_small(old(self)),
            decreases t.wrote@.len() - m,
        {
            let q = t.wrote[m];
            let ghost before = index_view(self.indexes.refs);
            index_del(&mut self.indexes.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                    index_has(refs2, p, y) && !(y == x && exists|n: int| 0 <= n < m + 1 && t.wrote@[n] == p)) by {
                    if y == x && p == q {
                        assert(t.wrote@[m as int] == p);
                    }
                    if exists|n: int| 0 <= n < m + 1 && t.wrote@[n] == p {
                        let n = choose|n: int| 0 <= n < m + 1 && t.wrote@[n] == p;
                        if n == m {
                            assert(p == q);
                        }
                    }
                    assert(index_has(before, p, y) <==> (
                        index_has(refs2, p, y) && !(y == x && exists|n: int| 0 <= n < m && t.wrote@[n] == p)));
                };
            }
            m += 1;
        }
        proof {
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) <==> (
                index_has(index_view(old(self).indexes.refs), p, y) && !(y == x && tensor_refers(t.spec_view(), p))) by {
                if t.spec_view().standby.contains(p) {
                    let n = choose|n: int| 0 <= n < t.standby@.len() && t.standby@[n] == p;
                }
                if t.spec_view().wrote.contains(p) {
                    let n = choose|n: int| 0 <= n < t.wrote@.len() && t.wrote@[n] == p;
                }
            };
        }
    }

    /// Adds `x` to (`add`) or takes it out of the members of storage `s`.
    pub(crate) fn set_member(&mut self, s: StorageId, x: TensorId, add: bool)
        requires
            old(self).indexes.wf(),
            old(self).indexes.members.dom_spec().contains(s),
        ensures
            final(self).indexes.wf(),
            final(self).storages == old(self).storages,
            final(self).indexes.members.dom_spec() =~= old(self).indexes.members.dom_spec(),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members).insert(
                s,
                if add { members_view(old(self).indexes.members)[s].insert(x) } else { members_view(old(self).indexes.members)[s].remove(x) },
            ),
            final(self).tensors == old(self).tensors,
            final(self).indexes.retained == old(self).indexes.retained,
            final(self).indexes.refs == old(self).indexes.refs,
            final(self).indexes.bytes == old(self).indexes.bytes,
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).changes == old(self).changes,
            final(self).same_small(old(self)),
    {
        let ghost pre = self.indexes.members;
        proof {
            assert(pre.map_view().dom() =~= pre.dom_spec());
        }
        let idx = match self.indexes.members.find(&s) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        proof {
            pre.lemma_map_view_at(idx as int);
        }
        let mut bucket = DenseMap::new();
        self.indexes.members.swap_val(idx, &mut bucket);
        let ghost b0 = bucket;
        if add {
            bucket.insert(x, ());
        } else {
            bucket.remove(&x);
        }
        let ghost b1 = bucket;
        self.indexes.members.swap_val(idx, &mut bucket);
        proof {
            lemma_dense_update(pre, self.indexes.members, idx as int, b1);
            assert(self.indexes.members.map_view() =~= pre.map_view().insert(s, b1));
            assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
            assert(b1.map_view().dom() =~= b1.dom_spec());
            assert(b0.map_view().dom() =~= b0.dom_spec());
            assert(members_view(self.indexes.members) =~= members_view(pre).insert(
                s,
                if add { members_view(pre)[s].insert(x) } else { members_view(pre)[s].remove(x) },
            ));
        }
    }

    /// Records tensor `x` with record `t`: it lies in its storage from now on, indexed under its
    /// retainers and the processes it names.
    pub(crate) fn insert_tensor(&mut self, x: TensorId, t: TensorRecord)
        requires
            old(self).wf_ledger(),
            !tensors_view(old(self).tensors).contains_key(x),
            storages_view(old(self).storages).contains_key(t.storage),
            t.wf(),
            old(self).devices.locations@.contains(x.1),
        ensures
            final(self).wf_ledger(),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors).insert(x, t.spec_view()),
            storages_view(final(self).storages) =~= storages_view(old(self).storages),
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        self.index_tensor(x, &t);
        let s = t.storage;
        proof {
            assert(storages_view(self.storages).dom() =~= self.storages.dom_spec());
            assert(members_view(self.indexes.members).dom() =~= self.indexes.members.dom_spec());
            assert(members_view(pre.indexes.members).dom() =~= storages_view(pre.storages).dom());
        }
        self.set_member(s, x, true);
        let ghost tv = t.spec_view();
        self.tensors.insert(x, t);
        proof {
            let tens0 = tensors_view(pre.tensors);
            let tens1 = tensors_view(self.tensors);
            assert(self.tensors.map_view() =~= pre.tensors.map_view().insert(x, t));
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            assert(pre.tensors.map_view().dom() =~= pre.tensors.dom_spec());
            assert(tens1 =~= tens0.insert(x, tv));
            assert forall|y: TensorId| #[trigger] self.tensors.dom_spec().contains(y) implies self.tensors.map_view()[y].wf() by {};
            let stos = storages_view(self.storages);
            let mem0 = members_view(pre.indexes.members);
            let mem1 = members_view(self.indexes.members);
            assert(stos =~= storages_view(pre.storages));
            assert(mem1.dom() =~= stos.dom()) by {
                assert(stos.dom() =~= self.storages.dom_spec());
                assert(mem1.dom() =~= self.indexes.members.dom_spec());
            };
            assert forall|y: TensorId| #[trigger] tens1.contains_key(y) implies {
                &&& stos.contains_key(tens1[y].storage)
                &&& mem1[tens1[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {
                if y != x {
                    assert(tens0.contains_key(y));
                }
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem1[s2].contains(y) && mem1.contains_key(s2) implies
                tens1.contains_key(y) && tens1[y].storage == s2 by {
                if !(s2 == s && y == x) {
                    assert(mem0[s2].contains(y));
                }
            };
            assert forall|y: TensorId, r: Retainer| tens1.contains_key(y) && #[trigger] tens1[y].retainers.contains(r) implies
                index_has(retained_view(self.indexes.retained), (r, access_bit(tens1[y].access)), y) by {
                if y != x {
                    assert(tens0[y].retainers.contains(r));
                }
            };
            assert forall|y: TensorId, p: ProcId| tens1.contains_key(y) && #[trigger] tensor_refers(tens1[y], p) implies
                index_has(index_view(self.indexes.refs), p, y) by {
                if y != x {
                    assert(tensor_refers(tens0[y], p));
                }
            };
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) implies
                tens1.contains_key(y) && tens1[y].retainers.contains(k.0) && access_bit(tens1[y].access) == k.1 by {
                if !(y == x) {
                    assert(index_has(retained_view(pre.indexes.retained), k, y));
                }
            };
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) implies
                tens1.contains_key(y) && tensor_refers(tens1[y], p) by {
                if !(y == x) {
                    assert(index_has(index_view(pre.indexes.refs), p, y));
                }
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        self.changes.record(s);
    }

    /// Takes tensor `x` out of the ledger and returns its record; its storage stays.
    pub(crate) fn remove_tensor(&mut self, x: TensorId) -> (res: TensorRecord)
        requires
            old(self).wf_ledger(),
            tensors_view(old(self).tensors).contains_key(x),
        ensures
            final(self).wf_ledger(),
            res.wf(),
            res.spec_view() == tensors_view(old(self).tensors)[x],
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors).remove(x),
            storages_view(final(self).storages) =~= storages_view(old(self).storages),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members).insert(
                res.storage, members_view(old(self).indexes.members)[res.storage].remove(x)),
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        proof {
            assert(pre.tensors.map_view().dom() =~= pre.tensors.dom_spec());
        }
        let t = match self.tensors.remove(&x) {
            Some(t) => t,
            None => {
                proof { assert(false); }
                return TensorRecord {
                    access: TensorAccess::Shared,
                    retainers: Vec::new(),
                    publisher: (0, 0),
                    writer: None,
                    standby: Vec::new(),
                    storage: 0,
                    wrote: Vec::new(),
                    offset: 0,
                    len: 0,
                    meta: Vec::new(),
                };
            }
        };
        self.unindex_tensor(x, &t);
        proof {
            assert(storages_view(self.storages).dom() =~= self.storages.dom_spec());
            assert(storages_view(pre.storages).contains_key(t.storage));
            assert(members_view(self.indexes.members).dom() =~= self.indexes.members.dom_spec());
            assert(members_view(pre.indexes.members).dom() =~= storages_view(pre.storages).dom());
        }
        self.set_member(t.storage, x, false);
        proof {
            let tens0 = tensors_view(pre.tensors);
            let tens1 = tensors_view(self.tensors);
            assert(self.tensors.map_view() =~= pre.tensors.map_view().remove(x));
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            assert(tens1 =~= tens0.remove(x));
            assert(t.spec_view() == tens0[x]);
            assert forall|y: TensorId| #[trigger] self.tensors.dom_spec().contains(y) implies self.tensors.map_view()[y].wf() by {};
            let stos = storages_view(self.storages);
            let mem0 = members_view(pre.indexes.members);
            let mem1 = members_view(self.indexes.members);
            assert(mem1.dom() =~= stos.dom()) by {
                assert(stos.dom() =~= self.storages.dom_spec());
                assert(mem1.dom() =~= self.indexes.members.dom_spec());
            };
            assert forall|y: TensorId| #[trigger] tens1.contains_key(y) implies {
                &&& stos.contains_key(tens1[y].storage)
                &&& mem1[tens1[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {
                assert(tens0.contains_key(y));
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem1[s2].contains(y) && mem1.contains_key(s2) implies
                tens1.contains_key(y) && tens1[y].storage == s2 by {
                assert(mem0[s2].contains(y));
            };
            assert forall|y: TensorId, r: Retainer| tens1.contains_key(y) && #[trigger] tens1[y].retainers.contains(r) implies
                index_has(retained_view(self.indexes.retained), (r, access_bit(tens1[y].access)), y) by {
                assert(tens0[y].retainers.contains(r));
            };
            assert forall|y: TensorId, p: ProcId| tens1.contains_key(y) && #[trigger] tensor_refers(tens1[y], p) implies
                index_has(index_view(self.indexes.refs), p, y) by {
                assert(tensor_refers(tens0[y], p));
            };
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) implies
                tens1.contains_key(y) && tens1[y].retainers.contains(k.0) && access_bit(tens1[y].access) == k.1 by {
                assert(index_has(retained_view(pre.indexes.retained), k, y));
            };
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) implies
                tens1.contains_key(y) && tensor_refers(tens1[y], p) by {
                assert(index_has(index_view(pre.indexes.refs), p, y));
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        self.changes.record(t.storage);
        t
    }

    /// Removes one retainer `r` from tensor `x` in place (without touching `members`, `refs`, or
    /// creating tombstones in `tensors`), emitting a single `changed` notification.
    pub(crate) fn drop_retainer_in_place(&mut self, x: TensorId, r: Retainer)
        requires
            old(self).wf_ledger(),
            tensors_view(old(self).tensors).contains_key(x),
            tensors_view(old(self).tensors)[x].retainers.contains(r),
            old(self).tensors.map_view()[x].retainers@.len() > 1,
        ensures
            final(self).wf_ledger(),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors).insert(
                x,
                SpecTensor {
                    retainers: tensors_view(old(self).tensors)[x].retainers.remove(r),
                    ..tensors_view(old(self).tensors)[x]
                },
            ),
            storages_view(final(self).storages) =~= storages_view(old(self).storages),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members),
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        proof {
            assert(pre.tensors.map_view().dom() =~= pre.tensors.dom_spec());
        }
        let idx = match self.tensors.find(&x) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let mut t = placeholder_tensor();
        self.tensors.swap_val(idx, &mut t);
        let ghost t0 = t;
        let bit = access_bit_of(t.access);
        let s = t.storage;
        vec_set_remove(&mut t.retainers, r);
        let ghost t1 = t;
        self.tensors.swap_val(idx, &mut t);
        retained_del(&mut self.indexes.retained, (r, bit), x);
        proof {
            let tens0 = tensors_view(pre.tensors);
            let tens1 = tensors_view(self.tensors);
            assert(t0 == pre.tensors.map_view()[x]);
            assert(self.tensors.map_view() =~= pre.tensors.map_view().insert(x, t1));
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            assert(t1.wf());
            assert(t1.spec_view() == SpecTensor {
                retainers: tens0[x].retainers.remove(r),
                ..tens0[x]
            });
            assert(tens1 =~= tens0.insert(x, t1.spec_view()));
            assert forall|y: TensorId| #[trigger] self.tensors.dom_spec().contains(y) implies self.tensors.map_view()[y].wf() by {};
            let stos = storages_view(self.storages);
            let mem = members_view(self.indexes.members);
            assert forall|y: TensorId| #[trigger] tens1.contains_key(y) implies {
                &&& stos.contains_key(tens1[y].storage)
                &&& mem[tens1[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {
                assert(tens0.contains_key(y));
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem[s2].contains(y) && mem.contains_key(s2) implies
                tens1.contains_key(y) && tens1[y].storage == s2 by {
                assert(tens0.contains_key(y));
            };
            assert forall|y: TensorId, rr: Retainer| tens1.contains_key(y) && #[trigger] tens1[y].retainers.contains(rr) implies
                index_has(retained_view(self.indexes.retained), (rr, access_bit(tens1[y].access)), y) by {
                assert(tens0.contains_key(y));
                assert(tens0[y].retainers.contains(rr));
                assert(!(y == x && rr == r));
            };
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) implies
                tens1.contains_key(y) && tens1[y].retainers.contains(k.0) && access_bit(tens1[y].access) == k.1 by {
                assert(index_has(retained_view(pre.indexes.retained), k, y));
                assert(!(k == (r, bit) && y == x));
            };
            assert forall|y: TensorId, p: ProcId| tens1.contains_key(y) && #[trigger] tensor_refers(tens1[y], p) implies
                index_has(index_view(self.indexes.refs), p, y) by {
                assert(tensor_refers(tens0[y], p));
            };
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), p, y) implies
                tens1.contains_key(y) && tensor_refers(tens1[y], p) by {
                assert(tensor_refers(tens0[y], p));
            };
        }
        self.changes.record(s);
    }

    /// A fresh storage number, never given before; `None` once the numbers ran out.
    pub(crate) fn fresh_storage(&mut self) -> (res: Option<StorageId>)
        requires
            old(self).wf_ledger(),
        ensures
            final(self).wf_ledger(),
            match res {
                Some(s) => !storages_view(final(self).storages).contains_key(s) && s < final(self).next_storage,
                None => true,
            },
            // Numbers are handed out in order: the next one is the number given.
            old(self).next_storage < u64::MAX ==> res == Some(old(self).next_storage)
                && final(self).next_storage == old(self).next_storage + 1,
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).indexes.members == old(self).indexes.members,
            final(self).indexes.retained == old(self).indexes.retained,
            final(self).indexes.refs == old(self).indexes.refs,
            final(self).indexes.bytes == old(self).indexes.bytes,
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).same_small(old(self)),
    {
        if self.next_storage == u64::MAX {
            return None;
        }
        let s = self.next_storage;
        self.next_storage = s + 1;
        Some(s)
    }

    /// Records storage `s`, which no tensor lies in yet.
    pub(crate) fn add_storage(
        &mut self,
        s: StorageId,
        spec: (LocationId, u64, DeploymentId),
        state: StorageState,
        origin: Option<LocationId>,
        derivation: Option<Derivation>,
    )
        requires
            old(self).wf_ledger(),
            !storages_view(old(self).storages).contains_key(s),
            s < old(self).next_storage,
            old(self).spec_view().storage_bytes(spec.2, spec.0) + spec.1 <= u64::MAX,
        ensures
            final(self).wf_ledger(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages).insert(
                s,
                SpecStorage {
                    location: spec.0,
                    size: spec.1 as nat,
                    owner: spec.2,
                    state,
                    origin,
                    derive: derivation_view(derivation),
                },
            ),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members).insert(s, Set::empty()),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors),
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let (location, size, owner) = spec;
        let ghost pre = *old(self);
        let cur = self.storage_bytes_of(owner, location);
        let ghost dv = derivation_view(derivation);
        let rec = StorageRecord { location, size, owner, state, origin, derivation };
        let ghost st = rec.spec_view();
        self.storages.insert(s, rec);
        let empty_members: DenseMap<TensorId, ()> = DenseMap::new();
        self.indexes.members.insert(s, empty_members);
        let next_b = cur + size;
        if next_b > 0 {
            self.indexes.bytes.insert((owner, location), next_b);
        }
        if !matches!(state, StorageState::Retained) {
            self.indexes.pending.insert(s, ());
        }
        proof {
            let stos0 = storages_view(pre.storages);
            let stos1 = storages_view(self.storages);
            assert(pre.storages.map_view().dom() =~= pre.storages.dom_spec());
            assert(self.storages.map_view() =~= pre.storages.map_view().insert(s, rec));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.insert(s, st));
            assert(st == SpecStorage { location, size: size as nat, owner, state, origin, derive: dv });
            assert(pre.indexes.members.map_view().dom() =~= pre.indexes.members.dom_spec());
            assert(self.indexes.members.map_view() =~= pre.indexes.members.map_view().insert(s, empty_members));
            assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
            assert(empty_members.dom_spec() =~= Set::empty()) by {
                assert(empty_members.map_view().dom() =~= empty_members.dom_spec());
            };
            let mem0 = members_view(pre.indexes.members);
            let mem1 = members_view(self.indexes.members);
            assert(mem1 =~= mem0.insert(s, Set::empty()));
            assert(index_wf(self.indexes.members));
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {
                assert(tens[y].storage != s);
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem1[s2].contains(y) && mem1.contains_key(s2) implies
                tens.contains_key(y) && tens[y].storage == s2 by {
                assert(s2 != s);
                assert(mem0[s2].contains(y));
            };
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.indexes.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                lemma_owned_bytes_insert(stos0, s, st, d, g);
                assert(count_of(pre.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
                assert(pre.spec_view().storages_of(owner, location) =~= owned(stos0, owner, location));
            };
            let pend = self.indexes.pending.dom_spec();
            assert forall|t: StorageId| #[trigger] pend.contains(t) implies stos1.contains_key(t) && stos1[t].pending() by {
                assert(self.indexes.pending.map_view().dom() =~= pend);
                assert(pre.indexes.pending.map_view().dom() =~= pre.indexes.pending.dom_spec());
                if t != s {
                    assert(pre.indexes.pending.dom_spec().contains(t));
                }
            };
            assert forall|t: StorageId| #[trigger] stos1.contains_key(t) && stos1[t].pending() implies pend.contains(t) by {
                assert(self.indexes.pending.map_view().dom() =~= pend);
                assert(pre.indexes.pending.map_view().dom() =~= pre.indexes.pending.dom_spec());
                if t != s {
                    assert(pre.indexes.pending.dom_spec().contains(t));
                }
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        self.changes.record(s);
    }

    /// Takes storage `s`, which no tensor lies in, out of the ledger.
    pub(crate) fn remove_storage(&mut self, s: StorageId)
        requires
            old(self).wf_ledger(),
            storages_view(old(self).storages).contains_key(s),
            members_view(old(self).indexes.members)[s].is_empty(),
        ensures
            final(self).wf_ledger(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages).remove(s),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members).remove(s),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors),
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        proof {
            assert(pre.storages.map_view().dom() =~= pre.storages.dom_spec());
        }
        let (owner, location, size) = match self.storages.get(&s) {
            Some(rec) => (rec.owner, rec.location, rec.size),
            None => {
                proof { assert(false); }
                return;
            }
        };
        let cur = self.storage_bytes_of(owner, location);
        proof {
            lemma_owned_bytes_remove(storages_view(pre.storages), s, owner, location);
            assert(pre.spec_view().storages_of(owner, location) =~= owned(storages_view(pre.storages), owner, location));
        }
        self.storages.remove(&s);
        self.indexes.members.remove(&s);
        let next_b = cur - size;
        if next_b > 0 {
            self.indexes.bytes.insert((owner, location), next_b);
        } else {
            self.indexes.bytes.remove(&(owner, location));
        }
        self.indexes.pending.remove(&s);
        proof {
            let stos0 = storages_view(pre.storages);
            let stos1 = storages_view(self.storages);
            assert(self.storages.map_view() =~= pre.storages.map_view().remove(s));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.remove(s));
            assert(pre.indexes.members.map_view().dom() =~= pre.indexes.members.dom_spec());
            assert(self.indexes.members.map_view() =~= pre.indexes.members.map_view().remove(s));
            assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
            let mem0 = members_view(pre.indexes.members);
            let mem1 = members_view(self.indexes.members);
            assert(mem1 =~= mem0.remove(s));
            assert(index_wf(self.indexes.members));
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {
                if tens[y].storage == s {
                    assert(mem0[s].contains(y));
                }
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem1[s2].contains(y) && mem1.contains_key(s2) implies
                tens.contains_key(y) && tens[y].storage == s2 by {
                assert(mem0[s2].contains(y));
            };
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.indexes.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                lemma_owned_bytes_remove(stos0, s, d, g);
                assert(count_of(pre.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
            };
            let pend = self.indexes.pending.dom_spec();
            assert(self.indexes.pending.map_view().dom() =~= pend);
            assert(pre.indexes.pending.map_view().dom() =~= pre.indexes.pending.dom_spec());
            assert(pend =~= pre.indexes.pending.dom_spec().remove(s));
        }
        // A backend that tracks changes recounts what it derives from this storage.
        self.changes.record(s);
    }

    /// Takes storage `s`'s derivation out of its record, its other facts kept.
    pub(crate) fn take_derivation(&mut self, s: StorageId) -> (res: Option<Derivation>)
        requires
            old(self).wf_ledger(),
            storages_view(old(self).storages).contains_key(s),
        ensures
            final(self).wf_ledger(),
            derivation_view(res) == storages_view(old(self).storages)[s].derive,
            storages_view(final(self).storages) =~= storages_view(old(self).storages).insert(
                s, SpecStorage { derive: None, ..storages_view(old(self).storages)[s] }),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors),
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        proof {
            assert(pre.storages.map_view().dom() =~= pre.storages.dom_spec());
        }
        let idx = match self.storages.find(&s) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return None;
            }
        };
        proof {
            pre.storages.lemma_map_view_at(idx as int);
        }
        // The record is taken out and put back at its index, so the storage keeps its position.
        let mut rec = placeholder_record();
        self.storages.swap_val(idx, &mut rec);
        let ghost stos0 = storages_view(pre.storages);
        let ghost rec0 = rec;
        let mut taken: Option<Derivation> = None;
        core::mem::swap(&mut rec.derivation, &mut taken);
        let ghost st = rec.spec_view();
        let ghost rec1 = rec;
        self.storages.swap_val(idx, &mut rec);
        proof {
            lemma_dense_update(pre.storages, self.storages, idx as int, rec1);
            let stos1 = storages_view(self.storages);
            assert(rec0.spec_view() == stos0[s]);
            assert(derivation_view(taken) == stos0[s].derive);
            assert(self.storages.map_view() =~= pre.storages.map_view().insert(s, rec1));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.insert(s, st));
            assert(st == SpecStorage { derive: None, ..stos0[s] });
            let mem0 = members_view(pre.indexes.members);
            let mem1 = members_view(self.indexes.members);
            assert(mem1 =~= mem0);
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {};
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.indexes.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                let mid = stos0.remove(s);
                lemma_owned_bytes_remove(stos0, s, d, g);
                assert(stos1 =~= mid.insert(s, st));
                lemma_owned_bytes_insert(mid, s, st, d, g);
                assert(count_of(pre.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
            };
            let pend = self.indexes.pending.dom_spec();
            assert forall|t: StorageId| #[trigger] pend.contains(t) implies stos1.contains_key(t) && stos1[t].pending() by {
                if t != s {
                    assert(stos1[t] == stos0[t]);
                }
            };
            assert forall|t: StorageId| #[trigger] stos1.contains_key(t) && stos1[t].pending() implies pend.contains(t) by {
                if t != s {
                    assert(stos1[t] == stos0[t]);
                }
            };
        }
        taken
    }

    /// Storage `s` takes `size` bytes and lifecycle `state`, its other facts kept.
    pub(crate) fn update_storage(&mut self, s: StorageId, size: u64, state: StorageState)
        requires
            old(self).wf_ledger(),
            storages_view(old(self).storages).contains_key(s),
            old(self).spec_view().storage_bytes(
                storages_view(old(self).storages)[s].owner,
                storages_view(old(self).storages)[s].location,
            ) - storages_view(old(self).storages)[s].size + size <= u64::MAX,
            state != StorageState::Retained ==> members_view(old(self).indexes.members)[s].is_empty(),
        ensures
            final(self).wf_ledger(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages).insert(
                s, SpecStorage { size: size as nat, state, ..storages_view(old(self).storages)[s] }),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors),
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        proof {
            assert(pre.storages.map_view().dom() =~= pre.storages.dom_spec());
        }
        let idx = match self.storages.find(&s) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        proof {
            pre.storages.lemma_map_view_at(idx as int);
        }
        // The record is taken out and put back at its index, so the storage keeps its position.
        let mut rec = placeholder_record();
        self.storages.swap_val(idx, &mut rec);
        let ghost stos0 = storages_view(pre.storages);
        let owner = rec.owner;
        let location = rec.location;
        let old_size = rec.size;
        proof {
            lemma_owned_bytes_remove(stos0, s, owner, location);
            assert(count_of(pre.indexes.bytes.map_view(), (owner, location)) == owned_bytes(stos0, owner, location));
            assert(pre.spec_view().storages_of(owner, location) =~= owned(stos0, owner, location));
        }
        let cur = match self.indexes.bytes.get(&(owner, location)) {
            Some(b) => *b,
            None => 0,
        };
        rec.size = size;
        rec.state = state;
        let ghost st = rec.spec_view();
        let ghost rec1 = rec;
        self.storages.swap_val(idx, &mut rec);
        proof {
            lemma_dense_update(pre.storages, self.storages, idx as int, rec1);
        }
        let next_b = cur - old_size + size;
        if next_b > 0 {
            self.indexes.bytes.insert((owner, location), next_b);
        } else {
            self.indexes.bytes.remove(&(owner, location));
        }
        if matches!(state, StorageState::Retained) {
            self.indexes.pending.remove(&s);
        } else {
            self.indexes.pending.insert(s, ());
        }
        proof {
            let stos1 = storages_view(self.storages);
            assert(self.storages.map_view() =~= pre.storages.map_view().insert(s, rec1));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.insert(s, st));
            assert(st == SpecStorage { size: size as nat, state, ..stos0[s] });
            let mem0 = members_view(pre.indexes.members);
            let mem1 = members_view(self.indexes.members);
            assert(mem1 =~= mem0);
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {};
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.indexes.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                let mid = stos0.remove(s);
                lemma_owned_bytes_remove(stos0, s, d, g);
                assert(stos1 =~= mid.insert(s, st));
                lemma_owned_bytes_insert(mid, s, st, d, g);
                assert(count_of(pre.indexes.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
            };
            let pend = self.indexes.pending.dom_spec();
            assert forall|t: StorageId| #[trigger] pend.contains(t) implies stos1.contains_key(t) && stos1[t].pending() by {
                assert(self.indexes.pending.map_view().dom() =~= pend);
                assert(pre.indexes.pending.map_view().dom() =~= pre.indexes.pending.dom_spec());
                if t != s {
                    assert(pre.indexes.pending.dom_spec().contains(t));
                }
            };
            assert forall|t: StorageId| #[trigger] stos1.contains_key(t) && stos1[t].pending() implies pend.contains(t) by {
                assert(self.indexes.pending.map_view().dom() =~= pend);
                assert(pre.indexes.pending.map_view().dom() =~= pre.indexes.pending.dom_spec());
                if t != s {
                    assert(pre.indexes.pending.dom_spec().contains(t));
                }
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        self.changes.record(s);
    }
}

} // verus!
