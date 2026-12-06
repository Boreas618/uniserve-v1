//! The ledger's representation: tensors and storages in hash maps, with the indexes that keep
//! every input of the machine O(1) amortized in the number of tensors.
//!
//! - `members[s]`: the tensors that lie in storage `s`, so a storage is released with its last
//!   tensor without a scan.
//! - `retained[(r, a)]`: the tensors retainer `r` retains, by access `a` (0 read-only, 1
//!   exclusive), so an epoch's retirement, an unclaim, a weights-only retention or a worker's
//!   `Retain` visits only the tensors it changes.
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

#[cfg(verus_keep_ghost)]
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

/// The tensors that lie in each storage, as the storages' records index them.
pub(crate) open spec fn members_view(m: DenseMap<StorageId, StorageRecord>) -> Map<StorageId, Set<TensorId>> {
    Map::new(m.dom_spec(), |s: StorageId| m.map_view()[s].members.dom_spec())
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
    &&& tens.dom().finite()
    &&& stos.dom().finite()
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
    &&& forall|d: DeploymentId, g: LocationId|
        #![trigger count_of(bytes, (d, g))]
        #![trigger owned_bytes(stos, d, g)]
        count_of(bytes, (d, g)) == owned_bytes(stos, d, g)
    &&& forall|s: StorageId| #[trigger] pending.contains(s) ==> stos.contains_key(s) && stos[s].pending()
    &&& forall|s: StorageId| #[trigger] stos.contains_key(s) && stos[s].pending() ==> pending.contains(s)
    &&& forall|s: StorageId| #[trigger] stos.contains_key(s) ==> s < next
}

impl DeviceStorage {
    /// The ledger's maps and indexes are well formed and agree (`ledger_ok`).
    pub(crate) open spec fn wf_ledger(&self) -> bool {
        &&& self.tensors.wf()
        &&& forall|id: TensorId| #[trigger] self.tensors.dom_spec().contains(id) ==> self.tensors.map_view()[id].wf()
        &&& self.storages.wf()
        &&& forall|s: StorageId| #[trigger] self.storages.dom_spec().contains(s) ==> self.storages.map_view()[s].members.wf()
        &&& index_wf(self.retained)
        &&& index_wf(self.refs)
        &&& self.bytes.wf()
        &&& self.pending.wf()
        &&& ledger_ok(
            tensors_view(self.tensors),
            storages_view(self.storages),
            members_view(self.storages),
            index_view(self.retained),
            index_view(self.refs),
            self.bytes.map_view(),
            self.pending.dom_spec(),
            self.locations@,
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
        &&& self.gpu_locations@ == other.gpu_locations@
        &&& self.device_room@ == other.device_room@
        &&& self.outside_limits == other.outside_limits
        &&& self.locations@ == other.locations@
        &&& self.sessions@ == other.sessions@
    }

    /// The ledger and the outputs are as in `other`.
    pub(crate) open spec fn same_small_but_lists(&self, other: &DeviceStorage) -> bool {
        &&& self.tensors == other.tensors
        &&& self.storages == other.storages
        &&& self.retained == other.retained
        &&& self.refs == other.refs
        &&& self.bytes == other.bytes
        &&& self.pending == other.pending
        &&& self.next_storage == other.next_storage
        &&& self.locations@ == other.locations@
        &&& self.device_room@ == other.device_room@
        &&& self.outside_limits == other.outside_limits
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
        &&& self.gpu_locations@ == other.gpu_locations@
        &&& self.device_room@ == other.device_room@
        &&& self.outside_limits == other.outside_limits
        &&& self.locations@ == other.locations@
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
        &&& self.gpu_locations@ == other.gpu_locations@
        &&& self.device_room@ == other.device_room@
        &&& self.outside_limits == other.outside_limits
        &&& self.locations@ == other.locations@
        &&& self.sessions@ == other.sessions@
        &&& self.outputs.view() == other.outputs.view()
        &&& self.outputs.wf() == other.outputs.wf()
    }
}

// ===========================================================================
// Index sets
// ===========================================================================

/// Adds `x` to the set `ix` holds under `k`.
pub(crate) fn index_add<K: TableKey + Copy>(ix: &mut DenseMap<K, DenseMap<TensorId, ()>>, k: K, x: TensorId)
    requires
        index_wf(*old(ix)),
    ensures
        index_wf(*final(ix)),
        forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*final(ix)), kk, y) <==> (
            index_has(index_view(*old(ix)), kk, y) || (kk == k && y == x)),
{
    let ghost pre = *ix;
    let mut inner = match ix.remove(&k) {
        Some(v) => v,
        None => DenseMap::new(),
    };
    proof {
        if pre.dom_spec().contains(k) {
            assert(pre.map_view().dom() =~= pre.dom_spec());
        }
    }
    let ghost inner0 = inner;
    inner.insert(x, ());
    ix.insert(k, inner);
    proof {
        assert(ix.map_view() =~= pre.map_view().remove(k).insert(k, inner));
        assert forall|kk: K| #[trigger] ix.dom_spec().contains(kk) implies ix.map_view()[kk].wf() by {
            assert(ix.map_view().dom() =~= ix.dom_spec());
            if kk != k {
                assert(pre.map_view().dom() =~= pre.dom_spec());
            }
        };
        assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
            index_has(index_view(pre), kk, y) || (kk == k && y == x)) by {
            assert(ix.map_view().dom() =~= ix.dom_spec());
            assert(pre.map_view().dom() =~= pre.dom_spec());
            if kk == k {
                assert(inner.map_view().dom() =~= inner.dom_spec());
                assert(inner0.map_view().dom() =~= inner0.dom_spec());
                assert(inner.dom_spec() =~= inner0.dom_spec().insert(x));
                if pre.dom_spec().contains(k) {
                    assert(inner0 == pre.map_view()[k]);
                } else {
                    assert(inner0.dom_spec() =~= Set::empty());
                }
            }
        };
    }
}

/// Takes `x` out of the set `ix` holds under `k`; a set left empty goes with its key.
pub(crate) fn index_del<K: TableKey + Copy>(ix: &mut DenseMap<K, DenseMap<TensorId, ()>>, k: K, x: TensorId)
    requires
        index_wf(*old(ix)),
    ensures
        index_wf(*final(ix)),
        forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*final(ix)), kk, y) <==> (
            index_has(index_view(*old(ix)), kk, y) && !(kk == k && y == x)),
{
    let ghost pre = *ix;
    match ix.remove(&k) {
        Some(inner) => {
            let mut inner = inner;
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(inner.wf());
            }
            let ghost inner0 = inner;
            proof {
                assert(inner0 == pre.map_view()[k]);
                assert(pre.dom_spec().contains(k));
            }
            inner.remove(&x);
            proof {
                assert(inner.map_view().dom() =~= inner.dom_spec());
                assert(inner0.map_view().dom() =~= inner0.dom_spec());
                assert(inner.dom_spec() =~= inner0.dom_spec().remove(x));
            }
            if !inner.is_empty() {
                ix.insert(k, inner);
                proof {
                    assert(ix.map_view() =~= pre.map_view().insert(k, inner));
                    assert(ix.map_view().dom() =~= ix.dom_spec());
                    assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                        index_has(index_view(pre), kk, y) && !(kk == k && y == x)) by {
                        if kk == k {
                            assert(index_view(*ix)[k] == inner.dom_spec());
                            assert(index_view(pre)[k] == inner0.dom_spec());
                        }
                    };
                }
            } else {
                proof {
                    assert(ix.map_view() =~= pre.map_view().remove(k));
                    assert(inner.dom_spec() =~= Set::empty());
                    assert(ix.map_view().dom() =~= ix.dom_spec());
                    assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                        index_has(index_view(pre), kk, y) && !(kk == k && y == x)) by {
                        if kk == k {
                            assert(index_view(pre)[k] == inner0.dom_spec());
                            assert(!inner.dom_spec().contains(y));
                        }
                    };
                }
            }
            proof {
                assert forall|kk: K| #[trigger] ix.dom_spec().contains(kk) implies ix.map_view()[kk].wf() by {
                    assert(ix.map_view().dom() =~= ix.dom_spec());
                };
            }
        }
        None => {
            proof {
                assert(pre.map_view().dom() =~= pre.dom_spec());
                assert(ix.map_view() =~= pre.map_view());
                assert forall|kk: K, y: TensorId| #[trigger] index_has(index_view(*ix), kk, y) <==> (
                    index_has(index_view(pre), kk, y) && !(kk == k && y == x)) by {
                    assert(ix.map_view().dom() =~= ix.dom_spec());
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
        s0.dom().finite(),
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
        s0.dom().finite(),
        !s0.contains_key(s),
    ensures
        owned_bytes(s0.insert(s, st), d, g) == owned_bytes(s0, d, g) + (if st.owner == d && st.location == g { st.size } else { 0 }),
{
    let s1 = s0.insert(s, st);
    if st.owner == d && st.location == g {
        assert(owned(s1, d, g) =~= owned(s0, d, g).insert(s));
        assert(owned(s0, d, g).finite());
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
        s0.dom().finite(),
        s0.contains_key(s),
    ensures
        owned_bytes(s0, d, g) == owned_bytes(s0.remove(s), d, g) + (if s0[s].owner == d && s0[s].location == g { s0[s].size } else { 0 }),
{
    let s1 = s0.remove(s);
    assert(s1.dom().finite());
    assert(s1.insert(s, s0[s]) =~= s0);
    lemma_owned_bytes_insert(s1, s, s0[s], d, g);
}

/// A storage record that stands in for one taken out of its map while it is updated.
pub(crate) fn placeholder_record() -> (res: StorageRecord)
    ensures
        res.members.wf(),
{
    StorageRecord {
        location: 0,
        size: 0,
        owner: 0,
        state: StorageState::Retained,
        origin: None,
        derivation: None,
        members: DenseMap::new(),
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
            members_view(self.storages),
            index_view(self.retained),
            index_view(self.refs),
            self.bytes.map_view(),
            self.pending.dom_spec(),
            self.locations@,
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
            assert(count_of(self.bytes.map_view(), (d, g)) == owned_bytes(storages_view(self.storages), d, g));
            assert(self.spec_view().storages_of(d, g) =~= owned(storages_view(self.storages), d, g));
        }
        match self.bytes.get(&(d, g)) {
            Some(b) => *b,
            None => 0,
        }
    }

    /// Indexes tensor `x`, of record `t`, under its retainers and the processes it names.
    pub(crate) fn index_tensor(&mut self, x: TensorId, t: &TensorRecord)
        requires
            index_wf(old(self).retained),
            index_wf(old(self).refs),
            t.wf(),
        ensures
            index_wf(final(self).retained),
            index_wf(final(self).refs),
            forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(final(self).retained), k, y) <==> (
                index_has(index_view(old(self).retained), k, y)
                || (y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))),
            forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(final(self).refs), p, y) <==> (
                index_has(index_view(old(self).refs), p, y) || (y == x && tensor_refers(t.spec_view(), p))),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).bytes == old(self).bytes,
            final(self).pending == old(self).pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let bit = access_bit_of(t.access);
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                0 <= i <= t.retainers@.len(),
                index_wf(self.retained),
                index_wf(self.refs),
                index_view(self.refs) == index_view(old(self).refs),
                self.refs == old(self).refs,
                forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) <==> (
                    index_has(index_view(old(self).retained), k, y)
                    || (y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.bytes == old(self).bytes,
                self.pending == old(self).pending,
                self.next_storage == old(self).next_storage,
                self.same_small(old(self)),
            decreases t.retainers@.len() - i,
        {
            let r = t.retainers[i];
            let ghost before = index_view(self.retained);
            index_add(&mut self.retained, (r, bit), x);
            proof {
                assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) <==> (
                    index_has(index_view(old(self).retained), k, y)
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
                        index_has(index_view(old(self).retained), k, y)
                        || (y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)));
                };
            }
            i += 1;
        }
        proof {
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) <==> (
                index_has(index_view(old(self).retained), k, y)
                || (y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))) by {
                if t.spec_view().retainers.contains(k.0) {
                    let j = choose|j: int| 0 <= j < t.retainers@.len() && t.retainers@[j] == k.0;
                }
            };
        }
        let ghost after_retained = self.retained;
        // The processes the tensor names: its writer, its standbys and its past writers.
        let ghost refs0 = index_view(self.refs);
        match t.writer {
            Some(w) => index_add(&mut self.refs, w, x),
            None => {}
        }
        let ghost refs1 = index_view(self.refs);
        proof {
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(refs1, p, y) <==> (
                index_has(refs0, p, y) || (y == x && t.writer == Some(p))) by {};
        }
        let mut j: usize = 0;
        while j < t.standby.len()
            invariant
                0 <= j <= t.standby@.len(),
                index_wf(self.refs),
                self.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
                    index_has(refs1, p, y) || (y == x && exists|m: int| 0 <= m < j && t.standby@[m] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.bytes == old(self).bytes,
                self.pending == old(self).pending,
                self.next_storage == old(self).next_storage,
                self.same_small(old(self)),
            decreases t.standby@.len() - j,
        {
            let q = t.standby[j];
            let ghost before = index_view(self.refs);
            index_add(&mut self.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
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
        let ghost refs2 = index_view(self.refs);
        let mut m: usize = 0;
        while m < t.wrote.len()
            invariant
                0 <= m <= t.wrote@.len(),
                index_wf(self.refs),
                self.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
                    index_has(refs2, p, y) || (y == x && exists|n: int| 0 <= n < m && t.wrote@[n] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.bytes == old(self).bytes,
                self.pending == old(self).pending,
                self.next_storage == old(self).next_storage,
                self.same_small(old(self)),
            decreases t.wrote@.len() - m,
        {
            let q = t.wrote[m];
            let ghost before = index_view(self.refs);
            index_add(&mut self.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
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
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
                index_has(index_view(old(self).refs), p, y) || (y == x && tensor_refers(t.spec_view(), p))) by {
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
            index_wf(old(self).retained),
            index_wf(old(self).refs),
            t.wf(),
        ensures
            index_wf(final(self).retained),
            index_wf(final(self).refs),
            forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(final(self).retained), k, y) <==> (
                index_has(index_view(old(self).retained), k, y)
                && !(y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))),
            forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(final(self).refs), p, y) <==> (
                index_has(index_view(old(self).refs), p, y) && !(y == x && tensor_refers(t.spec_view(), p))),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).bytes == old(self).bytes,
            final(self).pending == old(self).pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let bit = access_bit_of(t.access);
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                0 <= i <= t.retainers@.len(),
                index_wf(self.retained),
                index_wf(self.refs),
                self.refs == old(self).refs,
                forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) <==> (
                    index_has(index_view(old(self).retained), k, y)
                    && !(y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.bytes == old(self).bytes,
                self.pending == old(self).pending,
                self.next_storage == old(self).next_storage,
                self.same_small(old(self)),
            decreases t.retainers@.len() - i,
        {
            let r = t.retainers[i];
            let ghost before = index_view(self.retained);
            index_del(&mut self.retained, (r, bit), x);
            proof {
                assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) <==> (
                    index_has(index_view(old(self).retained), k, y)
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
                        index_has(index_view(old(self).retained), k, y)
                        && !(y == x && k.1 == bit && exists|j: int| 0 <= j < i && t.retainers@[j] == k.0)));
                };
            }
            i += 1;
        }
        proof {
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) <==> (
                index_has(index_view(old(self).retained), k, y)
                && !(y == x && k.1 == access_bit(t.access) && t.spec_view().retainers.contains(k.0))) by {
                if t.spec_view().retainers.contains(k.0) {
                    let j = choose|j: int| 0 <= j < t.retainers@.len() && t.retainers@[j] == k.0;
                }
            };
        }
        let ghost after_retained = self.retained;
        let ghost refs0 = index_view(self.refs);
        match t.writer {
            Some(w) => index_del(&mut self.refs, w, x),
            None => {}
        }
        let ghost refs1 = index_view(self.refs);
        proof {
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(refs1, p, y) <==> (
                index_has(refs0, p, y) && !(y == x && t.writer == Some(p))) by {};
        }
        let mut j: usize = 0;
        while j < t.standby.len()
            invariant
                0 <= j <= t.standby@.len(),
                index_wf(self.refs),
                self.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
                    index_has(refs1, p, y) && !(y == x && exists|m: int| 0 <= m < j && t.standby@[m] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.bytes == old(self).bytes,
                self.pending == old(self).pending,
                self.next_storage == old(self).next_storage,
                self.same_small(old(self)),
            decreases t.standby@.len() - j,
        {
            let q = t.standby[j];
            let ghost before = index_view(self.refs);
            index_del(&mut self.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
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
        let ghost refs2 = index_view(self.refs);
        let mut m: usize = 0;
        while m < t.wrote.len()
            invariant
                0 <= m <= t.wrote@.len(),
                index_wf(self.refs),
                self.retained == after_retained,
                forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
                    index_has(refs2, p, y) && !(y == x && exists|n: int| 0 <= n < m && t.wrote@[n] == p)),
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
                self.bytes == old(self).bytes,
                self.pending == old(self).pending,
                self.next_storage == old(self).next_storage,
                self.same_small(old(self)),
            decreases t.wrote@.len() - m,
        {
            let q = t.wrote[m];
            let ghost before = index_view(self.refs);
            index_del(&mut self.refs, q, x);
            proof {
                assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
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
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) <==> (
                index_has(index_view(old(self).refs), p, y) && !(y == x && tensor_refers(t.spec_view(), p))) by {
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
            old(self).storages.wf(),
            forall|t: StorageId| #[trigger] old(self).storages.dom_spec().contains(t) ==> old(self).storages.map_view()[t].members.wf(),
            old(self).storages.dom_spec().contains(s),
        ensures
            final(self).storages.wf(),
            forall|t: StorageId| #[trigger] final(self).storages.dom_spec().contains(t) ==> final(self).storages.map_view()[t].members.wf(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages),
            final(self).storages.dom_spec() =~= old(self).storages.dom_spec(),
            members_view(final(self).storages) =~= members_view(old(self).storages).insert(
                s,
                if add { members_view(old(self).storages)[s].insert(x) } else { members_view(old(self).storages)[s].remove(x) },
            ),
            final(self).tensors == old(self).tensors,
            final(self).retained == old(self).retained,
            final(self).refs == old(self).refs,
            final(self).bytes == old(self).bytes,
            final(self).pending == old(self).pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = self.storages;
        proof {
            assert(pre.map_view().dom() =~= pre.dom_spec());
        }
        let idx = match self.storages.find(&s) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        proof {
            pre.lemma_map_view_at(idx as int);
        }
        // The record is taken out and put back at its index, so the storage keeps its position.
        let mut rec = placeholder_record();
        self.storages.swap_val(idx, &mut rec);
        let ghost rec0 = rec;
        if add {
            rec.members.insert(x, ());
        } else {
            rec.members.remove(&x);
        }
        let ghost rec1 = rec;
        self.storages.swap_val(idx, &mut rec);
        proof {
            lemma_dense_update(pre, self.storages, idx as int, rec1);
            assert(self.storages.map_view() =~= pre.map_view().insert(s, rec1));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(rec1.members.map_view().dom() =~= rec1.members.dom_spec());
            assert(rec0.members.map_view().dom() =~= rec0.members.dom_spec());
            assert(rec1.spec_view() == rec0.spec_view());
            assert(storages_view(self.storages) =~= storages_view(pre));
            assert(members_view(self.storages) =~= members_view(pre).insert(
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
            old(self).locations@.contains(x.1),
        ensures
            final(self).wf_ledger(),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors).insert(x, t.spec_view()),
            storages_view(final(self).storages) =~= storages_view(old(self).storages),
            final(self).pending == old(self).pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        self.index_tensor(x, &t);
        let s = t.storage;
        proof {
            assert(storages_view(self.storages).dom() =~= self.storages.dom_spec());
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
            let mem0 = members_view(pre.storages);
            let mem1 = members_view(self.storages);
            assert(stos =~= storages_view(pre.storages));
            assert(mem1.dom() =~= stos.dom()) by {
                assert(stos.dom() =~= self.storages.dom_spec());
                assert(mem1.dom() =~= self.storages.dom_spec());
            };
            assert forall|y: TensorId| #[trigger] tens1.contains_key(y) implies {
                &&& stos.contains_key(tens1[y].storage)
                &&& mem1[tens1[y].storage].contains(y)
                &&& self.locations@.contains(y.1)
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
                index_has(index_view(self.retained), (r, access_bit(tens1[y].access)), y) by {
                if y != x {
                    assert(tens0[y].retainers.contains(r));
                }
            };
            assert forall|y: TensorId, p: ProcId| tens1.contains_key(y) && #[trigger] tensor_refers(tens1[y], p) implies
                index_has(index_view(self.refs), p, y) by {
                if y != x {
                    assert(tensor_refers(tens0[y], p));
                }
            };
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) implies
                tens1.contains_key(y) && tens1[y].retainers.contains(k.0) && access_bit(tens1[y].access) == k.1 by {
                if !(y == x) {
                    assert(index_has(index_view(pre.retained), k, y));
                }
            };
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) implies
                tens1.contains_key(y) && tensor_refers(tens1[y], p) by {
                if !(y == x) {
                    assert(index_has(index_view(pre.refs), p, y));
                }
            };
            assert(tens1.dom().finite());
        }
        // A backend that tracks changes recounts what it derives from this storage.
        if self.tracking {
            self.changed.push(s);
        }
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
            members_view(final(self).storages) =~= members_view(old(self).storages).insert(
                res.storage, members_view(old(self).storages)[res.storage].remove(x)),
            final(self).pending == old(self).pending,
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
            let mem0 = members_view(pre.storages);
            let mem1 = members_view(self.storages);
            assert(mem1.dom() =~= stos.dom()) by {
                assert(stos.dom() =~= self.storages.dom_spec());
                assert(mem1.dom() =~= self.storages.dom_spec());
            };
            assert forall|y: TensorId| #[trigger] tens1.contains_key(y) implies {
                &&& stos.contains_key(tens1[y].storage)
                &&& mem1[tens1[y].storage].contains(y)
                &&& self.locations@.contains(y.1)
            } by {
                assert(tens0.contains_key(y));
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem1[s2].contains(y) && mem1.contains_key(s2) implies
                tens1.contains_key(y) && tens1[y].storage == s2 by {
                assert(mem0[s2].contains(y));
            };
            assert forall|y: TensorId, r: Retainer| tens1.contains_key(y) && #[trigger] tens1[y].retainers.contains(r) implies
                index_has(index_view(self.retained), (r, access_bit(tens1[y].access)), y) by {
                assert(tens0[y].retainers.contains(r));
            };
            assert forall|y: TensorId, p: ProcId| tens1.contains_key(y) && #[trigger] tensor_refers(tens1[y], p) implies
                index_has(index_view(self.refs), p, y) by {
                assert(tensor_refers(tens0[y], p));
            };
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(index_view(self.retained), k, y) implies
                tens1.contains_key(y) && tens1[y].retainers.contains(k.0) && access_bit(tens1[y].access) == k.1 by {
                assert(index_has(index_view(pre.retained), k, y));
            };
            assert forall|p: ProcId, y: TensorId| #[trigger] index_has(index_view(self.refs), p, y) implies
                tens1.contains_key(y) && tensor_refers(tens1[y], p) by {
                assert(index_has(index_view(pre.refs), p, y));
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        if self.tracking {
            self.changed.push(t.storage);
        }
        t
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
            final(self).retained == old(self).retained,
            final(self).refs == old(self).refs,
            final(self).bytes == old(self).bytes,
            final(self).pending == old(self).pending,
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
        location: LocationId,
        size: u64,
        owner: DeploymentId,
        state: StorageState,
        origin: Option<LocationId>,
        derivation: Option<Derivation>,
    )
        requires
            old(self).wf_ledger(),
            !storages_view(old(self).storages).contains_key(s),
            s < old(self).next_storage,
            old(self).spec_view().storage_bytes(owner, location) + size <= u64::MAX,
        ensures
            final(self).wf_ledger(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages).insert(
                s, SpecStorage { location, size: size as nat, owner, state, origin, derive: derivation_view(derivation) }),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors),
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        let cur = self.storage_bytes_of(owner, location);
        let ghost dv = derivation_view(derivation);
        let rec = StorageRecord { location, size, owner, state, origin, derivation, members: DenseMap::new() };
        let ghost st = rec.spec_view();
        self.storages.insert(s, rec);
        self.bytes.insert((owner, location), cur + size);
        if !matches!(state, StorageState::Retained) {
            self.pending.insert(s, ());
        }
        proof {
            let stos0 = storages_view(pre.storages);
            let stos1 = storages_view(self.storages);
            assert(pre.storages.map_view().dom() =~= pre.storages.dom_spec());
            assert(self.storages.map_view() =~= pre.storages.map_view().insert(s, rec));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.insert(s, st));
            assert(st == SpecStorage { location, size: size as nat, owner, state, origin, derive: dv });
            assert(rec.members.dom_spec() =~= Set::empty()) by {
                assert(rec.members.map_view().dom() =~= rec.members.dom_spec());
            };
            let mem0 = members_view(pre.storages);
            let mem1 = members_view(self.storages);
            assert(mem1 =~= mem0.insert(s, Set::empty()));
            assert forall|t: StorageId| #[trigger] self.storages.dom_spec().contains(t) implies self.storages.map_view()[t].members.wf() by {};
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.locations@.contains(y.1)
            } by {
                assert(tens[y].storage != s);
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem1[s2].contains(y) && mem1.contains_key(s2) implies
                tens.contains_key(y) && tens[y].storage == s2 by {
                assert(s2 != s);
                assert(mem0[s2].contains(y));
            };
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                lemma_owned_bytes_insert(stos0, s, st, d, g);
                assert(count_of(pre.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
                assert(pre.spec_view().storages_of(owner, location) =~= owned(stos0, owner, location));
            };
            let pend = self.pending.dom_spec();
            assert forall|t: StorageId| #[trigger] pend.contains(t) implies stos1.contains_key(t) && stos1[t].pending() by {
                assert(self.pending.map_view().dom() =~= pend);
                assert(pre.pending.map_view().dom() =~= pre.pending.dom_spec());
                if t != s {
                    assert(pre.pending.dom_spec().contains(t));
                }
            };
            assert forall|t: StorageId| #[trigger] stos1.contains_key(t) && stos1[t].pending() implies pend.contains(t) by {
                assert(self.pending.map_view().dom() =~= pend);
                assert(pre.pending.map_view().dom() =~= pre.pending.dom_spec());
                if t != s {
                    assert(pre.pending.dom_spec().contains(t));
                }
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        if self.tracking {
            self.changed.push(s);
        }
    }

    /// Takes storage `s`, which no tensor lies in, out of the ledger.
    pub(crate) fn remove_storage(&mut self, s: StorageId)
        requires
            old(self).wf_ledger(),
            storages_view(old(self).storages).contains_key(s),
            members_view(old(self).storages)[s].is_empty(),
        ensures
            final(self).wf_ledger(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages).remove(s),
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
        self.bytes.insert((owner, location), cur - size);
        self.pending.remove(&s);
        proof {
            let stos0 = storages_view(pre.storages);
            let stos1 = storages_view(self.storages);
            assert(self.storages.map_view() =~= pre.storages.map_view().remove(s));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.remove(s));
            let mem0 = members_view(pre.storages);
            let mem1 = members_view(self.storages);
            assert(mem1 =~= mem0.remove(s));
            assert forall|t: StorageId| #[trigger] self.storages.dom_spec().contains(t) implies self.storages.map_view()[t].members.wf() by {};
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.locations@.contains(y.1)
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
                #![trigger count_of(self.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                lemma_owned_bytes_remove(stos0, s, d, g);
                assert(count_of(pre.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
            };
            let pend = self.pending.dom_spec();
            assert(self.pending.map_view().dom() =~= pend);
            assert(pre.pending.map_view().dom() =~= pre.pending.dom_spec());
            assert(pend =~= pre.pending.dom_spec().remove(s));
        }
        // A backend that tracks changes recounts what it derives from this storage.
        if self.tracking {
            self.changed.push(s);
        }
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
            members_view(final(self).storages) =~= members_view(old(self).storages),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors),
            final(self).pending == old(self).pending,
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
            let mem0 = members_view(pre.storages);
            let mem1 = members_view(self.storages);
            assert(mem1 =~= mem0);
            assert forall|t: StorageId| #[trigger] self.storages.dom_spec().contains(t) implies self.storages.map_view()[t].members.wf() by {};
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.locations@.contains(y.1)
            } by {};
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                let mid = stos0.remove(s);
                assert(mid.dom().finite());
                lemma_owned_bytes_remove(stos0, s, d, g);
                assert(stos1 =~= mid.insert(s, st));
                lemma_owned_bytes_insert(mid, s, st, d, g);
                assert(count_of(pre.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
            };
            let pend = self.pending.dom_spec();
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
            state != StorageState::Retained ==> members_view(old(self).storages)[s].is_empty(),
        ensures
            final(self).wf_ledger(),
            storages_view(final(self).storages) =~= storages_view(old(self).storages).insert(
                s, SpecStorage { size: size as nat, state, ..storages_view(old(self).storages)[s] }),
            members_view(final(self).storages) =~= members_view(old(self).storages),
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
            assert(count_of(pre.bytes.map_view(), (owner, location)) == owned_bytes(stos0, owner, location));
            assert(pre.spec_view().storages_of(owner, location) =~= owned(stos0, owner, location));
        }
        let cur = match self.bytes.get(&(owner, location)) {
            Some(b) => *b,
            None => 0,
        };
        let ghost members = rec.members;
        rec.size = size;
        rec.state = state;
        let ghost st = rec.spec_view();
        let ghost rec1 = rec;
        self.storages.swap_val(idx, &mut rec);
        proof {
            lemma_dense_update(pre.storages, self.storages, idx as int, rec1);
        }
        self.bytes.insert((owner, location), cur - old_size + size);
        if matches!(state, StorageState::Retained) {
            self.pending.remove(&s);
        } else {
            self.pending.insert(s, ());
        }
        proof {
            let stos1 = storages_view(self.storages);
            assert(self.storages.map_view() =~= pre.storages.map_view().insert(s, rec1));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(stos1 =~= stos0.insert(s, st));
            assert(st == SpecStorage { size: size as nat, state, ..stos0[s] });
            let mem0 = members_view(pre.storages);
            let mem1 = members_view(self.storages);
            assert(mem1 =~= mem0);
            assert forall|t: StorageId| #[trigger] self.storages.dom_spec().contains(t) implies self.storages.map_view()[t].members.wf() by {};
            let tens = tensors_view(self.tensors);
            assert forall|y: TensorId| #[trigger] tens.contains_key(y) implies {
                &&& stos1.contains_key(tens[y].storage)
                &&& mem1[tens[y].storage].contains(y)
                &&& self.locations@.contains(y.1)
            } by {};
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(self.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(stos1, d, g)]
                count_of(self.bytes.map_view(), (d, g)) == owned_bytes(stos1, d, g) by {
                let mid = stos0.remove(s);
                assert(mid.dom().finite());
                lemma_owned_bytes_remove(stos0, s, d, g);
                assert(stos1 =~= mid.insert(s, st));
                lemma_owned_bytes_insert(mid, s, st, d, g);
                assert(count_of(pre.bytes.map_view(), (d, g)) == owned_bytes(stos0, d, g));
            };
            let pend = self.pending.dom_spec();
            assert forall|t: StorageId| #[trigger] pend.contains(t) implies stos1.contains_key(t) && stos1[t].pending() by {
                assert(self.pending.map_view().dom() =~= pend);
                assert(pre.pending.map_view().dom() =~= pre.pending.dom_spec());
                if t != s {
                    assert(pre.pending.dom_spec().contains(t));
                }
            };
            assert forall|t: StorageId| #[trigger] stos1.contains_key(t) && stos1[t].pending() implies pend.contains(t) by {
                assert(self.pending.map_view().dom() =~= pend);
                assert(pre.pending.map_view().dom() =~= pre.pending.dom_spec());
                if t != s {
                    assert(pre.pending.dom_spec().contains(t));
                }
            };
        }
        // A backend that tracks changes recounts what it derives from this storage.
        if self.tracking {
            self.changed.push(s);
        }
    }
}

} // verus!
