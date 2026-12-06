//! The image of the machine: everything it holds as plain data ([`Image`]), which crosses an
//! exec of the Storage Server's process, and the machine an image restores, which checks the
//! image against the machine's invariant before it rebuilds the ledger's indexes.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey};
#[cfg(verus_keep_ghost)]
use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::actions::*;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::ops::*;
use super::spec::item_outside_exec;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

impl StorageImage {
    /// The storage an image states, as the spec states it.
    pub open spec fn spec_view(&self) -> SpecStorage {
        SpecStorage {
            location: self.location,
            size: self.size as nat,
            owner: self.owner,
            state: self.state,
            origin: self.origin,
            derive: derivation_view(self.derivation),
        }
    }
}

/// The tensors an image's list states.
pub(crate) open spec fn tensor_list_view(s: Seq<(TensorId, TensorRecord)>) -> Map<TensorId, SpecTensor> {
    Map::new(kv_dom(s), |x: TensorId| kv_map(s)[x].spec_view())
}

/// The storages an image's list states.
pub(crate) open spec fn storage_list_view(s: Seq<(StorageId, StorageImage)>) -> Map<StorageId, SpecStorage> {
    Map::new(kv_dom(s), |x: StorageId| kv_map(s)[x].spec_view())
}

/// The claimants' scopes of one epoch, as the spec states them.
pub(crate) open spec fn by_claimant_view(v: Vec<(ClaimantId, Vec<ScopeId>)>) -> Map<ClaimantId, Set<ScopeId>> {
    let cm = kv_map(v@);
    Map::new(cm.dom(), |cl: ClaimantId| cm[cl]@.to_set())
}

/// The outside-quota caps an image's list states.
pub(crate) open spec fn outside_list_view(v: Seq<((DeploymentId, LocationId), u64)>) -> Map<(DeploymentId, LocationId), nat> {
    Map::new(kv_map(v).dom(), |k: (DeploymentId, LocationId)| kv_map(v)[k] as nat)
}

/// The state of `DeviceStorage.tla` an image states: the machine's state over the image's lists.
pub closed spec fn image_state(image: Image) -> DeviceStorageSpec {
    let dm = kv_map(image.deployments@);
    let pm = kv_map(image.procs@);
    let lm = kv_map(image.limits@);
    let lostm = kv_map(image.lost@);
    let ts_active = image.ts_reservations@.len() > 0;
    DeviceStorageSpec {
        heads: kv_map(image.heads@),
        deployments: Map::new(dm.dom(), |d: DeploymentId| dm[d].spec_view()),
        procs: Map::new(pm.dom(), |p: ProcId| pm[p].spec_view()),
        tensors: tensor_list_view(image.tensors@),
        storages: storage_list_view(image.storages@),
        limits: Map::new(lm.dom(), |k: (DeploymentId, LocationId, EpochId)| lm[k] as nat),
        lost: Map::new(lostm.dom(), |r: Retainer| slot_map_view(lostm[r]@)),
        weights_only: image.weights_only@.to_set(),
        ts: SpecTs {
            up: ts_active,
            conn: ts_active,
            alive: ts_active,
            res: slot_map_view(image.ts_reservations@),
        },
        tasks: Map::empty(),
        gpu_locations: image.gpu_locations@.to_set(),
        device_room: room_view(image.device_room@),
        outside_limits: outside_list_view(image.outside_limits@),
        sessions: kv_map(image.sessions@),
    }
}

// ===========================================================================
// Lists and their maps
// ===========================================================================

/// An index at which list `s` holds key `k` of its map.
pub(crate) proof fn lemma_kv_index<K, V>(s: Seq<(K, V)>, k: K) -> (i: int)
    requires
        kv_dom(s).contains(k),
    ensures
        0 <= i < s.len(),
        s[i].0 == k,
        kv_unique(s) ==> kv_map(s)[k] == s[i].1,
{
    lemma_kv_dom_finite(s);
    let ks = s.map_values(|p: (K, V)| p.0);
    assert(ks.contains(k));
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == k;
    assert(s[i].0 == k);
    i
}

/// Two lists of the same keys in the same order, whose values `f` views alike, map each key to
/// values `f` views alike.
pub(crate) proof fn lemma_kv_same<K, V, W>(s1: Seq<(K, V)>, s2: Seq<(K, V)>, f: spec_fn(V) -> W)
    requires
        s1.len() == s2.len(),
        kv_unique(s1),
        forall|i: int| 0 <= i < s1.len() ==> #[trigger] s1[i].0 == s2[i].0 && f(s1[i].1) == f(s2[i].1),
    ensures
        kv_unique(s2),
        kv_dom(s1) == kv_dom(s2),
        kv_map(s1).dom() == kv_map(s2).dom(),
        forall|k: K| #[trigger] kv_dom(s1).contains(k) ==> f(kv_map(s1)[k]) == f(kv_map(s2)[k]),
{
    lemma_kv_dom_finite(s1);
    lemma_kv_dom_finite(s2);
    assert(kv_unique(s2)) by {
        assert forall|i: int, j: int| 0 <= i < s2.len() && 0 <= j < s2.len() && i != j implies s2[i].0 != s2[j].0 by {
            assert(s1[i].0 == s2[i].0);
            assert(s1[j].0 == s2[j].0);
        };
    };
    let key = |p: (K, V)| p.0;
    assert(s1.map_values(key) =~= s2.map_values(key)) by {
        assert forall|i: int| 0 <= i < s1.len() implies #[trigger] s1.map_values(key)[i] == s2.map_values(key)[i] by {
            assert(s1[i].0 == s2[i].0);
        };
    };
    assert forall|k: K| #[trigger] kv_dom(s1).contains(k) implies f(kv_map(s1)[k]) == f(kv_map(s2)[k]) by {
        let i = lemma_kv_index(s1, k);
        assert(s2[i].0 == k);
        lemma_kv_dom_finite(s2);
    };
}

/// A list of a dense map's keys in its order, with values `f` views as `g` views the map's, maps
/// each key to such a value.
pub(crate) proof fn lemma_dense_list<K: TableKey, V, P, W>(
    m: DenseMap<K, V>,
    s: Seq<(K, P)>,
    f: spec_fn(V) -> W,
    g: spec_fn(P) -> W,
)
    requires
        m.wf(),
        s.len() == m.keys_spec().len(),
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i].0 == m.keys_spec()[i] && g(s[i].1) == f(m.vals_spec()[i]),
    ensures
        kv_unique(s),
        kv_dom(s) == m.dom_spec(),
        forall|k: K| #[trigger] m.dom_spec().contains(k) ==> g(kv_map(s)[k]) == f(m.map_view()[k]),
{
    m.lemma_wf_facts();
    lemma_kv_dom_finite(s);
    assert(kv_unique(s)) by {
        assert forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j implies s[i].0 != s[j].0 by {
            assert(s[i].0 == m.keys_spec()[i]);
            assert(s[j].0 == m.keys_spec()[j]);
        };
    };
    let key = |p: (K, P)| p.0;
    assert(s.map_values(key) =~= m.keys_spec()) by {
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] s.map_values(key)[i] == m.keys_spec()[i] by {
            assert(s[i].0 == m.keys_spec()[i]);
        };
    };
    assert forall|k: K| #[trigger] m.dom_spec().contains(k) implies g(kv_map(s)[k]) == f(m.map_view()[k]) by {
        assert(m.keys_spec().contains(k));
        let i = choose|i: int| 0 <= i < m.keys_spec().len() && m.keys_spec()[i] == k;
        m.lemma_map_view_at(i);
        assert(s[i].0 == k);
    };
}

/// Copies a list of plain values.
pub(crate) fn copy_vec<T: Copy>(v: &Vec<T>) -> (res: Vec<T>)
    ensures
        res@ == v@,
{
    let mut out: Vec<T> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@ =~= v@.subrange(0, i as int),
        decreases v@.len() - i,
    {
        out.push(v[i]);
        i += 1;
    }
    proof {
        assert(v@.subrange(0, v@.len() as int) =~= v@);
    }
    out
}

/// Copies a deployment's record.
pub(crate) fn clone_dep(src: &DeploymentState) -> (res: DeploymentState)
    requires
        src.wf(),
    ensures
        res.wf(),
        res.spec_view() == src.spec_view(),
{
    let mut named: Vec<(EpochId, Vec<(ClaimantId, Vec<ScopeId>)>)> = Vec::new();
    let mut i: usize = 0;
    while i < src.named.len()
        invariant
            src.wf(),
            0 <= i <= src.named@.len(),
            named@.len() == i,
            forall|j: int| 0 <= j < i ==> {
                let e = #[trigger] named@[j];
                &&& e.0 == src.named@[j].0
                &&& kv_unique(e.1@)
                &&& forall|m: int| 0 <= m < e.1@.len() ==> seq_unique((#[trigger] e.1@[m]).1@)
                &&& by_claimant_view(e.1) == by_claimant_view(src.named@[j].1)
            },
        decreases src.named@.len() - i,
    {
        let by = DeviceStorage::clone_by_claimant(&src.named[i].1);
        proof {
            let sv = src.named@[i as int].1;
            lemma_kv_dom_finite(by@);
            lemma_kv_dom_finite(sv@);
            assert(by_claimant_view(by) =~= by_claimant_view(sv));
        }
        named.push((src.named[i].0, by));
        i += 1;
    }
    let res = DeploymentState {
        claim: src.claim,
        secret: src.secret,
        head: src.head,
        epochs: clone_vec_u64(&src.epochs),
        published: clone_vec_u64(&src.published),
        discarded: clone_vec_u64(&src.discarded),
        named,
    };
    proof {
        let f = |v: Vec<(ClaimantId, Vec<ScopeId>)>| by_claimant_view(v);
        assert forall|j: int| 0 <= j < src.named@.len() implies #[trigger] src.named@[j].0 == res.named@[j].0
            && f(src.named@[j].1) == f(res.named@[j].1) by {
            assert(res.named@[j] == named@[j]);
        };
        lemma_kv_same(src.named@, res.named@, f);
        let nm0 = kv_map(src.named@);
        let nm1 = kv_map(res.named@);
        lemma_kv_dom_finite(src.named@);
        lemma_kv_dom_finite(res.named@);
        assert(res.spec_view().named =~= src.spec_view().named) by {
            assert forall|e: EpochId| #[trigger] nm1.contains_key(e) implies
                res.spec_view().named[e] == src.spec_view().named[e] by {
                assert(f(nm0[e]) == f(nm1[e]));
                assert(by_claimant_view(nm1[e]) =~= res.spec_view().named[e]);
                assert(by_claimant_view(nm0[e]) =~= src.spec_view().named[e]);
            };
        };
        assert(res.spec_view() =~~= src.spec_view());
    }
    res
}

/// Copies a process's record.
pub(crate) fn clone_proc(src: &ProcState) -> (res: ProcState)
    ensures
        res.wf() == src.wf(),
        res.spec_view() == src.spec_view(),
{
    ProcState {
        identity: src.identity,
        lifecycle: src.lifecycle,
        epoch: src.epoch,
        claim: src.claim,
        alive: src.alive,
        shoot: src.shoot,
        reservations: clone_slot_map(&src.reservations),
    }
}

/// Copies a tensor's record.
pub(crate) fn clone_tensor(src: &TensorRecord) -> (res: TensorRecord)
    ensures
        res.wf() == src.wf(),
        res.spec_view() == src.spec_view(),
        res.meta@ == src.meta@,
{
    TensorRecord {
        access: src.access,
        retainers: clone_retainers(&src.retainers),
        publisher: src.publisher,
        writer: src.writer,
        standby: clone_vec_u64(&src.standby),
        storage: src.storage,
        wrote: clone_vec_u64(&src.wrote),
        offset: src.offset,
        len: src.len,
        meta: clone_bytes(&src.meta),
    }
}

/// Copies a storage's derivation.
pub(crate) fn clone_derivation(src: &Option<Derivation>) -> (res: Option<Derivation>)
    ensures
        derivation_view(res) == derivation_view(*src),
{
    match src {
        Some(d) => Some(Derivation {
            key: d.key,
            sources: copy_vec(&d.sources),
            meta: clone_bytes(&d.meta),
            tag: d.tag,
        }),
        None => None,
    }
}

// ===========================================================================
// Checks of an image
// ===========================================================================

/// Whether the keys of `v` are distinct.
pub(crate) fn keys_unique<K: TableKey + Copy, V>(v: &Vec<(K, V)>) -> (res: bool)
    ensures
        res ==> kv_unique(v@),
{
    let mut seen: DenseMap<K, ()> = DenseMap::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            seen.wf(),
            forall|j: int| 0 <= j < i ==> #[trigger] seen.dom_spec().contains(v@[j].0),
            forall|j: int, l: int| 0 <= j < i && 0 <= l < i && j != l ==> v@[j].0 != v@[l].0,
        decreases v@.len() - i,
    {
        let k = v[i].0;
        if seen.contains_key(&k) {
            return false;
        }
        let ghost seen0 = seen;
        seen.insert(k, ());
        proof {
            assert(seen.map_view().dom() =~= seen.dom_spec());
            assert(seen0.map_view().dom() =~= seen0.dom_spec());
            assert forall|j: int| 0 <= j < i + 1 implies #[trigger] seen.dom_spec().contains(v@[j].0) by {
                if j < i {
                    assert(seen0.dom_spec().contains(v@[j].0));
                }
            };
            assert forall|j: int, l: int| 0 <= j < i + 1 && 0 <= l < i + 1 && j != l implies v@[j].0 != v@[l].0 by {
                if j == i {
                    assert(seen0.dom_spec().contains(v@[l].0));
                } else if l == i {
                    assert(seen0.dom_spec().contains(v@[j].0));
                }
            };
        }
        i += 1;
    }
    true
}

/// Whether the items of `v` are distinct.
pub(crate) fn items_unique<T: TableKey + Copy>(v: &Vec<T>) -> (res: bool)
    ensures
        res ==> seq_unique(v@),
{
    let mut seen: DenseMap<T, ()> = DenseMap::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            seen.wf(),
            forall|j: int| 0 <= j < i ==> #[trigger] seen.dom_spec().contains(v@[j]),
            forall|j: int, l: int| 0 <= j < i && 0 <= l < i && j != l ==> v@[j] != v@[l],
        decreases v@.len() - i,
    {
        let k = v[i];
        if seen.contains_key(&k) {
            return false;
        }
        let ghost seen0 = seen;
        seen.insert(k, ());
        proof {
            assert(seen.map_view().dom() =~= seen.dom_spec());
            assert(seen0.map_view().dom() =~= seen0.dom_spec());
            assert forall|j: int| 0 <= j < i + 1 implies #[trigger] seen.dom_spec().contains(v@[j]) by {
                if j < i {
                    assert(seen0.dom_spec().contains(v@[j]));
                }
            };
            assert forall|j: int, l: int| 0 <= j < i + 1 && 0 <= l < i + 1 && j != l implies v@[j] != v@[l] by {
                if j == i {
                    assert(seen0.dom_spec().contains(v@[l]));
                } else if l == i {
                    assert(seen0.dom_spec().contains(v@[j]));
                }
            };
        }
        i += 1;
    }
    true
}

/// Whether `v` is a map of reservation slots to positive byte counts.
pub(crate) fn slot_map_ok(v: &Vec<((LocationId, ItemId), u64)>) -> (res: bool)
    ensures
        res ==> slot_map_wf(v@),
{
    if !keys_unique(v) {
        return false;
    }
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|j: int| 0 <= j < i ==> v@[j].1 > 0,
        decreases v@.len() - i,
    {
        if v[i].1 == 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether a deployment's record is well formed, its published epochs among its epochs and
/// disjoint from its discarded epochs.
pub(crate) fn dep_ok(d: &DeploymentState) -> (res: bool)
    ensures
        res ==> d.wf(),
        res ==> d.spec_view().published.subset_of(d.spec_view().epochs),
        res ==> d.spec_view().epochs.disjoint(d.spec_view().discarded),
{
    if !items_unique(&d.epochs) || !items_unique(&d.published) || !items_unique(&d.discarded) || !keys_unique(&d.named) {
        return false;
    }
    let mut i: usize = 0;
    while i < d.named.len()
        invariant
            0 <= i <= d.named@.len(),
            forall|j: int| 0 <= j < i ==> {
                &&& kv_unique((#[trigger] d.named@[j]).1@)
                &&& forall|m: int| 0 <= m < d.named@[j].1@.len() ==> seq_unique((#[trigger] d.named@[j].1@[m]).1@)
            },
        decreases d.named@.len() - i,
    {
        let by = &d.named[i].1;
        if !keys_unique(by) {
            return false;
        }
        let mut c: usize = 0;
        while c < by.len()
            invariant
                0 <= c <= by@.len(),
                forall|m: int| 0 <= m < c ==> seq_unique((#[trigger] by@[m]).1@),
            decreases by@.len() - c,
        {
            if !items_unique(&by[c].1) {
                return false;
            }
            c += 1;
        }
        i += 1;
    }
    let mut p: usize = 0;
    while p < d.published.len()
        invariant
            0 <= p <= d.published@.len(),
            forall|j: int| 0 <= j < p ==> d.epochs@.to_set().contains(#[trigger] d.published@[j]),
        decreases d.published@.len() - p,
    {
        if !set_u64_contains(&d.epochs, d.published[p]) {
            return false;
        }
        p += 1;
    }
    let mut e: usize = 0;
    while e < d.epochs.len()
        invariant
            0 <= e <= d.epochs@.len(),
            forall|j: int| 0 <= j < e ==> !d.discarded@.to_set().contains(#[trigger] d.epochs@[j]),
        decreases d.epochs@.len() - e,
    {
        if set_u64_contains(&d.discarded, d.epochs[e]) {
            return false;
        }
        e += 1;
    }
    proof {
        assert forall|ep: EpochId| d.published@.to_set().contains(ep) implies d.epochs@.to_set().contains(ep) by {
            let j = choose|j: int| 0 <= j < d.published@.len() && d.published@[j] == ep;
        };
        assert forall|ep: EpochId| d.epochs@.to_set().contains(ep) implies !d.discarded@.to_set().contains(ep) by {
            let j = choose|j: int| 0 <= j < d.epochs@.len() && d.epochs@[j] == ep;
        };
    }
    true
}

/// Whether a tensor's lists hold each process and retainer once.
pub(crate) fn tensor_wf_ok(t: &TensorRecord) -> (res: bool)
    ensures
        res ==> t.wf(),
{
    items_unique(&t.retainers) && items_unique(&t.standby) && items_unique(&t.wrote)
}

/// The tensor invariant (`tensor_inv`) of the spec at tensor `id`.
pub(crate) open spec fn tensor_ok_at(s: DeviceStorageSpec, id: TensorId) -> bool {
    let t = s.tensors[id];
    &&& !t.retainers.is_empty()
    &&& forall|r: Retainer| #[trigger] t.retainers.contains(r) ==> r.0 == t.publisher.0
    &&& s.storages.contains_key(t.storage)
    &&& s.storages[t.storage].location == id.1
    &&& s.storages[t.storage].state == StorageState::Retained
    &&& s.storages[t.storage].owner == t.publisher.0
    &&& t.offset + t.len <= s.storages[t.storage].size
    &&& (t.access == TensorAccess::Private ==> forall|id2: TensorId|
        #[trigger] s.tensors.contains_key(id2) && id2 != id ==> s.tensors[id2].storage != t.storage)
    &&& (t.access == TensorAccess::Shared ==> t.writer.is_none() && t.standby.is_empty())
    &&& match t.writer {
        Some(w) => s.procs.contains_key(w) && !t.standby.contains(w),
        None => true,
    }
    &&& forall|q: ProcId| #[trigger] t.standby.contains(q) ==> s.procs.contains_key(q)
    &&& forall|q: ProcId| #[trigger] t.wrote.contains(q) ==>
        s.procs.contains_key(q) && (s.procs[q].alive ==> t.writer == Some(q))
}

impl DeviceStorage {
    /// Whether process `p` is known, and whether it is alive.
    pub(crate) fn proc_alive(&self, p: ProcId) -> (res: Option<bool>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(alive) => self.spec_view().procs.contains_key(p) && self.spec_view().procs[p].alive == alive,
                None => !self.spec_view().procs.contains_key(p),
            },
    {
        match self.find_proc(p) {
            Some(idx) => Some(self.procs[idx].1.alive),
            None => None,
        }
    }

    /// Whether every process of `v` is known.
    pub(crate) fn procs_known(&self, v: &Vec<ProcId>) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res ==> forall|q: ProcId| #[trigger] v@.to_set().contains(q) ==> self.spec_view().procs.contains_key(q),
    {
        let mut i: usize = 0;
        while i < v.len()
            invariant
                self.wf_struct(),
                0 <= i <= v@.len(),
                forall|j: int| 0 <= j < i ==> self.spec_view().procs.contains_key(#[trigger] v@[j]),
            decreases v@.len() - i,
        {
            if self.proc_alive(v[i]).is_none() {
                return false;
            }
            i += 1;
        }
        proof {
            assert forall|q: ProcId| #[trigger] v@.to_set().contains(q) implies self.spec_view().procs.contains_key(q) by {
                let j = choose|j: int| 0 <= j < v@.len() && v@[j] == q;
            };
        }
        true
    }

    /// Whether tensor `x`, of record `t`, holds the tensor invariant.
    pub(crate) fn tensor_ok(&self, x: TensorId, t: &TensorRecord) -> (res: bool)
        requires
            self.wf_struct(),
            self.tensors.dom_spec().contains(x),
            *t == self.tensors.map_view()[x],
        ensures
            res ==> tensor_ok_at(self.spec_view(), x),
    {
        let ghost sv = self.spec_view();
        let ghost tv = t.spec_view();
        proof {
            assert(sv.tensors.contains_key(x));
            assert(sv.tensors[x] == tv);
        }
        if t.retainers.len() == 0 {
            return false;
        }
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                0 <= i <= t.retainers@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] t.retainers@[j]).0 == t.publisher.0,
            decreases t.retainers@.len() - i,
        {
            if t.retainers[i].0 != t.publisher.0 {
                return false;
            }
            i += 1;
        }
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let rec = match self.storages.get(&t.storage) {
            Some(rec) => rec,
            None => return false,
        };
        if rec.location != x.1 || !matches!(rec.state, StorageState::Retained) || rec.owner != t.publisher.0
            || t.offset > rec.size || t.len > rec.size - t.offset {
            return false;
        }
        if matches!(t.access, TensorAccess::Private) && rec.members.len() != 1 {
            return false;
        }
        if matches!(t.access, TensorAccess::Shared) && (t.writer.is_some() || t.standby.len() != 0) {
            return false;
        }
        match t.writer {
            Some(w) => {
                if self.proc_alive(w).is_none() || set_u64_contains(&t.standby, w) {
                    return false;
                }
            }
            None => {}
        }
        if !self.procs_known(&t.standby) {
            return false;
        }
        let mut k: usize = 0;
        while k < t.wrote.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= k <= t.wrote@.len(),
                forall|j: int| 0 <= j < k ==> {
                    let q = #[trigger] t.wrote@[j];
                    &&& sv.procs.contains_key(q)
                    &&& (sv.procs[q].alive ==> t.writer == Some(q))
                },
            decreases t.wrote@.len() - k,
        {
            let q = t.wrote[k];
            match self.proc_alive(q) {
                Some(alive) => {
                    if alive && t.writer != Some(q) {
                        return false;
                    }
                }
                None => return false,
            }
            k += 1;
        }
        proof {
            let s = t.storage;
            assert(sv.storages.contains_key(s));
            assert(sv.storages[s] == rec.spec_view());
            assert forall|r: Retainer| #[trigger] tv.retainers.contains(r) implies r.0 == tv.publisher.0 by {
                let j = choose|j: int| 0 <= j < t.retainers@.len() && t.retainers@[j] == r;
            };
            assert(!tv.retainers.is_empty()) by {
                assert(tv.retainers.contains(t.retainers@[0]));
            };
            if t.access == TensorAccess::Private {
                let mem = members_view(self.storages);
                assert(mem[s] == rec.members.dom_spec());
                assert(mem[sv.tensors[x].storage].contains(x));
                rec.members.lemma_wf_facts();
                assert(rec.members.keys_spec().contains(x));
                assert(rec.members.keys_spec()[0] == x);
                assert forall|id2: TensorId| #[trigger] sv.tensors.contains_key(id2) && id2 != x
                    implies sv.tensors[id2].storage != s by {
                    if sv.tensors[id2].storage == s {
                        assert(mem[sv.tensors[id2].storage].contains(id2));
                        assert(rec.members.keys_spec().contains(id2));
                    }
                };
            }
            if tv.access == TensorAccess::Shared {
                assert(tv.standby =~= Set::<ProcId>::empty());
            }
            match t.writer {
                Some(w) => {
                    assert(!tv.standby.contains(w));
                }
                None => {}
            }
            assert forall|q: ProcId| #[trigger] tv.wrote.contains(q) implies
                sv.procs.contains_key(q) && (sv.procs[q].alive ==> tv.writer == Some(q)) by {
                let j = choose|j: int| 0 <= j < t.wrote@.len() && t.wrote@[j] == q;
            };
        }
        true
    }

    /// Whether every tensor holds the tensor invariant and every retained storage holds a
    /// tensor (`tensor_inv`).
    pub(crate) fn tensors_ok(&self) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res ==> self.spec_view().tensor_inv(),
    {
        let ghost sv = self.spec_view();
        let mut i: usize = 0;
        proof {
            self.tensors.lemma_wf_facts();
        }
        while i < self.tensors.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= i <= self.tensors.keys_spec().len(),
                forall|j: int| 0 <= j < i ==> tensor_ok_at(sv, #[trigger] self.tensors.keys_spec()[j]),
            decreases self.tensors.keys_spec().len() - i,
        {
            proof {
                self.tensors.lemma_map_view_at(i as int);
            }
            let x = *self.tensors.key_at(i);
            if !self.tensor_ok(x, self.tensors.val_at(i)) {
                return false;
            }
            i += 1;
        }
        let mut k: usize = 0;
        proof {
            self.storages.lemma_wf_facts();
        }
        while k < self.storages.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= k <= self.storages.keys_spec().len(),
                forall|j: int| 0 <= j < k ==> {
                    let s = #[trigger] self.storages.keys_spec()[j];
                    sv.storages[s].state == StorageState::Retained ==>
                        exists|x: TensorId| #[trigger] sv.tensors.contains_key(x) && sv.tensors[x].storage == s
                },
            decreases self.storages.keys_spec().len() - k,
        {
            proof {
                self.storages.lemma_map_view_at(k as int);
            }
            let rec = self.storages.val_at(k);
            if matches!(rec.state, StorageState::Retained) && rec.members.is_empty() {
                return false;
            }
            proof {
                let s = self.storages.keys_spec()[k as int];
                if rec.state == StorageState::Retained {
                    let mem = members_view(self.storages);
                    assert(mem[s] == rec.members.dom_spec());
                    rec.members.lemma_wf_facts();
                    let x = rec.members.keys_spec()[0];
                    assert(rec.members.dom_spec().contains(x));
                    assert(mem.contains_key(s) && mem[s].contains(x));
                    assert(sv.tensors.contains_key(x) && sv.tensors[x].storage == s);
                }
            }
            k += 1;
        }
        proof {
            assert forall|id: TensorId| #[trigger] sv.tensors.contains_key(id) implies tensor_ok_at(sv, id) by {
                assert(self.tensors.keys_spec().contains(id));
                let j = choose|j: int| 0 <= j < self.tensors.keys_spec().len() && self.tensors.keys_spec()[j] == id;
            };
            assert forall|s: StorageId| #[trigger] sv.storages.contains_key(s) && sv.storages[s].state == StorageState::Retained
                implies exists|x: TensorId| #[trigger] sv.tensors.contains_key(x) && sv.tensors[x].storage == s by {
                assert(self.storages.keys_spec().contains(s));
                let j = choose|j: int| 0 <= j < self.storages.keys_spec().len() && self.storages.keys_spec()[j] == s;
            };
        }
        true
    }

    /// Whether every deployment publishes only its epochs and every limit names a deployment
    /// (`dep_and_quota_inv`).
    pub(crate) fn deps_ok(&self) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res ==> self.spec_view().dep_and_quota_inv(),
    {
        let ghost sv = self.spec_view();
        let mut i: usize = 0;
        while i < self.deployments.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.deployments@.len(),
                forall|j: int| 0 <= j < i ==> {
                    let dep = (#[trigger] self.deployments@[j]).1.spec_view();
                    &&& dep.published.subset_of(dep.epochs)
                    &&& dep.epochs.disjoint(dep.discarded)
                },
            decreases self.deployments@.len() - i,
        {
            if !dep_ok(&self.deployments[i].1) {
                return false;
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < self.limits.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= k <= self.limits@.len(),
                forall|j: int| 0 <= j < k ==> sv.deployments.contains_key((#[trigger] self.limits@[j]).0.0),
            decreases self.limits@.len() - k,
        {
            if self.find_dep(self.limits[k].0.0).is_none() {
                return false;
            }
            k += 1;
        }
        let mut r: usize = 0;
        while r < self.device_room.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= r <= self.device_room@.len(),
                forall|j: int| 0 <= j < r ==> sv.gpu_locations.contains((#[trigger] self.device_room@[j]).0),
            decreases self.device_room@.len() - r,
        {
            if !set_u32_contains(&self.gpu_locations, self.device_room[r].0) {
                return false;
            }
            r += 1;
        }
        let mut ol: usize = 0;
        proof {
            reveal(outside_limits_wf);
            self.outside_limits.lemma_wf_facts();
        }
        while ol < self.outside_limits.len()
            invariant
                self.wf_struct(),
                self.outside_limits.wf(),
                sv == self.spec_view(),
                0 <= ol <= self.outside_limits.keys_spec().len(),
                forall|j: int| 0 <= j < ol ==> sv.gpu_locations.contains((#[trigger] self.outside_limits.keys_spec()[j]).1),
            decreases self.outside_limits.keys_spec().len() - ol,
        {
            let key = *self.outside_limits.key_at(ol);
            if !set_u32_contains(&self.gpu_locations, key.1) {
                return false;
            }
            ol += 1;
        }
        proof {
            lemma_kv_dom_finite(self.deployments@);
            lemma_kv_dom_finite(self.limits@);
            lemma_kv_dom_finite(self.lost@);
            lemma_kv_dom_finite(self.device_room@);
            self.outside_limits.lemma_wf_facts();
            assert(self.outside_limits.dom_spec().finite());
            assert forall|d: DeploymentId| #[trigger] sv.deployments.contains_key(d) implies {
                &&& sv.deployments[d].published.subset_of(sv.deployments[d].epochs)
                &&& sv.deployments[d].epochs.disjoint(sv.deployments[d].discarded)
            } by {
                let j = lemma_kv_index(self.deployments@, d);
                assert(self.deployments@[j].1.spec_view().published.subset_of(self.deployments@[j].1.spec_view().epochs));
                assert(self.deployments@[j].1.spec_view().epochs.disjoint(self.deployments@[j].1.spec_view().discarded));
            };
            assert forall|key: (DeploymentId, LocationId, EpochId)| #[trigger] sv.limits.contains_key(key) implies
                sv.limits[key] > 0 && sv.deployments.contains_key(key.0) by {
                let j = lemma_kv_index(self.limits@, key);
                assert(sv.deployments.contains_key(self.limits@[j].0.0));
            };
            assert forall|r: Retainer| #[trigger] sv.lost.contains_key(r) implies {
                &&& sv.lost[r].dom().finite()
                &&& forall|slot: (LocationId, ItemId)| #[trigger] sv.lost[r].contains_key(slot) ==> sv.lost[r][slot] > 0
            } by {
                let j = lemma_kv_index(self.lost@, r);
                let v = self.lost@[j].1@;
                assert forall|slot: (LocationId, ItemId)| #[trigger] sv.lost[r].contains_key(slot) implies sv.lost[r][slot] > 0 by {
                    lemma_kv_dom_finite(v);
                    let m = lemma_kv_index(v, slot);
                };
            };
            assert forall|slot: (LocationId, ItemId)| #[trigger] sv.ts.res.contains_key(slot) implies sv.ts.res[slot] > 0 by {
                lemma_kv_dom_finite(self.ts_reservations@);
                let m = lemma_kv_index(self.ts_reservations@, slot);
            };
            assert forall|g: LocationId| #[trigger] sv.device_room.contains_key(g) implies sv.gpu_locations.contains(g) by {
                let m = lemma_kv_index(self.device_room@, g);
                assert(sv.gpu_locations.contains(self.device_room@[m].0));
            };
            assert forall|k: (DeploymentId, LocationId)| #[trigger] sv.outside_limits.contains_key(k) implies
                sv.outside_limits[k] > 0 && sv.gpu_locations.contains(k.1) by {
                assert(self.outside_limits.keys_spec().contains(k));
                let m = choose|m: int| 0 <= m < self.outside_limits.keys_spec().len()
                    && self.outside_limits.keys_spec()[m] == k;
                assert(sv.gpu_locations.contains(self.outside_limits.keys_spec()[m].1));
            };
            reveal(DeviceStorageSpec::outside_limits_map_inv);
            assert(DeviceStorageSpec::outside_limits_map_inv(sv.outside_limits, sv.gpu_locations));
        }
        true
    }

    /// Whether every process is launched, a finished fence's process is out, and only a
    /// connected process reserves (`proc_inv`, `reserved_live`).
    pub(crate) fn procs_ok(&self) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res ==> self.spec_view().proc_inv(),
            res ==> self.spec_view().reserved_live(),
    {
        let ghost sv = self.spec_view();
        let mut i: usize = 0;
        while i < self.procs.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.procs@.len(),
                forall|j: int| 0 <= j < i ==> {
                    let st = (#[trigger] self.procs@[j]).1;
                    &&& st.lifecycle != ProcLifecycle::Idle
                    &&& (st.shoot == ShootState::Done ==> !st.alive)
                    &&& (st.reservations@.len() > 0 ==> st.lifecycle == ProcLifecycle::Connected)
                },
            decreases self.procs@.len() - i,
        {
            let st = &self.procs[i].1;
            if matches!(st.lifecycle, ProcLifecycle::Idle)
                || (matches!(st.shoot, ShootState::Done) && st.alive)
                || (st.reservations.len() > 0 && !matches!(st.lifecycle, ProcLifecycle::Connected)) {
                return false;
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.procs@);
            assert forall|p: ProcId| #[trigger] sv.procs.contains_key(p) implies {
                let st = sv.procs[p];
                &&& st.lifecycle != ProcLifecycle::Idle
                &&& (st.shoot == ShootState::Done ==> !st.alive)
                &&& st.reservations.dom().finite()
                &&& forall|slot: (LocationId, ItemId)| #[trigger] st.reservations.contains_key(slot) ==> st.reservations[slot] > 0
            } by {
                let j = lemma_kv_index(self.procs@, p);
                let v = self.procs@[j].1.reservations@;
                assert forall|slot: (LocationId, ItemId)| #[trigger] sv.procs[p].reservations.contains_key(slot) implies
                    sv.procs[p].reservations[slot] > 0 by {
                    lemma_kv_dom_finite(v);
                    let m = lemma_kv_index(v, slot);
                };
            };
            assert forall|p: ProcId, slot: (LocationId, ItemId)|
                #[trigger] sv.procs.contains_key(p) && #[trigger] sv.procs[p].reservations.contains_key(slot)
                && sv.procs[p].reservations[slot] > 0 implies sv.procs[p].lifecycle == ProcLifecycle::Connected by {
                let j = lemma_kv_index(self.procs@, p);
                let v = self.procs@[j].1.reservations@;
                lemma_kv_dom_finite(v);
                let m = lemma_kv_index(v, slot);
            };
            assert forall|slot: (LocationId, ItemId)| #[trigger] sv.ts.res.contains_key(slot) && sv.ts.res[slot] > 0
                implies sv.ts.conn by {
                lemma_kv_dom_finite(self.ts_reservations@);
                let m = lemma_kv_index(self.ts_reservations@, slot);
            };
        }
        true
    }

    /// Whether every quota stated on a GPU holds its usage (`quota_bound`).
    pub(crate) fn quotas_ok(&self) -> (res: bool)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
            self.spec_view().proc_inv(),
            self.spec_view().dep_and_quota_inv(),
        ensures
            res ==> self.spec_view().quota_bound(),
    {
        let ghost sv = self.spec_view();
        let mut i: usize = 0;
        while i < self.limits.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                sv.tensor_inv(),
                sv.proc_inv(),
                sv.dep_and_quota_inv(),
                0 <= i <= self.limits@.len(),
                forall|j: int| 0 <= j < i ==> {
                    let key = (#[trigger] self.limits@[j]).0;
                    sv.gpu_locations.contains(key.1) ==> sv.usage(key.0, key.1) <= self.limits@[j].1
                },
            decreases self.limits@.len() - i,
        {
            let (key, lim) = self.limits[i];
            if set_u32_contains(&self.gpu_locations, key.1) {
                match self.usage_checked_with(key.0, key.1, &self.procs, &self.lost, &self.ts_reservations, Ghost(sv)) {
                    Some(u) => {
                        if u > lim {
                            return false;
                        }
                    }
                    None => return false,
                }
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.limits@);
            assert forall|d: DeploymentId, g: LocationId| sv.gpu_locations.contains(g) implies sv.fits(d, g) by {
                assert forall|e: EpochId| #[trigger] sv.limits.contains_key((d, g, e)) && sv.limits[(d, g, e)] > 0
                    implies sv.usage(d, g) <= sv.limits[(d, g, e)] by {
                    let j = lemma_kv_index(self.limits@, (d, g, e));
                    assert(self.limits@[j].0 == (d, g, e));
                };
            };
        }
        true
    }

    /// Whether every calibrated GPU's room holds what the ledger counts there (`device_bound`).
    pub(crate) fn devices_ok(&self) -> (res: bool)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
            self.spec_view().proc_inv(),
            self.spec_view().dep_and_quota_inv(),
        ensures
            res ==> self.spec_view().device_bound(),
    {
        let ghost sv = self.spec_view();
        let mut i: usize = 0;
        while i < self.device_room.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                sv.tensor_inv(),
                sv.proc_inv(),
                sv.dep_and_quota_inv(),
                0 <= i <= self.device_room@.len(),
                forall|j: int| 0 <= j < i ==>
                    sv.device_usage((#[trigger] self.device_room@[j]).0) <= self.device_room@[j].1 as nat,
            decreases self.device_room@.len() - i,
        {
            let (gpu, room) = self.device_room[i];
            match self.device_usage_checked_with(gpu, &self.procs, &self.lost, &self.ts_reservations, Ghost(sv)) {
                Some(u) => {
                    if u > room {
                        return false;
                    }
                }
                None => return false,
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.device_room@);
            assert forall|g: LocationId| #[trigger] sv.device_fits(g) by {
                if sv.device_room.contains_key(g) {
                    let j = lemma_kv_index(self.device_room@, g);
                    assert(self.device_room@[j].0 == g);
                }
            };
        }
        true
    }

    /// Whether every declared outside-quota cap holds its usage (`outside_bound`) and no lost
    /// reservation carries an outside-quota item (`no_lost_outside`).
    pub(crate) fn outside_ok(&self) -> (res: bool)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
            self.spec_view().proc_inv(),
            self.spec_view().dep_and_quota_inv(),
        ensures
            res ==> self.spec_view().outside_bound(),
            res ==> self.spec_view().no_lost_outside(),
    {
        let ghost sv = self.spec_view();
        let mut l: usize = 0;
        while l < self.lost.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= l <= self.lost@.len(),
                forall|j: int, m: int|
                    0 <= j < l && 0 <= m < (#[trigger] self.lost@[j]).1@.len()
                        ==> !item_outside((#[trigger] self.lost@[j].1@[m]).0.1),
            decreases self.lost@.len() - l,
        {
            let slots = &self.lost[l].1;
            let mut s: usize = 0;
            while s < slots.len()
                invariant
                    self.wf_struct(),
                    sv == self.spec_view(),
                    0 <= l < self.lost@.len(),
                    slots@ == self.lost@[l as int].1@,
                    0 <= s <= slots@.len(),
                    forall|m: int| 0 <= m < s ==> !item_outside((#[trigger] slots@[m]).0.1),
                decreases slots@.len() - s,
            {
                if item_outside_exec(slots[s].0.1) {
                    return false;
                }
                s += 1;
            }
            l += 1;
        }
        proof {
            reveal(outside_limits_wf);
            self.outside_limits.lemma_wf_facts();
        }
        let mut i: usize = 0;
        while i < self.outside_limits.len()
            invariant
                self.wf_struct(),
                self.outside_limits.wf(),
                sv == self.spec_view(),
                sv.tensor_inv(),
                sv.proc_inv(),
                sv.dep_and_quota_inv(),
                0 <= i <= self.outside_limits.keys_spec().len(),
                forall|j: int| 0 <= j < i ==> {
                    let k = #[trigger] self.outside_limits.keys_spec()[j];
                    sv.worker_outside_bytes(k.0, k.1) <= self.outside_limits.vals_spec()[j] as nat
                },
            decreases self.outside_limits.keys_spec().len() - i,
        {
            let (d, gpu) = *self.outside_limits.key_at(i);
            let lim = *self.outside_limits.val_at(i);
            match Self::worker_outside_bytes_checked(&self.procs, &self.lost, Ghost(sv), d, gpu) {
                Some(u) => {
                    if u > lim {
                        return false;
                    }
                }
                None => return false,
            }
            i += 1;
        }
        proof {
            reveal(DeviceStorageSpec::no_lost_outside);
            reveal(DeviceStorageSpec::outside_bound);
            lemma_kv_dom_finite(self.lost@);
            assert forall|r: Retainer, slot: (LocationId, ItemId)|
                #[trigger] sv.lost.contains_key(r) && #[trigger] sv.lost[r].contains_key(slot)
            implies !item_outside(slot.1) by {
                let j = lemma_kv_index(self.lost@, r);
                let v = self.lost@[j].1@;
                lemma_kv_dom_finite(v);
                let m = lemma_kv_index(v, slot);
                assert(self.lost@[j].1@[m].0 == slot);
            };
            self.outside_limits.lemma_wf_facts();
            assert forall|d: DeploymentId, g: LocationId| #[trigger] sv.outside_fits(d, g) by {
                if sv.outside_limits.contains_key((d, g)) {
                    assert(self.outside_limits.keys_spec().contains((d, g)));
                    let j = choose|j: int| 0 <= j < self.outside_limits.keys_spec().len()
                        && self.outside_limits.keys_spec()[j] == (d, g);
                    self.outside_limits.lemma_map_view_at(j);
                    assert(sv.worker_outside_bytes(d, g) <= self.outside_limits.vals_spec()[j] as nat);
                }
            };
        }
        true
    }

    /// Copies `self.outside_limits` into a plain key-value list preserving `outside_list_view`.
    fn copy_outside_limits(&self) -> (res: Vec<((DeploymentId, LocationId), u64)>)
        requires
            self.wf_struct(),
        ensures
            outside_list_view(res@) == outside_limits_view(self.outside_limits),
    {
        let mut out: Vec<((DeploymentId, LocationId), u64)> = Vec::new();
        let mut ol: usize = 0;
        proof {
            reveal(outside_limits_wf);
            self.outside_limits.lemma_wf_facts();
        }
        while ol < self.outside_limits.len()
            invariant
                self.wf_struct(),
                self.outside_limits.wf(),
                0 <= ol <= self.outside_limits.keys_spec().len(),
                out@.len() == ol,
                forall|j: int| 0 <= j < ol ==> #[trigger] out@[j].0 == self.outside_limits.keys_spec()[j]
                    && out@[j].1 == self.outside_limits.vals_spec()[j],
            decreases self.outside_limits.keys_spec().len() - ol,
        {
            let k = *self.outside_limits.key_at(ol);
            let v = *self.outside_limits.val_at(ol);
            out.push((k, v));
            ol += 1;
        }
        proof {
            let fnat = |v: u64| v as nat;
            lemma_dense_list(self.outside_limits, out@, fnat, fnat);
            assert(outside_list_view(out@) =~= outside_limits_view(self.outside_limits));
        }
        out
    }

    /// The machine as plain data: everything it holds but the outputs not taken yet.
    pub fn image(&self) -> (res: Image)
        requires
            self.inv(),
        ensures
            image_state(res) == self.abstract_state(),
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        // Deployments, processes and lost reservations: each record copied.
        let mut deployments: Vec<(DeploymentId, DeploymentState)> = Vec::new();
        let mut i: usize = 0;
        while i < self.deployments.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.deployments@.len(),
                deployments@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] deployments@[j].0 == self.deployments@[j].0
                    && deployments@[j].1.spec_view() == self.deployments@[j].1.spec_view(),
            decreases self.deployments@.len() - i,
        {
            let dep = clone_dep(&self.deployments[i].1);
            deployments.push((self.deployments[i].0, dep));
            i += 1;
        }
        let mut procs: Vec<(ProcId, ProcState)> = Vec::new();
        let mut p: usize = 0;
        while p < self.procs.len()
            invariant
                0 <= p <= self.procs@.len(),
                procs@.len() == p,
                forall|j: int| 0 <= j < p ==> #[trigger] procs@[j].0 == self.procs@[j].0
                    && procs@[j].1.spec_view() == self.procs@[j].1.spec_view(),
            decreases self.procs@.len() - p,
        {
            let st = clone_proc(&self.procs[p].1);
            procs.push((self.procs[p].0, st));
            p += 1;
        }
        let mut lost: Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)> = Vec::new();
        let mut l: usize = 0;
        while l < self.lost.len()
            invariant
                0 <= l <= self.lost@.len(),
                lost@.len() == l,
                forall|j: int| 0 <= j < l ==> #[trigger] lost@[j].0 == self.lost@[j].0 && lost@[j].1@ == self.lost@[j].1@,
            decreases self.lost@.len() - l,
        {
            let slots = clone_slot_map(&self.lost[l].1);
            lost.push((self.lost[l].0, slots));
            l += 1;
        }
        // The ledger: tensors and storages in the order the maps hold them.
        let mut tensors: Vec<(TensorId, TensorRecord)> = Vec::new();
        let mut t: usize = 0;
        proof {
            self.tensors.lemma_wf_facts();
        }
        while t < self.tensors.len()
            invariant
                self.wf_struct(),
                0 <= t <= self.tensors.keys_spec().len(),
                tensors@.len() == t,
                forall|j: int| 0 <= j < t ==> #[trigger] tensors@[j].0 == self.tensors.keys_spec()[j]
                    && tensors@[j].1.spec_view() == self.tensors.vals_spec()[j].spec_view(),
            decreases self.tensors.keys_spec().len() - t,
        {
            let x = *self.tensors.key_at(t);
            let rec = clone_tensor(self.tensors.val_at(t));
            tensors.push((x, rec));
            t += 1;
        }
        let mut storages: Vec<(StorageId, StorageImage)> = Vec::new();
        let mut s: usize = 0;
        proof {
            self.storages.lemma_wf_facts();
        }
        while s < self.storages.len()
            invariant
                self.wf_struct(),
                0 <= s <= self.storages.keys_spec().len(),
                storages@.len() == s,
                forall|j: int| 0 <= j < s ==> #[trigger] storages@[j].0 == self.storages.keys_spec()[j]
                    && storages@[j].1.spec_view() == self.storages.vals_spec()[j].spec_view(),
            decreases self.storages.keys_spec().len() - s,
        {
            let id = *self.storages.key_at(s);
            let rec = self.storages.val_at(s);
            storages.push((id, StorageImage {
                location: rec.location,
                size: rec.size,
                owner: rec.owner,
                state: rec.state,
                origin: rec.origin,
                derivation: clone_derivation(&rec.derivation),
            }));
            s += 1;
        }
        let outside_limits = self.copy_outside_limits();
        let res = Image {
            heads: copy_vec(&self.heads),
            deployments,
            procs,
            tensors,
            storages,
            limits: copy_vec(&self.limits),
            lost,
            weights_only: copy_vec(&self.weights_only),
            ts_reservations: clone_slot_map(&self.ts_reservations),
            gpu_locations: clone_vec_u32(&self.gpu_locations),
            device_room: copy_vec(&self.device_room),
            outside_limits,
            locations: clone_vec_u32(&self.locations),
            sessions: copy_vec(&self.sessions),
            next_storage: self.next_storage,
        };
        proof {
            let sv = self.spec_view();
            let is = image_state(res);
            let fd = |v: DeploymentState| v.spec_view();
            assert forall|j: int| 0 <= j < self.deployments@.len() implies #[trigger] self.deployments@[j].0 == res.deployments@[j].0
                && fd(self.deployments@[j].1) == fd(res.deployments@[j].1) by {
                assert(res.deployments@[j].0 == self.deployments@[j].0);
                assert(res.deployments@[j].1.spec_view() == self.deployments@[j].1.spec_view());
            };
            lemma_kv_same(self.deployments@, res.deployments@, fd);
            assert(is.deployments =~= sv.deployments);
            let fp = |v: ProcState| v.spec_view();
            assert forall|j: int| 0 <= j < self.procs@.len() implies #[trigger] self.procs@[j].0 == res.procs@[j].0
                && fp(self.procs@[j].1) == fp(res.procs@[j].1) by {};
            lemma_kv_same(self.procs@, res.procs@, fp);
            assert(is.procs =~= sv.procs);
            let fl = |v: Vec<((LocationId, ItemId), u64)>| slot_map_view(v@);
            assert forall|j: int| 0 <= j < self.lost@.len() implies #[trigger] self.lost@[j].0 == res.lost@[j].0
                && fl(self.lost@[j].1) == fl(res.lost@[j].1) by {};
            lemma_kv_same(self.lost@, res.lost@, fl);
            assert(is.lost =~= sv.lost);
            let ft = |v: TensorRecord| v.spec_view();
            lemma_dense_list(self.tensors, res.tensors@, ft, ft);
            assert(is.tensors =~= sv.tensors);
            let fs = |v: StorageRecord| v.spec_view();
            let fi = |v: StorageImage| v.spec_view();
            lemma_dense_list(self.storages, res.storages@, fs, fi);
            assert(is.storages =~= sv.storages);
            assert(is.outside_limits =~= sv.outside_limits);
            assert(is.ts =~~= sv.ts);
            assert(is =~~= sv);
        }
        res
    }

    /// The machine an image states, once the image is checked against the machine's invariant
    /// (`None` when it fails): the ledger's indexes are rebuilt, no output waits.
    pub fn restore(image: Image) -> (res: Option<DeviceStorage>)
        ensures
            match res {
                Some(m) => m.machine_inv() && m.abstract_state() == image_state(image) && m.drained(),
                None => true,
            },
    {
        let ghost given = image;
        let heads = image.heads;
        let deployments = image.deployments;
        let procs = image.procs;
        let tensors = image.tensors;
        let storages = image.storages;
        let limits = image.limits;
        let lost = image.lost;
        let weights_only = image.weights_only;
        let ts_reservations = image.ts_reservations;
        let gpu_locations = image.gpu_locations;
        let device_room = image.device_room;
        let outside_limits_list = image.outside_limits;
        let locations = image.locations;
        let sessions = image.sessions;
        let next_storage = image.next_storage;
        // The small maps are well formed (`wf_small`).
        if !keys_unique(&heads) || !keys_unique(&deployments) || !keys_unique(&procs) || !keys_unique(&limits)
            || !keys_unique(&lost) || !items_unique(&weights_only) || !slot_map_ok(&ts_reservations)
            || !items_unique(&gpu_locations) || !keys_unique(&device_room) || !keys_unique(&outside_limits_list)
            || !items_unique(&locations) || !keys_unique(&sessions) {
            return None;
        }
        let mut i: usize = 0;
        while i < deployments.len()
            invariant
                0 <= i <= deployments@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] deployments@[j]).1.wf(),
            decreases deployments@.len() - i,
        {
            if !dep_ok(&deployments[i].1) {
                return None;
            }
            i += 1;
        }
        let mut p: usize = 0;
        while p < procs.len()
            invariant
                0 <= p <= procs@.len(),
                forall|j: int| 0 <= j < p ==> (#[trigger] procs@[j]).1.wf(),
            decreases procs@.len() - p,
        {
            if !slot_map_ok(&procs[p].1.reservations) {
                return None;
            }
            p += 1;
        }
        let mut k: usize = 0;
        while k < limits.len()
            invariant
                0 <= k <= limits@.len(),
                forall|j: int| 0 <= j < k ==> (#[trigger] limits@[j]).1 > 0,
            decreases limits@.len() - k,
        {
            if limits[k].1 == 0 {
                return None;
            }
            k += 1;
        }
        let mut l: usize = 0;
        while l < lost.len()
            invariant
                0 <= l <= lost@.len(),
                forall|j: int| 0 <= j < l ==> slot_map_wf((#[trigger] lost@[j]).1@) && lost@[j].1@.len() > 0,
            decreases lost@.len() - l,
        {
            if lost[l].1.len() == 0 || !slot_map_ok(&lost[l].1) {
                return None;
            }
            l += 1;
        }
        let mut g: usize = 0;
        while g < gpu_locations.len()
            invariant
                0 <= g <= gpu_locations@.len(),
                forall|j: int| 0 <= j < g ==> locations@.contains(#[trigger] gpu_locations@[j]),
            decreases gpu_locations@.len() - g,
        {
            if !set_u32_contains(&locations, gpu_locations[g]) {
                return None;
            }
            g += 1;
        }
        proof {
            assert forall|x: LocationId| #[trigger] gpu_locations@.contains(x) implies locations@.contains(x) by {
                let j = choose|j: int| 0 <= j < gpu_locations@.len() && gpu_locations@[j] == x;
            };
        }
        let mut outside_limits: DenseMap<(DeploymentId, LocationId), u64> = DenseMap::new();
        let ghost ol0 = outside_limits_list@;
        let mut ol: usize = 0;
        proof {
            assert(ol0.subrange(0, 0) =~= Seq::<((DeploymentId, LocationId), u64)>::empty());
            assert(kv_map(ol0.subrange(0, 0)) =~= Map::empty());
            assert(outside_list_view(ol0.subrange(0, 0)) =~= Map::empty());
        }
        while ol < outside_limits_list.len()
            invariant
                ol0 == outside_limits_list@,
                kv_unique(ol0),
                0 <= ol <= ol0.len(),
                outside_limits.wf(),
                forall|k: (DeploymentId, LocationId)|
                    #[trigger] outside_limits.dom_spec().contains(k) ==> outside_limits.map_view()[k] > 0,
                outside_limits_view(outside_limits) == outside_list_view(ol0.subrange(0, ol as int)),
            decreases ol0.len() - ol,
        {
            let (key, cap) = outside_limits_list[ol];
            if cap == 0 {
                return None;
            }
            let ghost pre_ol = outside_limits_view(outside_limits);
            outside_limits.insert(key, cap);
            proof {
                let pre_l = ol0.subrange(0, ol as int);
                let post_l = ol0.subrange(0, ol + 1);
                assert(post_l =~= pre_l.push(ol0[ol as int]));
                lemma_kv_dom_finite(pre_l);
                assert(!kv_dom(pre_l).contains(key)) by {
                    if kv_dom(pre_l).contains(key) {
                        let m = lemma_kv_index(pre_l, key);
                        assert(ol0[m].0 == ol0[ol as int].0);
                    }
                };
                lemma_kv_push_fresh(pre_l, key, cap);
                lemma_kv_dom_finite(post_l);
                assert(outside_list_view(post_l) =~= outside_list_view(pre_l).insert(key, cap as nat));
                assert(outside_limits_view(outside_limits) =~= pre_ol.insert(key, cap as nat));
            }
            ol += 1;
        }
        proof {
            assert(ol0.subrange(0, ol0.len() as int) =~= ol0);
            assert(outside_limits_view(outside_limits) == outside_list_view(given.outside_limits@));
        }
        let mut m = DeviceStorage {
            heads,
            deployments,
            procs,
            tensors: DenseMap::new(),
            storages: DenseMap::new(),
            retained: DenseMap::new(),
            refs: DenseMap::new(),
            bytes: DenseMap::new(),
            pending: DenseMap::new(),
            limits,
            lost,
            weights_only,
            ts_reservations,
            gpu_locations,
            device_room,
            outside_limits,
            locations,
            sessions,
            next_storage,
            outputs: FifoQueue::new(),
            // A restored ledger notes no change until its backend has counted it
            // (`track_changes`).
            tracking: false,
            changed: Vec::new(),
        };
        proof {
            reveal(outside_limits_wf);
            assert(index_view(m.retained) =~= Map::empty());
            assert(index_view(m.refs) =~= Map::empty());
            assert(members_view(m.storages) =~= Map::empty());
            assert(tensors_view(m.tensors) =~= Map::empty());
            assert(storages_view(m.storages) =~= Map::empty());
            assert forall|d: DeploymentId, l: LocationId|
                #![trigger count_of(m.bytes.map_view(), (d, l))]
                #![trigger owned_bytes(storages_view(m.storages), d, l)]
                count_of(m.bytes.map_view(), (d, l)) == owned_bytes(storages_view(m.storages), d, l) by {
                assert(owned(storages_view(m.storages), d, l) =~= Set::empty());
                lemma_set_sum_empty(|s: StorageId| storages_view(m.storages)[s].size);
            };
            assert(m.wf_struct());
        }
        // The storages, each once, below the next storage number.
        let ghost s0 = storages@;
        let mut s: usize = 0;
        proof {
            assert(s0.subrange(0, 0) =~= Seq::<(StorageId, StorageImage)>::empty());
            assert(kv_map(s0.subrange(0, 0)) =~= Map::empty());
            assert(storage_list_view(s0.subrange(0, 0)) =~= Map::empty());
        }
        while s < storages.len()
            invariant
                m.wf_struct(),
                s0 == storages@,
                0 <= s <= s0.len(),
                m.heads@ == given.heads@,
                m.deployments@ == given.deployments@,
                m.procs@ == given.procs@,
                m.limits@ == given.limits@,
                m.lost@ == given.lost@,
                m.weights_only@ == given.weights_only@,
                m.ts_reservations@ == given.ts_reservations@,
                m.gpu_locations@ == given.gpu_locations@,
                m.device_room@ == given.device_room@,
                outside_limits_view(m.outside_limits) == outside_list_view(given.outside_limits@),
                m.locations@ == given.locations@,
                m.sessions@ == given.sessions@,
                m.next_storage == given.next_storage,
                m.queued().len() == 0,
                tensors_view(m.tensors) == Map::<TensorId, SpecTensor>::empty(),
                kv_unique(s0.subrange(0, s as int)),
                storages_view(m.storages) == storage_list_view(s0.subrange(0, s as int)),
            decreases s0.len() - s,
        {
            let id = storages[s].0;
            let st = &storages[s].1;
            proof {
                assert(m.storages.map_view().dom() =~= m.storages.dom_spec());
            }
            if m.storages.contains_key(&id) || id >= m.next_storage {
                return None;
            }
            let held = m.storage_bytes_of(st.owner, st.location);
            if held > u64::MAX - st.size {
                return None;
            }
            let ghost pre_stos = storages_view(m.storages);
            m.add_storage(id, st.location, st.size, st.owner, st.state, st.origin, clone_derivation(&st.derivation));
            proof {
                let pre_l = s0.subrange(0, s as int);
                let post_l = s0.subrange(0, s + 1);
                assert(post_l =~= pre_l.push((id, *st)));
                lemma_kv_dom_finite(pre_l);
                assert(!kv_dom(pre_l).contains(id));
                lemma_kv_push_fresh(pre_l, id, *st);
                lemma_kv_dom_finite(post_l);
                assert(storage_list_view(post_l) =~= storage_list_view(pre_l).insert(id, st.spec_view()));
                assert(storages_view(m.storages) =~= pre_stos.insert(id, st.spec_view()));
            }
            s += 1;
        }
        // The tensors, each once, in their storages: taken in order from the image's list.
        let ghost t0 = tensors@;
        let n = tensors.len();
        let mut rest = tensors;
        let mut rev: Vec<(TensorId, TensorRecord)> = Vec::new();
        while rest.len() > 0
            invariant
                rev@.len() + rest@.len() == t0.len(),
                rest@ == t0.subrange(0, rest@.len() as int),
                forall|j: int| 0 <= j < rev@.len() ==> #[trigger] rev@[j] == t0[t0.len() - 1 - j],
            decreases rest@.len(),
        {
            match rest.pop() {
                Some(item) => rev.push(item),
                None => {}
            }
        }
        let mut t: usize = 0;
        proof {
            assert(s0.subrange(0, s0.len() as int) =~= s0);
            assert(t0.subrange(0, 0) =~= Seq::<(TensorId, TensorRecord)>::empty());
            assert(kv_map(t0.subrange(0, 0)) =~= Map::empty());
            assert(tensor_list_view(t0.subrange(0, 0)) =~= Map::empty());
        }
        while t < n
            invariant
                m.wf_struct(),
                n == t0.len(),
                0 <= t <= t0.len(),
                rev@.len() == t0.len() - t,
                forall|j: int| 0 <= j < rev@.len() ==> #[trigger] rev@[j] == t0[t0.len() - 1 - j],
                m.heads@ == given.heads@,
                m.deployments@ == given.deployments@,
                m.procs@ == given.procs@,
                m.limits@ == given.limits@,
                m.lost@ == given.lost@,
                m.weights_only@ == given.weights_only@,
                m.ts_reservations@ == given.ts_reservations@,
                m.gpu_locations@ == given.gpu_locations@,
                m.device_room@ == given.device_room@,
                outside_limits_view(m.outside_limits) == outside_list_view(given.outside_limits@),
                m.locations@ == given.locations@,
                m.sessions@ == given.sessions@,
                m.queued().len() == 0,
                storages_view(m.storages) == storage_list_view(given.storages@),
                kv_unique(t0.subrange(0, t as int)),
                tensors_view(m.tensors) == tensor_list_view(t0.subrange(0, t as int)),
            decreases t0.len() - t,
        {
            let (x, rec) = match rev.pop() {
                Some(item) => item,
                None => {
                    proof {
                        assert(false);
                    }
                    return None;
                }
            };
            proof {
                assert((x, rec) == t0[t as int]);
                assert(m.tensors.map_view().dom() =~= m.tensors.dom_spec());
                assert(m.storages.map_view().dom() =~= m.storages.dom_spec());
            }
            if m.tensors.contains_key(&x) || !tensor_wf_ok(&rec) || !m.storages.contains_key(&rec.storage)
                || !set_u32_contains(&m.locations, x.1) {
                return None;
            }
            proof {
                assert(m.locations@.contains(x.1));
            }
            let ghost pre_tens = tensors_view(m.tensors);
            let ghost rv = rec.spec_view();
            m.insert_tensor(x, rec);
            proof {
                let pre_l = t0.subrange(0, t as int);
                let post_l = t0.subrange(0, t + 1);
                assert(post_l =~= pre_l.push(t0[t as int]));
                lemma_kv_dom_finite(pre_l);
                assert(!kv_dom(pre_l).contains(x));
                lemma_kv_push_fresh(pre_l, x, t0[t as int].1);
                lemma_kv_dom_finite(post_l);
                assert(tensor_list_view(post_l) =~= tensor_list_view(pre_l).insert(x, rv));
                assert(tensors_view(m.tensors) =~= pre_tens.insert(x, rv));
            }
            t += 1;
        }
        proof {
            assert(t0.subrange(0, t0.len() as int) =~= t0);
            assert(m.spec_view().tensors == tensor_list_view(given.tensors@));
            assert(m.spec_view().storages == storage_list_view(given.storages@));
        }
        // The ledger holds the spec's invariant.
        if !m.deps_ok() || !m.procs_ok() || !m.tensors_ok() {
            return None;
        }
        if !m.quotas_ok() || !m.devices_ok() || !m.outside_ok() {
            return None;
        }
        proof {
            let sv = m.spec_view();
            assert(sv.task_inv());
            assert(sv.spec_inv());
            m.lemma_inv();
            m.lemma_abstract_state();
            assert(sv =~~= image_state(given));
        }
        Some(m)
    }
}

} // verus!

/// Verification helpers the replay scripts and tests use: copies of the machine, which a
/// serving process never makes (an image crosses an exec instead).
#[cfg(any(test, feature = "verification"))]
impl DeviceStorage {
    /// A machine equal to `self`, with no output waiting.
    pub fn duplicate(&self) -> Self {
        match Self::restore(self.image()) {
            Some(m) => m,
            None => unreachable!("the image of a machine restores it"),
        }
    }
}

#[cfg(any(test, feature = "verification"))]
impl Clone for DeviceStorage {
    fn clone(&self) -> Self {
        self.duplicate()
    }
}

#[cfg(any(test, feature = "verification"))]
impl std::fmt::Debug for DeviceStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceStorage")
            .field("image", &self.image())
            .finish()
    }
}

#[cfg(any(test, feature = "verification"))]
impl PartialEq for DeviceStorage {
    fn eq(&self, other: &Self) -> bool {
        self.image() == other.image()
    }
}
