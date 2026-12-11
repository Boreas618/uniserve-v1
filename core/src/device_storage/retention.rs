//! Ending retentions: the retainers a claim retires, an unclaim names, a weights-only retention
//! leaves or a worker's `Retain` does not list, visited through the `retained` index alone, so
//! the cost is the number of retentions that end (each paid by the request that began it).

use vstd::prelude::*;

use crate::collections::{DenseMap, TableKey};

#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// The tensors `tens` once every pair `(r, x)` of `gone` ended `r`'s retention of `x`: a tensor
/// left with no retainer goes.
pub(crate) open spec fn minus(tens: Map<TensorId, SpecTensor>, gone: Set<(Retainer, TensorId)>) -> Map<TensorId, SpecTensor> {
    Map::new(
        tens.dom().filter(|x: TensorId| !tens[x].retainers.filter(|r: Retainer| !gone.contains((r, x))).is_empty()),
        |x: TensorId| SpecTensor { retainers: tens[x].retainers.filter(|r: Retainer| !gone.contains((r, x))), ..tens[x] },
    )
}

/// `tens` once `r`'s retention of `x` ended.
pub(crate) open spec fn drop_pair(tens: Map<TensorId, SpecTensor>, x: TensorId, r: Retainer) -> Map<TensorId, SpecTensor> {
    if tens[x].retainers.remove(r).is_empty() {
        tens.remove(x)
    } else {
        tens.insert(x, SpecTensor { retainers: tens[x].retainers.remove(r), ..tens[x] })
    }
}

/// Every retained storage holds a tensor.
pub(crate) open spec fn retained_nonempty(tens: Map<TensorId, SpecTensor>, stos: Map<StorageId, SpecStorage>) -> bool {
    forall|s: StorageId| #[trigger] stos.contains_key(s) && stos[s].state == StorageState::Retained ==>
        exists|x: TensorId| #[trigger] tens.contains_key(x) && tens[x].storage == s
}

/// What ending retentions keeps from `pre` to `cur`: tensors only lose retainers or go; a
/// storage goes only once it is retained and no tensor lies in it; every other storage stays.
pub(crate) open spec fn drop_progress(pre: DeviceStorageSpec, cur: DeviceStorageSpec) -> bool {
    &&& forall|s: StorageId| #[trigger] cur.storages.contains_key(s) ==>
        pre.storages.contains_key(s) && cur.storages[s] == pre.storages[s]
    &&& forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !cur.storages.contains_key(s) ==> (
        pre.storages[s].state == StorageState::Retained
        && forall|x: TensorId| #[trigger] cur.tensors.contains_key(x) ==> cur.tensors[x].storage != s)
    &&& retained_nonempty(cur.tensors, cur.storages)
    &&& forall|x: TensorId| #[trigger] cur.tensors.contains_key(x) ==>
        pre.tensors.contains_key(x) && cur.tensors[x].storage == pre.tensors[x].storage
}

pub(crate) proof fn lemma_drop_progress_refl(s: DeviceStorageSpec)
    requires
        retained_nonempty(s.tensors, s.storages),
    ensures
        drop_progress(s, s),
{
}

/// Ending retentions settles the storages as `Settle` states.
pub(crate) proof fn lemma_drop_progress_settled(pre: DeviceStorageSpec, cur: DeviceStorageSpec)
    requires
        drop_progress(pre, cur),
    ensures
        spec_settled(pre.storages, cur.tensors, cur.storages),
{
    assert forall|s: StorageId| #[trigger] cur.storages.contains_key(s) <==> (
        pre.storages.contains_key(s)
        && (pre.storages[s].pending() || exists|x: TensorId|
            #[trigger] cur.tensors.contains_key(x) && cur.tensors[x].storage == s)) by {
        if cur.storages.contains_key(s) {
            if !pre.storages[s].pending() {
                assert(cur.storages[s].state == StorageState::Retained);
            }
        }
    };
}

/// `minus` with nothing gone is the identity on tensors that all have a retainer.
pub(crate) proof fn lemma_minus_empty(tens: Map<TensorId, SpecTensor>)
    requires
        forall|x: TensorId| #[trigger] tens.contains_key(x) ==> !tens[x].retainers.is_empty(),
    ensures
        minus(tens, Set::empty()) =~= tens,
{
    assert forall|x: TensorId| tens.contains_key(x) implies
        tens[x].retainers.filter(|r: Retainer| !Set::<(Retainer, TensorId)>::empty().contains((r, x))) =~= tens[x].retainers by {};
    assert forall|x: TensorId| #[trigger] minus(tens, Set::empty()).contains_key(x) <==> tens.contains_key(x) by {
        if tens.contains_key(x) {
            assert(tens[x].retainers.filter(|r: Retainer| !Set::<(Retainer, TensorId)>::empty().contains((r, x))) =~= tens[x].retainers);
        }
    };
}

/// Ending one more retention is one more `drop_pair`.
pub(crate) proof fn lemma_minus_step(tens: Map<TensorId, SpecTensor>, gone: Set<(Retainer, TensorId)>, r: Retainer, x: TensorId)
    requires
        !gone.contains((r, x)),
        minus(tens, gone).contains_key(x),
        minus(tens, gone)[x].retainers.contains(r),
    ensures
        minus(tens, gone.insert((r, x))) =~= drop_pair(minus(tens, gone), x, r),
{
    let g1 = gone.insert((r, x));
    let cur = minus(tens, gone);
    let nxt = minus(tens, g1);
    assert(tens[x].retainers.filter(|q: Retainer| !g1.contains((q, x)))
        =~= cur[x].retainers.remove(r));
    assert forall|y: TensorId| y != x && tens.contains_key(y) implies
        tens[y].retainers.filter(|q: Retainer| !g1.contains((q, y)))
            =~= tens[y].retainers.filter(|q: Retainer| !gone.contains((q, y))) by {};
    assert forall|y: TensorId| #[trigger] nxt.contains_key(y) <==> drop_pair(cur, x, r).contains_key(y) by {
        if y != x && tens.contains_key(y) {
            assert(tens[y].retainers.filter(|q: Retainer| !g1.contains((q, y)))
                =~= tens[y].retainers.filter(|q: Retainer| !gone.contains((q, y))));
        }
    };
    assert forall|y: TensorId| #[trigger] nxt.contains_key(y) implies nxt[y] == drop_pair(cur, x, r)[y] by {
        if y != x {
            assert(tens[y].retainers.filter(|q: Retainer| !g1.contains((q, y)))
                =~= tens[y].retainers.filter(|q: Retainer| !gone.contains((q, y))));
        }
    };
}

/// Once `gone` holds exactly the retentions `pred` ends, `minus` is `Drop(pred)`.
pub(crate) proof fn lemma_minus_dropped(
    tens: Map<TensorId, SpecTensor>,
    gone: Set<(Retainer, TensorId)>,
    pred: spec_fn(TensorId, SpecTensor, Retainer) -> bool,
)
    requires
        forall|r: Retainer, x: TensorId| #[trigger] gone.contains((r, x)) ==>
            tens.contains_key(x) && tens[x].retainers.contains(r) && pred(x, tens[x], r),
        forall|r: Retainer, x: TensorId| tens.contains_key(x) && #[trigger] tens[x].retainers.contains(r)
            && pred(x, tens[x], r) ==> gone.contains((r, x)),
    ensures
        spec_dropped(tens, minus(tens, gone), pred),
{
    let post = minus(tens, gone);
    assert forall|x: TensorId| #[trigger] post.contains_key(x) <==> (
        tens.contains_key(x)
        && !tens[x].retainers.filter(|r: Retainer| !pred(x, tens[x], r)).is_empty()) by {
        if tens.contains_key(x) {
            assert(tens[x].retainers.filter(|r: Retainer| !gone.contains((r, x)))
                =~= tens[x].retainers.filter(|r: Retainer| !pred(x, tens[x], r)));
        }
    };
    assert forall|x: TensorId| #[trigger] post.contains_key(x) implies post[x] == (SpecTensor {
        retainers: tens[x].retainers.filter(|r: Retainer| !pred(x, tens[x], r)),
        ..tens[x]
    }) by {
        assert(tens[x].retainers.filter(|r: Retainer| !gone.contains((r, x)))
            =~= tens[x].retainers.filter(|r: Retainer| !pred(x, tens[x], r)));
    };
}

/// Which retentions an input ends: the index keys `(r, access)` it visits and, among their
/// tensors, the ones it keeps.
pub(crate) enum Selector {
    /// `Claim`: every retention of retired epochs of `d`, and `epoch`'s of the scopes no claimant
    /// of it names.
    Claim { d: DeploymentId, retired: Vec<EpochId>, epoch: EpochId, named: Vec<ScopeId> },
    /// `Unclaim`: `epoch`'s retention of `scopes`.
    Unclaim { d: DeploymentId, epoch: EpochId, scopes: Vec<ScopeId> },
    /// `KeepWeights`: the epochs' retention of every exclusive tensor but those of `keep`.
    KeepWeights { d: DeploymentId, epochs: Vec<EpochId>, keep: DenseMap<TensorKey, ()> },
    /// `Retain`: `ret`'s retention of every tensor but those of `listed`.
    Retain { ret: Retainer, listed: DenseMap<TensorId, ()> },
}

impl Selector {
    pub(crate) open spec fn wf(&self) -> bool {
        match self {
            Selector::Claim { retired, named, .. } => seq_unique(retired@) && seq_unique(named@),
            Selector::Unclaim { scopes, .. } => seq_unique(scopes@),
            Selector::KeepWeights { epochs, keep, .. } => seq_unique(epochs@) && keep.wf(),
            Selector::Retain { listed, .. } => listed.wf(),
        }
    }

    /// The retentions the input ends (`gone_*` of the spec).
    pub(crate) open spec fn gone(&self) -> spec_fn(TensorId, SpecTensor, Retainer) -> bool {
        match self {
            Selector::Claim { d, retired, epoch, named } => gone_claim(*d, retired@.to_set(), *epoch, named@.to_set()),
            Selector::Unclaim { d, epoch, scopes } => gone_unclaim(*d, *epoch, scopes@.to_set()),
            Selector::KeepWeights { d, epochs, keep } => gone_keep_weights(*d, epochs@.to_set(), keep.dom_spec()),
            Selector::Retain { ret, listed } => gone_retain(*ret, listed.dom_spec()),
        }
    }

    /// Whether the input visits the tensors of index key `(r, a)`.
    pub(crate) open spec fn visits(&self, r: Retainer, a: u8) -> bool {
        match self {
            Selector::Claim { d, retired, epoch, named } =>
                r.0 == *d && (retired@.contains(r.2) || (r.2 == *epoch && !named@.contains(r.1))),
            Selector::Unclaim { d, epoch, scopes } => r.0 == *d && r.2 == *epoch && scopes@.contains(r.1),
            Selector::KeepWeights { d, epochs, .. } => r.0 == *d && epochs@.contains(r.2) && a == 1,
            Selector::Retain { ret, .. } => r == *ret,
        }
    }

    /// Whether the input keeps tensor `x` among those it visits.
    pub(crate) open spec fn keeps(&self, x: TensorId) -> bool {
        match self {
            Selector::KeepWeights { keep, .. } => keep.dom_spec().contains(x.0),
            Selector::Retain { listed, .. } => listed.dom_spec().contains(x),
            _ => false,
        }
    }

    pub(crate) proof fn lemma_gone(&self, x: TensorId, t: SpecTensor, r: Retainer)
        ensures
            (self.gone())(x, t, r) <==> (self.visits(r, access_bit(t.access)) && !self.keeps(x)),
    {
    }

    pub(crate) fn keeps_exec(&self, x: &TensorId) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.keeps(*x),
    {
        match self {
            Selector::KeepWeights { keep, .. } => keep.contains_key(&x.0),
            Selector::Retain { listed, .. } => listed.contains_key(x),
            _ => false,
        }
    }
}

/// Whether `sel` ends `r`'s retention of `x` in `tens`.
pub(crate) open spec fn gone_pair(tens: Map<TensorId, SpecTensor>, sel: Selector, r: Retainer, x: TensorId) -> bool {
    tens.contains_key(x) && tens[x].retainers.contains(r) && (sel.gone())(x, tens[x], r)
}

/// The tensors of index set `k` of `ix`, as a list.
pub(crate) fn index_snapshot<K: TableKey>(ix: &DenseMap<K, DenseMap<TensorId, ()>>, k: K) -> (res: Vec<TensorId>)
    requires
        index_wf(*ix),
    ensures
        seq_unique(res@),
        forall|x: TensorId| #[trigger] res@.contains(x) <==> index_has(index_view(*ix), k, x),
{
    let mut out: Vec<TensorId> = Vec::new();
    proof {
        assert(ix.map_view().dom() =~= ix.dom_spec());
    }
    match ix.get(&k) {
        Some(inner) => {
            proof {
                inner.lemma_wf_facts();
            }
            let mut i: usize = 0;
            while i < inner.len()
                invariant
                    inner.wf(),
                    0 <= i <= inner.keys_spec().len(),
                    out@ =~= inner.keys_spec().subrange(0, i as int),
                    *inner == ix.map_view()[k],
                    ix.dom_spec().contains(k),
                decreases inner.keys_spec().len() - i,
            {
                out.push(*inner.key_at(i));
                i += 1;
            }
            proof {
                inner.lemma_wf_facts();
                assert(out@ =~= inner.keys_spec());
                assert forall|x: TensorId| #[trigger] out@.contains(x) <==> index_has(index_view(*ix), k, x) by {
                    assert(index_view(*ix)[k] == inner.dom_spec());
                };
            }
        }
        None => {}
    }
    out
}

/// The tensors of two-level `retained` index key `k = ((d, sc, ep), bit)`, as a list.
pub(crate) fn retained_snapshot(
    m: &RetainedIndex,
    k: (Retainer, u8),
) -> (res: Vec<TensorId>)
    requires
        retained_wf(*m),
    ensures
        seq_unique(res@),
        forall|x: TensorId| #[trigger] res@.contains(x) <==> index_has(retained_view(*m), k, x),
{
    let de = (k.0.0, k.0.2);
    let sa = (k.0.1, k.1);
    proof {
        assert(m.map_view().dom() =~= m.dom_spec());
    }
    match m.get(&de) {
        Some(ep_map) => {
            proof {
                assert(index_wf(*ep_map));
                assert(*ep_map == m.map_view()[de]);
            }
            let out = index_snapshot(ep_map, sa);
            proof {
                assert forall|x: TensorId| #[trigger] out@.contains(x) <==> index_has(retained_view(*m), k, x) by {
                    lemma_retained_dom_iff(*m, k);
                    assert(out@.contains(x) <==> index_has(index_view(*ep_map), sa, x));
                };
            }
            out
        }
        None => {
            proof {
                assert forall|x: TensorId| !index_has(retained_view(*m), k, x) by {
                    lemma_retained_dom_iff(*m, k);
                };
            }
            Vec::new()
        }
    }
}

impl DeviceStorage {
    /// Collects every `(retainer, access_bit)` key in `self.indexes.retained` selected by `sel`,
    /// probing only the `(deployment, epoch)` buckets named by `sel`.
    fn collect_selected_keys(&self, sel: &Selector) -> (keys: Vec<(Retainer, u8)>)
        requires
            self.wf_ledger(),
            sel.wf(),
        ensures
            seq_unique(keys@),
            forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) ==> sel.visits(k.0, k.1),
            forall|k: (Retainer, u8), x: TensorId|
                #[trigger] index_has(retained_view(self.indexes.retained), k, x) && sel.visits(k.0, k.1)
                    ==> keys@.contains(k),
    {
        let mut keys: Vec<(Retainer, u8)> = Vec::new();
        proof {
            assert(self.indexes.retained.map_view().dom() =~= self.indexes.retained.dom_spec());
        }
        match sel {
            Selector::Retain { ret, .. } => {
                let de = (ret.0, ret.2);
                if let Some(ep_map) = self.indexes.retained.get(&de) {
                    proof {
                        assert(ep_map.map_view().dom() =~= ep_map.dom_spec());
                    }
                    if ep_map.contains_key(&(ret.1, 0u8)) {
                        keys.push((*ret, 0u8));
                    }
                    if ep_map.contains_key(&(ret.1, 1u8)) {
                        keys.push((*ret, 1u8));
                    }
                }
                proof {
                    assert forall|k: (Retainer, u8), x: TensorId|
                        #[trigger] index_has(retained_view(self.indexes.retained), k, x) && sel.visits(k.0, k.1)
                        implies keys@.contains(k)
                    by {
                        lemma_retained_dom_iff(self.indexes.retained, k);
                        assert(k.0 == *ret);
                        assert(k.1 == 0u8 || k.1 == 1u8);
                        assert(self.indexes.retained.dom_spec().contains(de));
                        let ep_map = self.indexes.retained.map_view()[de];
                        assert(ep_map.dom_spec().contains((ret.1, k.1)));
                    };
                }
            }
            Selector::Unclaim { d, epoch, scopes } => {
                let de = (*d, *epoch);
                if let Some(ep_map) = self.indexes.retained.get(&de) {
                    proof {
                        assert(ep_map.map_view().dom() =~= ep_map.dom_spec());
                    }
                    let mut si: usize = 0;
                    while si < scopes.len()
                        invariant
                            self.wf_ledger(),
                            0 <= si <= scopes@.len(),
                            seq_unique(scopes@),
                            self.indexes.retained.dom_spec().contains(de),
                            *ep_map == self.indexes.retained.map_view()[de],
                            ep_map.wf(),
                            seq_unique(keys@),
                            forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                k.0.0 == *d && k.0.2 == *epoch
                                && (k.1 == 0u8 || k.1 == 1u8)
                                && (exists|j: int| 0 <= j < si && scopes@[j] == k.0.1)
                                && ep_map.dom_spec().contains((k.0.1, k.1))),
                        decreases scopes@.len() - si,
                    {
                        let sc = scopes[si];
                        let r = (*d, sc, *epoch);
                        proof {
                            assert(ep_map.map_view().dom() =~= ep_map.dom_spec());
                            assert(!keys@.contains((r, 0u8))) by {
                                if keys@.contains((r, 0u8)) {
                                    let j = choose|j: int| 0 <= j < si && scopes@[j] == sc;
                                    assert(scopes@[j] == scopes@[si as int]);
                                }
                            };
                            assert(!keys@.contains((r, 1u8))) by {
                                if keys@.contains((r, 1u8)) {
                                    let j = choose|j: int| 0 <= j < si && scopes@[j] == sc;
                                    assert(scopes@[j] == scopes@[si as int]);
                                }
                            };
                        }
                        if ep_map.contains_key(&(sc, 0u8)) {
                            keys.push((r, 0u8));
                        }
                        if ep_map.contains_key(&(sc, 1u8)) {
                            keys.push((r, 1u8));
                        }
                        proof {
                            assert forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                k.0.0 == *d && k.0.2 == *epoch
                                && (k.1 == 0u8 || k.1 == 1u8)
                                && (exists|j: int| 0 <= j < si + 1 && scopes@[j] == k.0.1)
                                && ep_map.dom_spec().contains((k.0.1, k.1)))
                            by {
                                if k.0 == r && (k.1 == 0u8 || k.1 == 1u8) && ep_map.dom_spec().contains((sc, k.1)) {
                                    assert(scopes@[si as int] == sc);
                                }
                                if exists|j: int| 0 <= j < si + 1 && scopes@[j] == k.0.1 {
                                    let j = choose|j: int| 0 <= j < si + 1 && scopes@[j] == k.0.1;
                                    if j == si {
                                        assert(k.0.1 == sc);
                                    }
                                }
                            };
                        }
                        si += 1;
                    }
                }
                proof {
                    assert forall|k: (Retainer, u8), x: TensorId|
                        #[trigger] index_has(retained_view(self.indexes.retained), k, x) && sel.visits(k.0, k.1)
                        implies keys@.contains(k)
                    by {
                        lemma_retained_dom_iff(self.indexes.retained, k);
                        assert(k.0.0 == *d && k.0.2 == *epoch);
                        assert(k.1 == 0u8 || k.1 == 1u8);
                        assert(scopes@.contains(k.0.1));
                        let j = choose|j: int| 0 <= j < scopes@.len() && scopes@[j] == k.0.1;
                        assert(self.indexes.retained.dom_spec().contains(de));
                    };
                }
            }
            Selector::KeepWeights { d, epochs, .. } => {
                let mut ei: usize = 0;
                while ei < epochs.len()
                    invariant
                        self.wf_ledger(),
                        0 <= ei <= epochs@.len(),
                        seq_unique(epochs@),
                        seq_unique(keys@),
                        forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                            k.0.0 == *d && k.1 == 1u8
                            && (exists|j: int| 0 <= j < ei && epochs@[j] == k.0.2)
                            && retained_view(self.indexes.retained).contains_key(k)),
                    decreases epochs@.len() - ei,
                {
                    let ep = epochs[ei];
                    let de = (*d, ep);
                    if let Some(ep_map) = self.indexes.retained.get(&de) {
                        proof {
                            ep_map.lemma_wf_facts();
                        }
                        let mut j: usize = 0;
                        while j < ep_map.len()
                            invariant
                                self.wf_ledger(),
                                0 <= ei < epochs@.len(),
                                ep == epochs@[ei as int],
                                de == (*d, ep),
                                seq_unique(epochs@),
                                self.indexes.retained.dom_spec().contains(de),
                                *ep_map == self.indexes.retained.map_view()[de],
                                ep_map.wf(),
                                0 <= j <= ep_map.keys_spec().len(),
                                seq_unique(keys@),
                                forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                    k.0.0 == *d && k.1 == 1u8
                                    && ((exists|m: int| 0 <= m < ei && epochs@[m] == k.0.2
                                            && retained_view(self.indexes.retained).contains_key(k))
                                        || (k.0.2 == ep && exists|n: int| 0 <= n < j && ep_map.keys_spec()[n] == (k.0.1, 1u8)))),
                            decreases ep_map.keys_spec().len() - j,
                        {
                            let sa = *ep_map.key_at(j);
                            if sa.1 == 1u8 {
                                let k = ((*d, sa.0, ep), 1u8);
                                proof {
                                    ep_map.lemma_wf_facts();
                                    assert(!keys@.contains(k)) by {
                                        if keys@.contains(k) {
                                            if exists|m: int| 0 <= m < ei && epochs@[m] == ep
                                                && retained_view(self.indexes.retained).contains_key(k) {
                                                let m = choose|m: int| 0 <= m < ei && epochs@[m] == ep;
                                                assert(epochs@[m] == epochs@[ei as int]);
                                            } else {
                                                let n = choose|n: int| 0 <= n < j && ep_map.keys_spec()[n] == sa;
                                                assert(ep_map.keys_spec()[n] == ep_map.keys_spec()[j as int]);
                                            }
                                        }
                                    };
                                }
                                keys.push(k);
                                proof {
                                    assert(ep_map.keys_spec()[j as int] == sa);
                                }
                            }
                            j += 1;
                        }
                        proof {
                            ep_map.lemma_wf_facts();
                            assert forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                k.0.0 == *d && k.1 == 1u8
                                && (exists|m: int| 0 <= m < ei + 1 && epochs@[m] == k.0.2)
                                && retained_view(self.indexes.retained).contains_key(k))
                            by {
                                lemma_retained_dom_iff(self.indexes.retained, k);
                                if k.0.0 == *d && k.1 == 1u8 && k.0.2 == ep && retained_view(self.indexes.retained).contains_key(k) {
                                    assert(ep_map.dom_spec().contains((k.0.1, 1u8)));
                                    assert(ep_map.keys_spec().contains((k.0.1, 1u8)));
                                    let n = choose|n: int| 0 <= n < ep_map.keys_spec().len() && ep_map.keys_spec()[n] == (k.0.1, 1u8);
                                }
                                if k.0.0 == *d && k.1 == 1u8 && k.0.2 == ep
                                    && exists|n: int| 0 <= n < ep_map.keys_spec().len() && ep_map.keys_spec()[n] == (k.0.1, 1u8) {
                                    assert(ep_map.dom_spec().contains((k.0.1, 1u8)));
                                    assert(epochs@[ei as int] == ep);
                                }
                            };
                        }
                    } else {
                        proof {
                            assert forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                k.0.0 == *d && k.1 == 1u8
                                && (exists|m: int| 0 <= m < ei + 1 && epochs@[m] == k.0.2)
                                && retained_view(self.indexes.retained).contains_key(k))
                            by {
                                lemma_retained_dom_iff(self.indexes.retained, k);
                                if k.0.0 == *d && k.0.2 == ep && retained_view(self.indexes.retained).contains_key(k) {
                                    assert(self.indexes.retained.dom_spec().contains(de));
                                }
                            };
                        }
                    }
                    ei += 1;
                }
                proof {
                    assert forall|k: (Retainer, u8), x: TensorId|
                        #[trigger] index_has(retained_view(self.indexes.retained), k, x) && sel.visits(k.0, k.1)
                        implies keys@.contains(k)
                    by {
                        assert(epochs@.contains(k.0.2));
                        let m = choose|m: int| 0 <= m < epochs@.len() && epochs@[m] == k.0.2;
                    };
                }
            }
            Selector::Claim { d, retired, epoch, named } => {
                let mut ri: usize = 0;
                while ri < retired.len()
                    invariant
                        self.wf_ledger(),
                        0 <= ri <= retired@.len(),
                        seq_unique(retired@),
                        seq_unique(keys@),
                        forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                            k.0.0 == *d
                            && (exists|m: int| 0 <= m < ri && retired@[m] == k.0.2)
                            && retained_view(self.indexes.retained).contains_key(k)),
                    decreases retired@.len() - ri,
                {
                    let ep = retired[ri];
                    let de = (*d, ep);
                    if let Some(ep_map) = self.indexes.retained.get(&de) {
                        proof {
                            ep_map.lemma_wf_facts();
                        }
                        let mut j: usize = 0;
                        while j < ep_map.len()
                            invariant
                                self.wf_ledger(),
                                0 <= ri < retired@.len(),
                                ep == retired@[ri as int],
                                de == (*d, ep),
                                seq_unique(retired@),
                                self.indexes.retained.dom_spec().contains(de),
                                *ep_map == self.indexes.retained.map_view()[de],
                                ep_map.wf(),
                                0 <= j <= ep_map.keys_spec().len(),
                                seq_unique(keys@),
                                forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                    k.0.0 == *d
                                    && ((exists|m: int| 0 <= m < ri && retired@[m] == k.0.2
                                            && retained_view(self.indexes.retained).contains_key(k))
                                        || (k.0.2 == ep && exists|n: int| 0 <= n < j && ep_map.keys_spec()[n] == (k.0.1, k.1)))),
                            decreases ep_map.keys_spec().len() - j,
                        {
                            let sa = *ep_map.key_at(j);
                            let k = ((*d, sa.0, ep), sa.1);
                            proof {
                                ep_map.lemma_wf_facts();
                                assert(!keys@.contains(k)) by {
                                    if keys@.contains(k) {
                                        if exists|m: int| 0 <= m < ri && retired@[m] == ep
                                            && retained_view(self.indexes.retained).contains_key(k) {
                                            let m = choose|m: int| 0 <= m < ri && retired@[m] == ep;
                                            assert(retired@[m] == retired@[ri as int]);
                                        } else {
                                            let n = choose|n: int| 0 <= n < j && ep_map.keys_spec()[n] == sa;
                                            assert(ep_map.keys_spec()[n] == ep_map.keys_spec()[j as int]);
                                        }
                                    }
                                };
                            }
                            keys.push(k);
                            proof {
                                assert(ep_map.keys_spec()[j as int] == sa);
                            }
                            j += 1;
                        }
                        proof {
                            ep_map.lemma_wf_facts();
                            assert forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                k.0.0 == *d
                                && (exists|m: int| 0 <= m < ri + 1 && retired@[m] == k.0.2)
                                && retained_view(self.indexes.retained).contains_key(k))
                            by {
                                lemma_retained_dom_iff(self.indexes.retained, k);
                                if k.0.0 == *d && k.0.2 == ep && retained_view(self.indexes.retained).contains_key(k) {
                                    assert(ep_map.dom_spec().contains((k.0.1, k.1)));
                                    assert(ep_map.keys_spec().contains((k.0.1, k.1)));
                                    let n = choose|n: int| 0 <= n < ep_map.keys_spec().len() && ep_map.keys_spec()[n] == (k.0.1, k.1);
                                }
                                if k.0.0 == *d && k.0.2 == ep
                                    && exists|n: int| 0 <= n < ep_map.keys_spec().len() && ep_map.keys_spec()[n] == (k.0.1, k.1) {
                                    assert(ep_map.dom_spec().contains((k.0.1, k.1)));
                                    assert(retired@[ri as int] == ep);
                                }
                            };
                        }
                    } else {
                        proof {
                            assert forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                k.0.0 == *d
                                && (exists|m: int| 0 <= m < ri + 1 && retired@[m] == k.0.2)
                                && retained_view(self.indexes.retained).contains_key(k))
                            by {
                                lemma_retained_dom_iff(self.indexes.retained, k);
                                if k.0.0 == *d && k.0.2 == ep && retained_view(self.indexes.retained).contains_key(k) {
                                    assert(self.indexes.retained.dom_spec().contains(de));
                                }
                            };
                        }
                    }
                    ri += 1;
                }
                if !vec_set_contains(retired, *epoch) {
                    let de = (*d, *epoch);
                    if let Some(ep_map) = self.indexes.retained.get(&de) {
                        proof {
                            ep_map.lemma_wf_facts();
                        }
                        let mut j: usize = 0;
                        while j < ep_map.len()
                            invariant
                                self.wf_ledger(),
                                seq_unique(retired@),
                                seq_unique(named@),
                                !retired@.to_set().contains(*epoch),
                                de == (*d, *epoch),
                                self.indexes.retained.dom_spec().contains(de),
                                *ep_map == self.indexes.retained.map_view()[de],
                                ep_map.wf(),
                                0 <= j <= ep_map.keys_spec().len(),
                                seq_unique(keys@),
                                forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) <==> (
                                    k.0.0 == *d
                                    && ((retired@.contains(k.0.2) && retained_view(self.indexes.retained).contains_key(k))
                                        || (k.0.2 == *epoch && !named@.contains(k.0.1)
                                            && exists|n: int| 0 <= n < j && ep_map.keys_spec()[n] == (k.0.1, k.1)))),
                            decreases ep_map.keys_spec().len() - j,
                        {
                            let sa = *ep_map.key_at(j);
                            if !vec_set_contains(named, sa.0) {
                                let k = ((*d, sa.0, *epoch), sa.1);
                                proof {
                                    ep_map.lemma_wf_facts();
                                    assert(!keys@.contains(k)) by {
                                        if keys@.contains(k) {
                                            if retired@.contains(*epoch) {
                                                assert(retired@.to_set().contains(*epoch));
                                            } else {
                                                let n = choose|n: int| 0 <= n < j && ep_map.keys_spec()[n] == sa;
                                                assert(ep_map.keys_spec()[n] == ep_map.keys_spec()[j as int]);
                                            }
                                        }
                                    };
                                }
                                keys.push(k);
                                proof {
                                    assert(ep_map.keys_spec()[j as int] == sa);
                                }
                            }
                            j += 1;
                        }
                    }
                }
                proof {
                    assert forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) implies sel.visits(k.0, k.1) by {
                        if !retired@.contains(k.0.2) {
                            assert(k.0.2 == *epoch && !named@.contains(k.0.1));
                        }
                    };
                    assert forall|k: (Retainer, u8), x: TensorId|
                        #[trigger] index_has(retained_view(self.indexes.retained), k, x) && sel.visits(k.0, k.1)
                        implies keys@.contains(k)
                    by {
                        if retired@.contains(k.0.2) {
                            let m = choose|m: int| 0 <= m < retired@.len() && retired@[m] == k.0.2;
                        } else {
                            lemma_retained_dom_iff(self.indexes.retained, k);
                            assert(k.0.2 == *epoch && !named@.contains(k.0.1));
                            assert(!retired@.to_set().contains(*epoch));
                            let de = (*d, *epoch);
                            assert(self.indexes.retained.dom_spec().contains(de));
                            let ep_map = self.indexes.retained.map_view()[de];
                            ep_map.lemma_wf_facts();
                            assert(ep_map.dom_spec().contains((k.0.1, k.1)));
                            assert(ep_map.keys_spec().contains((k.0.1, k.1)));
                            let n = choose|n: int| 0 <= n < ep_map.keys_spec().len() && ep_map.keys_spec()[n] == (k.0.1, k.1);
                        }
                    };
                }
            }
        }
        keys
    }

    /// Ends retainer `r`'s retention of tensor `x`; the tensor goes with its last retainer, and
    /// its storage with its last tensor. Returns whether the tensor went, and the storage freed.
    pub(crate) fn drop_one(&mut self, x: TensorId, r: Retainer) -> (res: (bool, Option<StorageId>))
        requires
            old(self).wf_ledger(),
            old(self).spec_view().tensors.contains_key(x),
            old(self).spec_view().tensors[x].retainers.contains(r),
            old(self).spec_view().storages[old(self).spec_view().tensors[x].storage].state == StorageState::Retained,
            retained_nonempty(old(self).spec_view().tensors, old(self).spec_view().storages),
        ensures
            final(self).wf_ledger(),
            final(self).spec_view().tensors =~= drop_pair(old(self).spec_view().tensors, x, r),
            res.0 == !final(self).spec_view().tensors.contains_key(x),
            match res.1 {
                Some(s) => {
                    &&& s == old(self).spec_view().tensors[x].storage
                    &&& old(self).spec_view().storages.contains_key(s)
                    &&& final(self).spec_view().storages =~= old(self).spec_view().storages.remove(s)
                    &&& forall|y: TensorId| #[trigger] final(self).spec_view().tensors.contains_key(y)
                        ==> final(self).spec_view().tensors[y].storage != s
                }
                None => final(self).spec_view().storages =~= old(self).spec_view().storages,
            },
            retained_nonempty(final(self).spec_view().tensors, final(self).spec_view().storages),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: final(self).spec_view().tensors,
                storages: final(self).spec_view().storages,
                ..old(self).spec_view()
            }),
            final(self).same_small(old(self)),
            final(self).next_storage == old(self).next_storage,
    {
        let ghost pre = old(self).spec_view();
        proof {
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
        }
        let has_more = match self.tensors.get(&x) {
            Some(t) => t.retainers.len() > 1,
            None => {
                proof { assert(false); }
                false
            }
        };
        if has_more {
            proof {
                let rs = self.tensors.map_view()[x].retainers@;
                assert(seq_unique(rs));
                assert(rs.len() > 1);
                assert(rs[0] != rs[1]);
                let other = if rs[0] != r { rs[0] } else { rs[1] };
                assert(rs.contains(other));
                assert(pre.tensors[x].retainers.remove(r).contains(other));
                assert(!pre.tensors[x].retainers.remove(r).is_empty());
            }
            self.drop_retainer_in_place(x, r);
            proof {
                let post = self.spec_view();
                assert(post.tensors =~= drop_pair(pre.tensors, x, r));
                assert forall|s2: StorageId| #[trigger] post.storages.contains_key(s2) && post.storages[s2].state == StorageState::Retained implies
                    exists|z: TensorId| #[trigger] post.tensors.contains_key(z) && post.tensors[z].storage == s2 by {
                    let z = choose|z: TensorId| #[trigger] pre.tensors.contains_key(z) && pre.tensors[z].storage == s2;
                    assert(post.tensors.contains_key(z));
                };
            }
            return (false, None);
        }
        let mut t = self.remove_tensor(x);
        let s = t.storage;
        vec_set_remove(&mut t.retainers, r);
        let ghost mid = self.spec_view();
        proof {
            assert(t.retainers@.to_set() =~= pre.tensors[x].retainers.remove(r));
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(mid.storages == pre.storages);
        }
        if t.retainers.is_empty() {
            proof {
                assert(t.retainers@.to_set().is_empty());
                assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
            }
            let empty = match self.indexes.members.get(&s) {
                Some(members) => members.is_empty(),
                None => {
                    proof { assert(false); }
                    false
                }
            };
            if empty {
                proof {
                    let mem = members_view(self.indexes.members);
                    assert(mem[s] == self.indexes.members.map_view()[s].dom_spec());
                    assert(mem[s] =~= Set::empty());
                }
                self.remove_storage(s);
                proof {
                    let post = self.spec_view();
                    assert forall|y: TensorId| #[trigger] post.tensors.contains_key(y) implies post.tensors[y].storage != s by {
                        if post.tensors[y].storage == s {
                            assert(mid.tensors.contains_key(y));
                            assert(members_view(old(self).indexes.members)[s].contains(y));
                        }
                    };
                    assert forall|s2: StorageId| #[trigger] post.storages.contains_key(s2) && post.storages[s2].state == StorageState::Retained implies
                        exists|y: TensorId| #[trigger] post.tensors.contains_key(y) && post.tensors[y].storage == s2 by {
                        let y = choose|y: TensorId| #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s2;
                        assert(y != x);
                        assert(post.tensors.contains_key(y));
                    };
                    assert(post.tensors =~= drop_pair(pre.tensors, x, r));
                }
                (true, Some(s))
            } else {
                proof {
                    let post = self.spec_view();
                    let mem = members_view(self.indexes.members);
                    assert(mem[s] =~= self.indexes.members.map_view()[s].dom_spec());
                    assert(self.indexes.members.map_view()[s].dom_spec() =~= self.indexes.members.map_view()[s].map_view().dom());
                    let members = self.indexes.members.map_view()[s];
                    members.lemma_wf_facts();
                    let y = members.keys_spec()[0];
                    assert(members.keys_spec().contains(y));
                    assert(mem[s].contains(y));
                    assert(mem.contains_key(s));
                    assert(post.tensors.contains_key(y) && post.tensors[y].storage == s);
                    assert forall|s2: StorageId| #[trigger] post.storages.contains_key(s2) && post.storages[s2].state == StorageState::Retained implies
                        exists|z: TensorId| #[trigger] post.tensors.contains_key(z) && post.tensors[z].storage == s2 by {
                        if s2 != s {
                            let z = choose|z: TensorId| #[trigger] pre.tensors.contains_key(z) && pre.tensors[z].storage == s2;
                            assert(post.tensors.contains_key(z));
                        }
                    };
                    assert(post.tensors =~= drop_pair(pre.tensors, x, r));
                }
                (true, None)
            }
        } else {
            proof {
                assert(t.retainers@.to_set().contains(t.retainers@[0]));
                assert(!pre.tensors[x].retainers.remove(r).is_empty());
            }
            let ghost tv = t.spec_view();
            self.insert_tensor(x, t);
            proof {
                let post = self.spec_view();
                assert(tv == SpecTensor { retainers: pre.tensors[x].retainers.remove(r), ..pre.tensors[x] });
                assert(post.tensors =~= drop_pair(pre.tensors, x, r));
                assert forall|s2: StorageId| #[trigger] post.storages.contains_key(s2) && post.storages[s2].state == StorageState::Retained implies
                    exists|z: TensorId| #[trigger] post.tensors.contains_key(z) && post.tensors[z].storage == s2 by {
                    let z = choose|z: TensorId| #[trigger] pre.tensors.contains_key(z) && pre.tensors[z].storage == s2;
                    assert(post.tensors.contains_key(z));
                };
            }
            (false, None)
        }
    }

    /// Ends every retention `sel` selects (`spec_dropped` with `sel.gone()`) and the storages
    /// left with no tensor (`spec_settled`), appending them to `released`. Returns how many
    /// tensors went.
    pub(crate) fn drop_selected(&mut self, sel: &Selector, released: &mut Vec<StorageId>) -> (count: u64)
        requires
            old(self).wf_ledger(),
            sel.wf(),
            old(self).spec_view().tensor_inv(),
            released_ok(old(self).spec_view(), old(self).spec_view(), old(released)@, old(released)@.len()),
        ensures
            final(self).wf_ledger(),
            spec_dropped(old(self).spec_view().tensors, final(self).spec_view().tensors, sel.gone()),
            spec_settled(old(self).spec_view().storages, final(self).spec_view().tensors, final(self).spec_view().storages),
            drop_progress(old(self).spec_view(), final(self).spec_view()),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: final(self).spec_view().tensors,
                storages: final(self).spec_view().storages,
                ..old(self).spec_view()
            }),
            final(released)@.subrange(0, old(released)@.len() as int) == old(released)@,
            released_ok(old(self).spec_view(), final(self).spec_view(), final(released)@, old(released)@.len()),
            final(self).same_small(old(self)),
            final(self).next_storage == old(self).next_storage,
    {
        let ghost pre = old(self).spec_view();
        let ghost len0 = old(released)@.len();
        let ghost released0 = old(released)@;
        proof {
            lemma_drop_progress_refl(pre);
            lemma_minus_empty(pre.tensors);
        }
        // The index keys the input visits, collected via epoch-scoped lookup.
        let keys = self.collect_selected_keys(sel);
        let ghost mut gone: Set<(Retainer, TensorId)> = Set::empty();
        let mut count: u64 = 0;
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.wf_ledger(),
                sel.wf(),
                0 <= ki <= keys@.len(),
                seq_unique(keys@),
                forall|k: (Retainer, u8)| #[trigger] keys@.contains(k) ==> sel.visits(k.0, k.1),
                forall|k: (Retainer, u8), x: TensorId|
                    #[trigger] index_has(retained_view(old(self).indexes.retained), k, x) && sel.visits(k.0, k.1)
                        ==> keys@.contains(k),
                pre == old(self).spec_view(),
                pre.tensor_inv(),
                self.spec_view().tensors == minus(pre.tensors, gone),
                drop_progress(pre, self.spec_view()),
                self.spec_view() == (DeviceStorageSpec {
                    tensors: self.spec_view().tensors,
                    storages: self.spec_view().storages,
                    ..pre
                }),
                forall|r: Retainer, x: TensorId| #[trigger] gone.contains((r, x)) ==> (
                    gone_pair(pre.tensors, *sel, r, x)
                    && exists|m: int| 0 <= m < ki && keys@[m] == (r, access_bit(pre.tensors[x].access))),
                forall|r: Retainer, x: TensorId| #[trigger] gone_pair(pre.tensors, *sel, r, x)
                    && (exists|m: int| 0 <= m < ki && keys@[m] == (r, access_bit(pre.tensors[x].access)))
                    ==> gone.contains((r, x)),
                released@.subrange(0, len0 as int) == released0,
                released_ok(pre, self.spec_view(), released@, len0),
                self.same_small(old(self)),
                self.next_storage == old(self).next_storage,
            decreases keys@.len() - ki,
        {
            let k = keys[ki];
            let r = k.0;
            let ids = retained_snapshot(&self.indexes.retained, k);
            proof {
                assert(keys@.contains(keys@[ki as int]));
                assert(sel.visits(k.0, k.1));
                assert forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                    pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(r)
                    && access_bit(pre.tensors[x].access) == k.1) by {
                    let cur = self.spec_view();
                    if ids@.contains(x) {
                        assert(index_has(retained_view(self.indexes.retained), k, x));
                        assert(cur.tensors.contains_key(x) && cur.tensors[x].retainers.contains(r));
                        assert(pre.tensors.contains_key(x));
                    }
                    if pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(r) && access_bit(pre.tensors[x].access) == k.1 {
                        assert(!gone.contains((r, x))) by {
                            if gone.contains((r, x)) {
                                let m = choose|m: int| 0 <= m < ki && keys@[m] == (r, access_bit(pre.tensors[x].access));
                                assert(keys@[m] == k);
                            }
                        };
                        assert(pre.tensors[x].retainers.filter(|q: Retainer| !gone.contains((q, x))).contains(r));
                        assert(cur.tensors.contains_key(x));
                        assert(cur.tensors[x].retainers.contains(r));
                        assert(cur.tensors[x].access == pre.tensors[x].access);
                    }
                };
            }
            let mut j: usize = 0;
            while j < ids.len()
                invariant
                    self.wf_ledger(),
                    sel.wf(),
                    0 <= ki < keys@.len(),
                    k == keys@[ki as int],
                    r == k.0,
                    sel.visits(k.0, k.1),
                    0 <= j <= ids@.len(),
                    seq_unique(ids@),
                    seq_unique(keys@),
                    forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                        pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(r)
                        && access_bit(pre.tensors[x].access) == k.1),
                    pre == old(self).spec_view(),
                    pre.tensor_inv(),
                    self.spec_view().tensors == minus(pre.tensors, gone),
                    drop_progress(pre, self.spec_view()),
                    self.spec_view() == (DeviceStorageSpec {
                        tensors: self.spec_view().tensors,
                        storages: self.spec_view().storages,
                        ..pre
                    }),
                    forall|r2: Retainer, x: TensorId| #[trigger] gone.contains((r2, x)) ==> (
                        gone_pair(pre.tensors, *sel, r2, x)
                        && ((exists|m: int| 0 <= m < ki && keys@[m] == (r2, access_bit(pre.tensors[x].access)))
                            || (r2 == r && exists|n: int| 0 <= n < j && ids@[n] == x))),
                    forall|r2: Retainer, x: TensorId| #[trigger] gone_pair(pre.tensors, *sel, r2, x)
                        && (exists|m: int| 0 <= m < ki && keys@[m] == (r2, access_bit(pre.tensors[x].access)))
                        ==> gone.contains((r2, x)),
                    forall|n: int| 0 <= n < j && !sel.keeps(ids@[n]) ==> gone.contains((r, #[trigger] ids@[n])),
                    released@.subrange(0, len0 as int) == released0,
                    released_ok(pre, self.spec_view(), released@, len0),
                    self.same_small(old(self)),
                    self.next_storage == old(self).next_storage,
                decreases ids@.len() - j,
            {
                let x = ids[j];
                if !sel.keeps_exec(&x) {
                    let ghost before = self.spec_view();
                    proof {
                        assert(ids@.contains(x));
                        assert(!gone.contains((r, x))) by {
                            if gone.contains((r, x)) {
                                if exists|m: int| 0 <= m < ki && keys@[m] == (r, access_bit(pre.tensors[x].access)) {
                                    let m = choose|m: int| 0 <= m < ki && keys@[m] == (r, access_bit(pre.tensors[x].access));
                                    assert(keys@[m] == keys@[ki as int]);
                                } else {
                                    let n = choose|n: int| 0 <= n < j && ids@[n] == x;
                                    assert(ids@[n] == ids@[j as int]);
                                }
                            }
                        };
                        assert(pre.tensors[x].retainers.filter(|q: Retainer| !gone.contains((q, x))).contains(r));
                        assert(before.tensors.contains_key(x));
                        assert(before.tensors[x].retainers.contains(r));
                        assert(before.storages.contains_key(pre.tensors[x].storage));
                        sel.lemma_gone(x, pre.tensors[x], r);
                        assert(keys@[ki as int] == k);
                        assert(keys@.contains(k));
                        assert(sel.visits(k.0, k.1));
                        assert(access_bit(pre.tensors[x].access) == k.1);
                        assert(!sel.keeps(x));
                        assert((sel.gone())(x, pre.tensors[x], r));
                        assert(gone_pair(pre.tensors, *sel, r, x));
                        lemma_minus_step(pre.tensors, gone, r, x);
                    }
                    let (went, freed) = self.drop_one(x, r);
                    if went && count < u64::MAX {
                        count = count + 1;
                    }
                    let ghost rel_before = released@;
                    match freed {
                        Some(s) => {
                            released.push(s);
                        }
                        None => {}
                    }
                    proof {
                        let gone_before = gone;
                        gone = gone.insert((r, x));
                        assert(ids@[j as int] == x);
                        assert forall|r2: Retainer, x2: TensorId| #[trigger] gone.contains((r2, x2)) implies (
                            gone_pair(pre.tensors, *sel, r2, x2)
                            && ((exists|m: int| 0 <= m < ki && keys@[m] == (r2, access_bit(pre.tensors[x2].access)))
                                || (r2 == r && exists|n: int| 0 <= n < j + 1 && ids@[n] == x2))) by {
                            if r2 == r && x2 == x {
                                assert(ids@[j as int] == x2);
                            } else {
                                assert(gone_before.contains((r2, x2)));
                            }
                        };
                        let after = self.spec_view();
                        assert(after.tensors == minus(pre.tensors, gone));
                        assert(drop_progress(pre, after)) by {
                            assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !after.storages.contains_key(s) implies (
                                pre.storages[s].state == StorageState::Retained
                                && forall|y: TensorId| #[trigger] after.tensors.contains_key(y) ==> after.tensors[y].storage != s) by {
                                if !before.storages.contains_key(s) {
                                    assert forall|y: TensorId| #[trigger] after.tensors.contains_key(y) implies after.tensors[y].storage != s by {
                                        assert(before.tensors.contains_key(y));
                                    };
                                } else {
                                    assert(before.storages[s] == pre.storages[s]);
                                }
                            };
                        };
                        assert(released@.subrange(0, len0 as int) == released0) by {
                            assert(rel_before.subrange(0, len0 as int) == released0);
                        };
                        lemma_released_step(pre, before, after, rel_before, released@, len0, freed);
                        assert forall|n: int| 0 <= n < j + 1 && !sel.keeps(ids@[n]) implies gone.contains((r, #[trigger] ids@[n])) by {};
                    }
                } else {
                    proof {
                        assert forall|n: int| 0 <= n < j + 1 && !sel.keeps(ids@[n]) implies gone.contains((r, #[trigger] ids@[n])) by {};
                    }
                }
                j += 1;
            }
            proof {
                assert forall|r2: Retainer, x: TensorId| #[trigger] gone_pair(pre.tensors, *sel, r2, x)
                    && (exists|m: int| 0 <= m < ki + 1 && keys@[m] == (r2, access_bit(pre.tensors[x].access)))
                    implies gone.contains((r2, x)) by {
                    let m = choose|m: int| 0 <= m < ki + 1 && keys@[m] == (r2, access_bit(pre.tensors[x].access));
                    if m == ki {
                        assert(ids@.contains(x));
                        let n = choose|n: int| 0 <= n < ids@.len() && ids@[n] == x;
                        sel.lemma_gone(x, pre.tensors[x], r2);
                    }
                };
                assert forall|r2: Retainer, x: TensorId| #[trigger] gone.contains((r2, x)) implies (
                    gone_pair(pre.tensors, *sel, r2, x)
                    && exists|m: int| 0 <= m < ki + 1 && keys@[m] == (r2, access_bit(pre.tensors[x].access))) by {
                    if !(exists|m: int| 0 <= m < ki && keys@[m] == (r2, access_bit(pre.tensors[x].access))) {
                        let n = choose|n: int| 0 <= n < ids@.len() && ids@[n] == x;
                        assert(ids@.contains(x));
                        assert(keys@[ki as int] == (r2, access_bit(pre.tensors[x].access)));
                    }
                };
            }
            ki += 1;
        }
        proof {
            let post = self.spec_view();
            assert forall|r: Retainer, x: TensorId| pre.tensors.contains_key(x) && #[trigger] pre.tensors[x].retainers.contains(r)
                && (sel.gone())(x, pre.tensors[x], r) implies gone.contains((r, x)) by {
                sel.lemma_gone(x, pre.tensors[x], r);
                let k = (r, access_bit(pre.tensors[x].access));
                assert(index_has(retained_view(old(self).indexes.retained), k, x));
                assert(keys@.contains(k));
                let m = choose|m: int| 0 <= m < keys@.len() && keys@[m] == k;
                assert(gone_pair(pre.tensors, *sel, r, x));
            };
            assert forall|r: Retainer, x: TensorId| #[trigger] gone.contains((r, x)) implies
                pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(r) && (sel.gone())(x, pre.tensors[x], r) by {
                assert(gone_pair(pre.tensors, *sel, r, x));
            };
            lemma_minus_dropped(pre.tensors, gone, sel.gone());
            lemma_drop_progress_settled(pre, post);
        }
        count
    }

    /// Ends `ret`'s retention of the exact distinct tensors `ids` alone (`O(|ids|)`), freeing any
    /// tensor left with no retainer and any storage left with no tensor, appending freed storages
    /// to `released`. Returns how many tensors went.
    pub(crate) fn drop_pairs(
        &mut self,
        ret: Retainer,
        ids: &Vec<TensorId>,
        released: &mut Vec<StorageId>,
    ) -> (count: u64)
        requires
            old(self).wf_ledger(),
            old(self).spec_view().tensor_inv(),
            seq_unique(ids@),
            forall|x: TensorId| #[trigger] ids@.contains(x) ==> (
                old(self).spec_view().tensors.contains_key(x)
                && old(self).spec_view().tensors[x].retainers.contains(ret)),
            released_ok(old(self).spec_view(), old(self).spec_view(), old(released)@, old(released)@.len()),
        ensures
            final(self).wf_ledger(),
            spec_dropped(
                old(self).spec_view().tensors,
                final(self).spec_view().tensors,
                gone_unretain(ret, ids@.to_set()),
            ),
            spec_settled(old(self).spec_view().storages, final(self).spec_view().tensors, final(self).spec_view().storages),
            drop_progress(old(self).spec_view(), final(self).spec_view()),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: final(self).spec_view().tensors,
                storages: final(self).spec_view().storages,
                ..old(self).spec_view()
            }),
            final(released)@.subrange(0, old(released)@.len() as int) == old(released)@,
            released_ok(old(self).spec_view(), final(self).spec_view(), final(released)@, old(released)@.len()),
            final(self).same_small(old(self)),
            final(self).next_storage == old(self).next_storage,
    {
        let ghost pre = old(self).spec_view();
        let ghost len0 = old(released)@.len();
        let ghost released0 = old(released)@;
        proof {
            lemma_drop_progress_refl(pre);
            lemma_minus_empty(pre.tensors);
        }
        let mut count: u64 = 0;
        let ghost mut gone: Set<(Retainer, TensorId)> = Set::empty();
        let mut j: usize = 0;
        while j < ids.len()
            invariant
                self.wf_ledger(),
                0 <= j <= ids@.len(),
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> (
                    pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(ret)),
                pre == old(self).spec_view(),
                pre.tensor_inv(),
                self.spec_view().tensors == minus(pre.tensors, gone),
                drop_progress(pre, self.spec_view()),
                self.spec_view() == (DeviceStorageSpec {
                    tensors: self.spec_view().tensors,
                    storages: self.spec_view().storages,
                    ..pre
                }),
                forall|r2: Retainer, x: TensorId| #[trigger] gone.contains((r2, x)) <==> (
                    r2 == ret && exists|n: int| 0 <= n < j && ids@[n] == x),
                released@.subrange(0, len0 as int) == released0,
                released_ok(pre, self.spec_view(), released@, len0),
                self.same_small(old(self)),
                self.next_storage == old(self).next_storage,
            decreases ids@.len() - j,
        {
            let x = ids[j];
            let ghost before = self.spec_view();
            proof {
                assert(ids@.contains(x)) by { assert(ids@[j as int] == x); };
                assert(!gone.contains((ret, x))) by {
                    if gone.contains((ret, x)) {
                        let n = choose|n: int| 0 <= n < j && ids@[n] == x;
                        assert(ids@[n] == ids@[j as int]);
                    }
                };
                assert(pre.tensors[x].retainers.filter(|q: Retainer| !gone.contains((q, x))).contains(ret));
                assert(before.tensors.contains_key(x));
                assert(before.tensors[x].retainers.contains(ret));
                assert(before.storages.contains_key(pre.tensors[x].storage));
                lemma_minus_step(pre.tensors, gone, ret, x);
            }
            let (went, freed) = self.drop_one(x, ret);
            if went && count < u64::MAX {
                count = count + 1;
            }
            let ghost rel_before = released@;
            match freed {
                Some(s) => {
                    released.push(s);
                }
                None => {}
            }
            proof {
                let gone_before = gone;
                gone = gone.insert((ret, x));
                assert forall|r2: Retainer, x2: TensorId| #[trigger] gone.contains((r2, x2)) <==> (
                    r2 == ret && exists|n: int| 0 <= n < j + 1 && ids@[n] == x2) by {
                    if r2 == ret && x2 == x {
                        assert(ids@[j as int] == x2);
                    } else if gone.contains((r2, x2)) {
                        assert(gone_before.contains((r2, x2)));
                        let n = choose|n: int| 0 <= n < j && ids@[n] == x2;
                        assert(0 <= n < j + 1 && ids@[n] == x2);
                    } else if r2 == ret && exists|n: int| 0 <= n < j + 1 && ids@[n] == x2 {
                        let n = choose|n: int| 0 <= n < j + 1 && ids@[n] == x2;
                        if n == j {
                            assert(x2 == x);
                        } else {
                            assert(gone_before.contains((r2, x2)));
                        }
                    }
                };
                let after = self.spec_view();
                assert(after.tensors == minus(pre.tensors, gone));
                assert(drop_progress(pre, after)) by {
                    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !after.storages.contains_key(s) implies (
                        pre.storages[s].state == StorageState::Retained
                        && forall|y: TensorId| #[trigger] after.tensors.contains_key(y) ==> after.tensors[y].storage != s) by {
                        if !before.storages.contains_key(s) {
                            assert forall|y: TensorId| #[trigger] after.tensors.contains_key(y) implies after.tensors[y].storage != s by {
                                assert(before.tensors.contains_key(y));
                            };
                        } else {
                            assert(before.storages[s] == pre.storages[s]);
                        }
                    };
                };
                assert(released@.subrange(0, len0 as int) == released0) by {
                    assert(rel_before.subrange(0, len0 as int) == released0);
                };
                lemma_released_step(pre, before, after, rel_before, released@, len0, freed);
            }
            j += 1;
        }
        proof {
            let post = self.spec_view();
            let pred = gone_unretain(ret, ids@.to_set());
            assert forall|r: Retainer, x: TensorId| pre.tensors.contains_key(x) && #[trigger] pre.tensors[x].retainers.contains(r)
                && pred(x, pre.tensors[x], r) implies gone.contains((r, x)) by {
                assert(ids@.to_set().contains(x));
                let n = choose|n: int| 0 <= n < ids@.len() && ids@[n] == x;
                assert(0 <= n < j && ids@[n] == x);
            };
            assert forall|r: Retainer, x: TensorId| #[trigger] gone.contains((r, x)) implies
                pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(r) && pred(x, pre.tensors[x], r) by {
                let n = choose|n: int| 0 <= n < ids@.len() && ids@[n] == x;
                assert(ids@.contains(x));
                assert(ids@.to_set().contains(x));
            };
            lemma_minus_dropped(pre.tensors, gone, pred);
            lemma_drop_progress_settled(pre, post);
        }
        count
    }
}

/// The entries of `released` from `len0` on name storages `pre` held and `cur` freed, each once,
/// and every storage freed since `pre` is among them.
pub(crate) open spec fn released_ok(pre: DeviceStorageSpec, cur: DeviceStorageSpec, released: Seq<StorageId>, len0: nat) -> bool {
    &&& released.len() >= len0
    &&& forall|a: int| len0 <= a < released.len() ==>
        pre.storages.contains_key(#[trigger] released[a]) && !cur.storages.contains_key(released[a])
    &&& forall|a: int, b: int| len0 <= a < b < released.len() ==> released[a] != released[b]
    &&& forall|s: StorageId| pre.storages.contains_key(s) && !cur.storages.contains_key(s) ==>
        exists|a: int| len0 <= a < released.len() && #[trigger] released[a] == s
}

/// Freeing at most one storage, appended to `released`, keeps `released_ok`.
pub(crate) proof fn lemma_released_step(
    pre: DeviceStorageSpec,
    before: DeviceStorageSpec,
    after: DeviceStorageSpec,
    rel_before: Seq<StorageId>,
    rel_after: Seq<StorageId>,
    len0: nat,
    freed: Option<StorageId>,
)
    requires
        released_ok(pre, before, rel_before, len0),
        forall|s: StorageId| #[trigger] before.storages.contains_key(s) ==> pre.storages.contains_key(s),
        match freed {
            Some(s) => before.storages.contains_key(s) && after.storages =~= before.storages.remove(s)
                && rel_after == rel_before.push(s),
            None => after.storages =~= before.storages && rel_after == rel_before,
        },
    ensures
        released_ok(pre, after, rel_after, len0),
{
    match freed {
        Some(s) => {
            assert forall|a: int| len0 <= a < rel_after.len() implies
                pre.storages.contains_key(#[trigger] rel_after[a]) && !after.storages.contains_key(rel_after[a]) by {
                if a < rel_before.len() {
                    assert(rel_after[a] == rel_before[a]);
                }
            };
            assert forall|a: int, b: int| len0 <= a < b < rel_after.len() implies rel_after[a] != rel_after[b] by {
                if b == rel_before.len() {
                    assert(rel_after[a] == rel_before[a]);
                    assert(!before.storages.contains_key(rel_before[a]));
                } else {
                    assert(rel_after[a] == rel_before[a]);
                    assert(rel_after[b] == rel_before[b]);
                }
            };
            assert forall|t: StorageId| pre.storages.contains_key(t) && !after.storages.contains_key(t) implies
                exists|a: int| len0 <= a < rel_after.len() && #[trigger] rel_after[a] == t by {
                if t == s {
                    assert(rel_after[rel_before.len() as int] == t);
                } else {
                    let a = choose|a: int| len0 <= a < rel_before.len() && #[trigger] rel_before[a] == t;
                    assert(rel_after[a] == t);
                }
            };
        }
        None => {}
    }
}

} // verus!
