use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{DenseMap, FifoQueue};

#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::spec::*;
use super::types::*;

mod collections;

pub(crate) use collections::*;

verus! {

broadcast use {
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// 5. Views of the records and of the machine
// ===========================================================================

impl DeploymentState {
    pub(crate) open spec fn wf(&self) -> bool {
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

    pub(crate) open spec fn spec_view(&self) -> SpecDep {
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
    pub(crate) fn private_epochs(&self) -> (res: Vec<EpochId>)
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

    pub(crate) fn named_scopes(&self, epoch: EpochId) -> (res: Vec<ScopeId>)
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
    pub(crate) open spec fn wf(&self) -> bool {
        slot_map_wf(self.reservations@)
    }

    pub(crate) open spec fn spec_view(&self) -> SpecProc {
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
    pub(crate) open spec fn wf(&self) -> bool {
        &&& seq_unique(self.retainers@)
        &&& seq_unique(self.standby@)
        &&& seq_unique(self.wrote@)
    }

    pub(crate) open spec fn spec_view(&self) -> SpecTensor {
        SpecTensor {
            access: self.access,
            retainers: self.retainers@.to_set(),
            publisher: self.publisher,
            writer: self.writer,
            standby: self.standby@.to_set(),
            storage: self.storage,
            wrote: self.wrote@.to_set(),
            offset: self.offset as nat,
            len: self.len as nat,
        }
    }
}

/// A derivation as the spec states it: the key derived and the tensors its copies read.
pub open spec fn derivation_view(d: Option<Derivation>) -> Option<(TensorKey, Set<TensorId>)> {
    match d {
        Some(d) => Some((d.key, d.sources@.to_set())),
        None => None,
    }
}

impl StorageRecord {
    pub(crate) open spec fn spec_view(&self) -> SpecStorage {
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

/// The room of each calibrated GPU, as the spec states it.
pub(crate) open spec fn room_view(v: Seq<(LocationId, u64)>) -> Map<LocationId, nat> {
    Map::new(kv_map(v).dom(), |g: LocationId| kv_map(v)[g] as nat)
}

/// The outside-quota reservation caps a [`DenseMap`] holds, as the spec states them.
pub(crate) open spec fn outside_limits_view(
    m: DenseMap<(DeploymentId, LocationId), u64>,
) -> Map<(DeploymentId, LocationId), nat> {
    Map::new(m.dom_spec(), |k: (DeploymentId, LocationId)| m.map_view()[k] as nat)
}

/// Which reservation items [`DeviceStorage::worker_scoped_bytes_checked`] sums.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkerScope {
    Inside,
    Outside,
    All,
}

impl WorkerScope {
    pub(crate) open spec fn includes(self, item: ItemId) -> bool {
        match self {
            WorkerScope::Inside => !item_outside(item),
            WorkerScope::Outside => item_outside(item),
            WorkerScope::All => true,
        }
    }

    pub(crate) fn includes_exec(self, item: ItemId) -> (res: bool)
        ensures
            res == self.includes(item),
    {
        match self {
            WorkerScope::Inside => !item_outside_exec(item),
            WorkerScope::Outside => item_outside_exec(item),
            WorkerScope::All => true,
        }
    }

    pub(crate) open spec fn spec_sum_of(self, s: DeviceStorageSpec, d: DeploymentId, g: LocationId) -> nat {
        match self {
            WorkerScope::Inside => s.worker_bytes(d, g),
            WorkerScope::Outside => s.worker_outside_bytes(d, g),
            WorkerScope::All => s.worker_all_bytes(d, g),
        }
    }

    pub(crate) open spec fn spec_keys_of(
        self,
        s: DeviceStorageSpec,
        d: DeploymentId,
        g: LocationId,
    ) -> Set<(ScopeId, EpochId, ItemId)> {
        match self {
            WorkerScope::Inside => s.inside_keys(d, g),
            WorkerScope::Outside => s.outside_keys(d, g),
            WorkerScope::All => s.worker_keys(d, g),
        }
    }
}

/// The tensors a [`DenseMap`] of records holds, as the spec states them.
pub(crate) open spec fn tensors_view(m: DenseMap<(TensorKey, LocationId), TensorRecord>) -> Map<(TensorKey, LocationId), SpecTensor> {
    Map::new(m.dom_spec(), |id: (TensorKey, LocationId)| m.map_view()[id].spec_view())
}

/// The storages a [`DenseMap`] of records holds, as the spec states them.
pub(crate) open spec fn storages_view(m: DenseMap<StorageId, StorageRecord>) -> Map<StorageId, SpecStorage> {
    Map::new(m.dom_spec(), |s: StorageId| m.map_view()[s].spec_view())
}

/// Well-formedness of `outside_limits` (opaque over the map alone so mutations to other
/// fields preserve it without unfolding).
#[verifier::opaque]
pub(crate) open spec fn outside_limits_wf(m: DenseMap<(DeploymentId, LocationId), u64>) -> bool {
    &&& m.wf()
    &&& forall|k: (DeploymentId, LocationId)|
        #[trigger] m.dom_spec().contains(k) ==> m.map_view()[k] > 0
}

impl DeviceStorage {
    /// Well-formedness of the small Vec-backed maps and sets and of the FIFO output queue.
    pub(crate) open spec fn wf_small(&self) -> bool {
        &&& kv_unique(self.heads@)
        &&& kv_unique(self.deployments@)
        &&& forall|i: int| 0 <= i < self.deployments@.len() ==> self.deployments@[i].1.wf()
        &&& kv_unique(self.procs@)
        &&& forall|i: int| 0 <= i < self.procs@.len() ==> self.procs@[i].1.wf()
        &&& kv_unique(self.limits@)
        &&& forall|i: int| 0 <= i < self.limits@.len() ==> self.limits@[i].1 > 0
        &&& kv_unique(self.lost@)
        &&& forall|i: int| 0 <= i < self.lost@.len() ==>
            slot_map_wf(self.lost@[i].1@) && self.lost@[i].1@.len() > 0
        &&& seq_unique(self.weights_only@)
        &&& slot_map_wf(self.ts_reservations@)
        &&& seq_unique(self.gpu_locations@)
        &&& kv_unique(self.device_room@)
        &&& outside_limits_wf(self.outside_limits)
        &&& seq_unique(self.locations@)
        &&& forall|g: LocationId| #[trigger] self.gpu_locations@.contains(g) ==> self.locations@.contains(g)
        &&& kv_unique(self.sessions@)
        &&& self.outputs.wf()
    }

    /// Structural well-formedness: the small maps and the ledger with its indexes.
    pub(crate) open spec fn wf_struct(&self) -> bool {
        self.wf_small() && self.wf_ledger()
    }

    /// Abstract mathematical TLA+ state view of `self`.
    pub(crate) open spec fn spec_view(&self) -> DeviceStorageSpec {
        let dm = kv_map(self.deployments@);
        let pm = kv_map(self.procs@);
        let lm = kv_map(self.limits@);
        let lostm = kv_map(self.lost@);
        let ts_res = slot_map_view(self.ts_reservations@);
        let ts_active = self.ts_reservations@.len() > 0;
        DeviceStorageSpec {
            heads: kv_map(self.heads@),
            deployments: Map::new(dm.dom(), |d: DeploymentId| dm[d].spec_view()),
            procs: Map::new(pm.dom(), |p: ProcId| pm[p].spec_view()),
            tensors: tensors_view(self.tensors),
            storages: storages_view(self.storages),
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
            device_room: room_view(self.device_room@),
            outside_limits: outside_limits_view(self.outside_limits),
            sessions: kv_map(self.sessions@),
        }
    }

    /// The outputs the machine queued and a backend has not taken yet.
    pub(crate) open spec fn queued(&self) -> Seq<Output> {
        self.outputs.view()
    }

    /// The state of `DeviceStorage.tla` the machine is at (`spec_view`), as public contracts
    /// state it.
    pub closed spec fn abstract_state(&self) -> DeviceStorageSpec {
        self.spec_view()
    }

    pub(crate) proof fn lemma_abstract_state(&self)
        ensures
            self.abstract_state() == self.spec_view(),
    {
    }
}

impl DeviceStorage {
    pub(crate) fn find_head(&self, h: HeadId) -> (res: Option<usize>)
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

    pub(crate) fn find_dep(&self, d: DeploymentId) -> (res: Option<usize>)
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

    pub(crate) fn find_proc(&self, p: ProcId) -> (res: Option<usize>)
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

    pub(crate) fn find_lost(&self, ret: Retainer) -> (res: Option<usize>)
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

    pub(crate) fn ensure_deployment(&mut self, d: DeploymentId) -> (idx: usize)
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
                    secret: 0,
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

    pub(crate) fn is_connected(&self, p: ProcId) -> (res: bool)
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

    pub(crate) fn is_current(&self, p: ProcId) -> (res: bool)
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

    pub(crate) fn is_held(&self, p: ProcId) -> (res: bool)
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

    pub(crate) fn sees(&self, p: ProcId, t: &TensorRecord) -> (res: bool)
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

    /// Whether the epoch that published `t` was discarded ([`DeviceStorageSpec::dropped`]).
    pub(crate) fn dropped(&self, t: &TensorRecord) -> (res: bool)
        requires
            self.wf_struct(),
            t.wf(),
        ensures
            res == self.spec_view().dropped(t.spec_view()),
    {
        let d_idx = match self.find_dep(t.publisher.0) {
            Some(idx) => idx,
            None => {
                proof {
                    assert(self.spec_view().dep_of(t.publisher.0).discarded =~= Set::empty());
                }
                return false;
            }
        };
        set_u64_contains(&self.deployments[d_idx].1.discarded, t.publisher.1)
    }

    /// Whether every retainer of `t` reads `c` ([`DeviceStorageSpec::seen_by`]).
    pub(crate) fn seen_by(&self, t: &TensorRecord, c: &TensorRecord) -> (res: bool)
        requires
            self.wf_struct(),
            t.wf(),
            c.wf(),
        ensures
            res == self.spec_view().seen_by(t.spec_view(), c.spec_view()),
    {
        if self.dropped(c) {
            return true;
        }
        let d_idx = match self.find_dep(c.publisher.0) {
            Some(idx) => idx,
            None => {
                proof {
                    assert(self.spec_view().dep_of(c.publisher.0).private_epochs() =~= Set::empty());
                }
                return true;
            }
        };
        let private = self.deployments[d_idx].1.private_epochs();
        if !set_u64_contains(&private, c.publisher.1) {
            return true;
        }
        let ghost hidden = !self.spec_view().dropped(c.spec_view())
            && self.spec_view().dep_of(c.publisher.0).private_epochs().contains(c.publisher.1);
        proof {
            assert(hidden);
        }
        // The copy is private to its epoch: every retainer must be of that epoch.
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                hidden == (!self.spec_view().dropped(c.spec_view())
                    && self.spec_view().dep_of(c.publisher.0).private_epochs().contains(c.publisher.1)),
                hidden,
                0 <= i <= t.retainers@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] t.retainers@[j]).2 == c.publisher.1,
            decreases t.retainers@.len() - i,
        {
            if t.retainers[i].2 != c.publisher.1 {
                proof {
                    let r = t.retainers@[i as int];
                    assert(t.retainers@.contains(r));
                    assert(t.spec_view().retainers.contains(r));
                    assert(!(forall|x: Retainer| #[trigger] t.spec_view().retainers.contains(x) ==> x.2 == c.publisher.1));
                }
                return false;
            }
            i += 1;
        }
        proof {
            assert forall|r: Retainer| #[trigger] t.spec_view().retainers.contains(r) implies r.2 == c.publisher.1 by {
                assert(t.retainers@.contains(r));
                let j = choose|j: int| 0 <= j < t.retainers@.len() && t.retainers@[j] == r;
            };
        }
        true
    }

    pub(crate) fn superseded(&self, writer: ProcId, requester: ProcId) -> (res: bool)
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

    pub(crate) proof fn lemma_collect_worker_max_entries_sound(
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

    pub(crate) fn collect_worker_max_entries(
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

    /// The bytes `deployment`'s workers and lost processes reserve on `gpu`: of every item when
    /// `all` (`worker_all_bytes`), else of the items inside its quota (`worker_bytes`). `None`
    /// Computes the exact sum of worker + lost reservations for `(deployment, gpu)` selected by
    /// `scope`, or `None` if the sum would overflow `u64::MAX`.
    pub(crate) fn worker_scoped_bytes_checked(
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
        scope: WorkerScope,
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
                Some(b) => b as nat == scope.spec_sum_of(spec_s@, deployment, gpu),
                None => scope.spec_sum_of(spec_s@, deployment, gpu) > u64::MAX as nat,
            },
    {
        let max_entries = Self::collect_worker_max_entries(procs, lost, spec_s, deployment, gpu);
        let mut total: u64 = 0;
        let mut idx: usize = 0;
        let ghost f = |k: (ScopeId, EpochId, ItemId)| spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2);
        let ghost keep = |k: (ScopeId, EpochId, ItemId)| scope.includes(k.2);
        let ghost target = scope.spec_keys_of(spec_s@, deployment, gpu);
        proof {
            assert(spec_s@.worker_keys(deployment, gpu).filter(keep) =~= target);
            lemma_finite_product_union_worker_keys(spec_s@, deployment, gpu);
            vstd::set_lib::lemma_len_subset(target, spec_s@.worker_keys(deployment, gpu));
        }
        while idx < max_entries.len()
            invariant
                0 <= idx <= max_entries@.len(),
                kv_unique(max_entries@),
                kv_dom(max_entries@) =~= spec_s@.worker_keys(deployment, gpu),
                target == scope.spec_keys_of(spec_s@, deployment, gpu),
                spec_s@.worker_keys(deployment, gpu).filter(keep) =~= target,
                target.finite(),
                forall|k: (ScopeId, EpochId, ItemId)| #[trigger] f(k) == spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2),
                forall|k: (ScopeId, EpochId, ItemId)| #[trigger] keep(k) == scope.includes(k.2),
                forall|j: int| 0 <= j < max_entries@.len() ==>
                    max_entries@[j].1 as nat == f(max_entries@[j].0),
                total as nat == set_sum(kv_dom(max_entries@.take(idx as int)).filter(keep), f),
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
            }
            if scope.includes_exec(_k.2) {
                proof {
                    assert(keep(_k));
                    assert(next_dom.filter(keep) =~= prev_dom.filter(keep).insert(_k));
                    lemma_set_sum_insert(prev_dom.filter(keep), _k, f);
                }
                match total.checked_add(b) {
                    Some(sum) => {
                        total = sum;
                    }
                    None => {
                        proof {
                            lemma_kv_dom_finite(max_entries@);
                            assert forall|k: (ScopeId, EpochId, ItemId)|
                                next_dom.filter(keep).contains(k) implies target.contains(k)
                            by {
                                assert(next_dom.contains(k));
                                let sub = max_entries@.take(idx as int + 1);
                                let j = choose|j: int| 0 <= j < sub.len() && sub[j].0 == k;
                                assert(max_entries@[j] == sub[j]);
                                assert(0 <= j < max_entries@.len() && max_entries@[j].0 == k);
                                assert(kv_dom(max_entries@).contains(k));
                            };
                            assert(next_dom.filter(keep).subset_of(target));
                            lemma_set_sum_subset(next_dom.filter(keep), target, f);
                            lemma_set_sum_eq(
                                target,
                                target,
                                f,
                                |k: (ScopeId, EpochId, ItemId)| spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2),
                            );
                            assert(set_sum(next_dom.filter(keep), f) == total as nat + b as nat);
                        }
                        return None;
                    }
                }
            } else {
                proof {
                    assert(!keep(_k));
                    assert(next_dom.filter(keep) =~= prev_dom.filter(keep));
                }
            }
            idx += 1;
        }
        proof {
            assert(max_entries@.take(max_entries@.len() as int) =~= max_entries@);
            assert(kv_dom(max_entries@).filter(keep) =~= target);
            lemma_set_sum_eq(
                kv_dom(max_entries@).filter(keep),
                target,
                f,
                |k: (ScopeId, EpochId, ItemId)| spec_s@.worker_res(deployment, gpu, k.0, k.1, k.2),
            );
        }
        Some(total)
    }

    /// Computes worker + lost reservations for `(deployment, gpu)` (all items when `all` is true,
    /// inside-quota items otherwise), or `None` if the sum would overflow `u64::MAX`.
    pub(crate) fn worker_bytes_checked(
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
        all: bool,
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
                Some(b) => b as nat == (if all {
                    spec_s@.worker_all_bytes(deployment, gpu)
                } else {
                    spec_s@.worker_bytes(deployment, gpu)
                }),
                None => (if all {
                    spec_s@.worker_all_bytes(deployment, gpu)
                } else {
                    spec_s@.worker_bytes(deployment, gpu)
                }) > u64::MAX as nat,
            },
    {
        Self::worker_scoped_bytes_checked(
            procs,
            lost,
            spec_s,
            deployment,
            gpu,
            if all { WorkerScope::All } else { WorkerScope::Inside },
        )
    }

    /// Computes worker + lost outside-quota reservations (`Item::Sanitizer`) for
    /// `(deployment, gpu)`, or `None` if the sum would overflow `u64::MAX`.
    pub(crate) fn worker_outside_bytes_checked(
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
                Some(b) => b as nat == spec_s@.worker_outside_bytes(deployment, gpu),
                None => spec_s@.worker_outside_bytes(deployment, gpu) > u64::MAX as nat,
            },
    {
        Self::worker_scoped_bytes_checked(procs, lost, spec_s, deployment, gpu, WorkerScope::Outside)
    }

    pub(crate) fn update_max_entry(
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

    pub(crate) fn ts_bytes_checked(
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

    pub(crate) fn usage_checked_with(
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
        let sb = self.storage_bytes_of(deployment, gpu);
        let wb = match Self::worker_bytes_checked(procs, lost, spec_s, deployment, gpu, false) {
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

    /// The room calibrated for `gpu`, if any.
    pub(crate) fn room_of(&self, gpu: LocationId) -> (res: Option<u64>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(r) => self.spec_view().device_room.contains_key(gpu)
                    && self.spec_view().device_room[gpu] == r as nat,
                None => !self.spec_view().device_room.contains_key(gpu),
            },
    {
        let mut i: usize = 0;
        while i < self.device_room.len()
            invariant
                0 <= i <= self.device_room@.len(),
                self.wf_struct(),
                forall|j: int| 0 <= j < i ==> self.device_room@[j].0 != gpu,
            decreases self.device_room@.len() - i,
        {
            if self.device_room[i].0 == gpu {
                proof { lemma_kv_dom_finite(self.device_room@); }
                return Some(self.device_room[i].1);
            }
            i += 1;
        }
        proof { lemma_kv_dom_finite(self.device_room@); }
        None
    }

    /// The outside-quota cap declared for `(deployment, gpu)`, if any.
    pub(crate) fn outside_limit_of(&self, deployment: DeploymentId, gpu: LocationId) -> (res: Option<u64>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(lim) => self.spec_view().outside_limits.contains_key((deployment, gpu))
                    && self.spec_view().outside_limits[(deployment, gpu)] == lim as nat,
                None => !self.spec_view().outside_limits.contains_key((deployment, gpu)),
            },
    {
        let key = (deployment, gpu);
        proof {
            reveal(outside_limits_wf);
            self.outside_limits.lemma_wf_facts();
            assert(self.outside_limits.map_view().dom() =~= self.outside_limits.dom_spec());
        }
        match self.outside_limits.get(&key) {
            Some(lim) => Some(*lim),
            None => None,
        }
    }

    /// Every deployment that may hold storages or reservations on `gpu` under `(procs, lost,
    /// self.bytes)`, each once; every other deployment holds nothing there (`device_part == 0`).
    pub(crate) fn device_holders(
        &self,
        gpu: LocationId,
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        _spec_s: Ghost<DeviceStorageSpec>,
    ) -> (res: Vec<DeploymentId>)
        requires
            self.wf_struct(),
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            kv_unique(lost@),
            forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
            _spec_s@.storages == self.spec_view().storages,
            _spec_s@.procs == Map::new(kv_map(procs@).dom(), |p: ProcId| kv_map(procs@)[p].spec_view()),
            _spec_s@.lost == Map::new(kv_map(lost@).dom(), |r: Retainer| slot_map_view(kv_map(lost@)[r]@)),
        ensures
            seq_unique(res@),
            forall|d: DeploymentId| !res@.to_set().contains(d) ==> _spec_s@.device_part(d, gpu) == 0,
    {
        let mut hs: Vec<DeploymentId> = Vec::new();
        let mut pi: usize = 0;
        while pi < procs.len()
            invariant
                0 <= pi <= procs@.len(),
                seq_unique(hs@),
                forall|j: int| 0 <= j < pi ==> hs@.to_set().contains((#[trigger] procs@[j]).1.identity.deployment),
            decreases procs@.len() - pi,
        {
            set_u32_insert(&mut hs, procs[pi].1.identity.deployment);
            pi += 1;
        }
        let mut li: usize = 0;
        while li < lost.len()
            invariant
                0 <= li <= lost@.len(),
                seq_unique(hs@),
                forall|j: int| 0 <= j < procs@.len() ==> hs@.to_set().contains((#[trigger] procs@[j]).1.identity.deployment),
                forall|j: int| 0 <= j < li ==> hs@.to_set().contains((#[trigger] lost@[j]).0.0),
            decreases lost@.len() - li,
        {
            set_u32_insert(&mut hs, lost[li].0.0);
            li += 1;
        }
        proof {
            self.bytes.lemma_wf_facts();
        }
        let mut bi: usize = 0;
        while bi < self.bytes.len()
            invariant
                self.wf_struct(),
                0 <= bi <= self.bytes.keys_spec().len(),
                seq_unique(hs@),
                forall|j: int| 0 <= j < procs@.len() ==> hs@.to_set().contains((#[trigger] procs@[j]).1.identity.deployment),
                forall|j: int| 0 <= j < lost@.len() ==> hs@.to_set().contains((#[trigger] lost@[j]).0.0),
                forall|j: int| 0 <= j < bi && (#[trigger] self.bytes.keys_spec()[j]).1 == gpu ==>
                    hs@.to_set().contains(self.bytes.keys_spec()[j].0),
            decreases self.bytes.keys_spec().len() - bi,
        {
            let key = *self.bytes.key_at(bi);
            if key.1 == gpu {
                set_u32_insert(&mut hs, key.0);
            }
            bi += 1;
        }
        proof {
            lemma_kv_dom_finite(procs@);
            lemma_kv_dom_finite(lost@);
            self.bytes.lemma_wf_facts();
            assert forall|d: DeploymentId| !hs@.to_set().contains(d) implies _spec_s@.device_part(d, gpu) == 0 by {
                // No process of `d` is connected, so it has no process reservation keys.
                assert(_spec_s@.dep_connected_procs(d) =~= Set::<ProcId>::empty()) by {
                    assert forall|p: ProcId| !_spec_s@.dep_connected_procs(d).contains(p) by {
                        if _spec_s@.dep_connected_procs(d).contains(p) {
                            assert(kv_dom(procs@).contains(p));
                            let j = choose|j: int| 0 <= j < procs@.len() && procs@[j].0 == p;
                            assert(procs@[j].1.identity.deployment == d);
                            assert(hs@.to_set().contains(d));
                        }
                    };
                };
                // No lost retainer of `d` exists, so it has no lost reservation keys.
                assert(_spec_s@.dep_lost_retainers(d) =~= Set::<Retainer>::empty()) by {
                    assert forall|r: Retainer| !_spec_s@.dep_lost_retainers(d).contains(r) by {
                        if _spec_s@.dep_lost_retainers(d).contains(r) {
                            assert(kv_dom(lost@).contains(r));
                            let j = choose|j: int| 0 <= j < lost@.len() && lost@[j].0 == r;
                            assert(lost@[j].0.0 == d);
                            assert(hs@.to_set().contains(d));
                        }
                    };
                };
                assert(_spec_s@.worker_proc_keys(d, gpu) =~= Set::<(ScopeId, EpochId, ItemId)>::empty()) by {
                    assert(_spec_s@.dep_connected_procs(d).map(|p: ProcId| _spec_s@.proc_res_keys(p, gpu))
                        =~= Set::<Set<(ScopeId, EpochId, ItemId)>>::empty());
                };
                assert(_spec_s@.worker_lost_keys(d, gpu) =~= Set::<(ScopeId, EpochId, ItemId)>::empty()) by {
                    assert(_spec_s@.dep_lost_retainers(d).map(|r: Retainer| _spec_s@.lost_res_keys(r, gpu))
                        =~= Set::<Set<(ScopeId, EpochId, ItemId)>>::empty());
                };
                assert(_spec_s@.worker_keys(d, gpu) =~= Set::<(ScopeId, EpochId, ItemId)>::empty());
                lemma_set_sum_empty(|k: (ScopeId, EpochId, ItemId)| _spec_s@.worker_res(d, gpu, k.0, k.1, k.2));
                // No positive storage counter exists for `(d, gpu)`.
                assert(!self.bytes.map_view().contains_key((d, gpu))) by {
                    if self.bytes.map_view().contains_key((d, gpu)) {
                        assert(self.bytes.dom_spec().contains((d, gpu)));
                        assert(self.bytes.keys_spec().contains((d, gpu)));
                        let j = choose|j: int| 0 <= j < self.bytes.keys_spec().len() && self.bytes.keys_spec()[j] == (d, gpu);
                        assert(hs@.to_set().contains(self.bytes.keys_spec()[j].0));
                    }
                };
                assert(count_of(self.bytes.map_view(), (d, gpu)) == 0);
                assert(owned_bytes(storages_view(self.storages), d, gpu) == 0);
                assert(_spec_s@.storages_of(d, gpu) =~= owned(storages_view(self.storages), d, gpu));
                lemma_set_sum_eq(
                    _spec_s@.storages_of(d, gpu),
                    owned(storages_view(self.storages), d, gpu),
                    |s: StorageId| _spec_s@.storages[s].size,
                    |s: StorageId| storages_view(self.storages)[s].size,
                );
                assert(_spec_s@.storage_bytes(d, gpu) == 0);
            };
        }
        hs
    }

    /// What one deployment holds on `gpu` under `(procs, lost)`: its storages and all of its
    /// reservations (inside and outside its quota); `None` past `u64::MAX`.
    pub(crate) fn device_part_checked(
        &self,
        deployment: DeploymentId,
        gpu: LocationId,
        procs: &Vec<(ProcId, ProcState)>,
        lost: &Vec<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            kv_unique(lost@),
            forall|i: int| 0 <= i < lost@.len() ==> slot_map_wf(lost@[i].1@) && lost@[i].1@.len() > 0,
            spec_s@.storages == self.spec_view().storages,
            spec_s@.procs == Map::new(kv_map(procs@).dom(), |p: ProcId| kv_map(procs@)[p].spec_view()),
            spec_s@.lost == Map::new(kv_map(lost@).dom(), |r: Retainer| slot_map_view(kv_map(lost@)[r]@)),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(v) => v as nat == spec_s@.device_part(deployment, gpu),
                None => spec_s@.device_part(deployment, gpu) > u64::MAX as nat,
            },
    {
        let sb = self.storage_bytes_of(deployment, gpu);
        proof {
            assert(spec_s@.storages_of(deployment, gpu) =~= self.spec_view().storages_of(deployment, gpu));
            lemma_set_sum_eq(
                spec_s@.storages_of(deployment, gpu),
                self.spec_view().storages_of(deployment, gpu),
                |s: StorageId| spec_s@.storages[s].size,
                |s: StorageId| self.spec_view().storages[s].size,
            );
            assert(sb as nat == spec_s@.storage_bytes(deployment, gpu));
        }
        let wb = match Self::worker_bytes_checked(procs, lost, spec_s, deployment, gpu, true) {
            Some(v) => v,
            None => return None,
        };
        sb.checked_add(wb)
    }

    /// Everything the ledger counts on `gpu` under `(procs, lost, ts_res)`: every deployment's
    /// storages and reservations (inside its quota and outside it) and the Transfer Server's
    /// reservations; `None` past `u64::MAX`.
    pub(crate) fn device_usage_checked_with(
        &self,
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
                Some(u) => u as nat == spec_s@.device_usage(gpu),
                None => spec_s@.device_usage(gpu) > u64::MAX as nat,
            },
    {
        let hs = self.device_holders(gpu, procs, lost, spec_s);
        let ghost f = |d: DeploymentId| spec_s@.device_part(d, gpu);
        proof {
            lemma_device_holders_sum(spec_s@, hs@.to_set(), gpu, f);
            assert(hs@.subrange(0, 0).to_set() =~= Set::<DeploymentId>::empty());
            lemma_set_sum_empty(f);
        }
        let mut total: u64 = 0;
        let mut i: usize = 0;
        while i < hs.len()
            invariant
                self.wf_struct(),
                kv_unique(procs@),
                forall|j: int| 0 <= j < procs@.len() ==> procs@[j].1.wf(),
                kv_unique(lost@),
                forall|j: int| 0 <= j < lost@.len() ==> slot_map_wf(lost@[j].1@) && lost@[j].1@.len() > 0,
                spec_s@.storages == self.spec_view().storages,
                spec_s@.procs == Map::new(kv_map(procs@).dom(), |p: ProcId| kv_map(procs@)[p].spec_view()),
                spec_s@.lost == Map::new(kv_map(lost@).dom(), |r: Retainer| slot_map_view(kv_map(lost@)[r]@)),
                spec_s@.proc_inv(),
                spec_s@.dep_and_quota_inv(),
                seq_unique(hs@),
                0 <= i <= hs@.len(),
                forall|d: DeploymentId| f(d) == spec_s@.device_part(d, gpu),
                set_sum(hs@.to_set(), f) + spec_s@.ts_bytes(gpu) == spec_s@.device_usage(gpu),
                total as nat == set_sum(hs@.subrange(0, i as int).to_set(), f),
            decreases hs@.len() - i,
        {
            let d = hs[i];
            let ghost prev = hs@.subrange(0, i as int).to_set();
            let ghost next = hs@.subrange(0, i + 1).to_set();
            proof {
                assert(hs@.contains(d)) by { assert(hs@[i as int] == d); };
                assert(!prev.contains(d)) by {
                    if prev.contains(d) {
                        let m = choose|m: int| 0 <= m < i && hs@[m] == d;
                        assert(hs@[m] == hs@[i as int]);
                    }
                };
                assert(hs@.subrange(0, i + 1) =~= hs@.subrange(0, i as int).push(d));
                assert(next =~= prev.insert(d));
                lemma_set_sum_insert(prev, d, f);
            }
            let part = match self.device_part_checked(d, gpu, procs, lost, spec_s) {
                Some(v) => v,
                None => {
                    proof {
                        lemma_set_sum_remove(hs@.to_set(), d, f);
                    }
                    return None;
                }
            };
            match total.checked_add(part) {
                Some(sum) => {
                    total = sum;
                }
                None => {
                    proof {
                        assert(next.subset_of(hs@.to_set()));
                        lemma_set_sum_subset(next, hs@.to_set(), f);
                        assert(set_sum(next, f) == total as nat + part as nat);
                    }
                    return None;
                }
            }
            i += 1;
        }
        proof {
            assert(hs@.subrange(0, hs@.len() as int) =~= hs@);
            assert(total as nat + spec_s@.ts_bytes(gpu) == spec_s@.device_usage(gpu));
        }
        let tb = match Self::ts_bytes_checked(ts_res, spec_s, gpu) {
            Some(v) => v,
            None => return None,
        };
        total.checked_add(tb)
    }

    /// Whether calibrated GPU `g`'s room holds its usage once a storage of `old` bytes there
    /// takes `new` (always holds when `g` is not calibrated).
    pub(crate) fn device_admits(&self, g: LocationId, old: u64, new: u64) -> (res: bool)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            old as nat <= self.spec_view().device_usage(g),
        ensures
            res && self.spec_view().device_room.contains_key(g) ==>
                self.spec_view().device_usage(g) - old + new <= self.spec_view().device_room[g],
    {
        let room = match self.room_of(g) {
            Some(r) => r,
            None => return true,
        };
        let usage = match self.device_usage_checked_with(
            g,
            &self.procs,
            &self.lost,
            &self.ts_reservations,
            Ghost(self.spec_view()),
        ) {
            Some(u) => u,
            None => return false,
        };
        usage - old <= room && new <= room - (usage - old)
    }

    /// Computes total quota usage for `(deployment, gpu)` under current state.
    pub(crate) fn usage(&self, deployment: DeploymentId, gpu: LocationId) -> (res: u64)
        requires
            self.wf_struct() && self.spec_view().spec_inv(),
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

    pub(crate) fn limit_in(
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
    pub(crate) fn limit(&self, deployment: DeploymentId, gpu: LocationId) -> (res: Option<u64>)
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

}

} // verus!
