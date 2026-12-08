use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::FifoQueue;
use crate::collections::{DenseMap, TableKey};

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
// Views of the records and of the machine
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

    /// Whether `epoch` is private to itself (`(epochs \ pub) U disc`).
    pub(crate) fn is_private_epoch(&self, epoch: EpochId) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_view().private_epochs().contains(epoch),
    {
        (vec_set_contains(&self.epochs, epoch) && !vec_set_contains(&self.published, epoch))
            || vec_set_contains(&self.discarded, epoch)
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
                        vec_set_insert(&mut scopes, sc_vec[s]);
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
            && vec_set_contains(&self.deployments[d_idx].1.epochs, epoch)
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
        !self.deployments[d_idx].1.is_private_epoch(t.publisher.1)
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
        vec_set_contains(&self.deployments[d_idx].1.discarded, t.publisher.1)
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
        if !self.deployments[d_idx].1.is_private_epoch(c.publisher.1) {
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

    pub(crate) open spec fn ov_view(
        ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
    ) -> Option<(usize, Seq<((LocationId, ItemId), u64)>)> {
        match ov {
            Some(p) => Some((p.0, p.1@)),
            None => None,
        }
    }

    pub(crate) open spec fn proc_ov_wf(
        procs: Seq<(ProcId, ProcState)>,
        ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
    ) -> bool {
        match ov {
            Some((idx, res)) => (idx as int) < procs.len() && slot_map_wf(res),
            None => true,
        }
    }

    pub(crate) open spec fn lost_ov_wf(
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
    ) -> bool {
        match ov {
            Some((idx, slots)) => (idx as int) < lost.len() && slot_map_wf(slots),
            None => true,
        }
    }

    pub(crate) open spec fn effective_proc_res(
        procs: Seq<(ProcId, ProcState)>,
        i: int,
        ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
    ) -> Seq<((LocationId, ItemId), u64)> {
        match ov {
            Some((idx, res)) if i == idx as int => res,
            _ => procs[i].1.reservations@,
        }
    }

    pub(crate) open spec fn effective_lost_slots(
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        i: int,
        ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
    ) -> Seq<((LocationId, ItemId), u64)> {
        match ov {
            Some((idx, slots)) if i == idx as int => slots,
            _ => lost[i].1@,
        }
    }

    pub(crate) open spec fn spec_procs_with_ov(
        procs: Seq<(ProcId, ProcState)>,
        ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
    ) -> Map<ProcId, SpecProc> {
        let base = Map::new(kv_map(procs).dom(), |p: ProcId| kv_map(procs)[p].spec_view());
        match ov {
            Some((idx, res)) => base.insert(
                procs[idx as int].0,
                SpecProc { reservations: slot_map_view(res), ..procs[idx as int].1.spec_view() },
            ),
            None => base,
        }
    }

    pub(crate) open spec fn spec_lost_with_ov(
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
    ) -> Map<Retainer, Map<(LocationId, ItemId), nat>> {
        let base = Map::new(kv_map(lost).dom(), |r: Retainer| slot_map_view(kv_map(lost)[r]@));
        match ov {
            Some((idx, slots)) => {
                let r = lost[idx as int].0;
                if slots.len() == 0 {
                    base.remove(r)
                } else {
                    base.insert(r, slot_map_view(slots))
                }
            }
            None => base,
        }
    }

    fn dense_update_max<K: TableKey + Copy>(
        m: &mut DenseMap<K, u64>,
        key: K,
        bytes: u64,
    )
        requires
            old(m).wf(),
            forall|k: K| #[trigger] old(m).dom_spec().contains(k) ==> old(m).map_view()[k] > 0,
            bytes > 0,
        ensures
            final(m).wf(),
            final(m).dom_spec() =~= old(m).dom_spec().insert(key),
            forall|k: K| #[trigger] final(m).dom_spec().contains(k) ==> final(m).map_view()[k] > 0,
            final(m).map_view() =~= old(m).map_view().insert(
                key,
                if old(m).dom_spec().contains(key) && old(m).map_view()[key] > bytes {
                    old(m).map_view()[key]
                } else {
                    bytes
                },
            ),
    {
        proof {
            m.lemma_wf_facts();
        }
        match m.find(&key) {
            Some(idx) => {
                let cur = *m.val_at(idx);
                proof {
                    m.lemma_wf_facts();
                    m.lemma_map_view_at(idx as int);
                }
                if bytes > cur {
                    m.set_val(idx, bytes);
                } else {
                    proof {
                        assert(old(m).map_view().insert(key, cur) =~= old(m).map_view());
                    }
                }
                proof {
                    m.lemma_wf_facts();
                    assert(m.dom_spec() =~= old(m).dom_spec().insert(key));
                }
            }
            None => {
                let _ = m.insert(key, bytes);
                proof {
                    m.lemma_wf_facts();
                    assert(m.dom_spec() =~= old(m).dom_spec().insert(key));
                }
            }
        }
    }

    proof fn lemma_effective_proc_match(
        procs: Seq<(ProcId, ProcState)>,
        proc_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        j: int,
    )
        requires
            kv_unique(procs),
            forall|i: int| 0 <= i < procs.len() ==> procs[i].1.wf(),
            Self::proc_ov_wf(procs, proc_ov),
            0 <= j < procs.len(),
        ensures
            Self::spec_procs_with_ov(procs, proc_ov).contains_key(procs[j].0),
            Self::spec_procs_with_ov(procs, proc_ov)[procs[j].0] == (SpecProc {
                reservations: slot_map_view(Self::effective_proc_res(procs, j, proc_ov)),
                ..procs[j].1.spec_view()
            }),
    {
        lemma_kv_dom_finite(procs);
        let p = procs[j].0;
        assert(kv_map(procs).contains_key(p));
        assert(kv_map(procs)[p] == procs[j].1);
        if let Some((idx, _)) = proc_ov {
            if p == procs[idx as int].0 {
                assert(j == idx as int);
            }
        }
    }

    proof fn lemma_effective_lost_match(
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        j: int,
    )
        requires
            kv_unique(lost),
            forall|i: int| 0 <= i < lost.len() ==> slot_map_wf(lost[i].1@) && lost[i].1@.len() > 0,
            Self::lost_ov_wf(lost, lost_ov),
            0 <= j < lost.len(),
        ensures
            Self::effective_lost_slots(lost, j, lost_ov).len() == 0
                <==> !Self::spec_lost_with_ov(lost, lost_ov).contains_key(lost[j].0),
            Self::spec_lost_with_ov(lost, lost_ov).contains_key(lost[j].0) ==>
                Self::spec_lost_with_ov(lost, lost_ov)[lost[j].0]
                    == slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)),
    {
        lemma_kv_dom_finite(lost);
        let r = lost[j].0;
        assert(kv_map(lost).contains_key(r));
        assert(kv_map(lost)[r] == lost[j].1);
        if let Some((idx, slots)) = lost_ov {
            if r == lost[idx as int].0 {
                assert(j == idx as int);
                if slots.len() == 0 {
                    assert(!Self::spec_lost_with_ov(lost, lost_ov).contains_key(r));
                }
            }
        }
    }

    proof fn lemma_worker_max_entry_mem(
        procs: Seq<(ProcId, ProcState)>,
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        proc_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        max_entries: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>,
        spec_s: DeviceStorageSpec,
        dep_filter: Option<DeploymentId>,
        gpu: LocationId,
        p: (DeploymentId, (ScopeId, EpochId, ItemId)),
    )
        requires
            kv_unique(procs),
            forall|i: int| 0 <= i < procs.len() ==> procs[i].1.wf(),
            kv_unique(lost),
            forall|i: int| 0 <= i < lost.len() ==> slot_map_wf(lost[i].1@) && lost[i].1@.len() > 0,
            Self::proc_ov_wf(procs, proc_ov),
            Self::lost_ov_wf(lost, lost_ov),
            spec_s.procs == Self::spec_procs_with_ov(procs, proc_ov),
            spec_s.lost == Self::spec_lost_with_ov(lost, lost_ov),
            spec_s.proc_inv(),
            spec_s.dep_and_quota_inv(),
            max_entries.wf(),
            forall|q: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(q) ==>
                max_entries.map_view()[q] > 0 && (dep_filter is None || q.0 == dep_filter.unwrap()),
            forall|j: int, item: ItemId| 0 <= j < procs.len()
                && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                && (dep_filter is None || procs[j].1.identity.deployment == dep_filter.unwrap())
                && (#[trigger] slot_map_view(Self::effective_proc_res(procs, j, proc_ov)).contains_key((gpu, item))) ==> (
                max_entries.dom_spec().contains((procs[j].1.identity.deployment, (procs[j].1.identity.scope, procs[j].1.epoch, item)))
                && slot_map_view(Self::effective_proc_res(procs, j, proc_ov))[(gpu, item)]
                    <= max_entries.map_view()[(procs[j].1.identity.deployment, (procs[j].1.identity.scope, procs[j].1.epoch, item))] as nat),
            forall|j: int, item: ItemId| 0 <= j < lost.len()
                && (dep_filter is None || (#[trigger] lost[j]).0.0 == dep_filter.unwrap())
                && (#[trigger] slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)).contains_key((gpu, item))) ==> (
                max_entries.dom_spec().contains((lost[j].0.0, (lost[j].0.1, lost[j].0.2, item)))
                && slot_map_view(Self::effective_lost_slots(lost, j, lost_ov))[(gpu, item)]
                    <= max_entries.map_view()[(lost[j].0.0, (lost[j].0.1, lost[j].0.2, item))] as nat),
            forall|q: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(q) ==> (
                (exists|j: int| 0 <= j < procs.len()
                    && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == q.0
                    && procs[j].1.identity.scope == q.1.0
                    && procs[j].1.epoch == q.1.1
                    && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, q.1.2))
                        == max_entries.map_view()[q] as nat)
                || (exists|j: int| 0 <= j < lost.len() && (#[trigger] lost[j]).0 == (q.0, q.1.0, q.1.1)
                    && map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), (gpu, q.1.2))
                        == max_entries.map_view()[q] as nat)
            ),
        ensures
            max_entries.dom_spec().contains(p) <==>
                ((dep_filter is None || p.0 == dep_filter.unwrap()) && spec_s.worker_keys(p.0, gpu).contains(p.1)),
    {
        lemma_kv_dom_finite(procs);
        lemma_kv_dom_finite(lost);
        max_entries.lemma_wf_facts();
        let d = p.0;
        let k = p.1;
        lemma_worker_keys_iff(spec_s, d, gpu, k);
        let vs = spec_s.worker_res_values(d, gpu, k.0, k.1, k.2);
        if max_entries.dom_spec().contains(p) {
            let cur = max_entries.map_view()[p] as nat;
            assert(cur > 0);
            if exists|j: int| 0 <= j < procs.len()
                && procs[j].1.lifecycle == ProcLifecycle::Connected
                && procs[j].1.identity.deployment == d
                && procs[j].1.identity.scope == k.0
                && procs[j].1.epoch == k.1
                && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, k.2)) == cur
            {
                let j = choose|j: int| 0 <= j < procs.len()
                    && procs[j].1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == d
                    && procs[j].1.identity.scope == k.0
                    && procs[j].1.epoch == k.1
                    && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, k.2)) == cur;
                Self::lemma_effective_proc_match(procs, proc_ov, j);
                let pid = procs[j].0;
                let filt = spec_s.procs.dom().filter(|pp: ProcId|
                    spec_s.procs[pp].lifecycle == ProcLifecycle::Connected
                    && spec_s.procs[pp].identity.deployment == d
                    && spec_s.procs[pp].identity.scope == k.0
                    && spec_s.procs[pp].epoch == k.1
                    && spec_s.procs[pp].reservations.contains_key((gpu, k.2))
                    && spec_s.procs[pp].reservations[(gpu, k.2)] > 0);
                assert(filt.contains(pid));
                assert(filt.map(|pp: ProcId| spec_s.procs[pp].reservations[(gpu, k.2)]).contains(cur));
                assert(vs.contains(cur));
                lemma_set_max_nat_member(vs, cur);
            } else {
                let j = choose|j: int| 0 <= j < lost.len()
                    && lost[j].0 == (d, k.0, k.1)
                    && map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), (gpu, k.2)) == cur;
                Self::lemma_effective_lost_match(lost, lost_ov, j);
                assert(Self::effective_lost_slots(lost, j, lost_ov).len() > 0) by {
                    if Self::effective_lost_slots(lost, j, lost_ov).len() == 0 {
                        lemma_kv_dom_finite(Self::effective_lost_slots(lost, j, lost_ov));
                        assert(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)) =~= Map::empty());
                    }
                };
                assert(spec_s.lost.contains_key((d, k.0, k.1)));
                assert(vs.contains(cur));
                lemma_set_max_nat_member(vs, cur);
            }
            assert(spec_s.worker_res(d, gpu, k.0, k.1, k.2) >= cur > 0);
        }
        if (dep_filter is None || d == dep_filter.unwrap()) && spec_s.worker_keys(d, gpu).contains(k) {
            assert(!vs.is_empty());
            lemma_set_max_nat_in_set(vs);
            let mv = set_max_nat(vs);
            assert(mv > 0);
            let cur: nat = if max_entries.dom_spec().contains(p) { max_entries.map_view()[p] as nat } else { 0 };
            let r = (d, k.0, k.1);
            let slot = (gpu, k.2);
            if spec_s.lost.contains_key(r) && spec_s.lost[r].contains_key(slot) && spec_s.lost[r][slot] == mv {
                assert(kv_dom(lost).contains(r));
                let j = choose|j: int| 0 <= j < lost.len() && lost[j].0 == r;
                Self::lemma_effective_lost_match(lost, lost_ov, j);
                assert(map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), slot) == mv);
                assert(mv <= cur);
            } else {
                let pid = choose|pp: ProcId|
                    spec_s.procs.dom().contains(pp)
                    && spec_s.procs[pp].lifecycle == ProcLifecycle::Connected
                    && spec_s.procs[pp].identity.deployment == d
                    && spec_s.procs[pp].identity.scope == k.0
                    && spec_s.procs[pp].epoch == k.1
                    && spec_s.procs[pp].reservations.contains_key(slot)
                    && spec_s.procs[pp].reservations[slot] == mv;
                assert(kv_dom(procs).contains(pid));
                let j = choose|j: int| 0 <= j < procs.len() && procs[j].0 == pid;
                Self::lemma_effective_proc_match(procs, proc_ov, j);
                assert(map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), slot) == mv);
                assert(mv <= cur);
            }
            assert(cur > 0);
            assert(max_entries.dom_spec().contains(p));
        }
    }

    proof fn lemma_worker_max_entry_val(
        procs: Seq<(ProcId, ProcState)>,
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        proc_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        max_entries: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>,
        spec_s: DeviceStorageSpec,
        dep_filter: Option<DeploymentId>,
        gpu: LocationId,
        p: (DeploymentId, (ScopeId, EpochId, ItemId)),
    )
        requires
            kv_unique(procs),
            forall|i: int| 0 <= i < procs.len() ==> procs[i].1.wf(),
            kv_unique(lost),
            forall|i: int| 0 <= i < lost.len() ==> slot_map_wf(lost[i].1@) && lost[i].1@.len() > 0,
            Self::proc_ov_wf(procs, proc_ov),
            Self::lost_ov_wf(lost, lost_ov),
            spec_s.procs == Self::spec_procs_with_ov(procs, proc_ov),
            spec_s.lost == Self::spec_lost_with_ov(lost, lost_ov),
            spec_s.proc_inv(),
            spec_s.dep_and_quota_inv(),
            max_entries.wf(),
            max_entries.dom_spec().contains(p),
            forall|q: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(q) ==>
                max_entries.map_view()[q] > 0 && (dep_filter is None || q.0 == dep_filter.unwrap()),
            forall|j: int, item: ItemId| 0 <= j < procs.len()
                && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                && (dep_filter is None || procs[j].1.identity.deployment == dep_filter.unwrap())
                && (#[trigger] slot_map_view(Self::effective_proc_res(procs, j, proc_ov)).contains_key((gpu, item))) ==> (
                max_entries.dom_spec().contains((procs[j].1.identity.deployment, (procs[j].1.identity.scope, procs[j].1.epoch, item)))
                && slot_map_view(Self::effective_proc_res(procs, j, proc_ov))[(gpu, item)]
                    <= max_entries.map_view()[(procs[j].1.identity.deployment, (procs[j].1.identity.scope, procs[j].1.epoch, item))] as nat),
            forall|j: int, item: ItemId| 0 <= j < lost.len()
                && (dep_filter is None || (#[trigger] lost[j]).0.0 == dep_filter.unwrap())
                && (#[trigger] slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)).contains_key((gpu, item))) ==> (
                max_entries.dom_spec().contains((lost[j].0.0, (lost[j].0.1, lost[j].0.2, item)))
                && slot_map_view(Self::effective_lost_slots(lost, j, lost_ov))[(gpu, item)]
                    <= max_entries.map_view()[(lost[j].0.0, (lost[j].0.1, lost[j].0.2, item))] as nat),
            forall|q: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(q) ==> (
                (exists|j: int| 0 <= j < procs.len()
                    && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == q.0
                    && procs[j].1.identity.scope == q.1.0
                    && procs[j].1.epoch == q.1.1
                    && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, q.1.2))
                        == max_entries.map_view()[q] as nat)
                || (exists|j: int| 0 <= j < lost.len() && (#[trigger] lost[j]).0 == (q.0, q.1.0, q.1.1)
                    && map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), (gpu, q.1.2))
                        == max_entries.map_view()[q] as nat)
            ),
        ensures
            max_entries.map_view()[p] as nat == spec_s.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
            spec_s.holders().contains(p.0),
    {
        lemma_kv_dom_finite(procs);
        lemma_kv_dom_finite(lost);
        max_entries.lemma_wf_facts();
        let d = p.0;
        let k = p.1;
        let vs = spec_s.worker_res_values(d, gpu, k.0, k.1, k.2);
        let cur = max_entries.map_view()[p] as nat;
        assert forall|v: nat| vs.contains(v) implies v <= cur by {
            let r = (d, k.0, k.1);
            let slot = (gpu, k.2);
            if spec_s.lost.contains_key(r) && spec_s.lost[r].contains_key(slot) && spec_s.lost[r][slot] == v {
                assert(kv_dom(lost).contains(r));
                let j = choose|j: int| 0 <= j < lost.len() && lost[j].0 == r;
                Self::lemma_effective_lost_match(lost, lost_ov, j);
                assert(map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), slot) == v);
            } else {
                let pid = choose|pp: ProcId|
                    spec_s.procs.dom().contains(pp)
                    && spec_s.procs[pp].lifecycle == ProcLifecycle::Connected
                    && spec_s.procs[pp].identity.deployment == d
                    && spec_s.procs[pp].identity.scope == k.0
                    && spec_s.procs[pp].epoch == k.1
                    && spec_s.procs[pp].reservations.contains_key(slot)
                    && spec_s.procs[pp].reservations[slot] == v;
                assert(kv_dom(procs).contains(pid));
                let j = choose|j: int| 0 <= j < procs.len() && procs[j].0 == pid;
                Self::lemma_effective_proc_match(procs, proc_ov, j);
                assert(map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), slot) == v);
            }
        };
        lemma_set_max_nat_bound(vs, cur);
        if exists|j: int| 0 <= j < procs.len()
            && procs[j].1.lifecycle == ProcLifecycle::Connected
            && procs[j].1.identity.deployment == d
            && procs[j].1.identity.scope == k.0
            && procs[j].1.epoch == k.1
            && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, k.2)) == cur
        {
            let j = choose|j: int| 0 <= j < procs.len()
                && procs[j].1.lifecycle == ProcLifecycle::Connected
                && procs[j].1.identity.deployment == d
                && procs[j].1.identity.scope == k.0
                && procs[j].1.epoch == k.1
                && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, k.2)) == cur;
            Self::lemma_effective_proc_match(procs, proc_ov, j);
            let pid = procs[j].0;
            let filt = spec_s.procs.dom().filter(|pp: ProcId|
                spec_s.procs[pp].lifecycle == ProcLifecycle::Connected
                && spec_s.procs[pp].identity.deployment == d
                && spec_s.procs[pp].identity.scope == k.0
                && spec_s.procs[pp].epoch == k.1
                && spec_s.procs[pp].reservations.contains_key((gpu, k.2))
                && spec_s.procs[pp].reservations[(gpu, k.2)] > 0);
            assert(filt.contains(pid));
            assert(filt.map(|pp: ProcId| spec_s.procs[pp].reservations[(gpu, k.2)]).contains(cur));
            assert(vs.contains(cur));
            lemma_set_max_nat_member(vs, cur);
            assert(spec_s.procs.dom().map(|pp: ProcId| spec_s.procs[pp].identity.deployment).contains(d));
            assert(spec_s.holders().contains(d));
        } else {
            let j = choose|j: int| 0 <= j < lost.len()
                && lost[j].0 == (d, k.0, k.1)
                && map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), (gpu, k.2)) == cur;
            Self::lemma_effective_lost_match(lost, lost_ov, j);
            assert(Self::effective_lost_slots(lost, j, lost_ov).len() > 0) by {
                if Self::effective_lost_slots(lost, j, lost_ov).len() == 0 {
                    lemma_kv_dom_finite(Self::effective_lost_slots(lost, j, lost_ov));
                    assert(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)) =~= Map::empty());
                }
            };
            assert(spec_s.lost.contains_key((d, k.0, k.1)));
            assert(vs.contains(cur));
            lemma_set_max_nat_member(vs, cur);
            assert(spec_s.lost.dom().map(|r: Retainer| r.0).contains(d));
            assert(spec_s.holders().contains(d));
        }
    }

    pub(crate) proof fn lemma_collect_worker_max_entries_sound(
        procs: Seq<(ProcId, ProcState)>,
        lost: Seq<(Retainer, Vec<((LocationId, ItemId), u64)>)>,
        proc_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<(usize, Seq<((LocationId, ItemId), u64)>)>,
        max_entries: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>,
        spec_s: DeviceStorageSpec,
        dep_filter: Option<DeploymentId>,
        gpu: LocationId,
    )
        requires
            kv_unique(procs),
            forall|i: int| 0 <= i < procs.len() ==> procs[i].1.wf(),
            kv_unique(lost),
            forall|i: int| 0 <= i < lost.len() ==> slot_map_wf(lost[i].1@) && lost[i].1@.len() > 0,
            Self::proc_ov_wf(procs, proc_ov),
            Self::lost_ov_wf(lost, lost_ov),
            spec_s.procs == Self::spec_procs_with_ov(procs, proc_ov),
            spec_s.lost == Self::spec_lost_with_ov(lost, lost_ov),
            spec_s.proc_inv(),
            spec_s.dep_and_quota_inv(),
            max_entries.wf(),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                max_entries.map_view()[p] > 0 && (dep_filter is None || p.0 == dep_filter.unwrap()),
            forall|j: int, item: ItemId| 0 <= j < procs.len()
                && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                && (dep_filter is None || procs[j].1.identity.deployment == dep_filter.unwrap())
                && (#[trigger] slot_map_view(Self::effective_proc_res(procs, j, proc_ov)).contains_key((gpu, item))) ==> (
                max_entries.dom_spec().contains((procs[j].1.identity.deployment, (procs[j].1.identity.scope, procs[j].1.epoch, item)))
                && slot_map_view(Self::effective_proc_res(procs, j, proc_ov))[(gpu, item)]
                    <= max_entries.map_view()[(procs[j].1.identity.deployment, (procs[j].1.identity.scope, procs[j].1.epoch, item))] as nat),
            forall|j: int, item: ItemId| 0 <= j < lost.len()
                && (dep_filter is None || (#[trigger] lost[j]).0.0 == dep_filter.unwrap())
                && (#[trigger] slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)).contains_key((gpu, item))) ==> (
                max_entries.dom_spec().contains((lost[j].0.0, (lost[j].0.1, lost[j].0.2, item)))
                && slot_map_view(Self::effective_lost_slots(lost, j, lost_ov))[(gpu, item)]
                    <= max_entries.map_view()[(lost[j].0.0, (lost[j].0.1, lost[j].0.2, item))] as nat),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==> (
                (exists|j: int| 0 <= j < procs.len()
                    && (#[trigger] procs[j]).1.lifecycle == ProcLifecycle::Connected
                    && procs[j].1.identity.deployment == p.0
                    && procs[j].1.identity.scope == p.1.0
                    && procs[j].1.epoch == p.1.1
                    && map_slot_bytes(slot_map_view(Self::effective_proc_res(procs, j, proc_ov)), (gpu, p.1.2))
                        == max_entries.map_view()[p] as nat)
                || (exists|j: int| 0 <= j < lost.len() && (#[trigger] lost[j]).0 == (p.0, p.1.0, p.1.1)
                    && map_slot_bytes(slot_map_view(Self::effective_lost_slots(lost, j, lost_ov)), (gpu, p.1.2))
                        == max_entries.map_view()[p] as nat)
            ),
        ensures
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) <==>
                    ((dep_filter is None || p.0 == dep_filter.unwrap()) && spec_s.worker_keys(p.0, gpu).contains(p.1)),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) ==>
                    max_entries.map_view()[p] as nat == spec_s.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) ==> spec_s.holders().contains(p.0),
    {
        assert forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
            #[trigger] max_entries.dom_spec().contains(p) <==>
                ((dep_filter is None || p.0 == dep_filter.unwrap()) && spec_s.worker_keys(p.0, gpu).contains(p.1))
        by {
            Self::lemma_worker_max_entry_mem(
                procs, lost, proc_ov, lost_ov, max_entries, spec_s, dep_filter, gpu, p,
            );
        };
        assert forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
            #[trigger] max_entries.dom_spec().contains(p)
        implies max_entries.map_view()[p] as nat == spec_s.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2)
            && spec_s.holders().contains(p.0)
        by {
            Self::lemma_worker_max_entry_val(
                procs, lost, proc_ov, lost_ov, max_entries, spec_s, dep_filter, gpu, p,
            );
        };
    }

    /// Collects the maximum reservation bytes per `(deployment, (scope, epoch, item))` on `gpu`
    /// in a single pass, optionally restricted to one deployment `dep_filter`.
    pub(crate) fn collect_worker_max_entries(
        &self,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        _spec_s: Ghost<DeviceStorageSpec>,
        dep_filter: Option<DeploymentId>,
        gpu: LocationId,
    ) -> (res: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>)
        requires
            self.wf_struct(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            _spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            _spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
            _spec_s@.proc_inv(),
            _spec_s@.dep_and_quota_inv(),
        ensures
            res.wf(),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] res.dom_spec().contains(p) <==>
                    ((dep_filter is None || p.0 == dep_filter.unwrap()) && _spec_s@.worker_keys(p.0, gpu).contains(p.1)),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] res.dom_spec().contains(p) ==>
                    res.map_view()[p] as nat == _spec_s@.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] res.dom_spec().contains(p) ==> _spec_s@.holders().contains(p.0),
    {
        let ghost pov = Self::ov_view(proc_ov);
        let ghost lov = Self::ov_view(lost_ov);
        let mut max_entries: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64> = DenseMap::new();
        let mut p_i: usize = 0;
        while p_i < self.procs.len()
            invariant
                0 <= p_i <= self.procs@.len(),
                self.wf_struct(),
                pov == Self::ov_view(proc_ov),
                Self::proc_ov_wf(self.procs@, pov),
                max_entries.wf(),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                    max_entries.map_view()[p] > 0 && (dep_filter is None || p.0 == dep_filter.unwrap()),
                forall|j: int, item: ItemId| 0 <= j < p_i
                    && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                    && (dep_filter is None || self.procs@[j].1.identity.deployment == dep_filter.unwrap())
                    && (#[trigger] slot_map_view(Self::effective_proc_res(self.procs@, j, pov)).contains_key((gpu, item))) ==> (
                    max_entries.dom_spec().contains((self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item)))
                    && slot_map_view(Self::effective_proc_res(self.procs@, j, pov))[(gpu, item)]
                        <= max_entries.map_view()[(self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item))] as nat),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                    exists|j: int| 0 <= j < p_i
                        && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                        && self.procs@[j].1.identity.deployment == p.0
                        && self.procs@[j].1.identity.scope == p.1.0
                        && self.procs@[j].1.epoch == p.1.1
                        && map_slot_bytes(slot_map_view(Self::effective_proc_res(self.procs@, j, pov)), (gpu, p.1.2))
                            == max_entries.map_view()[p] as nat,
            decreases self.procs@.len() - p_i,
        {
            let st = &self.procs[p_i].1;
            let dep_match = match dep_filter {
                Some(fd) => st.identity.deployment == fd,
                None => true,
            };
            if matches!(st.lifecycle, ProcLifecycle::Connected) && dep_match {
                let res_vec = match proc_ov {
                    Some(ov) if ov.0 == p_i => &ov.1,
                    _ => &st.reservations,
                };
                let mut r_i: usize = 0;
                while r_i < res_vec.len()
                    invariant
                        0 <= p_i < self.procs@.len(),
                        0 <= r_i <= res_vec@.len(),
                        st == &self.procs@[p_i as int].1,
                        dep_filter is None || st.identity.deployment == dep_filter.unwrap(),
                        pov == Self::ov_view(proc_ov),
                        res_vec@ == Self::effective_proc_res(self.procs@, p_i as int, pov),
                        self.wf_struct(),
                        Self::proc_ov_wf(self.procs@, pov),
                        max_entries.wf(),
                        forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                            max_entries.map_view()[p] > 0 && (dep_filter is None || p.0 == dep_filter.unwrap()),
                        forall|j: int, item: ItemId| 0 <= j < p_i
                            && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                            && (dep_filter is None || self.procs@[j].1.identity.deployment == dep_filter.unwrap())
                            && (#[trigger] slot_map_view(Self::effective_proc_res(self.procs@, j, pov)).contains_key((gpu, item))) ==> (
                            max_entries.dom_spec().contains((self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item)))
                            && slot_map_view(Self::effective_proc_res(self.procs@, j, pov))[(gpu, item)]
                                <= max_entries.map_view()[(self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item))] as nat),
                        forall|m: int| 0 <= m < r_i && (#[trigger] res_vec@[m]).0.0 == gpu ==> (
                            max_entries.dom_spec().contains((st.identity.deployment, (st.identity.scope, st.epoch, res_vec@[m].0.1)))
                            && res_vec@[m].1 as nat
                                <= max_entries.map_view()[(st.identity.deployment, (st.identity.scope, st.epoch, res_vec@[m].0.1))] as nat),
                        forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==> (
                            (exists|j: int| 0 <= j < p_i
                                && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                                && self.procs@[j].1.identity.deployment == p.0
                                && self.procs@[j].1.identity.scope == p.1.0
                                && self.procs@[j].1.epoch == p.1.1
                                && map_slot_bytes(slot_map_view(Self::effective_proc_res(self.procs@, j, pov)), (gpu, p.1.2))
                                    == max_entries.map_view()[p] as nat)
                            || (exists|m: int| 0 <= m < r_i
                                && st.identity.deployment == p.0
                                && st.identity.scope == p.1.0 && st.epoch == p.1.1
                                && (#[trigger] res_vec@[m]).0 == (gpu, p.1.2)
                                && res_vec@[m].1 as nat == max_entries.map_view()[p] as nat)
                        ),
                    decreases res_vec@.len() - r_i,
                {
                    let ((loc, item), bytes) = res_vec[r_i];
                    if loc == gpu && bytes > 0 {
                        let key = (st.identity.deployment, (st.identity.scope, st.epoch, item));
                        Self::dense_update_max(&mut max_entries, key, bytes);
                    }
                    r_i += 1;
                }
                proof {
                    lemma_kv_dom_finite(res_vec@);
                }
            }
            p_i += 1;
        }

        let mut l_i: usize = 0;
        while l_i < self.lost.len()
            invariant
                0 <= l_i <= self.lost@.len(),
                self.wf_struct(),
                pov == Self::ov_view(proc_ov),
                lov == Self::ov_view(lost_ov),
                Self::proc_ov_wf(self.procs@, pov),
                Self::lost_ov_wf(self.lost@, lov),
                max_entries.wf(),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                    max_entries.map_view()[p] > 0 && (dep_filter is None || p.0 == dep_filter.unwrap()),
                forall|j: int, item: ItemId| 0 <= j < self.procs@.len()
                    && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                    && (dep_filter is None || self.procs@[j].1.identity.deployment == dep_filter.unwrap())
                    && (#[trigger] slot_map_view(Self::effective_proc_res(self.procs@, j, pov)).contains_key((gpu, item))) ==> (
                    max_entries.dom_spec().contains((self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item)))
                    && slot_map_view(Self::effective_proc_res(self.procs@, j, pov))[(gpu, item)]
                        <= max_entries.map_view()[(self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item))] as nat),
                forall|j: int, item: ItemId| 0 <= j < l_i
                    && (dep_filter is None || (#[trigger] self.lost@[j]).0.0 == dep_filter.unwrap())
                    && (#[trigger] slot_map_view(Self::effective_lost_slots(self.lost@, j, lov)).contains_key((gpu, item))) ==> (
                    max_entries.dom_spec().contains((self.lost@[j].0.0, (self.lost@[j].0.1, self.lost@[j].0.2, item)))
                    && slot_map_view(Self::effective_lost_slots(self.lost@, j, lov))[(gpu, item)]
                        <= max_entries.map_view()[(self.lost@[j].0.0, (self.lost@[j].0.1, self.lost@[j].0.2, item))] as nat),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==> (
                    (exists|j: int| 0 <= j < self.procs@.len()
                        && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                        && self.procs@[j].1.identity.deployment == p.0
                        && self.procs@[j].1.identity.scope == p.1.0
                        && self.procs@[j].1.epoch == p.1.1
                        && map_slot_bytes(slot_map_view(Self::effective_proc_res(self.procs@, j, pov)), (gpu, p.1.2))
                            == max_entries.map_view()[p] as nat)
                    || (exists|j: int| 0 <= j < l_i && (#[trigger] self.lost@[j]).0 == (p.0, p.1.0, p.1.1)
                        && map_slot_bytes(slot_map_view(Self::effective_lost_slots(self.lost@, j, lov)), (gpu, p.1.2))
                            == max_entries.map_view()[p] as nat)
                ),
            decreases self.lost@.len() - l_i,
        {
            let ret = self.lost[l_i].0;
            let dep_match = match dep_filter {
                Some(fd) => ret.0 == fd,
                None => true,
            };
            if dep_match {
                let items = match lost_ov {
                    Some(ov) if ov.0 == l_i => &ov.1,
                    _ => &self.lost[l_i].1,
                };
                let mut m_i: usize = 0;
                while m_i < items.len()
                    invariant
                        0 <= l_i < self.lost@.len(),
                        0 <= m_i <= items@.len(),
                        ret == self.lost@[l_i as int].0,
                        dep_filter is None || ret.0 == dep_filter.unwrap(),
                        pov == Self::ov_view(proc_ov),
                        lov == Self::ov_view(lost_ov),
                        items@ == Self::effective_lost_slots(self.lost@, l_i as int, lov),
                        self.wf_struct(),
                        Self::proc_ov_wf(self.procs@, pov),
                        Self::lost_ov_wf(self.lost@, lov),
                        max_entries.wf(),
                        forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                            max_entries.map_view()[p] > 0 && (dep_filter is None || p.0 == dep_filter.unwrap()),
                        forall|j: int, item: ItemId| 0 <= j < self.procs@.len()
                            && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                            && (dep_filter is None || self.procs@[j].1.identity.deployment == dep_filter.unwrap())
                            && (#[trigger] slot_map_view(Self::effective_proc_res(self.procs@, j, pov)).contains_key((gpu, item))) ==> (
                            max_entries.dom_spec().contains((self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item)))
                            && slot_map_view(Self::effective_proc_res(self.procs@, j, pov))[(gpu, item)]
                                <= max_entries.map_view()[(self.procs@[j].1.identity.deployment, (self.procs@[j].1.identity.scope, self.procs@[j].1.epoch, item))] as nat),
                        forall|j: int, item: ItemId| 0 <= j < l_i
                            && (dep_filter is None || (#[trigger] self.lost@[j]).0.0 == dep_filter.unwrap())
                            && (#[trigger] slot_map_view(Self::effective_lost_slots(self.lost@, j, lov)).contains_key((gpu, item))) ==> (
                            max_entries.dom_spec().contains((self.lost@[j].0.0, (self.lost@[j].0.1, self.lost@[j].0.2, item)))
                            && slot_map_view(Self::effective_lost_slots(self.lost@, j, lov))[(gpu, item)]
                                <= max_entries.map_view()[(self.lost@[j].0.0, (self.lost@[j].0.1, self.lost@[j].0.2, item))] as nat),
                        forall|m: int| 0 <= m < m_i && (#[trigger] items@[m]).0.0 == gpu ==> (
                            max_entries.dom_spec().contains((ret.0, (ret.1, ret.2, items@[m].0.1)))
                            && items@[m].1 as nat
                                <= max_entries.map_view()[(ret.0, (ret.1, ret.2, items@[m].0.1))] as nat),
                        forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==> (
                            (exists|j: int| 0 <= j < self.procs@.len()
                                && (#[trigger] self.procs@[j]).1.lifecycle == ProcLifecycle::Connected
                                && self.procs@[j].1.identity.deployment == p.0
                                && self.procs@[j].1.identity.scope == p.1.0
                                && self.procs@[j].1.epoch == p.1.1
                                && map_slot_bytes(slot_map_view(Self::effective_proc_res(self.procs@, j, pov)), (gpu, p.1.2))
                                    == max_entries.map_view()[p] as nat)
                            || (exists|j: int| 0 <= j < l_i && (#[trigger] self.lost@[j]).0 == (p.0, p.1.0, p.1.1)
                                && map_slot_bytes(slot_map_view(Self::effective_lost_slots(self.lost@, j, lov)), (gpu, p.1.2))
                                    == max_entries.map_view()[p] as nat)
                            || (exists|m: int| 0 <= m < m_i
                                && ret.0 == p.0 && ret.1 == p.1.0 && ret.2 == p.1.1
                                && (#[trigger] items@[m]).0 == (gpu, p.1.2)
                                && items@[m].1 as nat == max_entries.map_view()[p] as nat)
                        ),
                    decreases items@.len() - m_i,
                {
                    let ((loc, item), bytes) = items[m_i];
                    if loc == gpu && bytes > 0 {
                        let key = (ret.0, (ret.1, ret.2, item));
                        Self::dense_update_max(&mut max_entries, key, bytes);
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
                self.procs@, self.lost@, pov, lov, max_entries, _spec_s@, dep_filter, gpu,
            );
        }
        max_entries
    }

    proof fn lemma_set_sum_fst_const<A, B>(
        pairs: Set<(A, B)>,
        a: A,
        f: spec_fn((A, B)) -> nat,
        g: spec_fn(B) -> nat,
    )
        requires
            forall|p: (A, B)| pairs.contains(p) ==> p.0 == a && f(p) == g(p.1),
        ensures
            set_sum(pairs, f) == set_sum(pairs.map(|p: (A, B)| p.1), g),
        decreases pairs.len(),
    {
        if pairs.is_empty() {
            assert(pairs.map(|p: (A, B)| p.1) =~= Set::<B>::empty());
        } else {
            let p0 = pairs.choose();
            let rest = pairs.remove(p0);
            Self::lemma_set_sum_fst_const(rest, a, f, g);
            let m_rest = rest.map(|p: (A, B)| p.1);
            let m_all = pairs.map(|p: (A, B)| p.1);
            assert(!m_rest.contains(p0.1)) by {
                if m_rest.contains(p0.1) {
                    let q = choose|q: (A, B)| rest.contains(q) && q.1 == p0.1;
                    assert(q == p0);
                }
            };
            assert(m_all =~= m_rest.insert(p0.1)) by {
                assert forall|b: B| m_all.contains(b) <==> m_rest.insert(p0.1).contains(b) by {
                    if m_all.contains(b) {
                        let q = choose|q: (A, B)| pairs.contains(q) && q.1 == b;
                        if q != p0 {
                            assert(rest.contains(q));
                        }
                    }
                    if m_rest.insert(p0.1).contains(b) {
                        if b == p0.1 {
                            assert(pairs.contains(p0));
                        } else {
                            let q = choose|q: (A, B)| rest.contains(q) && q.1 == b;
                            assert(pairs.contains(q));
                        }
                    }
                };
            };
            lemma_set_sum_insert(m_rest, p0.1, g);
        }
    }

    proof fn lemma_dep_pairs_sum(
        max_entries: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>,
        spec_s: DeviceStorageSpec,
        deployment: DeploymentId,
        gpu: LocationId,
        scope: WorkerScope,
        keep: spec_fn((DeploymentId, (ScopeId, EpochId, ItemId))) -> bool,
        f: spec_fn((DeploymentId, (ScopeId, EpochId, ItemId))) -> nat,
    )
        requires
            max_entries.wf(),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) <==>
                    (p.0 == deployment && spec_s.worker_keys(p.0, gpu).contains(p.1)),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] keep(p) == scope.includes(p.1.2),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] f(p) == spec_s.worker_res(deployment, gpu, p.1.0, p.1.1, p.1.2),
        ensures
            set_sum(max_entries.dom_spec().filter(keep), f) == scope.spec_sum_of(spec_s, deployment, gpu),
    {
        let target_pairs = max_entries.dom_spec().filter(keep);
        let g = |k: (ScopeId, EpochId, ItemId)| spec_s.worker_res(deployment, gpu, k.0, k.1, k.2);
        Self::lemma_set_sum_fst_const(target_pairs, deployment, f, g);
        let mapped = target_pairs.map(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.1);
        let target_keys = scope.spec_keys_of(spec_s, deployment, gpu);
        assert(mapped =~= target_keys) by {
            assert forall|k: (ScopeId, EpochId, ItemId)|
                mapped.contains(k) <==> target_keys.contains(k)
            by {
                if mapped.contains(k) {
                    let p = choose|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                        target_pairs.contains(p) && p.1 == k;
                    assert(p == (deployment, k));
                }
                if target_keys.contains(k) {
                    assert(max_entries.dom_spec().contains((deployment, k)));
                    assert(target_pairs.contains((deployment, k)));
                }
            };
        };
        lemma_set_sum_eq(
            mapped,
            target_keys,
            g,
            |k: (ScopeId, EpochId, ItemId)| spec_s.worker_res(deployment, gpu, k.0, k.1, k.2),
        );
    }

    /// Computes the exact sum of worker + lost reservations for `(deployment, gpu)` selected by
    /// `scope`, or `None` if the sum would overflow `u64::MAX`.
    pub(crate) fn worker_scoped_bytes_checked(
        &self,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
        scope: WorkerScope,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(b) => b as nat == scope.spec_sum_of(spec_s@, deployment, gpu),
                None => scope.spec_sum_of(spec_s@, deployment, gpu) > u64::MAX as nat,
            },
    {
        let max_entries = self.collect_worker_max_entries(proc_ov, lost_ov, spec_s, Some(deployment), gpu);
        let mut total: u64 = 0;
        let mut idx: usize = 0;
        let ghost f = |p: (DeploymentId, (ScopeId, EpochId, ItemId))| spec_s@.worker_res(deployment, gpu, p.1.0, p.1.1, p.1.2);
        let ghost keep = |p: (DeploymentId, (ScopeId, EpochId, ItemId))| scope.includes(p.1.2);
        let ghost target_pairs = max_entries.dom_spec().filter(keep);
        proof {
            max_entries.lemma_wf_facts();
            Self::lemma_dep_pairs_sum(max_entries, spec_s@, deployment, gpu, scope, keep, f);
            assert(max_entries.keys_spec().take(0).to_set().filter(keep)
                =~= Set::<(DeploymentId, (ScopeId, EpochId, ItemId))>::empty());
            lemma_set_sum_empty(f);
        }
        while idx < max_entries.len()
            invariant
                0 <= idx <= max_entries.keys_spec().len(),
                max_entries.wf(),
                target_pairs == max_entries.dom_spec().filter(keep),
                set_sum(target_pairs, f) == scope.spec_sum_of(spec_s@, deployment, gpu),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                    #[trigger] f(p) == spec_s@.worker_res(deployment, gpu, p.1.0, p.1.1, p.1.2),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] keep(p) == scope.includes(p.1.2),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                    p.0 == deployment && max_entries.map_view()[p] as nat == f(p),
                total as nat == set_sum(max_entries.keys_spec().take(idx as int).to_set().filter(keep), f),
            decreases max_entries.keys_spec().len() - idx,
        {
            let p = *max_entries.key_at(idx);
            let b = *max_entries.val_at(idx);
            let ghost prev_dom = max_entries.keys_spec().take(idx as int).to_set();
            let ghost next_dom = max_entries.keys_spec().take(idx as int + 1).to_set();
            proof {
                max_entries.lemma_wf_facts();
                max_entries.lemma_map_view_at(idx as int);
                assert(!prev_dom.contains(p)) by {
                    if prev_dom.contains(p) {
                        let m = choose|m: int| 0 <= m < idx && max_entries.keys_spec()[m] == p;
                        assert(max_entries.keys_spec()[m] == max_entries.keys_spec()[idx as int]);
                    }
                };
                assert(max_entries.keys_spec().take(idx as int + 1)
                    =~= max_entries.keys_spec().take(idx as int).push(p));
                assert(next_dom =~= prev_dom.insert(p));
                assert(b as nat == f(p));
            }
            if scope.includes_exec(p.1.2) {
                proof {
                    assert(keep(p));
                    assert(next_dom.filter(keep) =~= prev_dom.filter(keep).insert(p));
                    lemma_set_sum_insert(prev_dom.filter(keep), p, f);
                }
                match total.checked_add(b) {
                    Some(sum) => {
                        total = sum;
                    }
                    None => {
                        proof {
                            assert(next_dom.filter(keep).subset_of(target_pairs)) by {
                                assert forall|x: (DeploymentId, (ScopeId, EpochId, ItemId))|
                                    next_dom.filter(keep).contains(x) implies target_pairs.contains(x)
                                by {
                                    assert(next_dom.contains(x));
                                    let sub = max_entries.keys_spec().take(idx as int + 1);
                                    let j = choose|j: int| 0 <= j < sub.len() && sub[j] == x;
                                    assert(max_entries.keys_spec()[j] == x);
                                    assert(max_entries.dom_spec().contains(x));
                                };
                            };
                            lemma_set_sum_subset(next_dom.filter(keep), target_pairs, f);
                            assert(set_sum(next_dom.filter(keep), f) == total as nat + b as nat);
                        }
                        return None;
                    }
                }
            } else {
                proof {
                    assert(!keep(p));
                    assert(next_dom.filter(keep) =~= prev_dom.filter(keep));
                }
            }
            idx += 1;
        }
        proof {
            max_entries.lemma_wf_facts();
            assert(max_entries.keys_spec().take(max_entries.keys_spec().len() as int) =~= max_entries.keys_spec());
            assert(max_entries.keys_spec().to_set() =~= max_entries.dom_spec());
            assert(max_entries.keys_spec().to_set().filter(keep) =~= target_pairs);
        }
        Some(total)
    }

    /// Computes worker + lost reservations for `(deployment, gpu)` (all items when `all` is true,
    /// inside-quota items otherwise), or `None` if the sum would overflow `u64::MAX`.
    pub(crate) fn worker_bytes_checked(
        &self,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
        all: bool,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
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
        self.worker_scoped_bytes_checked(
            proc_ov,
            lost_ov,
            spec_s,
            deployment,
            gpu,
            if all { WorkerScope::All } else { WorkerScope::Inside },
        )
    }

    /// Computes worker + lost outside-quota reservations (`StorageTag::Sanitizer`) for
    /// `(deployment, gpu)`, or `None` if the sum would overflow `u64::MAX`.
    pub(crate) fn worker_outside_bytes_checked(
        &self,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        deployment: DeploymentId,
        gpu: LocationId,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(b) => b as nat == spec_s@.worker_outside_bytes(deployment, gpu),
                None => spec_s@.worker_outside_bytes(deployment, gpu) > u64::MAX as nat,
            },
    {
        self.worker_scoped_bytes_checked(proc_ov, lost_ov, spec_s, deployment, gpu, WorkerScope::Outside)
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
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        ts_res: &Vec<((LocationId, ItemId), u64)>,
        spec_s: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            slot_map_wf(ts_res@),
            spec_s@.tensors == self.spec_view().tensors,
            spec_s@.storages == self.spec_view().storages,
            spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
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
        let wb = match self.worker_bytes_checked(proc_ov, lost_ov, spec_s, deployment, gpu, false) {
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

    /// Sums owned storage bytes across all deployments on `gpu` in a single pass over `self.bytes`.
    pub(crate) fn device_storage_bytes_checked(
        &self,
        gpu: LocationId,
        _spec_s: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            _spec_s@.storages == self.spec_view().storages,
        ensures
            match res {
                Some(b) => b as nat == set_sum(_spec_s@.holders(), |d: DeploymentId| _spec_s@.storage_bytes(d, gpu)),
                None => set_sum(_spec_s@.holders(), |d: DeploymentId| _spec_s@.storage_bytes(d, gpu)) > u64::MAX as nat,
            },
    {
        let ghost f = |d: DeploymentId| _spec_s@.storage_bytes(d, gpu);
        let ghost mut seen: Set<DeploymentId> = Set::empty();
        proof {
            self.bytes.lemma_wf_facts();
            lemma_set_sum_empty(f);
        }
        let mut total: u64 = 0;
        let mut bi: usize = 0;
        while bi < self.bytes.len()
            invariant
                self.wf_struct(),
                _spec_s@.storages == self.spec_view().storages,
                0 <= bi <= self.bytes.keys_spec().len(),
                forall|d: DeploymentId| #[trigger] f(d) == _spec_s@.storage_bytes(d, gpu),
                forall|d: DeploymentId| seen.contains(d) <==>
                    exists|j: int| 0 <= j < bi && (#[trigger] self.bytes.keys_spec()[j]) == (d, gpu),
                seen.subset_of(_spec_s@.holders()),
                total as nat == set_sum(seen, f),
            decreases self.bytes.keys_spec().len() - bi,
        {
            let key = *self.bytes.key_at(bi);
            if key.1 == gpu {
                let b = *self.bytes.val_at(bi);
                let ghost d = key.0;
                proof {
                    self.bytes.lemma_wf_facts();
                    self.bytes.lemma_map_view_at(bi as int);
                    assert(!seen.contains(d)) by {
                        if seen.contains(d) {
                            let j = choose|j: int| 0 <= j < bi && self.bytes.keys_spec()[j] == (d, gpu);
                            assert(self.bytes.keys_spec()[j] == self.bytes.keys_spec()[bi as int]);
                        }
                    };
                    assert(self.bytes.dom_spec().contains((d, gpu)));
                    assert(self.bytes.map_view()[(d, gpu)] == b);
                    assert(b > 0);
                    assert(count_of(self.bytes.map_view(), (d, gpu)) == b as nat);
                    assert(owned_bytes(storages_view(self.storages), d, gpu) == b as nat);
                    assert(_spec_s@.storages_of(d, gpu) =~= owned(storages_view(self.storages), d, gpu));
                    lemma_set_sum_eq(
                        _spec_s@.storages_of(d, gpu),
                        owned(storages_view(self.storages), d, gpu),
                        |s: StorageId| _spec_s@.storages[s].size,
                        |s: StorageId| storages_view(self.storages)[s].size,
                    );
                    assert(_spec_s@.storage_bytes(d, gpu) == b as nat);
                    assert(f(d) == b as nat);
                    assert(!_spec_s@.storages_of(d, gpu).is_empty()) by {
                        if _spec_s@.storages_of(d, gpu).is_empty() {
                            assert(_spec_s@.storages_of(d, gpu) =~= Set::<StorageId>::empty());
                            lemma_set_sum_empty(|s: StorageId| _spec_s@.storages[s].size);
                            assert(f(d) == 0);
                        }
                    };
                    let s0 = _spec_s@.storages_of(d, gpu).choose();
                    assert(_spec_s@.storages.dom().contains(s0) && _spec_s@.storages[s0].owner == d);
                    assert(_spec_s@.storages.dom().map(|s: StorageId| _spec_s@.storages[s].owner).contains(d));
                    assert(_spec_s@.holders().contains(d));
                    lemma_set_sum_insert(seen, d, f);
                }
                match total.checked_add(b) {
                    Some(sum) => {
                        total = sum;
                        proof { seen = seen.insert(d); }
                    }
                    None => {
                        proof {
                            assert(seen.insert(d).subset_of(_spec_s@.holders()));
                            lemma_set_sum_subset(seen.insert(d), _spec_s@.holders(), f);
                            lemma_set_sum_eq(
                                _spec_s@.holders(),
                                _spec_s@.holders(),
                                f,
                                |dd: DeploymentId| _spec_s@.storage_bytes(dd, gpu),
                            );
                        }
                        return None;
                    }
                }
            }
            bi += 1;
        }
        proof {
            self.bytes.lemma_wf_facts();
            assert forall|d: DeploymentId| _spec_s@.holders().contains(d) && !seen.contains(d)
            implies f(d) == 0 by {
                assert(!self.bytes.dom_spec().contains((d, gpu))) by {
                    if self.bytes.dom_spec().contains((d, gpu)) {
                        assert(self.bytes.keys_spec().contains((d, gpu)));
                        let j = choose|j: int| 0 <= j < self.bytes.keys_spec().len()
                            && self.bytes.keys_spec()[j] == (d, gpu);
                        assert(seen.contains(d));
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
            };
            lemma_set_sum_zero_extend(seen, _spec_s@.holders(), f);
            lemma_set_sum_eq(
                _spec_s@.holders(),
                _spec_s@.holders(),
                f,
                |d: DeploymentId| _spec_s@.storage_bytes(d, gpu),
            );
        }
        Some(total)
    }

    pub(crate) proof fn lemma_device_worker_map_sum(
        max_entries: DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>,
        spec_s: DeviceStorageSpec,
        gpu: LocationId,
    )
        requires
            max_entries.wf(),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) <==> spec_s.worker_keys(p.0, gpu).contains(p.1),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) ==>
                    max_entries.map_view()[p] as nat == spec_s.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] max_entries.dom_spec().contains(p) ==> spec_s.holders().contains(p.0),
        ensures
            set_sum(
                max_entries.dom_spec(),
                |p: (DeploymentId, (ScopeId, EpochId, ItemId))| spec_s.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
            ) == set_sum(spec_s.holders(), |d: DeploymentId| spec_s.worker_all_bytes(d, gpu)),
    {
        let f2 = |d: DeploymentId, k: (ScopeId, EpochId, ItemId)| spec_s.worker_res(d, gpu, k.0, k.1, k.2);
        lemma_set_sum_group_by_fst(max_entries.dom_spec(), spec_s.holders(), f2);
        assert forall|d: DeploymentId| spec_s.holders().contains(d) implies
            set_sum(
                max_entries.dom_spec().filter(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.0 == d)
                    .map(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.1),
                |k: (ScopeId, EpochId, ItemId)| f2(d, k),
            ) == spec_s.worker_all_bytes(d, gpu)
        by {
            let grp = max_entries.dom_spec()
                .filter(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.0 == d)
                .map(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.1);
            assert(grp =~= spec_s.worker_keys(d, gpu)) by {
                assert forall|k: (ScopeId, EpochId, ItemId)|
                    grp.contains(k) <==> spec_s.worker_keys(d, gpu).contains(k)
                by {
                    if grp.contains(k) {
                        let p = choose|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                            max_entries.dom_spec().contains(p) && p.0 == d && p.1 == k;
                        assert(p == (d, k));
                    }
                    if spec_s.worker_keys(d, gpu).contains(k) {
                        assert(max_entries.dom_spec().contains((d, k)));
                        assert(max_entries.dom_spec().filter(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.0 == d).contains((d, k)));
                    }
                };
            };
            lemma_set_sum_eq(
                grp,
                spec_s.worker_keys(d, gpu),
                |k: (ScopeId, EpochId, ItemId)| f2(d, k),
                |k: (ScopeId, EpochId, ItemId)| spec_s.worker_res(d, gpu, k.0, k.1, k.2),
            );
        };
        lemma_set_sum_eq(
            spec_s.holders(),
            spec_s.holders(),
            |d: DeploymentId| set_sum(
                max_entries.dom_spec().filter(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.0 == d)
                    .map(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.1),
                |k: (ScopeId, EpochId, ItemId)| f2(d, k),
            ),
            |d: DeploymentId| spec_s.worker_all_bytes(d, gpu),
        );
        lemma_set_sum_eq(
            max_entries.dom_spec(),
            max_entries.dom_spec(),
            |p: (DeploymentId, (ScopeId, EpochId, ItemId))| f2(p.0, p.1),
            |p: (DeploymentId, (ScopeId, EpochId, ItemId))| spec_s.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
        );
    }

    pub(crate) proof fn lemma_device_usage_split(spec_s: DeviceStorageSpec, gpu: LocationId)
        ensures
            set_sum(spec_s.holders(), |d: DeploymentId| spec_s.storage_bytes(d, gpu))
                + set_sum(spec_s.holders(), |d: DeploymentId| spec_s.worker_all_bytes(d, gpu))
                + spec_s.ts_bytes(gpu)
                == spec_s.device_usage(gpu),
    {
        let fs = |d: DeploymentId| spec_s.storage_bytes(d, gpu);
        let fw = |d: DeploymentId| spec_s.worker_all_bytes(d, gpu);
        lemma_set_sum_add(spec_s.holders(), fs, fw);
        lemma_set_sum_eq(
            spec_s.holders(),
            spec_s.holders(),
            |d: DeploymentId| fs(d) + fw(d),
            |d: DeploymentId| spec_s.device_part(d, gpu),
        );
        lemma_set_sum_eq(
            spec_s.holders(),
            spec_s.holders(),
            fs,
            |d: DeploymentId| spec_s.storage_bytes(d, gpu),
        );
        lemma_set_sum_eq(
            spec_s.holders(),
            spec_s.holders(),
            fw,
            |d: DeploymentId| spec_s.worker_all_bytes(d, gpu),
        );
    }

    /// Sums all worker + lost reservations (inside and outside quota) across all deployments on
    /// `gpu` in a single pass.
    pub(crate) fn device_worker_bytes_checked(
        &self,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        spec_s: Ghost<DeviceStorageSpec>,
        gpu: LocationId,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(b) => b as nat == set_sum(spec_s@.holders(), |d: DeploymentId| spec_s@.worker_all_bytes(d, gpu)),
                None => set_sum(spec_s@.holders(), |d: DeploymentId| spec_s@.worker_all_bytes(d, gpu)) > u64::MAX as nat,
            },
    {
        let max_entries = self.collect_worker_max_entries(proc_ov, lost_ov, spec_s, None, gpu);
        let ghost f = |p: (DeploymentId, (ScopeId, EpochId, ItemId))| spec_s@.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2);
        proof {
            max_entries.lemma_wf_facts();
            Self::lemma_device_worker_map_sum(max_entries, spec_s@, gpu);
            assert(max_entries.keys_spec().take(0).to_set() =~= Set::<(DeploymentId, (ScopeId, EpochId, ItemId))>::empty());
            lemma_set_sum_empty(f);
        }
        let mut total: u64 = 0;
        let mut idx: usize = 0;
        while idx < max_entries.len()
            invariant
                0 <= idx <= max_entries.keys_spec().len(),
                max_entries.wf(),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] f(p) == spec_s@.worker_res(p.0, gpu, p.1.0, p.1.1, p.1.2),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))| #[trigger] max_entries.dom_spec().contains(p) ==>
                    max_entries.map_view()[p] as nat == f(p),
                set_sum(max_entries.dom_spec(), f)
                    == set_sum(spec_s@.holders(), |d: DeploymentId| spec_s@.worker_all_bytes(d, gpu)),
                total as nat == set_sum(max_entries.keys_spec().take(idx as int).to_set(), f),
            decreases max_entries.keys_spec().len() - idx,
        {
            let ghost k = max_entries.keys_spec()[idx as int];
            let b = *max_entries.val_at(idx);
            let ghost prev_dom = max_entries.keys_spec().take(idx as int).to_set();
            let ghost next_dom = max_entries.keys_spec().take(idx as int + 1).to_set();
            proof {
                max_entries.lemma_wf_facts();
                max_entries.lemma_map_view_at(idx as int);
                assert(!prev_dom.contains(k)) by {
                    if prev_dom.contains(k) {
                        let m = choose|m: int| 0 <= m < idx && max_entries.keys_spec()[m] == k;
                        assert(max_entries.keys_spec()[m] == max_entries.keys_spec()[idx as int]);
                    }
                };
                assert(max_entries.keys_spec().take(idx as int + 1)
                    =~= max_entries.keys_spec().take(idx as int).push(k));
                assert(next_dom =~= prev_dom.insert(k));
                assert(b as nat == f(k));
                lemma_set_sum_insert(prev_dom, k, f);
            }
            match total.checked_add(b) {
                Some(sum) => {
                    total = sum;
                }
                None => {
                    proof {
                        assert(next_dom.subset_of(max_entries.dom_spec())) by {
                            assert forall|x: (DeploymentId, (ScopeId, EpochId, ItemId))|
                                next_dom.contains(x) implies max_entries.dom_spec().contains(x)
                            by {
                                let sub = max_entries.keys_spec().take(idx as int + 1);
                                let j = choose|j: int| 0 <= j < sub.len() && sub[j] == x;
                                assert(max_entries.keys_spec()[j] == x);
                            };
                        };
                        lemma_set_sum_subset(next_dom, max_entries.dom_spec(), f);
                    }
                    return None;
                }
            }
            idx += 1;
        }
        proof {
            max_entries.lemma_wf_facts();
            assert(max_entries.keys_spec().take(max_entries.keys_spec().len() as int) =~= max_entries.keys_spec());
            assert(max_entries.keys_spec().to_set() =~= max_entries.dom_spec());
        }
        Some(total)
    }

    /// Everything the ledger counts on `gpu` under optional candidate overrides and `ts_res`:
    /// every deployment's storages and reservations (inside its quota and outside it) and the
    /// Transfer Server's reservations; `None` past `u64::MAX`.
    pub(crate) fn device_usage_checked_with(
        &self,
        gpu: LocationId,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        ts_res: &Vec<((LocationId, ItemId), u64)>,
        spec_s: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<u64>)
        requires
            self.wf_struct(),
            self.spec_view().tensor_inv(),
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            slot_map_wf(ts_res@),
            spec_s@.tensors == self.spec_view().tensors,
            spec_s@.storages == self.spec_view().storages,
            spec_s@.procs == Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
            spec_s@.lost == Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
            spec_s@.ts.res == slot_map_view(ts_res@),
            spec_s@.proc_inv(),
            spec_s@.dep_and_quota_inv(),
        ensures
            match res {
                Some(u) => u as nat == spec_s@.device_usage(gpu),
                None => spec_s@.device_usage(gpu) > u64::MAX as nat,
            },
    {
        proof {
            Self::lemma_device_usage_split(spec_s@, gpu);
        }
        let sb = match self.device_storage_bytes_checked(gpu, spec_s) {
            Some(v) => v,
            None => return None,
        };
        let wb = match self.device_worker_bytes_checked(proc_ov, lost_ov, spec_s, gpu) {
            Some(v) => v,
            None => return None,
        };
        let tb = match Self::ts_bytes_checked(ts_res, spec_s, gpu) {
            Some(v) => v,
            None => return None,
        };
        let s1 = match sb.checked_add(wb) {
            Some(v) => v,
            None => return None,
        };
        s1.checked_add(tb)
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
            None,
            None,
            &self.ts_reservations,
            Ghost(self.spec_view()),
        ) {
            Some(u) => u,
            None => return false,
        };
        usage - old <= room && new <= room - (usage - old)
    }

    /// Computes total quota usage for `(deployment, gpu)` under current state, or `None` if the
    /// sum would overflow `u64::MAX`.
    pub(crate) fn usage_checked(&self, deployment: DeploymentId, gpu: LocationId) -> (res: Option<u64>)
        requires
            self.wf_struct() && self.spec_view().spec_inv(),
        ensures
            match res {
                Some(u) => u as nat == self.spec_view().usage(deployment, gpu),
                None => self.spec_view().usage(deployment, gpu) > u64::MAX as nat,
            },
    {
        self.usage_checked_with(
            deployment,
            gpu,
            None,
            None,
            &self.ts_reservations,
            Ghost(self.spec_view()),
        )
    }

    pub(crate) open spec fn spec_limits_with_ov(
        limits: Seq<((DeploymentId, LocationId, EpochId), u64)>,
        deployment: DeploymentId,
        gpu: LocationId,
        override_ep: Option<(EpochId, u64)>,
    ) -> Map<(DeploymentId, LocationId, EpochId), u64> {
        match override_ep {
            Some((ep, nv)) => kv_map(limits).insert((deployment, gpu, ep), nv),
            None => kv_map(limits),
        }
    }

    /// Strictest positive limit for `(deployment, gpu)` in `limits`, optionally overriding
    /// `(deployment, gpu, ep)` with `nv > 0` without cloning `limits`.
    pub(crate) fn limit_with_override(
        limits: &Vec<((DeploymentId, LocationId, EpochId), u64)>,
        deployment: DeploymentId,
        gpu: LocationId,
        override_ep: Option<(EpochId, u64)>,
    ) -> (res: Option<u64>)
        requires
            kv_unique(limits@),
            forall|i: int| 0 <= i < limits@.len() ==> limits@[i].1 > 0,
            match override_ep {
                Some((_, nv)) => nv > 0,
                None => true,
            },
        ensures
            match res {
                Some(m) => {
                    &&& m > 0
                    &&& exists|e: EpochId| #[trigger] Self::spec_limits_with_ov(limits@, deployment, gpu, override_ep).contains_key((deployment, gpu, e))
                        && Self::spec_limits_with_ov(limits@, deployment, gpu, override_ep)[(deployment, gpu, e)] == m
                    &&& forall|e: EpochId| #[trigger] Self::spec_limits_with_ov(limits@, deployment, gpu, override_ep).contains_key((deployment, gpu, e))
                        ==> m <= Self::spec_limits_with_ov(limits@, deployment, gpu, override_ep)[(deployment, gpu, e)]
                }
                None => forall|e: EpochId| !Self::spec_limits_with_ov(limits@, deployment, gpu, override_ep).contains_key((deployment, gpu, e)),
            },
    {
        let mut best: Option<u64> = match override_ep {
            Some((_, nv)) => Some(nv),
            None => None,
        };
        let mut i: usize = 0;
        while i < limits.len()
            invariant
                0 <= i <= limits@.len(),
                kv_unique(limits@),
                forall|j: int| 0 <= j < limits@.len() ==> limits@[j].1 > 0,
                match override_ep {
                    Some((_, nv)) => nv > 0,
                    None => true,
                },
                match best {
                    Some(m) => {
                        &&& m > 0
                        &&& (match override_ep {
                                Some((_, nv)) => m == nv,
                                None => false,
                            } || exists|j: int| 0 <= j < i && limits@[j].0.0 == deployment
                                && limits@[j].0.1 == gpu
                                && !(override_ep is Some && override_ep.unwrap().0 == limits@[j].0.2)
                                && limits@[j].1 == m)
                        &&& match override_ep {
                            Some((_, nv)) => m <= nv,
                            None => true,
                        }
                        &&& forall|j: int| 0 <= j < i && limits@[j].0.0 == deployment
                            && limits@[j].0.1 == gpu
                            && !(override_ep is Some && override_ep.unwrap().0 == limits@[j].0.2)
                            ==> m <= limits@[j].1
                    }
                    None => override_ep is None && forall|j: int| 0 <= j < i ==>
                        !(limits@[j].0.0 == deployment && limits@[j].0.1 == gpu),
                },
            decreases limits@.len() - i,
        {
            let ((d, g, e), lim) = limits[i];
            let overridden = match override_ep {
                Some((ov_ep, _)) => e == ov_ep,
                None => false,
            };
            if d == deployment && g == gpu && !overridden {
                best = match best {
                    None => Some(lim),
                    Some(cur) => Some(if lim < cur { lim } else { cur }),
                };
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(limits@);
            let lm = Self::spec_limits_with_ov(limits@, deployment, gpu, override_ep);
            match best {
                Some(m) => {
                    if match override_ep { Some((_, nv)) => m == nv, None => false } {
                        let (ep, _) = override_ep.unwrap();
                        assert(lm.contains_key((deployment, gpu, ep)));
                        assert(lm[(deployment, gpu, ep)] == m);
                    } else {
                        let j = choose|j: int| 0 <= j < limits@.len() && limits@[j].0.0 == deployment
                            && limits@[j].0.1 == gpu
                            && !(override_ep is Some && override_ep.unwrap().0 == limits@[j].0.2)
                            && limits@[j].1 == m;
                        let e0 = limits@[j].0.2;
                        assert(kv_map(limits@).contains_key((deployment, gpu, e0)));
                        assert(lm.contains_key((deployment, gpu, e0)));
                        assert(lm[(deployment, gpu, e0)] == m);
                    }
                    assert forall|e: EpochId| #[trigger] lm.contains_key((deployment, gpu, e))
                    implies m <= lm[(deployment, gpu, e)] by {
                        if override_ep is Some && e == override_ep.unwrap().0 {
                            let (_, nv) = override_ep.unwrap();
                            assert(m <= nv);
                        } else {
                            assert(kv_map(limits@).contains_key((deployment, gpu, e)));
                            let k = choose|k: int| 0 <= k < limits@.len() && limits@[k].0 == (deployment, gpu, e);
                            assert(m <= limits@[k].1);
                        }
                    };
                }
                None => {
                    assert forall|e: EpochId| !lm.contains_key((deployment, gpu, e)) by {
                        if lm.contains_key((deployment, gpu, e)) {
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
        let res = Self::limit_with_override(&self.limits, deployment, gpu, None);
        proof {
            lemma_kv_dom_finite(self.limits@);
            let lm = Self::spec_limits_with_ov(self.limits@, deployment, gpu, None);
            assert(lm == kv_map(self.limits@));
            match res {
                Some(m) => {
                    let e0 = choose|e: EpochId| lm.contains_key((deployment, gpu, e))
                        && lm[(deployment, gpu, e)] == m;
                    assert(self.spec_view().limits.contains_key((deployment, gpu, e0)));
                    assert(self.spec_view().limits[(deployment, gpu, e0)] == m as nat);
                    assert forall|e: EpochId| self.spec_view().limits.contains_key((deployment, gpu, e))
                    implies m as nat <= self.spec_view().limits[(deployment, gpu, e)] by {
                        assert(lm.contains_key((deployment, gpu, e)));
                    };
                }
                None => {
                    assert forall|e: EpochId| !self.spec_view().limits.contains_key((deployment, gpu, e)) by {
                        if self.spec_view().limits.contains_key((deployment, gpu, e)) {
                            assert(lm.contains_key((deployment, gpu, e)));
                        }
                    };
                }
            }
        }
        res
    }
}

} // verus!
