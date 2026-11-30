use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::std_specs::btree::group_btree_axioms;

use super::types::*;

verus! {

broadcast use {
    group_btree_axioms,
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// 1. Mathematical finite-set summation (`SumOf` in `DeviceStorage.tla`)
// ===========================================================================

/// Mathematical sum of `f(x)` over every element `x` of a finite set `s`.
pub open spec fn set_sum<K>(s: Set<K>, f: spec_fn(K) -> nat) -> nat
    decreases s.len(),
{
    if s.finite() && !s.is_empty() {
        let x = s.choose();
        f(x) + set_sum(s.remove(x), f)
    } else {
        0
    }
}

pub(crate) proof fn lemma_set_sum_empty<K>(f: spec_fn(K) -> nat)
    ensures
        set_sum(Set::<K>::empty(), f) == 0,
{
}

pub(crate) proof fn lemma_set_sum_remove<K>(s: Set<K>, x: K, f: spec_fn(K) -> nat)
    requires
        s.finite(),
        s.contains(x),
    ensures
        set_sum(s, f) == f(x) + set_sum(s.remove(x), f),
    decreases s.len(),
{
    let y = s.choose();
    if y == x {
    } else {
        let s1 = s.remove(y);
        assert(s1.finite());
        assert(s1.contains(x));
        assert(s1.len() < s.len());
        lemma_set_sum_remove(s1, x, f);
        let s2 = s.remove(x);
        assert(s2.finite());
        assert(s2.contains(y));
        assert(s2.len() < s.len());
        lemma_set_sum_remove(s2, y, f);
        assert(s1.remove(x) =~= s2.remove(y));
    }
}

pub(crate) proof fn lemma_set_sum_insert<K>(s: Set<K>, x: K, f: spec_fn(K) -> nat)
    requires
        s.finite(),
        !s.contains(x),
    ensures
        set_sum(s.insert(x), f) == set_sum(s, f) + f(x),
{
    let s1 = s.insert(x);
    assert(s1.finite());
    assert(s1.contains(x));
    lemma_set_sum_remove(s1, x, f);
    assert(s1.remove(x) =~= s);
}

pub(crate) proof fn lemma_set_sum_eq<K>(s1: Set<K>, s2: Set<K>, f1: spec_fn(K) -> nat, f2: spec_fn(K) -> nat)
    requires
        s1.finite(),
        s1 =~= s2,
        forall|x: K| s1.contains(x) ==> f1(x) == f2(x),
    ensures
        set_sum(s1, f1) == set_sum(s2, f2),
    decreases s1.len(),
{
    assert(s1 == s2);
    if !s1.is_empty() {
        let x = s1.choose();
        lemma_set_sum_eq(s1.remove(x), s2.remove(x), f1, f2);
    }
}

pub(crate) proof fn lemma_set_sum_subset<K>(s1: Set<K>, s2: Set<K>, f: spec_fn(K) -> nat)
    requires
        s2.finite(),
        s1.subset_of(s2),
    ensures
        set_sum(s1, f) <= set_sum(s2, f),
    decreases s2.len(),
{
    vstd::set_lib::lemma_len_subset(s1, s2);
    if !s1.is_empty() {
        let x = s1.choose();
        assert(s2.contains(x));
        lemma_set_sum_remove(s2, x, f);
        assert(s1.remove(x).subset_of(s2.remove(x)));
        lemma_set_sum_subset(s1.remove(x), s2.remove(x), f);
    }
}

pub(crate) proof fn lemma_set_sum_le<K>(s: Set<K>, f1: spec_fn(K) -> nat, f2: spec_fn(K) -> nat)
    requires
        s.finite(),
        forall|x: K| s.contains(x) ==> f1(x) <= f2(x),
    ensures
        set_sum(s, f1) <= set_sum(s, f2),
    decreases s.len(),
{
    if !s.is_empty() {
        let x = s.choose();
        lemma_set_sum_le(s.remove(x), f1, f2);
    }
}

pub(crate) proof fn lemma_set_sum_subset_le<K>(
    s1: Set<K>,
    s2: Set<K>,
    f1: spec_fn(K) -> nat,
    f2: spec_fn(K) -> nat,
)
    requires
        s2.finite(),
        s1.subset_of(s2),
        forall|x: K| s1.contains(x) ==> f1(x) <= f2(x),
    ensures
        set_sum(s1, f1) <= set_sum(s2, f2),
{
    vstd::set_lib::lemma_len_subset(s1, s2);
    lemma_set_sum_le(s1, f1, f2);
    lemma_set_sum_subset(s1, s2, f2);
}

pub(crate) proof fn lemma_set_sum_filter_pos<K>(s: Set<K>, f: spec_fn(K) -> nat)
    requires
        s.finite(),
    ensures
        set_sum(s, f) == set_sum(s.filter(|x: K| f(x) > 0), f),
    decreases s.len(),
{
    if s.is_empty() {
        assert(s.filter(|x: K| f(x) > 0) =~= Set::<K>::empty());
    } else {
        let x = s.choose();
        let rest = s.remove(x);
        lemma_set_sum_filter_pos(rest, f);
        let f_s = s.filter(|y: K| f(y) > 0);
        let f_rest = rest.filter(|y: K| f(y) > 0);
        vstd::set_lib::lemma_len_subset(f_rest, rest);
        if f(x) > 0 {
            assert(!f_rest.contains(x));
            assert(f_s =~= f_rest.insert(x));
            lemma_set_sum_insert(f_rest, x, f);
        } else {
            assert(f(x) == 0);
            assert(f_s =~= f_rest);
        }
    }
}

pub(crate) proof fn lemma_seq_nodup_to_set_finite<K>(s: Seq<K>)
    ensures
        s.to_set().finite(),
{
}

pub(crate) proof fn lemma_map_finite<A, B>(s: Set<A>, f: spec_fn(A) -> B)
    ensures
        s.map(f).finite(),
{
}

// ===========================================================================
// 2. Abstract TLA+ State & 1-to-1 Action Specification (`DeviceStorage.tla`)
// ===========================================================================

/// Abstract deployment record matching `dep[d]` in `DeviceStorage.tla`.
pub ghost struct SpecDep {
    pub claim: nat,
    pub head: Option<HeadId>,
    pub epochs: Set<EpochId>,
    pub published: Set<EpochId>,
    pub discarded: Set<EpochId>,
    pub named: Map<EpochId, Map<ClaimantId, Set<ScopeId>>>,
}

impl SpecDep {
    pub open spec fn empty() -> SpecDep {
        SpecDep {
            claim: 0,
            head: None,
            epochs: Set::empty(),
            published: Set::empty(),
            discarded: Set::empty(),
            named: Map::empty(),
        }
    }

    /// `(epochs \ pub) U disc` (`Private(d)` in `DeviceStorage.tla`).
    pub open spec fn private_epochs(self) -> Set<EpochId> {
        self.epochs.difference(self.published).union(self.discarded)
    }

    /// Union of scopes named by any claimant for `epoch` (`Named(e, named)` in `DeviceStorage.tla`).
    pub open spec fn named_scopes(self, epoch: EpochId) -> Set<ScopeId> {
        if self.named.contains_key(epoch) {
            let by_cl = self.named[epoch];
            by_cl.dom().map(|cl: ClaimantId| by_cl[cl]).flatten()
        } else {
            Set::empty()
        }
    }
}

/// Abstract worker process record matching `proc[p]`, `shot[p]`, `res[p]` in `DeviceStorage.tla`.
pub ghost struct SpecProc {
    pub identity: ProcIdentity,
    pub lifecycle: ProcLifecycle,
    pub epoch: EpochId,
    pub claim: nat,
    pub alive: bool,
    pub shoot: ShootState,
    /// Only strictly positive reservations are present (missing key means 0 bytes).
    pub reservations: Map<(LocationId, ItemId), nat>,
}

/// Abstract tensor record matching `ten[id]` in `DeviceStorage.tla`.
pub ghost struct SpecTensor {
    pub access: TensorAccess,
    pub retainers: Set<Retainer>,
    pub publisher: (DeploymentId, EpochId),
    pub writer: Option<ProcId>,
    pub standby: Set<ProcId>,
    pub storage: StorageId,
    pub wrote: Set<ProcId>,
    /// The tensor's byte range in its storage (`ten[id].off`, `ten[id].len`).
    pub offset: nat,
    pub len: nat,
}

/// Abstract storage record matching `sto[s]` in `DeviceStorage.tla`: its location, its size as
/// its allocator observed it (or as asked while it is created), the deployment that owns it, its
/// lifecycle, for a weight move's host copy the GPU it came from, and for a storage held for a
/// derivation the key derived into it and the tensors its copies read (the model keeps these on
/// the derivation's task, `task[t].dkey` and `task[t].regions`; the task itself is the Transfer
/// Server's, outside the ledger).
pub ghost struct SpecStorage {
    pub location: LocationId,
    pub size: nat,
    pub owner: DeploymentId,
    pub state: StorageState,
    pub origin: Option<LocationId>,
    pub derive: Option<(TensorKey, Set<TensorId>)>,
}

impl SpecStorage {
    /// An allocation no tensor lies in yet (`sto[s].st \in {"allocating", "allocated"}`).
    pub open spec fn pending(self) -> bool {
        self.state != StorageState::Retained
    }
}

/// Transfer Server task lifecycle matching `task[t].st` in `DeviceStorage.tla`.
pub enum SpecTaskState {
    Free,
    Run,
    Lost,
    Done,
    Orphan,
}

/// Transfer Server task record matching `task[t]` in `DeviceStorage.tla`.
pub ghost struct SpecTask {
    pub st: SpecTaskState,
    pub owner_proc: Option<ProcId>,
    pub owner_head: Option<HeadId>,
    pub prio: nat,
    pub regions: Set<(TensorKey, LocationId)>,
    pub cancel: bool,
    pub deadline: bool,
    pub left: nat,
    pub inflight: bool,
    pub reaped: bool,
}

/// Transfer Server process record matching `ts` in `DeviceStorage.tla`.
pub ghost struct SpecTs {
    pub up: bool,
    pub conn: bool,
    pub alive: bool,
    pub res: Map<(LocationId, ItemId), nat>,
}

/// Complete abstract state matching `DeviceStorage.tla` (`dep`, `hconn`, `proc`, `shot`, `ten`,
/// `sto`, `limits`, `res`, `lost`, `wonly`, `ts`, `task`).
pub ghost struct DeviceStorageSpec {
    pub heads: Map<HeadId, (DeploymentId, bool)>,
    pub deployments: Map<DeploymentId, SpecDep>,
    pub procs: Map<ProcId, SpecProc>,
    pub tensors: Map<(TensorKey, LocationId), SpecTensor>,
    pub storages: Map<StorageId, SpecStorage>,
    pub limits: Map<(DeploymentId, LocationId, EpochId), nat>,
    pub lost: Map<Retainer, Map<(LocationId, ItemId), nat>>,
    pub weights_only: Set<(DeploymentId, EpochId)>,
    pub ts: SpecTs,
    pub tasks: Map<u64, SpecTask>,
    pub gpu_locations: Set<LocationId>,
    /// Each engine's buffer pool session, with the head that opened it and whether it closes.
    pub sessions: Map<SessionId, (HeadId, bool)>,
}

/// Whether tensor `t` names `p` as its writer, a standby or a process that wrote it.
pub open spec fn tensor_refers(t: SpecTensor, p: ProcId) -> bool {
    t.writer == Some(p) || t.standby.contains(p) || t.wrote.contains(p)
}

/// Helper: deployment record for `d` (default empty if absent).
pub open spec fn dep_or_empty(deps: Map<DeploymentId, SpecDep>, d: DeploymentId) -> SpecDep {
    if deps.contains_key(d) { deps[d] } else { SpecDep::empty() }
}

/// Helper: positive reservation bytes of `m` at `slot`, or 0.
pub open spec fn map_slot_bytes(m: Map<(LocationId, ItemId), nat>, slot: (LocationId, ItemId)) -> nat {
    if m.contains_key(slot) { m[slot] } else { 0 }
}

/// Maximum of a finite set of natural numbers (0 if empty).
pub open spec fn set_max_nat(s: Set<nat>) -> nat
    decreases s.len(),
{
    if s.finite() && !s.is_empty() {
        let x = s.choose();
        let rest = set_max_nat(s.remove(x));
        if x >= rest { x } else { rest }
    } else {
        0
    }
}

pub(crate) proof fn lemma_set_max_nat_member(s: Set<nat>, x: nat)
    requires
        s.finite(),
        s.contains(x),
    ensures
        x <= set_max_nat(s),
    decreases s.len(),
{
    let y = s.choose();
    if x != y {
        lemma_set_max_nat_member(s.remove(y), x);
    }
}

pub(crate) proof fn lemma_set_max_nat_bound(s: Set<nat>, b: nat)
    requires
        s.finite(),
        forall|x: nat| s.contains(x) ==> x <= b,
    ensures
        set_max_nat(s) <= b,
    decreases s.len(),
{
    if !s.is_empty() {
        let y = s.choose();
        lemma_set_max_nat_bound(s.remove(y), b);
    }
}

pub(crate) proof fn lemma_set_max_nat_in_set(s: Set<nat>)
    requires
        s.finite(),
        !s.is_empty(),
    ensures
        s.contains(set_max_nat(s)),
    decreases s.len(),
{
    let y = s.choose();
    let r = s.remove(y);
    if r.is_empty() {
        assert(set_max_nat(r) == 0);
        assert(set_max_nat(s) == y);
    } else {
        lemma_set_max_nat_in_set(r);
        let rm = set_max_nat(r);
        assert(s.contains(rm));
    }
}

impl DeviceStorageSpec {
    pub open spec fn dep_of(self, d: DeploymentId) -> SpecDep {
        dep_or_empty(self.deployments, d)
    }

    pub open spec fn is_connected(self, p: ProcId) -> bool {
        self.procs.contains_key(p) && self.procs[p].lifecycle == ProcLifecycle::Connected
    }

    pub open spec fn is_current(self, p: ProcId) -> bool {
        &&& self.procs.contains_key(p)
        &&& self.procs[p].claim > 0
        &&& self.procs[p].claim == self.dep_of(self.procs[p].identity.deployment).claim
    }

    pub open spec fn is_held(self, p: ProcId) -> bool {
        &&& self.is_current(p)
        &&& self.dep_of(self.procs[p].identity.deployment).epochs.contains(self.procs[p].epoch)
    }

    pub open spec fn retainer_of(self, p: ProcId) -> Retainer {
        (self.procs[p].identity.deployment, self.procs[p].identity.scope, self.procs[p].epoch)
    }

    /// `Sees(p, t)` / `Reads(p, t)` in `DeviceStorage.tla` (no hazards).
    pub open spec fn sees(self, p: ProcId, t: SpecTensor) -> bool {
        &&& self.procs.contains_key(p)
        &&& t.publisher.0 == self.procs[p].identity.deployment
        &&& (t.publisher.1 == self.procs[p].epoch
            || !self.dep_of(t.publisher.0).private_epochs().contains(t.publisher.1))
    }

    /// `Superseded(w, p)` in `DeviceStorage.tla`.
    pub open spec fn superseded(self, w: ProcId, p: ProcId) -> bool {
        ||| !self.is_held(w)
        ||| !self.is_connected(w)
        ||| (self.procs.contains_key(w) && self.procs.contains_key(p)
            && self.procs[w].identity.scope == self.procs[p].identity.scope
            && self.procs[w].identity.generation < self.procs[p].identity.generation)
    }

    /// `IsHead(h)` in `DeviceStorage.tla`.
    pub open spec fn is_head(self, h: HeadId) -> bool {
        &&& self.heads.contains_key(h)
        &&& self.heads[h].1
        &&& self.dep_of(self.heads[h].0).head == Some(h)
    }

    /// `Claimable(h)` in `DeviceStorage.tla`.
    pub open spec fn claimable(self, h: HeadId) -> bool {
        &&& self.heads.contains_key(h)
        &&& self.heads[h].1
        &&& match self.dep_of(self.heads[h].0).head {
            None => true,
            Some(cur) => cur == h || !(self.heads.contains_key(cur) && self.heads[cur].1),
        }
    }

    /// `Holders(d)` in `DeviceStorage.tla`.
    pub open spec fn is_holder(self, d: DeploymentId, p: ProcId) -> bool {
        &&& self.procs.contains_key(p)
        &&& self.procs[p].identity.deployment == d
        &&& exists|id: (TensorKey, LocationId)|
            #[trigger] self.tensors.contains_key(id) && self.refers(self.tensors[id], p)
    }

    /// Whether tensor `t` names `p` as its writer, a standby or a process that wrote it.
    pub open spec fn refers(self, t: SpecTensor, p: ProcId) -> bool {
        tensor_refers(t, p)
    }

    /// `ClaimVictims(d)` in `DeviceStorage.tla`.
    pub open spec fn claim_victims(self, d: DeploymentId) -> Set<ProcId> {
        let claim = self.dep_of(d).claim;
        self.procs.dom().filter(|p: ProcId|
            self.procs[p].shoot != ShootState::Done
            && self.procs[p].identity.deployment == d
            && (self.procs[p].lifecycle == ProcLifecycle::Connected
                || (self.is_holder(d, p) && (self.procs[p].claim != claim || claim == 0))))
    }

    /// `WriteVictims(p, found)` in `DeviceStorage.tla`.
    pub open spec fn write_victims(self, p: ProcId, found: Set<(TensorKey, LocationId)>) -> Set<ProcId> {
        found.filter(|id: (TensorKey, LocationId)|
            self.tensors.contains_key(id)
            && self.tensors[id].access == TensorAccess::Private
            && match self.tensors[id].writer {
                Some(w) => w != p
                    && !(self.procs.contains_key(w) && self.procs[w].shoot == ShootState::Done),
                None => false,
            }
        ).map(|id: (TensorKey, LocationId)| match self.tensors[id].writer {
            Some(w) => w,
            None => 0u64,
        })
    }

    /// `StoragesOf(d, g)` in `DeviceStorage.tla`.
    /// Every storage `d` owns at `g`, pending allocations included: what the GPU holds for it.
    pub open spec fn storages_of(self, d: DeploymentId, g: LocationId) -> Set<StorageId> {
        self.storages.dom().filter(|s: StorageId|
            self.storages[s].location == g && self.storages[s].owner == d)
    }

    /// Storage bytes counted toward `(d, g)` quota.
    pub open spec fn storage_bytes(self, d: DeploymentId, g: LocationId) -> nat {
        set_sum(self.storages_of(d, g), |s: StorageId| self.storages[s].size)
    }

    /// Candidate values for `WorkerRes(d, scope, epoch, (g, item))`.
    pub open spec fn worker_res_values(
        self,
        d: DeploymentId,
        g: LocationId,
        scope: ScopeId,
        epoch: EpochId,
        item: ItemId,
    ) -> Set<nat> {
        let slot = (g, item);
        let from_procs = self.procs.dom().filter(|p: ProcId|
            self.procs[p].lifecycle == ProcLifecycle::Connected
            && self.procs[p].identity.deployment == d
            && self.procs[p].identity.scope == scope
            && self.procs[p].epoch == epoch
            && self.procs[p].reservations.contains_key(slot)
            && self.procs[p].reservations[slot] > 0)
            .map(|p: ProcId| self.procs[p].reservations[slot]);
        let r = (d, scope, epoch);
        if self.lost.contains_key(r)
            && self.lost[r].contains_key(slot)
            && self.lost[r][slot] > 0
        {
            from_procs.insert(self.lost[r][slot])
        } else {
            from_procs
        }
    }

    /// `WorkerRes(d, scope, epoch, <<g, item>>)` in `DeviceStorage.tla`.
    pub open spec fn worker_res(
        self,
        d: DeploymentId,
        g: LocationId,
        scope: ScopeId,
        epoch: EpochId,
        item: ItemId,
    ) -> nat {
        set_max_nat(self.worker_res_values(d, g, scope, epoch, item))
    }

    /// Active `(location, item)` slots for one connected process on `g`.
    pub open spec fn proc_res_slots(self, p: ProcId, g: LocationId) -> Set<(LocationId, ItemId)> {
        self.procs[p].reservations.dom()
            .filter(|slot: (LocationId, ItemId)| slot.0 == g && self.procs[p].reservations[slot] > 0)
    }

    /// Active `(scope, epoch, item)` keys for one connected process on `g`.
    pub open spec fn proc_res_keys(self, p: ProcId, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.proc_res_slots(p, g)
            .map(|slot: (LocationId, ItemId)| (self.procs[p].identity.scope, self.procs[p].epoch, slot.1))
    }

    /// Connected processes of deployment `d`.
    pub open spec fn dep_connected_procs(self, d: DeploymentId) -> Set<ProcId> {
        self.procs.dom().filter(|p: ProcId|
            self.procs[p].lifecycle == ProcLifecycle::Connected
            && self.procs[p].identity.deployment == d)
    }

    /// Active `(scope, epoch, item)` keys from connected worker processes on `(d, g)`.
    pub open spec fn worker_proc_keys(self, d: DeploymentId, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.dep_connected_procs(d).map(|p: ProcId| self.proc_res_keys(p, g)).flatten()
    }

    /// Active `(location, item)` slots for one lost retainer on `g`.
    pub open spec fn lost_res_slots(self, r: Retainer, g: LocationId) -> Set<(LocationId, ItemId)> {
        self.lost[r].dom()
            .filter(|slot: (LocationId, ItemId)| slot.0 == g && self.lost[r][slot] > 0)
    }

    /// Active `(scope, epoch, item)` keys for one lost retainer on `g`.
    pub open spec fn lost_res_keys(self, r: Retainer, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.lost_res_slots(r, g)
            .map(|slot: (LocationId, ItemId)| (r.1, r.2, slot.1))
    }

    /// Lost retainers of deployment `d`.
    pub open spec fn dep_lost_retainers(self, d: DeploymentId) -> Set<Retainer> {
        self.lost.dom().filter(|r: Retainer| r.0 == d)
    }

    /// Active `(scope, epoch, item)` keys from lost reservations on `(d, g)`.
    pub open spec fn worker_lost_keys(self, d: DeploymentId, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.dep_lost_retainers(d).map(|r: Retainer| self.lost_res_keys(r, g)).flatten()
    }

    /// Active `(scope, epoch, item)` keys with strictly positive reservation on `(d, g)`.
    pub open spec fn worker_keys(self, d: DeploymentId, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.worker_proc_keys(d, g).union(self.worker_lost_keys(d, g))
    }

    /// Total worker + lost reservation bytes for `(d, g)`.
    pub open spec fn worker_bytes(self, d: DeploymentId, g: LocationId) -> nat {
        set_sum(self.worker_keys(d, g), |k: (ScopeId, EpochId, ItemId)|
            self.worker_res(d, g, k.0, k.1, k.2))
    }

    /// Active TS reservation slots with strictly positive bytes on `g`.
    pub open spec fn ts_key_slots(self, g: LocationId) -> Set<(LocationId, ItemId)> {
        self.ts.res.dom()
            .filter(|slot: (LocationId, ItemId)| slot.0 == g && self.ts.res[slot] > 0)
    }

    /// Active TS reservation items with strictly positive bytes on `g`.
    pub open spec fn ts_keys(self, g: LocationId) -> Set<ItemId> {
        self.ts_key_slots(g).map(|slot: (LocationId, ItemId)| slot.1)
    }

    /// Total Transfer Server reservation bytes on `g`.
    pub open spec fn ts_bytes(self, g: LocationId) -> nat {
        set_sum(self.ts_keys(g), |item: ItemId| self.ts.res[(g, item)])
    }

    /// Total quota usage for `(d, g)` matching `Usage(d, g)` in `DeviceStorage.tla`.
    pub open spec fn usage(self, d: DeploymentId, g: LocationId) -> nat {
        self.storage_bytes(d, g) + self.worker_bytes(d, g) + self.ts_bytes(g)
    }

    /// `Fits(d, g)` in `DeviceStorage.tla`: usage <= every positive stated limit for `(d, g)`.
    pub open spec fn fits(self, d: DeploymentId, g: LocationId) -> bool {
        forall|e: EpochId|
            #[trigger] self.limits.contains_key((d, g, e)) && self.limits[(d, g, e)] > 0
                ==> self.usage(d, g) <= self.limits[(d, g, e)]
    }

    /// `Copying(t)` in `DeviceStorage.tla`.
    pub open spec fn task_copying(self, t: u64) -> bool {
        self.tasks.contains_key(t)
        && (self.tasks[t].st == SpecTaskState::Run
            || (self.tasks[t].st == SpecTaskState::Lost && !self.tasks[t].reaped))
    }

    /// `Queued(t)` in `DeviceStorage.tla`.
    pub open spec fn task_queued(self, t: u64) -> bool {
        self.task_copying(t) && !self.tasks[t].cancel && self.tasks[t].left > 0
    }

    // -----------------------------------------------------------------------
    // Safety properties S1–S6 (`StorageSafety.tla`) and `IndInv`
    // -----------------------------------------------------------------------

    /// S1 Quota (`QuotaBound` in `StorageSafety.tla`).
    pub open spec fn quota_bound(self) -> bool {
        forall|d: DeploymentId, g: LocationId|
            self.gpu_locations.contains(g) ==> self.fits(d, g)
    }

    /// S2 Exclusive writer uniqueness (`OneWriter` in `StorageSafety.tla`).
    pub open spec fn one_writer(self) -> bool {
        forall|id: (TensorKey, LocationId)|
            #[trigger] self.tensors.contains_key(id) ==>
                forall|p1: ProcId, p2: ProcId|
                    self.tensors[id].wrote.contains(p1)
                    && self.tensors[id].wrote.contains(p2)
                    && self.procs.contains_key(p1) && self.procs[p1].alive
                    && self.procs.contains_key(p2) && self.procs[p2].alive
                        ==> p1 == p2
    }

    /// S3 Live reservations (`ReservedLive` in `StorageSafety.tla`).
    pub open spec fn reserved_live(self) -> bool {
        &&& forall|slot: (LocationId, ItemId)|
            #[trigger] self.ts.res.contains_key(slot) && self.ts.res[slot] > 0 ==> self.ts.conn
        &&& forall|p: ProcId, slot: (LocationId, ItemId)|
            #[trigger] self.procs.contains_key(p)
            && #[trigger] self.procs[p].reservations.contains_key(slot)
            && self.procs[p].reservations[slot] > 0
                ==> self.procs[p].lifecycle == ProcLifecycle::Connected
    }

    /// S4 Task end (`TaskEnd` in `StorageSafety.tla`).
    pub open spec fn task_end(self) -> bool {
        forall|t: u64|
            #[trigger] self.tasks.contains_key(t) && self.tasks[t].st == SpecTaskState::Done
                ==> !self.tasks[t].inflight
    }

    /// `ProcInv` in `StorageInductive.tla`.
    pub open spec fn proc_inv(self) -> bool {
        &&& self.procs.dom().finite()
        &&& forall|p: ProcId| #[trigger] self.procs.contains_key(p) ==> {
            let st = self.procs[p];
            &&& st.lifecycle != ProcLifecycle::Idle
            &&& (st.shoot == ShootState::Done ==> !st.alive)
            &&& st.reservations.dom().finite()
            &&& forall|slot: (LocationId, ItemId)|
                #[trigger] st.reservations.contains_key(slot) ==> st.reservations[slot] > 0
        }
    }

    /// `TensorInv` in `StorageInductive.tla` + storage liveness / no-orphan invariant (D1/D3).
    pub open spec fn tensor_inv(self) -> bool {
        &&& self.tensors.dom().finite()
        &&& self.storages.dom().finite()
        &&& forall|id: (TensorKey, LocationId)| #[trigger] self.tensors.contains_key(id) ==> {
            let t = self.tensors[id];
            &&& t.retainers.finite()
            &&& !t.retainers.is_empty()
            &&& forall|r: Retainer| #[trigger] t.retainers.contains(r) ==> r.0 == t.publisher.0
            &&& self.storages.contains_key(t.storage)
            &&& self.storages[t.storage].location == id.1
            &&& self.storages[t.storage].state == StorageState::Retained
            &&& self.storages[t.storage].owner == t.publisher.0
            &&& t.offset + t.len <= self.storages[t.storage].size
            &&& (t.access == TensorAccess::Private ==> forall|id2: (TensorKey, LocationId)|
                #[trigger] self.tensors.contains_key(id2) && id2 != id
                    ==> self.tensors[id2].storage != t.storage)
            &&& (t.access == TensorAccess::Shared ==> t.writer.is_none() && t.standby.is_empty())
            &&& match t.writer {
                Some(w) => self.procs.contains_key(w) && !t.standby.contains(w),
                None => true,
            }
            &&& t.standby.finite()
            &&& forall|q: ProcId| #[trigger] t.standby.contains(q) ==> self.procs.contains_key(q)
            &&& t.wrote.finite()
            &&& forall|q: ProcId| #[trigger] t.wrote.contains(q) ==>
                self.procs.contains_key(q)
                && (self.procs[q].alive ==> t.writer == Some(q))
        }
        &&& forall|s: StorageId| #[trigger] self.storages.contains_key(s)
            && self.storages[s].state == StorageState::Retained ==>
            exists|id: (TensorKey, LocationId)|
                #[trigger] self.tensors.contains_key(id) && self.tensors[id].storage == s
    }

    /// `TaskInv` in `StorageInductive.tla`.
    pub open spec fn task_inv(self) -> bool {
        &&& (!self.ts.up ==> !self.ts.alive)
        &&& (!self.ts.alive ==> forall|t: u64| #[trigger] self.tasks.contains_key(t) ==> !self.tasks[t].inflight)
        &&& forall|t: u64| #[trigger] self.tasks.contains_key(t) ==> {
            let tk = self.tasks[t];
            &&& (tk.st == SpecTaskState::Run ==> !tk.reaped)
            &&& ((tk.st == SpecTaskState::Free || tk.st == SpecTaskState::Done
                || tk.st == SpecTaskState::Orphan || tk.reaped) ==> !tk.inflight)
            &&& (tk.inflight ==> tk.left > 0)
        }
    }

    /// Deployment & quota map finiteness + D4 (`published <= epochs` and `epochs` disjoint from
    /// `discarded`, so no active or published epoch is ever marked discarded).
    pub open spec fn dep_and_quota_inv(self) -> bool {
        &&& self.deployments.dom().finite()
        &&& self.limits.dom().finite()
        &&& self.lost.dom().finite()
        &&& self.ts.res.dom().finite()
        &&& forall|d: DeploymentId| #[trigger] self.deployments.contains_key(d) ==> {
            &&& self.deployments[d].published.subset_of(self.deployments[d].epochs)
            &&& self.deployments[d].epochs.disjoint(self.deployments[d].discarded)
        }
        &&& forall|k: (DeploymentId, LocationId, EpochId)| #[trigger] self.limits.contains_key(k) ==>
            self.limits[k] > 0 && self.deployments.contains_key(k.0)
        &&& forall|r: Retainer| #[trigger] self.lost.contains_key(r) ==> {
            &&& self.lost[r].dom().finite()
            &&& forall|slot: (LocationId, ItemId)|
                #[trigger] self.lost[r].contains_key(slot) ==> self.lost[r][slot] > 0
        }
        &&& forall|slot: (LocationId, ItemId)| #[trigger] self.ts.res.contains_key(slot) ==>
            self.ts.res[slot] > 0
    }

    /// Full inductive invariant matching `IndInv` in `StorageInductive.tla`.
    pub open spec fn spec_inv(self) -> bool {
        &&& self.dep_and_quota_inv()
        &&& self.proc_inv()
        &&& self.tensor_inv()
        &&& self.task_inv()
        &&& self.reserved_live()
        &&& self.quota_bound()
    }
}

/// Helper: carried state unchanged across `Handover` (`carried` in `DeviceStorage.tla`).
pub open spec fn same_carried(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Initial state predicate matching `Init` in `DeviceStorage.tla`.
pub open spec fn spec_init(s: DeviceStorageSpec) -> bool {
    &&& s.heads == Map::<HeadId, (DeploymentId, bool)>::empty()
    &&& s.deployments == Map::<DeploymentId, SpecDep>::empty()
    &&& s.procs == Map::<ProcId, SpecProc>::empty()
    &&& s.tensors == Map::<(TensorKey, LocationId), SpecTensor>::empty()
    &&& s.storages == Map::<StorageId, SpecStorage>::empty()
    &&& s.limits == Map::<(DeploymentId, LocationId, EpochId), nat>::empty()
    &&& s.lost == Map::<Retainer, Map<(LocationId, ItemId), nat>>::empty()
    &&& s.weights_only == Set::<(DeploymentId, EpochId)>::empty()
    &&& !s.ts.up && !s.ts.conn && !s.ts.alive
    &&& s.ts.res == Map::<(LocationId, ItemId), nat>::empty()
    &&& s.tasks == Map::<u64, SpecTask>::empty()
    &&& s.sessions == Map::<SessionId, (HeadId, bool)>::empty()
}

/// `Settle(tens)` in `DeviceStorage.tla`: drop the retained storages no tensor lies in; a pending
/// allocation stays.
pub open spec fn spec_settled(
    sto0: Map<StorageId, SpecStorage>,
    tens1: Map<(TensorKey, LocationId), SpecTensor>,
    sto1: Map<StorageId, SpecStorage>,
) -> bool {
    &&& forall|s: StorageId| #[trigger] sto1.contains_key(s) <==> (
        sto0.contains_key(s)
        && (sto0[s].pending() || exists|id: (TensorKey, LocationId)|
            #[trigger] tens1.contains_key(id) && tens1[id].storage == s))
    &&& forall|s: StorageId| #[trigger] sto1.contains_key(s) ==> sto1[s] == sto0[s]
}

/// `Drop(Gone)` in `DeviceStorage.tla`: remove retainers matching `gone` and drop empty tensors.
pub open spec fn spec_dropped(
    tens0: Map<(TensorKey, LocationId), SpecTensor>,
    tens1: Map<(TensorKey, LocationId), SpecTensor>,
    gone: spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool,
) -> bool {
    &&& forall|id: (TensorKey, LocationId)| #[trigger] tens1.contains_key(id) <==> (
        tens0.contains_key(id)
        && !tens0[id].retainers.filter(|r: Retainer| !gone(id, tens0[id], r)).is_empty())
    &&& forall|id: (TensorKey, LocationId)| #[trigger] tens1.contains_key(id) ==>
        tens1[id] == SpecTensor {
            retainers: tens0[id].retainers.filter(|r: Retainer| !gone(id, tens0[id], r)),
            ..tens0[id]
        }
}

/// `HeadConnect(h)` in `DeviceStorage.tla`.
pub open spec fn spec_head_connect(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    deployment: DeploymentId,
) -> bool {
    &&& (!pre.heads.contains_key(head) || (pre.heads[head].0 == deployment && !pre.heads[head].1))
    &&& post.heads == pre.heads.insert(head, (deployment, true))
    &&& post.deployments == (
        if pre.deployments.contains_key(deployment) {
            pre.deployments
        } else {
            pre.deployments.insert(deployment, SpecDep::empty())
        })
    &&& post.procs == pre.procs
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// The sessions `sessions` once their opener `head` is gone: each closes once the engine's
/// processes are out.
pub open spec fn spec_sessions_follow(
    sessions: Map<SessionId, (HeadId, bool)>,
    head: HeadId,
) -> Map<SessionId, (HeadId, bool)> {
    Map::new(
        sessions.dom(),
        |k: SessionId| if sessions[k].0 == head { (head, true) } else { sessions[k] },
    )
}

/// `HeadDisconnect(h)` in `DeviceStorage.tla`.
pub open spec fn spec_head_disconnect(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
) -> bool {
    &&& pre.heads.contains_key(head)
    &&& {
        let d = pre.heads[head].0;
        &&& post.heads == pre.heads.insert(head, (d, false))
        &&& post.deployments == (
            if pre.deployments.contains_key(d) && pre.deployments[d].head == Some(head) {
                pre.deployments.insert(d, SpecDep { head: None, ..pre.deployments[d] })
            } else {
                pre.deployments
            })
        &&& post.procs == pre.procs
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == Map::new(
            pre.tasks.dom(),
            |t: u64| if pre.tasks[t].owner_head == Some(head)
                && (pre.tasks[t].st == SpecTaskState::Run || pre.tasks[t].st == SpecTaskState::Lost)
            {
                SpecTask { cancel: true, ..pre.tasks[t] }
            } else {
                pre.tasks[t]
            })
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == spec_sessions_follow(pre.sessions, head)
    }
}

/// `ClaimWait(h)` in `DeviceStorage.tla`: shoot down previous claim's victims, unless the
/// fence of one failed (the claim is then refused).
pub open spec fn spec_claim_wait(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
) -> bool {
    &&& pre.claimable(head)
    &&& {
        let d = pre.heads[head].0;
        let victims = pre.claim_victims(d);
        &&& pre.dep_of(d).head != Some(head)
        &&& !victims.is_empty()
        &&& forall|w: ProcId| victims.contains(w) ==> pre.procs[w].shoot != ShootState::Failed
        &&& post.procs == Map::new(
            pre.procs.dom(),
            |p: ProcId| if victims.contains(p) && pre.procs[p].shoot == ShootState::None {
                SpecProc { shoot: ShootState::Killing, ..pre.procs[p] }
            } else {
                pre.procs[p]
            })
        &&& post.heads == pre.heads
        &&& post.deployments == (
            if pre.deployments.contains_key(d) {
                pre.deployments
            } else {
                pre.deployments.insert(d, SpecDep::empty())
            })
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// Retainer predicate dropped by `spec_claim`.
pub open spec fn gone_claim(
    d: DeploymentId,
    retired: Set<EpochId>,
    epoch: EpochId,
    named_now: Set<ScopeId>,
) -> spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool {
    |_id: (TensorKey, LocationId), _rec: SpecTensor, r: Retainer|
        r.0 == d && (retired.contains(r.2) || (r.2 == epoch && !named_now.contains(r.1)))
}

/// Retainer predicate dropped by `spec_unclaim`.
pub open spec fn gone_unclaim(
    d: DeploymentId,
    epoch: EpochId,
    scopes: Set<ScopeId>,
) -> spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool {
    |_id: (TensorKey, LocationId), _rec: SpecTensor, r: Retainer|
        r.0 == d && r.2 == epoch && scopes.contains(r.1)
}

/// Retainer predicate dropped by `spec_keep_weights`.
pub open spec fn gone_keep_weights(
    d: DeploymentId,
    epochs: Set<EpochId>,
    keep_exclusive: Set<TensorKey>,
) -> spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool {
    |id: (TensorKey, LocationId), rec: SpecTensor, r: Retainer|
        r.0 == d && epochs.contains(r.2)
            && rec.access == TensorAccess::Private
            && !keep_exclusive.contains(id.0)
}

/// Named-scopes map computed by `spec_claim`.
pub open spec fn spec_claim_named(
    epochs1: Set<EpochId>,
    named0: Map<EpochId, Map<ClaimantId, Set<ScopeId>>>,
    epoch: EpochId,
    claimant: ClaimantId,
    scopes: Set<ScopeId>,
) -> Map<EpochId, Map<ClaimantId, Set<ScopeId>>> {
    let epoch_named0 = if named0.contains_key(epoch) { named0[epoch] } else { Map::empty() };
    Map::new(
        epochs1.filter(|e: EpochId| e == epoch || named0.contains_key(e)),
        |e: EpochId| if e == epoch {
            epoch_named0.insert(claimant, scopes)
        } else {
            named0[e]
        },
    )
}

/// `Claim(h, cl, S, e, R)` in `DeviceStorage.tla`.
pub open spec fn spec_claim(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    claimant: ClaimantId,
    scopes: Set<ScopeId>,
    epoch: EpochId,
    retire: Set<EpochId>,
) -> bool {
    &&& pre.claimable(head)
    &&& !retire.contains(epoch)
    &&& {
        let d = pre.heads[head].0;
        let dep0 = pre.dep_of(d);
        let held = dep0.head == Some(head);
        let trial = dep0.epochs.difference(dep0.published);
        let retired = if held { retire } else { retire.union(trial.remove(epoch)) };
        let epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(retired);
        let pub1 = (if held { dep0.published } else { Set::empty() }).intersect(epochs1);
        let disc1 = if held { dep0.discarded.union(trial.intersect(retired)) } else { Set::empty() };
        let claim1: nat = if held { dep0.claim } else { dep0.claim + 1 };
        let named0 = if held { dep0.named } else { Map::empty() };
        let named1 = spec_claim_named(epochs1, named0, epoch, claimant, scopes);
        let dep1 = SpecDep {
            claim: claim1,
            head: Some(head),
            epochs: epochs1,
            published: pub1,
            discarded: disc1,
            named: named1,
        };
        let named_now = dep1.named_scopes(epoch);
        &&& (!held || !dep0.discarded.contains(epoch))
        &&& (held || pre.claim_victims(d).is_empty())
        &&& post.deployments == pre.deployments.insert(d, dep1)
        &&& spec_dropped(
            pre.tensors,
            post.tensors,
            gone_claim(d, retired, epoch, named_now),
        )
        &&& spec_settled(pre.storages, post.tensors, post.storages)
        &&& post.limits == pre.limits.remove_keys(
            pre.limits.dom().filter(|k: (DeploymentId, LocationId, EpochId)| k.0 == d && retired.contains(k.2)))
        &&& post.lost == pre.lost.remove_keys(
            pre.lost.dom().filter(|r: Retainer| r.0 == d && (!held || retired.contains(r.2))))
        &&& post.weights_only == pre.weights_only.filter(
            |x: (DeploymentId, EpochId)| x.0 != d || (held && !retired.contains(x.1)))
        &&& post.heads == pre.heads
        &&& post.procs == pre.procs
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// `Unclaim(h, e, S)` in `DeviceStorage.tla`.
pub open spec fn spec_unclaim(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    epoch: EpochId,
    scopes: Set<ScopeId>,
) -> bool {
    &&& pre.is_head(head)
    &&& {
        let d = pre.heads[head].0;
        let dep0 = pre.dep_of(d);
        let named1 = if dep0.epochs.contains(epoch) && dep0.named.contains_key(epoch) {
            let by_cl = dep0.named[epoch];
            dep0.named.insert(
                epoch,
                Map::new(by_cl.dom(), |cl: ClaimantId| by_cl[cl].difference(scopes)),
            )
        } else {
            dep0.named
        };
        &&& post.deployments == pre.deployments.insert(d, SpecDep { named: named1, ..dep0 })
        &&& spec_dropped(
            pre.tensors,
            post.tensors,
            gone_unclaim(d, epoch, scopes),
        )
        &&& spec_settled(pre.storages, post.tensors, post.storages)
        &&& post.heads == pre.heads
        &&& post.procs == pre.procs
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// `Publish(h, E)` in `DeviceStorage.tla`.
pub open spec fn spec_publish(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    epochs: Set<EpochId>,
) -> bool {
    &&& pre.is_head(head)
    &&& {
        let d = pre.heads[head].0;
        let dep0 = pre.dep_of(d);
        &&& epochs.subset_of(dep0.epochs)
        &&& post.deployments == pre.deployments.insert(
            d,
            SpecDep {
                published: dep0.published.union(epochs),
                discarded: dep0.discarded.difference(epochs),
                ..dep0
            },
        )
        &&& post.heads == pre.heads
        &&& post.procs == pre.procs
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// `KeepWeights(h, E, C)` in `DeviceStorage.tla`.
pub open spec fn spec_keep_weights(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    epochs: Set<EpochId>,
    keep_exclusive: Set<TensorKey>,
) -> bool {
    &&& pre.is_head(head)
    &&& {
        let d = pre.heads[head].0;
        &&& spec_dropped(
            pre.tensors,
            post.tensors,
            gone_keep_weights(d, epochs, keep_exclusive),
        )
        &&& spec_settled(pre.storages, post.tensors, post.storages)
        &&& post.lost == pre.lost.remove_keys(
            pre.lost.dom().filter(|r: Retainer| r.0 == d && epochs.contains(r.2)))
        &&& post.weights_only == pre.weights_only.union(
            epochs.map(|ep: EpochId| (d, ep)))
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.procs == pre.procs
        &&& post.limits == pre.limits
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// `Launch(p, e, c)` in `DeviceStorage.tla`.
pub open spec fn spec_launch_proc(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    identity: ProcIdentity,
    epoch: EpochId,
    claim: nat,
) -> bool {
    &&& !pre.procs.contains_key(proc_id)
    &&& claim <= pre.dep_of(identity.deployment).claim
    &&& post.deployments == (
        if pre.deployments.contains_key(identity.deployment) {
            pre.deployments
        } else {
            pre.deployments.insert(identity.deployment, SpecDep::empty())
        })
    &&& post.procs == pre.procs.insert(
        proc_id,
        SpecProc {
            identity,
            lifecycle: ProcLifecycle::Launched,
            epoch,
            claim,
            alive: true,
            shoot: ShootState::None,
            reservations: Map::empty(),
        },
    )
    &&& post.heads == pre.heads
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// `Connect(p)` in `DeviceStorage.tla`.
pub open spec fn spec_connect_proc(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    &&& pre.procs.contains_key(proc_id)
    &&& pre.procs[proc_id].lifecycle == ProcLifecycle::Launched
    &&& pre.procs[proc_id].alive
    &&& post.procs == pre.procs.insert(
        proc_id,
        SpecProc { lifecycle: ProcLifecycle::Connected, ..pre.procs[proc_id] },
    )
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Retained lost-reservation byte value for `slot` when `proc_id` disconnects.
pub open spec fn spec_disconnect_lost_slot(
    pre: DeviceStorageSpec,
    proc_id: ProcId,
    slot: (LocationId, ItemId),
) -> nat {
    let st = pre.procs[proc_id];
    let d = st.identity.deployment;
    let ret = pre.retainer_of(proc_id);
    let keep = pre.dep_of(d).epochs.contains(st.epoch) && !pre.weights_only.contains((d, st.epoch));
    let old_lost = if pre.lost.contains_key(ret) { pre.lost[ret] } else { Map::empty() };
    let cur = map_slot_bytes(old_lost, slot);
    let old_b = map_slot_bytes(st.reservations, slot);
    let another = exists|q: ProcId|
        #[trigger] pre.procs.contains_key(q)
        && q != proc_id
        && pre.procs[q].lifecycle == ProcLifecycle::Connected
        && pre.retainer_of(q) == ret
        && map_slot_bytes(pre.procs[q].reservations, slot) > 0;
    if keep && !another && old_b > cur { old_b } else { cur }
}

/// Lost-reservation map entry for `proc_id`'s retainer after `spec_disconnect_proc`.
pub open spec fn spec_disconnect_lost_entry(
    pre: DeviceStorageSpec,
    proc_id: ProcId,
) -> Map<(LocationId, ItemId), nat> {
    let st = pre.procs[proc_id];
    let ret = pre.retainer_of(proc_id);
    let old_lost = if pre.lost.contains_key(ret) { pre.lost[ret] } else { Map::empty() };
    Map::new(
        old_lost.dom().union(st.reservations.dom()).filter(|slot: (LocationId, ItemId)| spec_disconnect_lost_slot(pre, proc_id, slot) > 0),
        |slot: (LocationId, ItemId)| spec_disconnect_lost_slot(pre, proc_id, slot),
    )
}

/// `storages` without the allocations `p` was granted and did not put: they go with its
/// connection.
pub open spec fn spec_drop_allocated(
    storages: Map<StorageId, SpecStorage>,
    p: ProcId,
) -> Map<StorageId, SpecStorage> {
    storages.remove_keys(storages.dom().filter(|s: StorageId|
        storages[s].state == StorageState::Allocated(StorageHolder::Proc(p))))
}

/// The closing of `p`'s connection once its allocations went (`Disconnect(p)` but its
/// storages): what it reserved ends, kept for its relaunch where its epoch serves, and its
/// tasks are cancelled.
pub open spec fn spec_close_proc(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& {
        let st = pre.procs[proc_id];
        let d = st.identity.deployment;
        let ret = pre.retainer_of(proc_id);
        let keep = pre.dep_of(d).epochs.contains(st.epoch) && !pre.weights_only.contains((d, st.epoch));
        let new_lost_entry = spec_disconnect_lost_entry(pre, proc_id);
        &&& post.procs == pre.procs.insert(
            proc_id,
            SpecProc {
                lifecycle: ProcLifecycle::Closed,
                reservations: Map::empty(),
                ..st
            },
        )
        &&& post.lost == (
            if keep {
                if new_lost_entry.dom().is_empty() {
                    pre.lost.remove(ret)
                } else {
                    pre.lost.insert(ret, new_lost_entry)
                }
            } else {
                pre.lost
            })
        &&& post.tasks == Map::new(
            pre.tasks.dom(),
            |t: u64| if pre.tasks[t].owner_proc == Some(proc_id)
                && (pre.tasks[t].st == SpecTaskState::Run || pre.tasks[t].st == SpecTaskState::Lost)
            {
                SpecTask { cancel: true, ..pre.tasks[t] }
            } else {
                pre.tasks[t]
            })
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// `Disconnect(p)` in `DeviceStorage.tla`: `p`'s connection closed; the allocations it was
/// granted and did not put are freed, and it is closed (`spec_close_proc`).
pub open spec fn spec_disconnect_proc(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    spec_close_proc(DeviceStorageSpec { storages: spec_drop_allocated(pre.storages, proc_id), ..pre }, post, proc_id)
}

/// `Die(p)` in `DeviceStorage.tla`.
pub open spec fn spec_proc_died(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    &&& pre.procs.contains_key(proc_id)
    &&& post.procs == pre.procs.insert(
        proc_id,
        SpecProc { alive: false, ..pre.procs[proc_id] },
    )
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// `ShootDone(p)` in `DeviceStorage.tla`.
pub open spec fn spec_shoot_done(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    &&& pre.procs.contains_key(proc_id)
    &&& pre.procs[proc_id].shoot == ShootState::Killing
    &&& !pre.procs[proc_id].alive
    &&& post.procs == pre.procs.insert(
        proc_id,
        SpecProc { shoot: ShootState::Done, ..pre.procs[proc_id] },
    )
    &&& post.tensors == Map::new(
        pre.tensors.dom(),
        |id: (TensorKey, LocationId)| SpecTensor {
            writer: if pre.tensors[id].writer == Some(proc_id) { None } else { pre.tensors[id].writer },
            standby: pre.tensors[id].standby.remove(proc_id),
            wrote: pre.tensors[id].wrote.remove(proc_id),
            ..pre.tensors[id]
        },
    )
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// One tensor of a put (`puts[id]` in `Put(p, puts)`): its access, the allocation it lies in and
/// its byte range there.
pub ghost struct SpecPut {
    pub access: TensorAccess,
    pub storage: StorageId,
    pub offset: nat,
    pub len: nat,
}

/// Whether put `pt` of tensor `id` lies in an allocation `p` holds and has not put yet, owned by
/// `p`'s deployment at `id`'s location, within its observed size.
pub open spec fn spec_put_fits(pre: DeviceStorageSpec, p: ProcId, id: (TensorKey, LocationId), pt: SpecPut) -> bool {
    &&& pre.storages.contains_key(pt.storage)
    &&& pre.storages[pt.storage].state == StorageState::Allocated(StorageHolder::Proc(p))
    &&& pre.storages[pt.storage].owner == pre.procs[p].identity.deployment
    &&& pre.storages[pt.storage].location == id.1
    &&& pt.offset + pt.len <= pre.storages[pt.storage].size
}

/// The tensors once `p` put `puts`: a new key lies in its put's storage; a read-only key another
/// epoch on trial published, which `p` does not see, takes `p`'s storage; a read-only key `p`
/// sees keeps its copy and adds `p`'s retainer.
pub open spec fn spec_put_tensors(
    pre: DeviceStorageSpec,
    p: ProcId,
    puts: Map<(TensorKey, LocationId), SpecPut>,
) -> Map<(TensorKey, LocationId), SpecTensor> {
    let st = pre.procs[p];
    let ret = pre.retainer_of(p);
    Map::new(
        pre.tensors.dom().union(puts.dom()),
        |id: (TensorKey, LocationId)| if !puts.contains_key(id) {
            pre.tensors[id]
        } else if !pre.tensors.contains_key(id) {
            let pt = puts[id];
            SpecTensor {
                access: pt.access,
                retainers: Set::empty().insert(ret),
                publisher: (st.identity.deployment, st.epoch),
                writer: if pt.access == TensorAccess::Private { Some(p) } else { None },
                standby: Set::empty(),
                storage: pt.storage,
                wrote: if pt.access == TensorAccess::Private { Set::empty().insert(p) } else { Set::empty() },
                offset: pt.offset,
                len: pt.len,
            }
        } else if !pre.sees(p, pre.tensors[id]) {
            let pt = puts[id];
            SpecTensor {
                retainers: pre.tensors[id].retainers.insert(ret),
                publisher: (st.identity.deployment, st.epoch),
                storage: pt.storage,
                offset: pt.offset,
                len: pt.len,
                ..pre.tensors[id]
            }
        } else {
            SpecTensor { retainers: pre.tensors[id].retainers.insert(ret), ..pre.tensors[id] }
        },
    )
}

/// The storages a put names, retained from then on (the settle that follows drops those no
/// tensor lies in).
pub open spec fn spec_put_storages(
    storages: Map<StorageId, SpecStorage>,
    puts: Map<(TensorKey, LocationId), SpecPut>,
) -> Map<StorageId, SpecStorage> {
    Map::new(
        storages.dom(),
        |s: StorageId| if exists|id: (TensorKey, LocationId)| #[trigger] puts.contains_key(id) && puts[id].storage == s {
            SpecStorage { state: StorageState::Retained, ..storages[s] }
        } else {
            storages[s]
        },
    )
}

/// `Put(p, puts)` in `DeviceStorage.tla`: `p` publishes the tensors `puts` in the allocations
/// it was granted. The quota counted each allocation when it was made, at the size its allocator
/// observed, so a put adds nothing to it.
pub open spec fn spec_put(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    puts: Map<(TensorKey, LocationId), SpecPut>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& puts.dom().finite()
    &&& forall|id: (TensorKey, LocationId)| #[trigger] puts.contains_key(id) ==>
        spec_put_fits(pre, proc_id, id, puts[id])
    &&& forall|id: (TensorKey, LocationId)| #[trigger] puts.contains_key(id) && pre.tensors.contains_key(id) ==> (
        pre.tensors[id].access == TensorAccess::Shared
        && puts[id].access == TensorAccess::Shared
        && pre.tensors[id].publisher.0 == pre.procs[proc_id].identity.deployment)
    &&& forall|id: (TensorKey, LocationId), id2: (TensorKey, LocationId)|
        #[trigger] puts.contains_key(id) && #[trigger] puts.contains_key(id2) && id != id2
        && puts[id].access == TensorAccess::Private ==> puts[id2].storage != puts[id].storage
    &&& post.tensors == spec_put_tensors(pre, proc_id, puts)
    &&& spec_settled(spec_put_storages(pre.storages, puts), post.tensors, post.storages)
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Tensors visible to `proc_id` among `keys` in `spec_get` / `spec_get_wait`.
pub open spec fn spec_get_found(
    pre: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
) -> Set<(TensorKey, LocationId)> {
    keys.filter(|id: (TensorKey, LocationId)|
        pre.tensors.contains_key(id) && pre.sees(proc_id, pre.tensors[id]))
}

/// `GetWait(p, K)` in `DeviceStorage.tla`: the writers are shot down, unless the fence of one
/// failed (the get is then refused).
pub open spec fn spec_get_wait(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& {
        let found = spec_get_found(pre, proc_id, keys);
        let victims = pre.write_victims(proc_id, found);
        &&& !victims.is_empty()
        &&& forall|w: ProcId| victims.contains(w) ==> pre.superseded(w, proc_id)
        &&& forall|w: ProcId| victims.contains(w) ==>
            !(pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Failed)
        &&& post.procs == Map::new(
            pre.procs.dom(),
            |q: ProcId| if victims.contains(q) && pre.procs[q].shoot == ShootState::None {
                SpecProc { shoot: ShootState::Killing, ..pre.procs[q] }
            } else {
                pre.procs[q]
            })
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// `Get(p, K, mode)` in `DeviceStorage.tla`.
pub open spec fn spec_get(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
    mode: GetMode,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& {
        let found = spec_get_found(pre, proc_id, keys);
        let ret = pre.retainer_of(proc_id);
        &&& (mode == GetMode::Read ==> forall|id: (TensorKey, LocationId)|
            #[trigger] found.contains(id) ==> pre.tensors[id].access == TensorAccess::Shared)
        &&& (mode == GetMode::Write ==> pre.write_victims(proc_id, found).is_empty())
        &&& post.tensors == Map::new(
            pre.tensors.dom(),
            |id: (TensorKey, LocationId)| {
                let t = pre.tensors[id];
                if !found.contains(id) {
                    t
                } else {
                    SpecTensor {
                        retainers: t.retainers.insert(ret),
                        writer: if mode == GetMode::Write && t.access == TensorAccess::Private {
                            Some(proc_id)
                        } else {
                            t.writer
                        },
                        standby: if t.access == TensorAccess::Private {
                            match mode {
                                GetMode::Write => t.standby.remove(proc_id),
                                GetMode::Standby => if t.writer != Some(proc_id) {
                                    t.standby.insert(proc_id)
                                } else {
                                    t.standby
                                },
                                GetMode::Read => t.standby,
                            }
                        } else {
                            t.standby
                        },
                        wrote: if mode == GetMode::Write && t.access == TensorAccess::Private {
                            t.wrote.insert(proc_id)
                        } else {
                            t.wrote
                        },
                        ..t
                    }
                }
            })
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.procs == pre.procs
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
    }
}

/// Whether `p` stands by for every copy of `ids` and still sees it: what a promotion takes.
pub open spec fn spec_promotable(pre: DeviceStorageSpec, p: ProcId, ids: Set<(TensorKey, LocationId)>) -> bool {
    forall|id: (TensorKey, LocationId)| #[trigger] ids.contains(id) ==> (
        pre.tensors.contains_key(id)
        && pre.tensors[id].standby.contains(p)
        && pre.sees(p, pre.tensors[id]))
}

/// The writers of `ids` that must be out before `p` is promoted (`PromoteVictims(p, I)`).
pub open spec fn spec_promote_victims(pre: DeviceStorageSpec, p: ProcId, ids: Set<(TensorKey, LocationId)>) -> Set<ProcId> {
    ids.filter(|id: (TensorKey, LocationId)| match pre.tensors[id].writer {
        Some(w) => w != p && !(pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Done),
        None => false,
    }).map(|id: (TensorKey, LocationId)| match pre.tensors[id].writer {
        Some(w) => w,
        None => 0u64,
    })
}

/// `PromoteWait(p, I)` in `DeviceStorage.tla`: the writers of the copies are shot down, unless
/// the fence of one failed (the promotion is then refused).
pub open spec fn spec_promote_wait(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    ids: Set<(TensorKey, LocationId)>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& spec_promotable(pre, proc_id, ids)
    &&& {
        let victims = spec_promote_victims(pre, proc_id, ids);
        &&& !victims.is_empty()
        &&& forall|w: ProcId| victims.contains(w) ==>
            !(pre.is_held(w) && pre.is_connected(w)
                && pre.procs[w].identity.scope != pre.procs[proc_id].identity.scope)
        &&& forall|w: ProcId| victims.contains(w) ==>
            !(pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Failed)
        &&& post.procs == Map::new(
            pre.procs.dom(),
            |q: ProcId| if victims.contains(q) && pre.procs[q].shoot == ShootState::None {
                SpecProc { shoot: ShootState::Killing, ..pre.procs[q] }
            } else {
                pre.procs[q]
            })
    }
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// `Promote(p, I)` in `DeviceStorage.tla`: `p` becomes the writer of the copies once their
/// writers are out.
pub open spec fn spec_promote(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    ids: Set<(TensorKey, LocationId)>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& spec_promotable(pre, proc_id, ids)
    &&& spec_promote_victims(pre, proc_id, ids).is_empty()
    &&& post.tensors == Map::new(
        pre.tensors.dom(),
        |id: (TensorKey, LocationId)| if ids.contains(id) {
            SpecTensor {
                writer: Some(proc_id),
                standby: pre.tensors[id].standby.remove(proc_id),
                wrote: pre.tensors[id].wrote.insert(proc_id),
                ..pre.tensors[id]
            }
        } else {
            pre.tensors[id]
        })
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// `ReleaseWrite(p, C)` in `DeviceStorage.tla`.
pub open spec fn spec_release_write(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Set<TensorKey>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& post.tensors == Map::new(
        pre.tensors.dom(),
        |id: (TensorKey, LocationId)| {
            let t = pre.tensors[id];
            if keys.contains(id.0) && t.writer == Some(proc_id) {
                SpecTensor {
                    writer: None,
                    wrote: t.wrote.remove(proc_id),
                    ..t
                }
            } else {
                t
            }
        },
    )
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Helper: updated reservation map `Reserved(old, gpu, items)` retaining only positive entries.
pub open spec fn apply_slot_updates(
    old: Map<(LocationId, ItemId), nat>,
    gpu: LocationId,
    items: Map<ItemId, nat>,
) -> Map<(LocationId, ItemId), nat> {
    let all_slots = old.dom().union(items.dom().map(|it: ItemId| (gpu, it)));
    let val = |slot: (LocationId, ItemId)| -> nat {
        if slot.0 == gpu && items.contains_key(slot.1) {
            items[slot.1]
        } else {
            map_slot_bytes(old, slot)
        }
    };
    Map::new(all_slots.filter(|slot: (LocationId, ItemId)| val(slot) > 0), val)
}

/// Helper: lost reservation map after removing `(gpu, it)` entries present in `items`.
pub open spec fn spec_reserve_lost_kept(
    old_lost: Map<(LocationId, ItemId), nat>,
    gpu: LocationId,
    items: Map<ItemId, nat>,
) -> Map<(LocationId, ItemId), nat> {
    old_lost.remove_keys(
        old_lost.dom().filter(|slot: (LocationId, ItemId)| slot.0 == gpu && items.contains_key(slot.1)))
}

/// `Reserve(p, g, lim, R)` in `DeviceStorage.tla`.
pub open spec fn spec_reserve(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    gpu: LocationId,
    limit: Option<nat>,
    items: Map<ItemId, nat>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_current(proc_id)
    &&& items.dom().finite()
    &&& {
        let st = pre.procs[proc_id];
        let d = st.identity.deployment;
        let ret = pre.retainer_of(proc_id);
        let limits1 = match limit {
            Some(lim) if lim > 0 => pre.limits.insert((d, gpu, st.epoch), lim),
            _ => pre.limits,
        };
        let procs1 = pre.procs.insert(
            proc_id,
            SpecProc {
                reservations: apply_slot_updates(st.reservations, gpu, items),
                ..st
            },
        );
        let lost1 = if pre.lost.contains_key(ret) {
            let kept = spec_reserve_lost_kept(pre.lost[ret], gpu, items);
            if kept.dom().is_empty() {
                pre.lost.remove(ret)
            } else {
                pre.lost.insert(ret, kept)
            }
        } else {
            pre.lost
        };
        let wonly1 = if exists|it: ItemId| #[trigger] items.contains_key(it) && items[it] > 0 {
            pre.weights_only.remove((d, st.epoch))
        } else {
            pre.weights_only
        };
        &&& post.limits == limits1
        &&& post.procs == procs1
        &&& post.lost == lost1
        &&& post.weights_only == wonly1
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
        &&& post.fits(d, gpu)
    }
}

/// `TsReserve(g, R)` in `DeviceStorage.tla`.
pub open spec fn spec_ts_reserve(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    gpu: LocationId,
    items: Map<ItemId, nat>,
) -> bool {
    &&& items.dom().finite()
    &&& {
        let res1 = apply_slot_updates(pre.ts.res, gpu, items);
        &&& post.ts.res == res1
        &&& (!res1.dom().is_empty() ==> post.ts.conn)
        &&& (post.ts.alive ==> post.ts.up)
        &&& (!post.ts.alive ==> forall|t: u64| #[trigger] pre.tasks.contains_key(t) ==> !pre.tasks[t].inflight)
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.procs == pre.procs
        &&& post.tensors == pre.tensors
        &&& post.storages == pre.storages
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
        &&& post.sessions == pre.sessions
        &&& forall|d: DeploymentId| post.fits(d, gpu)
    }
}

/// `TsClose` / `Handover` reservation reset (`TransferServerReset`): clears Transfer Server
/// reservations while leaving all carried server state unchanged (`S3 HandsOver`).
pub open spec fn spec_ts_reset(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
) -> bool {
    &&& same_carried(pre, post)
    &&& post.ts == SpecTs {
        up: false,
        conn: false,
        alive: false,
        res: Map::empty(),
    }
    &&& post.tasks == Map::new(
        pre.tasks.dom(),
        |t: u64| SpecTask {
            inflight: false,
            st: if pre.tasks[t].st == SpecTaskState::Run || pre.tasks[t].st == SpecTaskState::Lost {
                SpecTaskState::Done
            } else {
                pre.tasks[t].st
            },
            ..pre.tasks[t]
        },
    )
}

/// Every part of the state but the storages is unchanged.
pub open spec fn spec_only_storages(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.tensors == pre.tensors
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Whether every quota of `d` on `g` holds its usage once `g` is a GPU.
pub open spec fn spec_fits_at(s: DeviceStorageSpec, d: DeploymentId, g: LocationId) -> bool {
    s.gpu_locations.contains(g) ==> s.fits(d, g)
}

/// `Allocate(p, s, loc, bytes)` in `DeviceStorage.tla`: storage `storage` of `bytes` is created
/// for `p` at `location`, counted on its deployment's quota at once; refused past the quota.
pub open spec fn spec_allocate(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    storage: StorageId,
    location: LocationId,
    bytes: nat,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& !pre.storages.contains_key(storage)
    &&& post.storages == pre.storages.insert(
        storage,
        SpecStorage {
            location,
            size: bytes,
            owner: pre.procs[proc_id].identity.deployment,
            state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
            origin: None,
            derive: None,
        },
    )
    &&& spec_fits_at(post, pre.procs[proc_id].identity.deployment, location)
    &&& spec_only_storages(pre, post)
}

/// `Allocated(s, observed)` in `DeviceStorage.tla`: the allocator created `storage`, `observed`
/// bytes long, for a process still connected; its quota counts the observed size from then on,
/// and a size its quota does not hold is refused (`Unallocate`).
pub open spec fn spec_allocated(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storage: StorageId,
    observed: nat,
) -> bool {
    &&& pre.storages.contains_key(storage)
    &&& match pre.storages[storage].state {
        StorageState::Allocating(StorageHolder::Proc(p)) => {
            &&& pre.is_connected(p)
            &&& post.storages == pre.storages.insert(
                storage,
                SpecStorage {
                    size: observed,
                    state: StorageState::Allocated(StorageHolder::Proc(p)),
                    ..pre.storages[storage]
                },
            )
        }
        _ => false,
    }
    &&& spec_fits_at(post, pre.storages[storage].owner, pre.storages[storage].location)
    &&& spec_only_storages(pre, post)
}

/// `Unallocate(s)` in `DeviceStorage.tla`: a pending allocation is freed; a derivation's storage
/// is freed by its end alone (`spec_derived`).
pub open spec fn spec_unallocate(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storage: StorageId,
) -> bool {
    &&& pre.storages.contains_key(storage)
    &&& pre.storages[storage].pending()
    &&& !spec_deriving(pre.storages[storage].state)
    &&& post.storages == pre.storages.remove(storage)
    &&& spec_only_storages(pre, post)
}

/// Retainer predicate dropped by `spec_retain`: `ret`'s retention of every tensor it does not
/// list.
pub open spec fn gone_retain(
    ret: Retainer,
    listed: Set<(TensorKey, LocationId)>,
) -> spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool {
    |id: (TensorKey, LocationId), _rec: SpecTensor, r: Retainer| r == ret && !listed.contains(id)
}

/// The tensors once `ret` retains `listed` (before the retention of the rest ends).
pub open spec fn spec_retain_listed(
    tensors: Map<(TensorKey, LocationId), SpecTensor>,
    ret: Retainer,
    listed: Set<(TensorKey, LocationId)>,
) -> Map<(TensorKey, LocationId), SpecTensor> {
    Map::new(
        tensors.dom(),
        |id: (TensorKey, LocationId)| if listed.contains(id) {
            SpecTensor { retainers: tensors[id].retainers.insert(ret), ..tensors[id] }
        } else {
            tensors[id]
        },
    )
}

/// `Retain(p, K)` in `DeviceStorage.tla`: `p`'s epoch retains the copies of `keys` it sees for
/// `p`'s scope, and its retention of every other tensor of the scope ends.
pub open spec fn spec_retain(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& {
        let ret = pre.retainer_of(proc_id);
        let listed = spec_get_found(pre, proc_id, keys);
        let mid = spec_retain_listed(pre.tensors, ret, listed);
        &&& spec_dropped(mid, post.tensors, gone_retain(ret, listed))
        &&& spec_settled(pre.storages, post.tensors, post.storages)
    }
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// `Fenced(p)` in `DeviceStorage.tla`: a fence's process exited and left every GPU, so it died
/// and its shoot-down is done, in one step (`Die(p)` then `ShootDone(p)`).
pub open spec fn spec_fenced(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    exists|mid: DeviceStorageSpec|
        spec_proc_died(pre, mid, proc_id) && #[trigger] spec_shoot_done(mid, post, proc_id)
}

/// `ShootFail(p)` in `DeviceStorage.tla`: the fence's process did not leave its GPUs by the
/// deadline; it keeps its access, and every request that waits for it is refused.
pub open spec fn spec_shoot_failed(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
) -> bool {
    &&& pre.procs.contains_key(proc_id)
    &&& pre.procs[proc_id].shoot == ShootState::Killing
    &&& post.procs == pre.procs.insert(proc_id, SpecProc { shoot: ShootState::Failed, ..pre.procs[proc_id] })
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Whether storage `s` of deployment `d` holds read-only tensors alone: what a move copies.
pub open spec fn spec_movable(pre: DeviceStorageSpec, d: DeploymentId, s: StorageId) -> bool {
    &&& pre.storages.contains_key(s)
    &&& pre.storages[s].state == StorageState::Retained
    &&& pre.storages[s].owner == d
    &&& forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s
        ==> pre.tensors[id].access == TensorAccess::Shared
}

/// `MoveBegin(h, targets)` in `DeviceStorage.tla`: a head's weight move creates each target
/// `t` of `targets[t] = (source, location, origin)`, the size of its source, for the move to
/// copy the source into; the quotas count the targets at once, and refuse a move past them.
pub open spec fn spec_move_begin(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>,
) -> bool {
    &&& pre.is_head(head)
    &&& targets.dom().finite()
    &&& {
        let d = pre.heads[head].0;
        &&& forall|t: StorageId| #[trigger] targets.contains_key(t) ==> {
            &&& !pre.storages.contains_key(t)
            &&& spec_movable(pre, d, targets[t].0)
            &&& pre.storages[targets[t].0].location != targets[t].1
        }
        &&& post.storages == pre.storages.union_prefer_right(Map::new(
            targets.dom(),
            |t: StorageId| SpecStorage {
                location: targets[t].1,
                size: pre.storages[targets[t].0].size,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Move),
                origin: targets[t].2,
                derive: None,
            },
        ))
        &&& forall|g: LocationId| spec_fits_at(post, d, g)
    }
    &&& spec_only_storages(pre, post)
}

/// The id a copy of `id` takes at location `loc`.
pub open spec fn spec_moved_id(id: (TensorKey, LocationId), loc: LocationId) -> (TensorKey, LocationId) {
    (id.0, loc)
}

/// The tensors once the copies in `source` lie in `target` at `loc`: each is keyed anew by
/// `loc`; a key that has a copy there keeps that copy, which takes over this one's retainers.
pub open spec fn spec_relocated(
    pre: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
) -> Map<(TensorKey, LocationId), SpecTensor> {
    let moved = |id: (TensorKey, LocationId)| pre.tensors.contains_key(id) && pre.tensors[id].storage == source;
    let from = |id: (TensorKey, LocationId)| (id.0, pre.storages[source].location);
    Map::new(
        pre.tensors.dom().filter(|id: (TensorKey, LocationId)| !moved(id)).union(
            pre.tensors.dom().filter(|id: (TensorKey, LocationId)| moved(id)).map(
                |id: (TensorKey, LocationId)| spec_moved_id(id, loc))),
        |id: (TensorKey, LocationId)| if id.1 == loc && moved(from(id)) {
            if pre.tensors.contains_key(id) {
                SpecTensor {
                    retainers: pre.tensors[id].retainers.union(pre.tensors[from(id)].retainers),
                    ..pre.tensors[id]
                }
            } else {
                SpecTensor { storage: target, ..pre.tensors[from(id)] }
            }
        } else {
            pre.tensors[id]
        },
    )
}

/// `Relocate(src, tgt, observed)` in `DeviceStorage.tla`: a move's copy of `source` into
/// `target`, `observed` bytes long, ended. The copies in `source` lie in `target` from then on
/// (`spec_relocated`); `source` is freed, and `target` is retained at its observed size, or freed
/// when no copy moved into it.
pub open spec fn spec_relocate(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    observed: nat,
) -> bool {
    &&& pre.storages.contains_key(target)
    &&& pre.storages[target].state == StorageState::Allocating(StorageHolder::Move)
    &&& source != target
    &&& {
        let d = pre.storages[target].owner;
        let loc = pre.storages[target].location;
        let from = pre.storages[source].location;
        &&& spec_movable(pre, d, source)
        &&& from != loc
        &&& pre.storages[source].size <= observed
        &&& forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id)
            && pre.tensors[id].storage == source && pre.tensors.contains_key(spec_moved_id(id, loc)) ==> (
                pre.tensors[spec_moved_id(id, loc)].publisher.0 == d
                && pre.tensors[spec_moved_id(id, loc)].access == TensorAccess::Shared)
        &&& post.tensors == spec_relocated(pre, source, target, loc)
        &&& post.storages == {
            let rest = pre.storages.remove(source);
            if exists|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == target {
                rest.insert(target, SpecStorage { size: observed, state: StorageState::Retained, ..pre.storages[target] })
            } else {
                rest.remove(target)
            }
        }
        &&& spec_fits_at(post, d, loc)
    }
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// Whether a storage in `state` is held for a derivation.
pub open spec fn spec_deriving(state: StorageState) -> bool {
    match state {
        StorageState::Allocating(StorageHolder::Derive(_)) => true,
        _ => false,
    }
}

/// `Derive(p, t, k, l, s, bytes, srcs, prio)` in `DeviceStorage.tla`: storage `storage` of `bytes`
/// is created at `location` for `proc_id`'s derivation of the read-only `key`, which has no copy
/// there, from `sources`, read-only tensors of this host `proc_id`'s scope and epoch retains (a
/// get before), or none when the derivation's copies read another host's storage alone; the
/// quota counts it at once and refuses a derivation past it. Nothing lies in the storage until
/// the derivation ends (`spec_derived`).
pub open spec fn spec_derive(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    storage: StorageId,
    key: TensorKey,
    location: LocationId,
    bytes: nat,
    sources: Set<TensorId>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& !pre.storages.contains_key(storage)
    &&& !pre.tensors.contains_key((key, location))
    &&& forall|x: TensorId| #[trigger] sources.contains(x) ==> {
        &&& pre.tensors.contains_key(x)
        &&& pre.tensors[x].access == TensorAccess::Shared
        &&& pre.tensors[x].retainers.contains(pre.retainer_of(proc_id))
    }
    &&& post.storages == pre.storages.insert(
        storage,
        SpecStorage {
            location,
            size: bytes,
            owner: pre.procs[proc_id].identity.deployment,
            state: StorageState::Allocating(StorageHolder::Derive(proc_id)),
            origin: None,
            derive: Some((key, sources)),
        },
    )
    &&& spec_fits_at(post, pre.procs[proc_id].identity.deployment, location)
    &&& spec_only_storages(pre, post)
}

/// `DeriveOK(t, observed)` in `DeviceStorage.tla`, with the copies of the derivation held in
/// `storage` landed and its allocator's `observed` size: the size is at least the one asked, the
/// worker still reaches its deployment's tensors and its epoch still retains every source, and
/// the key has no copy at the location.
pub open spec fn spec_derive_ok(pre: DeviceStorageSpec, storage: StorageId, observed: nat) -> bool {
    let st = pre.storages[storage];
    match (st.state, st.derive) {
        (StorageState::Allocating(StorageHolder::Derive(p)), Some((key, sources))) => {
            &&& st.size <= observed
            &&& pre.is_connected(p)
            &&& pre.is_held(p)
            &&& pre.procs[p].identity.deployment == st.owner
            &&& !pre.tensors.contains_key((key, st.location))
            &&& forall|x: TensorId| #[trigger] sources.contains(x) ==>
                pre.tensors.contains_key(x) && pre.tensors[x].retainers.contains(pre.retainer_of(p))
        }
        _ => false,
    }
}

/// The derived key's copy once derivation `storage` publishes: read-only, retained by its
/// worker's scope and epoch, published by that epoch, the whole of the storage as asked.
pub open spec fn spec_derived_tensor(pre: DeviceStorageSpec, storage: StorageId, p: ProcId) -> SpecTensor {
    SpecTensor {
        access: TensorAccess::Shared,
        retainers: Set::empty().insert(pre.retainer_of(p)),
        publisher: (pre.storages[storage].owner, pre.procs[p].epoch),
        writer: None,
        standby: Set::empty(),
        storage,
        wrote: Set::empty(),
        offset: 0,
        len: pre.storages[storage].size,
    }
}

/// `DeriveEnd(t, observed)` in `DeviceStorage.tla`: the derivation held in `storage` ended, its
/// copies landed with the allocator's `observed` size (`Some`) or not (`None`). With every copy
/// landed and `spec_derive_ok`, its key is put, read-only, in the storage, retained at the observed
/// size; otherwise (or whenever its task failed) the storage is freed and nothing is published.
pub open spec fn spec_derived(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storage: StorageId,
    observed: Option<nat>,
) -> bool {
    &&& pre.storages.contains_key(storage)
    &&& match (pre.storages[storage].state, pre.storages[storage].derive) {
        (StorageState::Allocating(StorageHolder::Derive(p)), Some((key, _sources))) => {
            let st = pre.storages[storage];
            ||| match observed {
                Some(b) => {
                    &&& spec_derive_ok(pre, storage, b)
                    &&& post.tensors == pre.tensors.insert((key, st.location), spec_derived_tensor(pre, storage, p))
                    &&& post.storages == pre.storages.insert(
                        storage,
                        SpecStorage { size: b, state: StorageState::Retained, derive: None, ..st },
                    )
                    &&& spec_fits_at(post, st.owner, st.location)
                    &&& post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre })
                }
                None => false,
            }
            ||| {
                &&& post.storages == pre.storages.remove(storage)
                &&& spec_only_storages(pre, post)
            }
        }
        _ => false,
    }
}

/// Every part of the state but the sessions is unchanged.
pub open spec fn spec_only_sessions(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
}

/// `OpenSession(h, e, gen, c)` in `DeviceStorage.tla`: an engine's main process opens its
/// session, under the deployment's current claim `claim`, of an epoch the claim holds.
pub open spec fn spec_open_session(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    epoch: EpochId,
    generation: u64,
    claim: nat,
) -> bool {
    &&& pre.heads.contains_key(head)
    &&& pre.heads[head].1
    &&& {
        let d = pre.heads[head].0;
        &&& claim > 0
        &&& claim == pre.dep_of(d).claim
        &&& pre.dep_of(d).epochs.contains(epoch)
        &&& !pre.sessions.contains_key((d, epoch, generation))
        &&& post.sessions == pre.sessions.insert((d, epoch, generation), (head, false))
    }
    &&& spec_only_sessions(pre, post)
}

/// `CloseSession(h, k)` in `DeviceStorage.tla`: the session's opener closes it.
pub open spec fn spec_close_session(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    session: SessionId,
) -> bool {
    &&& pre.sessions.contains_key(session)
    &&& pre.sessions[session] == (head, false)
    &&& post.sessions == pre.sessions.insert(session, (head, true))
    &&& spec_only_sessions(pre, post)
}

/// `SessionEnd(k)` in `DeviceStorage.tla`: a session closed, or its buffer pool refused it.
pub open spec fn spec_session_end(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    session: SessionId,
) -> bool {
    &&& pre.sessions.contains_key(session)
    &&& post.sessions == pre.sessions.remove(session)
    &&& spec_only_sessions(pre, post)
}

/// Whether process `p` may be forgotten: its connection closed, no fence of it runs, and no
/// tensor names it.
pub open spec fn spec_forgettable_proc(s: DeviceStorageSpec, p: ProcId) -> bool {
    &&& s.procs.contains_key(p)
    &&& s.procs[p].lifecycle == ProcLifecycle::Closed
    &&& s.procs[p].shoot != ShootState::Killing
    &&& forall|id: (TensorKey, LocationId)| #[trigger] s.tensors.contains_key(id) ==> !s.refers(s.tensors[id], p)
    &&& forall|t: u64| #[trigger] s.tasks.contains_key(t) ==> s.tasks[t].owner_proc != Some(p)
}

/// Whether head `h` may be forgotten: its connection closed, it heads no deployment and opened no
/// session.
pub open spec fn spec_forgettable_head(s: DeviceStorageSpec, h: HeadId) -> bool {
    &&& s.heads.contains_key(h)
    &&& !s.heads[h].1
    &&& forall|d: DeploymentId| #[trigger] s.deployments.contains_key(d) ==> s.deployments[d].head != Some(h)
    &&& forall|k: SessionId| #[trigger] s.sessions.contains_key(k) ==> s.sessions[k].0 != h
    &&& forall|t: u64| #[trigger] s.tasks.contains_key(t) ==> s.tasks[t].owner_head != Some(h)
}

/// `Prune(P, H)` in `DeviceStorage.tla`: the server forgets processes and heads nothing refers
/// to any more, so what it holds stays bounded by what serves.
pub open spec fn spec_prune(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    procs: Set<ProcId>,
    heads: Set<HeadId>,
) -> bool {
    &&& forall|p: ProcId| #[trigger] procs.contains(p) ==> spec_forgettable_proc(pre, p)
    &&& forall|h: HeadId| #[trigger] heads.contains(h) ==> spec_forgettable_head(pre, h)
    &&& post.procs == pre.procs.remove_keys(procs)
    &&& post.heads == pre.heads.remove_keys(heads)
    &&& post.deployments == pre.deployments
    &&& post.tensors == pre.tensors
    &&& post.storages == pre.storages
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.sessions == pre.sessions
}

/// `Submit` task action (`DeviceStorage.tla` `Submit`) for S2/S4/S6 specification coverage.
pub open spec fn spec_submit_task(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    task_id: u64,
    owner_proc: Option<ProcId>,
    owner_head: Option<HeadId>,
    regions: Set<(TensorKey, LocationId)>,
    prio: nat,
    deadline: bool,
    chunks: nat,
) -> bool {
    &&& pre.ts.conn
    &&& (!pre.tasks.contains_key(task_id) || pre.tasks[task_id].st == SpecTaskState::Free)
    &&& match (owner_proc, owner_head) {
        (Some(p), None) => pre.is_connected(p) && pre.is_current(p),
        (None, Some(h)) => pre.heads.contains_key(h) && pre.heads[h].1,
        _ => false,
    }
    &&& same_carried(pre, post)
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask {
            st: SpecTaskState::Run,
            owner_proc,
            owner_head,
            prio,
            regions,
            cancel: false,
            deadline,
            left: chunks,
            inflight: false,
            reaped: false,
        },
    )
}

/// `StartChunk(t)` (`DeviceStorage.tla`) enforcing S6 `PriorityOrder`.
pub open spec fn spec_start_chunk(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    task_id: u64,
) -> bool {
    &&& pre.ts.alive
    &&& pre.task_queued(task_id)
    &&& !pre.tasks[task_id].inflight
    &&& forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[task_id].prio
    &&& same_carried(pre, post)
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask { inflight: true, ..pre.tasks[task_id] },
    )
}

/// `EndChunk(t)` (`DeviceStorage.tla`).
pub open spec fn spec_end_chunk(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    task_id: u64,
) -> bool {
    &&& pre.ts.alive
    &&& pre.tasks.contains_key(task_id)
    &&& pre.tasks[task_id].inflight
    &&& same_carried(pre, post)
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask {
            inflight: false,
            left: (pre.tasks[task_id].left - 1) as nat,
            ..pre.tasks[task_id]
        },
    )
}

/// `TsReport(t)` (`DeviceStorage.tla`) enforcing S4 `TaskEnd`.
pub open spec fn spec_ts_report(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    task_id: u64,
) -> bool {
    &&& pre.ts.conn && pre.ts.alive
    &&& pre.tasks.contains_key(task_id)
    &&& pre.tasks[task_id].st == SpecTaskState::Run
    &&& !pre.tasks[task_id].inflight
    &&& same_carried(pre, post)
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks.insert(
        task_id,
        SpecTask { st: SpecTaskState::Done, ..pre.tasks[task_id] },
    )
}

/// `Handover` (`DeviceStorage.tla`) enforcing S3 `HandsOver` and `ReservedLive`.
pub open spec fn spec_handover(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
) -> bool {
    &&& forall|p: ProcId| #[trigger] pre.procs.contains_key(p) ==> pre.procs[p].shoot != ShootState::Killing
    &&& forall|t: u64| #[trigger] pre.tasks.contains_key(t) ==>
        (pre.tasks[t].st == SpecTaskState::Free || pre.tasks[t].st == SpecTaskState::Done)
    &&& same_carried(pre, post)
    &&& post.ts == SpecTs { up: false, conn: false, alive: false, res: Map::empty() }
    &&& post.tasks == pre.tasks
}

/// Complete next-state relation `Next` matching `DeviceStorage.tla`.
pub open spec fn spec_next(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    ||| exists|h: HeadId, d: DeploymentId| spec_head_connect(pre, post, h, d)
    ||| exists|h: HeadId| spec_head_disconnect(pre, post, h)
    ||| exists|h: HeadId| spec_claim_wait(pre, post, h)
    ||| exists|h: HeadId, cl: ClaimantId, scopes: Set<ScopeId>, ep: EpochId, ret: Set<EpochId>|
            spec_claim(pre, post, h, cl, scopes, ep, ret)
    ||| exists|h: HeadId, ep: EpochId, scopes: Set<ScopeId>|
            spec_unclaim(pre, post, h, ep, scopes)
    ||| exists|h: HeadId, eps: Set<EpochId>| spec_publish(pre, post, h, eps)
    ||| exists|h: HeadId, eps: Set<EpochId>, keep_ex: Set<TensorKey>|
            spec_keep_weights(pre, post, h, eps, keep_ex)
    ||| exists|p: ProcId, id: ProcIdentity, ep: EpochId, c: nat|
            spec_launch_proc(pre, post, p, id, ep, c)
    ||| exists|p: ProcId| spec_connect_proc(pre, post, p)
    ||| exists|p: ProcId| spec_disconnect_proc(pre, post, p)
    ||| exists|p: ProcId| spec_proc_died(pre, post, p)
    ||| exists|p: ProcId| spec_shoot_done(pre, post, p)
    ||| exists|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>| spec_put(pre, post, p, puts)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_get_wait(pre, post, p, ks)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode|
            spec_get(pre, post, p, ks, m)
    ||| exists|p: ProcId, ids: Set<(TensorKey, LocationId)>| spec_promote_wait(pre, post, p, ids)
    ||| exists|p: ProcId, ids: Set<(TensorKey, LocationId)>| spec_promote(pre, post, p, ids)
    ||| exists|p: ProcId, ks: Set<TensorKey>| spec_release_write(pre, post, p, ks)
    ||| exists|p: ProcId, g: LocationId, lim: Option<nat>, items: Map<ItemId, nat>|
            spec_reserve(pre, post, p, g, lim, items)
    ||| exists|g: LocationId, items: Map<ItemId, nat>| spec_ts_reserve(pre, post, g, items)
    ||| spec_ts_reset(pre, post)
    ||| exists|t: u64, op: Option<ProcId>, oh: Option<HeadId>, reg: Set<(TensorKey, LocationId)>, pr: nat, dl: bool, ch: nat|
            spec_submit_task(pre, post, t, op, oh, reg, pr, dl, ch)
    ||| exists|t: u64| spec_start_chunk(pre, post, t)
    ||| exists|t: u64| spec_end_chunk(pre, post, t)
    ||| exists|t: u64| spec_ts_report(pre, post, t)
    ||| spec_handover(pre, post)
    ||| exists|p: ProcId, sto: StorageId, loc: LocationId, b: nat| spec_allocate(pre, post, p, sto, loc, b)
    ||| exists|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b)
    ||| exists|sto: StorageId| spec_unallocate(pre, post, sto)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks)
    ||| exists|p: ProcId| spec_fenced(pre, post, p)
    ||| exists|p: ProcId| spec_shoot_failed(pre, post, p)
    ||| exists|h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
            spec_move_begin(pre, post, h, ts)
    ||| exists|src: StorageId, tgt: StorageId, b: nat| spec_relocate(pre, post, src, tgt, b)
    ||| exists|p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, srcs: Set<TensorId>|
            spec_derive(pre, post, p, sto, k, loc, b, srcs)
    ||| exists|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b)
    ||| exists|h: HeadId, e: EpochId, g: u64, c: nat| spec_open_session(pre, post, h, e, g, c)
    ||| exists|h: HeadId, k: SessionId| spec_close_session(pre, post, h, k)
    ||| exists|k: SessionId| spec_session_end(pre, post, k)
    ||| exists|ps: Set<ProcId>, hs: Set<HeadId>| spec_prune(pre, post, ps, hs)
}

// ---------------------------------------------------------------------------
// Action-level safety properties S2 (`Scoped`), S3 (`HandsOver`), S5 (`Retired`), S6 (`PriorityOrder`)
// ---------------------------------------------------------------------------

/// `GrantOK(q, t)` in `StorageSafety.tla`: `q` is held and reads `t`.
pub open spec fn spec_grant_ok(s: DeviceStorageSpec, q: ProcId, t: SpecTensor) -> bool {
    s.is_held(q) && s.sees(q, t)
}

/// Whether `post.tensors[id]` gained retainer `r` from another copy of its key, which a move
/// took away: the retention a relocation carries to the copy that takes its place.
pub open spec fn spec_carried_retainer(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    id: (TensorKey, LocationId),
    r: Retainer,
) -> bool {
    exists|from: (TensorKey, LocationId)|
        #[trigger] pre.tensors.contains_key(from) && from.0 == id.0 && from != id
        && !post.tensors.contains_key(from) && pre.tensors[from].retainers.contains(r)
}

/// S2 `ScopedStep` in `StorageSafety.tla`.
pub open spec fn spec_scoped_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    &&& forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) ==> {
        let t = post.tensors[id];
        let pre_ret = if pre.tensors.contains_key(id) { pre.tensors[id].retainers } else { Set::empty() };
        let pre_writer = if pre.tensors.contains_key(id) { pre.tensors[id].writer } else { None };
        let pre_standby = if pre.tensors.contains_key(id) { pre.tensors[id].standby } else { Set::empty() };
        &&& forall|r: Retainer| t.retainers.contains(r) && !pre_ret.contains(r) ==> (
            (exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, t))
            || spec_carried_retainer(pre, post, id, r))
        &&& match t.writer {
            Some(w) => t.writer != pre_writer ==> spec_grant_ok(pre, w, t),
            None => true,
        }
        &&& forall|q: ProcId| t.standby.contains(q) && !pre_standby.contains(q) ==>
            spec_grant_ok(pre, q, t)
    }
    &&& forall|p: ProcId, slot: (LocationId, ItemId)|
        pre.procs.contains_key(p) && post.procs.contains_key(p)
        && map_slot_bytes(post.procs[p].reservations, slot) > map_slot_bytes(pre.procs[p].reservations, slot)
            ==> pre.is_current(p)
    &&& forall|t: u64| post.tasks.contains_key(t)
        && (!pre.tasks.contains_key(t) || pre.tasks[t].st == SpecTaskState::Free)
        && post.tasks[t].st == SpecTaskState::Run
            ==> match post.tasks[t].owner_proc {
                Some(p) => pre.is_current(p),
                None => true,
            }
}

/// S3 `HandsOver` in `StorageSafety.tla`: handover/TS-reset preserves all carried state.
pub open spec fn spec_hands_over_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    (spec_handover(pre, post) || spec_ts_reset(pre, post)) ==> same_carried(pre, post)
}

/// S5 `RetiredStep` in `StorageSafety.tla`: retiring an epoch drops all its tensor retainers.
pub open spec fn spec_retired_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    forall|d: DeploymentId, e: EpochId|
        pre.dep_of(d).epochs.contains(e)
        && !post.dep_of(d).epochs.contains(e)
        && (post.dep_of(d).claim == pre.dep_of(d).claim || !pre.dep_of(d).published.contains(e)) ==>
            forall|id: (TensorKey, LocationId), r: Retainer|
                post.tensors.contains_key(id) && #[trigger] post.tensors[id].retainers.contains(r)
                    ==> !(r.0 == d && r.2 == e)
}

/// S6 `PriorityStep` in `StorageSafety.tla`: only a highest-priority queued task starts a chunk.
pub open spec fn spec_priority_order_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    forall|t: u64|
        post.tasks.contains_key(t)
        && !(pre.tasks.contains_key(t) && pre.tasks[t].inflight)
        && post.tasks[t].inflight ==>
            forall|u: u64| pre.task_queued(u) ==> pre.tasks[u].prio <= pre.tasks[t].prio
}

/// `SessionScoped` in `StorageSafety.tla`: a session opens only for a head connected before the
/// step that serves the session's deployment, while that deployment holds a claim whose epochs
/// include the session's epoch.
pub open spec fn spec_session_scoped_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    forall|k: SessionId| #[trigger] post.sessions.contains_key(k) && !pre.sessions.contains_key(k) ==> {
        let h = post.sessions[k].0;
        &&& pre.heads.contains_key(h)
        &&& pre.heads[h].1
        &&& pre.heads[h].0 == k.0
        &&& pre.dep_of(k.0).claim > 0
        &&& pre.dep_of(k.0).epochs.contains(k.1)
    }
}

// ===========================================================================
// 3. Pure Spec Proofs: Initiation, Quota Monotonicity, Induction, and S1–S6
// ===========================================================================

pub(crate) proof fn lemma_worker_res_values_finite(
    s: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
    scope: ScopeId,
    epoch: EpochId,
    item: ItemId,
)
    requires
        s.procs.dom().finite(),
    ensures
        s.worker_res_values(d, g, scope, epoch, item).finite(),
{
    let slot = (g, item);
    let ps = s.procs.dom().filter(|p: ProcId|
        s.procs[p].lifecycle == ProcLifecycle::Connected
        && s.procs[p].identity.deployment == d
        && s.procs[p].identity.scope == scope
        && s.procs[p].epoch == epoch
        && s.procs[p].reservations.contains_key(slot)
        && s.procs[p].reservations[slot] > 0);
    vstd::set_lib::lemma_len_subset(ps, s.procs.dom());
    lemma_map_finite(ps, |p: ProcId| s.procs[p].reservations[slot]);
}

pub(crate) proof fn lemma_finite_product_union_worker_keys(
    s: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
)
    requires
        s.proc_inv(),
        s.dep_and_quota_inv(),
    ensures
        s.worker_keys(d, g).finite(),
        s.ts_keys(g).finite(),
        s.storages_of(d, g).finite(),
{
}

pub(crate) proof fn lemma_worker_keys_iff(
    s: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
    k: (ScopeId, EpochId, ItemId),
)
    ensures
        s.worker_keys(d, g).contains(k) <==> s.worker_res(d, g, k.0, k.1, k.2) > 0,
{
    let vs = s.worker_res_values(d, g, k.0, k.1, k.2);
    let slot = (g, k.2);
    let r = (d, k.0, k.1);
    if s.worker_keys(d, g).contains(k) {
        if s.worker_proc_keys(d, g).contains(k) {
            let p_sets = s.dep_connected_procs(d).map(|p: ProcId| s.proc_res_keys(p, g));
            let ps = choose|ps: Set<(ScopeId, EpochId, ItemId)>| p_sets.contains(ps) && ps.contains(k);
            let p = choose|p: ProcId| s.dep_connected_procs(d).contains(p) && ps == s.proc_res_keys(p, g);
            let sl_filt = s.procs[p].reservations.dom()
                .filter(|sl: (LocationId, ItemId)| sl.0 == g && s.procs[p].reservations[sl] > 0);
            assert(s.proc_res_keys(p, g).contains(k));
            let sl = choose|sl: (LocationId, ItemId)|
                s.procs[p].reservations.dom().contains(sl)
                && sl.0 == g && s.procs[p].reservations[sl] > 0
                && (s.procs[p].identity.scope, s.procs[p].epoch, sl.1) == k;
            assert(sl == slot);
            let v = s.procs[p].reservations[slot];
            let p_filt = s.procs.dom().filter(|pp: ProcId|
                s.procs[pp].lifecycle == ProcLifecycle::Connected
                && s.procs[pp].identity.deployment == d
                && s.procs[pp].identity.scope == k.0
                && s.procs[pp].epoch == k.1
                && s.procs[pp].reservations.contains_key(slot)
                && s.procs[pp].reservations[slot] > 0);
            assert(p_filt.contains(p));
            assert(p_filt.map(|pp: ProcId| s.procs[pp].reservations[slot]).contains(v));
            assert(vs.contains(v));
            lemma_set_max_nat_member(vs, v);
        } else {
            assert(s.worker_lost_keys(d, g).contains(k));
            let l_sets = s.dep_lost_retainers(d).map(|rr: Retainer| s.lost_res_keys(rr, g));
            let ls = choose|ls: Set<(ScopeId, EpochId, ItemId)>| l_sets.contains(ls) && ls.contains(k);
            let rr = choose|rr: Retainer| s.dep_lost_retainers(d).contains(rr) && ls == s.lost_res_keys(rr, g);
            assert(s.lost_res_keys(rr, g).contains(k));
            let sl = choose|sl: (LocationId, ItemId)|
                s.lost[rr].dom().contains(sl)
                && sl.0 == g && s.lost[rr][sl] > 0
                && (rr.1, rr.2, sl.1) == k;
            assert(rr == r && sl == slot);
            let v = s.lost[r][slot];
            assert(vs.contains(v));
            lemma_set_max_nat_member(vs, v);
        }
    }
    if s.worker_res(d, g, k.0, k.1, k.2) > 0 {
        assert(!vs.is_empty());
        lemma_set_max_nat_in_set(vs);
        let mv = set_max_nat(vs);
        if s.lost.contains_key(r) && s.lost[r].contains_key(slot) && s.lost[r][slot] > 0 {
            assert(s.dep_lost_retainers(d).contains(r));
            assert(s.lost_res_slots(r, g).contains(slot));
            assert(s.lost_res_keys(r, g).contains(k));
            assert(s.dep_lost_retainers(d).map(|rr: Retainer| s.lost_res_keys(rr, g)).contains(s.lost_res_keys(r, g)));
            assert(s.worker_lost_keys(d, g).contains(k));
        } else {
            let p = choose|p: ProcId|
                s.procs.dom().contains(p)
                && s.procs[p].lifecycle == ProcLifecycle::Connected
                && s.procs[p].identity.deployment == d
                && s.procs[p].identity.scope == k.0
                && s.procs[p].epoch == k.1
                && s.procs[p].reservations.contains_key(slot)
                && s.procs[p].reservations[slot] > 0;
            assert(s.dep_connected_procs(d).contains(p));
            assert(s.proc_res_slots(p, g).contains(slot));
            assert(s.proc_res_keys(p, g).contains(k));
            assert(s.dep_connected_procs(d).map(|pp: ProcId| s.proc_res_keys(pp, g)).contains(s.proc_res_keys(p, g)));
            assert(s.worker_proc_keys(d, g).contains(k));
        }
    }
}

/// Usage comparison helper: when storages, worker_res, and ts_res are pointwise `<=`,
/// total `usage(d, g)` is `<=`.
pub(crate) proof fn lemma_usage_monotone(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
)
    requires
        pre.proc_inv(),
        pre.dep_and_quota_inv(),
        post.proc_inv(),
        post.dep_and_quota_inv(),
        post.storages_of(d, g).subset_of(pre.storages_of(d, g)),
        forall|s: StorageId| post.storages_of(d, g).contains(s) ==>
            post.storages[s].size <= pre.storages[s].size,
        forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res(d, g, sc, ep, it) <= pre.worker_res(d, g, sc, ep, it),
        post.ts_keys(g).subset_of(pre.ts_keys(g)),
        forall|it: ItemId| post.ts_keys(g).contains(it) ==>
            post.ts.res[(g, it)] <= pre.ts.res[(g, it)],
    ensures
        post.usage(d, g) <= pre.usage(d, g),
{
    lemma_set_sum_subset_le(
        post.storages_of(d, g),
        pre.storages_of(d, g),
        |s: StorageId| post.storages[s].size,
        |s: StorageId| pre.storages[s].size,
    );
    assert(post.worker_keys(d, g).subset_of(pre.worker_keys(d, g))) by {
        assert forall|k: (ScopeId, EpochId, ItemId)| post.worker_keys(d, g).contains(k)
        implies pre.worker_keys(d, g).contains(k) by {
            lemma_worker_keys_iff(post, d, g, k);
            lemma_worker_keys_iff(pre, d, g, k);
            assert(post.worker_res(d, g, k.0, k.1, k.2) <= pre.worker_res(d, g, k.0, k.1, k.2));
        };
    };
    lemma_set_sum_subset_le(
        post.worker_keys(d, g),
        pre.worker_keys(d, g),
        |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
        |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
    );
    lemma_set_sum_subset_le(
        post.ts_keys(g),
        pre.ts_keys(g),
        |it: ItemId| post.ts.res[(g, it)],
        |it: ItemId| pre.ts.res[(g, it)],
    );
}

pub(crate) proof fn lemma_worker_res_le_if_values_bound(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
    sc: ScopeId,
    ep: EpochId,
    it: ItemId,
)
    requires
        pre.procs.dom().finite(),
        post.procs.dom().finite(),
        forall|v: nat| post.worker_res_values(d, g, sc, ep, it).contains(v) ==>
            exists|w: nat| pre.worker_res_values(d, g, sc, ep, it).contains(w) && v <= w,
    ensures
        post.worker_res(d, g, sc, ep, it) <= pre.worker_res(d, g, sc, ep, it),
{
    lemma_worker_res_values_finite(pre, d, g, sc, ep, it);
    lemma_worker_res_values_finite(post, d, g, sc, ep, it);
    let pv = pre.worker_res_values(d, g, sc, ep, it);
    let qv = post.worker_res_values(d, g, sc, ep, it);
    assert forall|v: nat| qv.contains(v) implies v <= set_max_nat(pv) by {
        let w = choose|w: nat| pv.contains(w) && v <= w;
        lemma_set_max_nat_member(pv, w);
    };
    lemma_set_max_nat_bound(qv, set_max_nat(pv));
}

pub(crate) proof fn lemma_same_usage_if_same_res_and_sto(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
)
    requires
        pre.proc_inv(),
        pre.dep_and_quota_inv(),
        post.proc_inv(),
        post.dep_and_quota_inv(),
        post.storages_of(d, g) =~= pre.storages_of(d, g),
        forall|s: StorageId| post.storages_of(d, g).contains(s) ==>
            post.storages[s].size == pre.storages[s].size,
        forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res_values(d, g, sc, ep, it) =~= pre.worker_res_values(d, g, sc, ep, it),
        post.ts.res == pre.ts.res,
    ensures
        post.usage(d, g) == pre.usage(d, g),
{
    lemma_usage_monotone(pre, post, d, g);
    lemma_usage_monotone(post, pre, d, g);
}

/// Usage frame for a step that keeps every reservation: the lost and Transfer Server
/// reservations are unchanged, every process connected after the step was connected before it
/// with the same identity, epoch and reservations, and `d`'s storages at `g` only shrink.
pub(crate) proof fn lemma_usage_le_frame(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
)
    requires
        pre.proc_inv(),
        pre.dep_and_quota_inv(),
        post.proc_inv(),
        post.dep_and_quota_inv(),
        post.lost == pre.lost,
        post.ts.res == pre.ts.res,
        forall|s: StorageId| #[trigger] post.storages_of(d, g).contains(s) ==>
            pre.storages_of(d, g).contains(s) && post.storages[s].size <= pre.storages[s].size,
        forall|p: ProcId| #[trigger] post.procs.contains_key(p)
            && post.procs[p].lifecycle == ProcLifecycle::Connected ==> {
                &&& pre.procs.contains_key(p)
                &&& pre.procs[p].lifecycle == ProcLifecycle::Connected
                &&& pre.procs[p].identity == post.procs[p].identity
                &&& pre.procs[p].epoch == post.procs[p].epoch
                &&& pre.procs[p].reservations == post.procs[p].reservations
            },
    ensures
        post.usage(d, g) <= pre.usage(d, g),
{
    assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
        post.worker_res(d, g, sc, ep, it) <= pre.worker_res(d, g, sc, ep, it)
    by {
        assert forall|v: nat| post.worker_res_values(d, g, sc, ep, it).contains(v)
        implies exists|w: nat| pre.worker_res_values(d, g, sc, ep, it).contains(w) && v <= w by {
            let slot = (g, it);
            let r = (d, sc, ep);
            if post.lost.contains_key(r) && post.lost[r].contains_key(slot) && post.lost[r][slot] == v {
                assert(pre.worker_res_values(d, g, sc, ep, it).contains(v));
            } else {
                // `v` is the reservation of a process connected after the step, which held the
                // same reservation, connected, before it.
                let q = choose|q: ProcId|
                    post.procs.dom().contains(q)
                    && post.procs[q].lifecycle == ProcLifecycle::Connected
                    && post.procs[q].identity.deployment == d
                    && post.procs[q].identity.scope == sc
                    && post.procs[q].epoch == ep
                    && post.procs[q].reservations.contains_key(slot)
                    && post.procs[q].reservations[slot] == v;
                let pre_ps = pre.procs.dom().filter(|p: ProcId|
                    pre.procs[p].lifecycle == ProcLifecycle::Connected
                    && pre.procs[p].identity.deployment == d
                    && pre.procs[p].identity.scope == sc
                    && pre.procs[p].epoch == ep
                    && pre.procs[p].reservations.contains_key(slot)
                    && pre.procs[p].reservations[slot] > 0);
                assert(pre_ps.contains(q));
                assert(pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot]).contains(v));
                assert(pre.worker_res_values(d, g, sc, ep, it).contains(v));
            }
        };
        lemma_worker_res_le_if_values_bound(pre, post, d, g, sc, ep, it);
    };
    assert(post.storages_of(d, g).subset_of(pre.storages_of(d, g)));
    assert(post.ts_keys(g) =~= pre.ts_keys(g)) by {
        assert(post.ts_key_slots(g) =~= pre.ts_key_slots(g));
    };
    lemma_usage_monotone(pre, post, d, g);
}

/// Initiation: `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: DeviceStorageSpec)
    requires
        spec_init(s),
    ensures
        s.spec_inv(),
{
    assert forall|d: DeploymentId, g: LocationId| s.gpu_locations.contains(g) implies s.fits(d, g) by {};
}

/// Safety implication: `spec_inv(s)` implies all state safety invariants S1, S2 (`OneWriter`,
/// `PublishedReadable`), S3 (`ReservedLive`), and S4 (`TaskEnd`).
pub proof fn lemma_spec_inv_implies_safety(s: DeviceStorageSpec)
    requires
        s.spec_inv(),
    ensures
        s.quota_bound(),
        s.one_writer(),
        s.reserved_live(),
        s.task_end(),
        forall|d: DeploymentId| #[trigger] s.deployments.contains_key(d) ==>
            s.deployments[d].published.disjoint(s.deployments[d].private_epochs()),
{
    assert forall|d: DeploymentId| #[trigger] s.deployments.contains_key(d) implies
        s.deployments[d].published.disjoint(s.deployments[d].private_epochs()) by {
        let dep = s.deployments[d];
        assert(dep.published.subset_of(dep.epochs));
        assert(dep.epochs.disjoint(dep.discarded));
    };
    assert forall|id: (TensorKey, LocationId)| #[trigger] s.tensors.contains_key(id) implies
        forall|p1: ProcId, p2: ProcId|
            s.tensors[id].wrote.contains(p1)
            && s.tensors[id].wrote.contains(p2)
            && s.procs.contains_key(p1) && s.procs[p1].alive
            && s.procs.contains_key(p2) && s.procs[p2].alive
                ==> p1 == p2
    by {
        assert forall|p1: ProcId, p2: ProcId|
            s.tensors[id].wrote.contains(p1)
            && s.tensors[id].wrote.contains(p2)
            && s.procs.contains_key(p1) && s.procs[p1].alive
            && s.procs.contains_key(p2) && s.procs[p2].alive
        implies p1 == p2 by {
            assert(s.tensors[id].writer == Some(p1));
            assert(s.tensors[id].writer == Some(p2));
        };
    };
}

/// Helper lemma: `spec_dropped` + `spec_settled` preserves `tensor_inv` and shrinks `storages_of`.
pub(crate) proof fn lemma_drop_settle_preserves_tensor_inv(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    gone: spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool,
)
    requires
        pre.spec_inv(),
        post.procs == pre.procs,
        spec_dropped(pre.tensors, post.tensors, gone),
        spec_settled(pre.storages, post.tensors, post.storages),
    ensures
        post.tensor_inv(),
        forall|d: DeploymentId, g: LocationId|
            post.storages_of(d, g).subset_of(pre.storages_of(d, g))
            && (forall|s: StorageId| post.storages_of(d, g).contains(s) ==>
                post.storages[s].size == pre.storages[s].size),
{
    lemma_drop_settle_tensor_inv(pre, post, gone);
    assert forall|d: DeploymentId, g: LocationId|
        post.storages_of(d, g).subset_of(pre.storages_of(d, g))
    by {
        assert forall|s: StorageId| post.storages_of(d, g).contains(s)
        implies pre.storages_of(d, g).contains(s) by {
            assert(post.storages[s] == pre.storages[s]);
        };
    };
}

/// `spec_dropped` + `spec_settled` keeps `tensor_inv`: every copy left keeps its storage, which
/// the settle keeps unchanged, and a retained storage the settle keeps holds a copy. The storages
/// left are some of those before, unchanged.
pub(crate) proof fn lemma_drop_settle_tensor_inv(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    gone: spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool,
)
    requires
        pre.tensor_inv(),
        post.procs == pre.procs,
        spec_dropped(pre.tensors, post.tensors, gone),
        spec_settled(pre.storages, post.tensors, post.storages),
    ensures
        post.tensor_inv(),
        forall|s: StorageId| #[trigger] post.storages.contains_key(s) ==>
            pre.storages.contains_key(s) && post.storages[s] == pre.storages[s],
{
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
        &&& pre.tensors.contains_key(id)
        &&& post.tensors[id].retainers.subset_of(pre.tensors[id].retainers)
        &&& post.storages.contains_key(post.tensors[id].storage)
        &&& post.storages[post.tensors[id].storage] == pre.storages[post.tensors[id].storage]
    } by {
        assert(pre.tensors.contains_key(id));
        assert(pre.storages.contains_key(post.tensors[id].storage));
    };
    assert forall|id: (TensorKey, LocationId), id2: (TensorKey, LocationId)|
        #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors.contains_key(id2)
        && id2 != id && post.tensors[id].access == TensorAccess::Private
    implies post.tensors[id2].storage != post.tensors[id].storage by {
        assert(pre.tensors.contains_key(id) && pre.tensors.contains_key(id2));
    };
    assert(post.tensor_inv());
}

pub(crate) proof fn lemma_step_claim_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    claimant: ClaimantId,
    scopes: Set<ScopeId>,
    epoch: EpochId,
    retire: Set<EpochId>,
)
    requires
        pre.spec_inv(),
        spec_claim(pre, post, head, claimant, scopes, epoch, retire),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let d = pre.heads[head].0;
    let dep0 = pre.dep_of(d);
    let held = dep0.head == Some(head);
    let trial = dep0.epochs.difference(dep0.published);
    let retired = if held { retire } else { retire.union(trial.remove(epoch)) };
    let dep1 = post.deployments[d];
    let named_now = dep1.named_scopes(epoch);
    let gone = gone_claim(d, retired, epoch, named_now);

    lemma_drop_settle_preserves_tensor_inv(pre, post, gone);
    vstd::set_lib::lemma_len_subset(post.limits.dom(), pre.limits.dom());
    vstd::set_lib::lemma_len_subset(post.lost.dom(), pre.lost.dom());
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.task_inv());
    assert(post.reserved_live());

    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res(dd, g, sc, ep, it) <= pre.worker_res(dd, g, sc, ep, it)
        by {
            assert forall|v: nat| post.worker_res_values(dd, g, sc, ep, it).contains(v)
            implies exists|w: nat| pre.worker_res_values(dd, g, sc, ep, it).contains(w) && v <= w by {
                let slot = (g, it);
                let r = (dd, sc, ep);
                if post.lost.contains_key(r) && post.lost[r].contains_key(slot) && post.lost[r][slot] == v {
                    assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot) && pre.lost[r][slot] == v);
                    assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                } else {
                    assert(pre.procs == post.procs);
                    assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                }
            };
            lemma_worker_res_le_if_values_bound(pre, post, dd, g, sc, ep, it);
        };
        lemma_usage_monotone(pre, post, dd, g);
        assert forall|e: EpochId|
            #[trigger] post.limits.contains_key((dd, g, e)) && post.limits[(dd, g, e)] > 0
        implies post.usage(dd, g) <= post.limits[(dd, g, e)] by {
            assert(pre.limits.contains_key((dd, g, e)));
            assert(pre.fits(dd, g));
        };
    };

    assert(spec_scoped_step(pre, post)) by {
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
            let t = post.tensors[id];
            let pre_ret = if pre.tensors.contains_key(id) { pre.tensors[id].retainers } else { Set::empty() };
            let pre_writer = if pre.tensors.contains_key(id) { pre.tensors[id].writer } else { None };
            let pre_standby = if pre.tensors.contains_key(id) { pre.tensors[id].standby } else { Set::empty() };
            &&& forall|r: Retainer| t.retainers.contains(r) && !pre_ret.contains(r) ==>
                exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, t)
            &&& match t.writer {
                Some(w) => t.writer != pre_writer ==> spec_grant_ok(pre, w, t),
                None => true,
            }
            &&& forall|q: ProcId| t.standby.contains(q) && !pre_standby.contains(q) ==>
                spec_grant_ok(pre, q, t)
        } by {
            assert(pre.tensors.contains_key(id));
        };
    };

    assert(spec_retired_step(pre, post)) by {
        assert forall|dd: DeploymentId, e: EpochId|
            pre.dep_of(dd).epochs.contains(e)
            && !post.dep_of(dd).epochs.contains(e)
            && (post.dep_of(dd).claim == pre.dep_of(dd).claim || !pre.dep_of(dd).published.contains(e))
        implies forall|id: (TensorKey, LocationId), r: Retainer|
            post.tensors.contains_key(id) && #[trigger] post.tensors[id].retainers.contains(r)
                ==> !(r.0 == dd && r.2 == e)
        by {
            assert(dd == d);
            assert(e != epoch);
            if held {
                assert(retired.contains(e));
            } else {
                assert(!dep0.published.contains(e));
                assert(trial.contains(e));
                assert(retired.contains(e));
            }
        };
    };
}

pub(crate) proof fn lemma_step_unclaim_or_keep_weights_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        (exists|h: HeadId, ep: EpochId, scopes: Set<ScopeId>| spec_unclaim(pre, post, h, ep, scopes))
        || (exists|h: HeadId, eps: Set<EpochId>, kex: Set<TensorKey>| spec_keep_weights(pre, post, h, eps, kex)),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    if exists|h: HeadId, ep: EpochId, scopes: Set<ScopeId>| spec_unclaim(pre, post, h, ep, scopes) {
        let (h, ep, scopes) = choose|h: HeadId, ep: EpochId, scopes: Set<ScopeId>|
            spec_unclaim(pre, post, h, ep, scopes);
        let d = pre.heads[h].0;
        let gone = gone_unclaim(d, ep, scopes);
        lemma_drop_settle_preserves_tensor_inv(pre, post, gone);
    } else {
        let (h, eps, kex) = choose|h: HeadId, eps: Set<EpochId>, kex: Set<TensorKey>|
            spec_keep_weights(pre, post, h, eps, kex);
        let d = pre.heads[h].0;
        let gone = gone_keep_weights(d, eps, kex);
        lemma_drop_settle_preserves_tensor_inv(pre, post, gone);
    }
    assert(post.dep_and_quota_inv());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res(dd, g, sc, ep, it) <= pre.worker_res(dd, g, sc, ep, it)
        by {
            assert forall|v: nat| post.worker_res_values(dd, g, sc, ep, it).contains(v)
            implies exists|w: nat| pre.worker_res_values(dd, g, sc, ep, it).contains(w) && v <= w by {
                let slot = (g, it);
                let r = (dd, sc, ep);
                if post.lost.contains_key(r) && post.lost[r].contains_key(slot) && post.lost[r][slot] == v {
                    assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot) && pre.lost[r][slot] == v);
                    assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                } else {
                    assert(pre.procs == post.procs);
                    assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                }
            };
            lemma_worker_res_le_if_values_bound(pre, post, dd, g, sc, ep, it);
        };
        lemma_usage_monotone(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

/// Freeing a process's pending allocations keeps the invariant: no tensor lies in them, and a
/// quota only shrinks.
pub(crate) proof fn lemma_drop_allocated_preserves(pre: DeviceStorageSpec, proc_id: ProcId)
    requires
        pre.spec_inv(),
    ensures
        (DeviceStorageSpec { storages: spec_drop_allocated(pre.storages, proc_id), ..pre }).spec_inv(),
{
    let post = DeviceStorageSpec { storages: spec_drop_allocated(pre.storages, proc_id), ..pre };
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
        pre.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    // Every copy lies in a retained storage, which the drop keeps.
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies
        post.storages.contains_key(post.tensors[id].storage)
    by {
        assert(pre.storages[pre.tensors[id].storage].state == StorageState::Retained);
    };
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

pub(crate) proof fn lemma_step_disconnect_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
)
    requires
        pre.spec_inv(),
        spec_disconnect_proc(pre, post, proc_id),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let mid = DeviceStorageSpec { storages: spec_drop_allocated(pre.storages, proc_id), ..pre };
    lemma_drop_allocated_preserves(pre, proc_id);
    lemma_step_close_preserves(mid, post, proc_id);
}

pub(crate) proof fn lemma_step_close_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
)
    requires
        pre.spec_inv(),
        spec_close_proc(pre, post, proc_id),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let st = pre.procs[proc_id];
    let d0 = st.identity.deployment;
    let ret = pre.retainer_of(proc_id);
    let keep = pre.dep_of(d0).epochs.contains(st.epoch) && !pre.weights_only.contains((d0, st.epoch));
    if keep {
        let old_lost = if pre.lost.contains_key(ret) { pre.lost[ret] } else { Map::empty() };
        let dom_u = old_lost.dom().union(st.reservations.dom());
        assert(dom_u.finite());
        if post.lost.contains_key(ret) {
            vstd::set_lib::lemma_len_subset(post.lost[ret].dom(), dom_u);
        }
    }
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());

    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res(dd, g, sc, ep, it) <= pre.worker_res(dd, g, sc, ep, it)
        by {
            assert forall|v: nat| post.worker_res_values(dd, g, sc, ep, it).contains(v)
            implies exists|w: nat| pre.worker_res_values(dd, g, sc, ep, it).contains(w) && v <= w by {
                let slot = (g, it);
                let r = (dd, sc, ep);
                if post.lost.contains_key(r) && post.lost[r].contains_key(slot) && post.lost[r][slot] == v {
                    if r == ret && keep {
                        let old_lost = if pre.lost.contains_key(ret) { pre.lost[ret] } else { Map::empty() };
                        if v == map_slot_bytes(old_lost, slot) && v > 0 {
                            assert(pre.lost.contains_key(ret) && pre.lost[ret].contains_key(slot));
                            assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                        } else {
                            assert(v == map_slot_bytes(st.reservations, slot));
                            assert(st.reservations.contains_key(slot) && st.reservations[slot] == v);
                            let pre_ps = pre.procs.dom().filter(|p: ProcId|
                                pre.procs[p].lifecycle == ProcLifecycle::Connected
                                && pre.procs[p].identity.deployment == dd
                                && pre.procs[p].identity.scope == sc
                                && pre.procs[p].epoch == ep
                                && pre.procs[p].reservations.contains_key(slot)
                                && pre.procs[p].reservations[slot] > 0);
                            assert(pre_ps.contains(proc_id));
                            assert(pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot]).contains(v));
                            assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                        }
                    } else {
                        assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                    }
                } else {
                    let q = choose|q: ProcId|
                        post.procs.dom().contains(q)
                        && post.procs[q].lifecycle == ProcLifecycle::Connected
                        && post.procs[q].identity.deployment == dd
                        && post.procs[q].identity.scope == sc
                        && post.procs[q].epoch == ep
                        && post.procs[q].reservations.contains_key(slot)
                        && post.procs[q].reservations[slot] == v;
                    assert(q != proc_id);
                    let pre_ps = pre.procs.dom().filter(|p: ProcId|
                        pre.procs[p].lifecycle == ProcLifecycle::Connected
                        && pre.procs[p].identity.deployment == dd
                        && pre.procs[p].identity.scope == sc
                        && pre.procs[p].epoch == ep
                        && pre.procs[p].reservations.contains_key(slot)
                        && pre.procs[p].reservations[slot] > 0);
                    assert(pre_ps.contains(q));
                    assert(pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot]).contains(v));
                    assert(pre.worker_res_values(dd, g, sc, ep, it).contains(v));
                }
            };
            lemma_worker_res_le_if_values_bound(pre, post, dd, g, sc, ep, it);
        };
        lemma_usage_monotone(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

pub(crate) proof fn lemma_step_put_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    puts: Map<(TensorKey, LocationId), SpecPut>,
)
    requires
        pre.spec_inv(),
        spec_put(pre, post, proc_id, puts),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let d = pre.procs[proc_id].identity.deployment;
    let ret = pre.retainer_of(proc_id);
    let ps = spec_put_storages(pre.storages, puts);

    // A put's storage is an allocation pending for `proc_id`, so no copy lay in it before.
    assert forall|id: (TensorKey, LocationId), id2: (TensorKey, LocationId)|
        #[trigger] puts.contains_key(id) && #[trigger] pre.tensors.contains_key(id2)
    implies pre.tensors[id2].storage != puts[id].storage by {
        assert(spec_put_fits(pre, proc_id, id, puts[id]));
        assert(pre.storages[pre.tensors[id2].storage].state == StorageState::Retained);
    };

    // A copy a put places (a new key, or a read-only key `proc_id` does not see) lies in its
    // put's storage; every other copy keeps its retained storage, which no put names.
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
        let t = post.tensors[id];
        &&& pre.storages.contains_key(t.storage)
        &&& ps.contains_key(t.storage)
        &&& ps[t.storage] == SpecStorage { state: StorageState::Retained, ..pre.storages[t.storage] }
        &&& pre.storages[t.storage].location == id.1
        &&& pre.storages[t.storage].owner == t.publisher.0
        &&& t.offset + t.len <= pre.storages[t.storage].size
        &&& post.storages.contains_key(t.storage)
        &&& post.storages[t.storage] == ps[t.storage]
    } by {
        let t = post.tensors[id];
        if puts.contains_key(id) && (!pre.tensors.contains_key(id) || !pre.sees(proc_id, pre.tensors[id])) {
            assert(spec_put_fits(pre, proc_id, id, puts[id]));
            assert(t.storage == puts[id].storage);
            assert(t.offset == puts[id].offset && t.len == puts[id].len);
            assert(t.publisher.0 == d);
            assert(puts.contains_key(id) && puts[id].storage == t.storage);
            assert(ps[t.storage] == SpecStorage { state: StorageState::Retained, ..pre.storages[t.storage] });
        } else {
            assert(pre.tensors.contains_key(id));
            assert(t.storage == pre.tensors[id].storage);
            assert(t.publisher == pre.tensors[id].publisher);
            assert(t.offset == pre.tensors[id].offset && t.len == pre.tensors[id].len);
            assert(pre.storages[t.storage].state == StorageState::Retained);
            assert forall|id2: (TensorKey, LocationId)| #[trigger] puts.contains_key(id2) implies
                puts[id2].storage != t.storage by {};
            assert(ps[t.storage] == pre.storages[t.storage]);
        }
        assert(ps.contains_key(t.storage));
        assert(post.storages.contains_key(t.storage));
        assert(post.storages[t.storage] == ps[t.storage]);
    };

    // An exclusive copy lies alone in its storage.
    assert forall|id: (TensorKey, LocationId), id2: (TensorKey, LocationId)|
        #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors.contains_key(id2)
        && id2 != id && post.tensors[id].access == TensorAccess::Private
    implies post.tensors[id2].storage != post.tensors[id].storage by {
        let placed = puts.contains_key(id) && (!pre.tensors.contains_key(id) || !pre.sees(proc_id, pre.tensors[id]));
        let placed2 = puts.contains_key(id2) && (!pre.tensors.contains_key(id2) || !pre.sees(proc_id, pre.tensors[id2]));
        if placed && placed2 {
            assert(!pre.tensors.contains_key(id));
            assert(puts[id].access == TensorAccess::Private);
        } else if placed {
            assert(pre.tensors.contains_key(id2));
        } else if placed2 {
            assert(pre.tensors.contains_key(id));
        } else {
            assert(pre.tensors.contains_key(id) && pre.tensors.contains_key(id2));
        }
    };

    // The retainers and the writers of the copies are those of `proc_id`'s deployment.
    assert forall|id: (TensorKey, LocationId), r: Retainer|
        #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors[id].retainers.contains(r)
    implies r.0 == post.tensors[id].publisher.0 by {
        if puts.contains_key(id) && pre.tensors.contains_key(id) {
            assert(pre.tensors[id].publisher.0 == d);
        }
    };
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies
        !post.tensors[id].retainers.is_empty()
    by {
        assert(post.tensors[id].retainers.contains(ret) || pre.tensors[id].retainers == post.tensors[id].retainers);
    };

    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
        pre.storages.contains_key(s)
        && post.storages[s].location == pre.storages[s].location
        && post.storages[s].owner == pre.storages[s].owner
        && post.storages[s].size == pre.storages[s].size
    by {};
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());

    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };

    assert(spec_scoped_step(pre, post)) by {
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) && puts.contains_key(id)
        implies spec_grant_ok(pre, proc_id, post.tensors[id]) by {};
        assert forall|id: (TensorKey, LocationId), r: Retainer|
            #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors[id].retainers.contains(r)
            && !(if pre.tensors.contains_key(id) { pre.tensors[id].retainers } else { Set::empty() }).contains(r)
        implies exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, post.tensors[id])
        by {
            assert(puts.contains_key(id));
            assert(r == ret);
            assert(pre.procs.contains_key(proc_id) && pre.retainer_of(proc_id) == r && spec_grant_ok(pre, proc_id, post.tensors[id]));
        };
    };
}

pub(crate) proof fn lemma_step_get_or_promote_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        (exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode| spec_get(pre, post, p, ks, m))
        || (exists|p: ProcId, ids: Set<(TensorKey, LocationId)>| spec_promote(pre, post, p, ids))
        || (exists|p: ProcId, ks: Set<TensorKey>| spec_release_write(pre, post, p, ks)),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.task_inv());
    assert(post.reserved_live());

    if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode| spec_get(pre, post, p, ks, m) {
        let (p, ks, m) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode|
            spec_get(pre, post, p, ks, m);
        let found = ks.filter(|id: (TensorKey, LocationId)|
            pre.tensors.contains_key(id) && pre.sees(p, pre.tensors[id]));
        assert(post.tensor_inv()) by {
            assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
                let t = post.tensors[id];
                &&& t.retainers.finite()
                &&& !t.retainers.is_empty()
                &&& forall|r: Retainer| #[trigger] t.retainers.contains(r) ==> r.0 == t.publisher.0
                &&& post.storages.contains_key(t.storage)
                &&& post.storages[t.storage].location == id.1
                &&& (t.access == TensorAccess::Shared ==> t.writer.is_none() && t.standby.is_empty())
                &&& match t.writer {
                    Some(w) => post.procs.contains_key(w) && !t.standby.contains(w),
                    None => true,
                }
                &&& t.standby.finite()
                &&& forall|q: ProcId| #[trigger] t.standby.contains(q) ==> post.procs.contains_key(q)
                &&& t.wrote.finite()
                &&& forall|q: ProcId| #[trigger] t.wrote.contains(q) ==>
                    post.procs.contains_key(q)
                    && (post.procs[q].alive ==> t.writer == Some(q))
            } by {
                let t0 = pre.tensors[id];
                let t = post.tensors[id];
                if found.contains(id) {
                    assert(t0.publisher.0 == pre.procs[p].identity.deployment);
                    if m == GetMode::Write && t0.access == TensorAccess::Private {
                        assert forall|q: ProcId| #[trigger] t.wrote.contains(q) && post.procs[q].alive
                        implies t.writer == Some(q) by {
                            if q != p {
                                assert(t0.wrote.contains(q));
                                assert(t0.writer == Some(q));
                                if !(pre.procs.contains_key(q) && pre.procs[q].shoot == ShootState::Done) {
                                    let f_ids = found.filter(|fid: (TensorKey, LocationId)|
                                        pre.tensors.contains_key(fid)
                                        && pre.tensors[fid].access == TensorAccess::Private
                                        && match pre.tensors[fid].writer {
                                            Some(w) => w != p
                                                && !(pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Done),
                                            None => false,
                                        });
                                    assert(f_ids.contains(id));
                                    assert(pre.write_victims(p, found).contains(q));
                                }
                                assert(pre.procs[q].shoot == ShootState::Done);
                                assert(!pre.procs[q].alive);
                            }
                        };
                    }
                }
            };
        };
        assert(spec_scoped_step(pre, post)) by {
            assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
                let t = post.tensors[id];
                let pre_ret = pre.tensors[id].retainers;
                let pre_writer = pre.tensors[id].writer;
                let pre_standby = pre.tensors[id].standby;
                &&& forall|r: Retainer| t.retainers.contains(r) && !pre_ret.contains(r) ==>
                    exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, t)
                &&& match t.writer {
                    Some(w) => t.writer != pre_writer ==> spec_grant_ok(pre, w, t),
                    None => true,
                }
                &&& forall|q: ProcId| t.standby.contains(q) && !pre_standby.contains(q) ==>
                    spec_grant_ok(pre, q, t)
            } by {
                if found.contains(id) {
                    assert(spec_grant_ok(pre, p, post.tensors[id]));
                    assert forall|r: Retainer|
                        post.tensors[id].retainers.contains(r) && !pre.tensors[id].retainers.contains(r)
                    implies exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, post.tensors[id])
                    by {
                        assert(r == pre.retainer_of(p));
                    };
                }
            };
        };
    } else if exists|p: ProcId, ids: Set<(TensorKey, LocationId)>| spec_promote(pre, post, p, ids) {
        let (p, ids) = choose|p: ProcId, ids: Set<(TensorKey, LocationId)>|
            spec_promote(pre, post, p, ids);
        // A promoted copy is exclusive (`p` stands by for it), and its previous writer, other
        // than `p`, is shot down, so it is not alive.
        assert forall|id: (TensorKey, LocationId), q: ProcId|
            #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors[id].wrote.contains(q)
        implies post.procs.contains_key(q) && (post.procs[q].alive ==> post.tensors[id].writer == Some(q)) by {
            let t0 = pre.tensors[id];
            if ids.contains(id) && q != p {
                assert(t0.wrote.contains(q));
                if post.procs[q].alive && t0.writer == Some(q) {
                    let f_ids = ids.filter(|fid: (TensorKey, LocationId)| match pre.tensors[fid].writer {
                        Some(w) => w != p && !(pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Done),
                        None => false,
                    });
                    if !(pre.procs.contains_key(q) && pre.procs[q].shoot == ShootState::Done) {
                        assert(f_ids.contains(id));
                        assert(spec_promote_victims(pre, p, ids).contains(q));
                    }
                }
            }
        };
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) && ids.contains(id)
        implies pre.tensors[id].access == TensorAccess::Private by {
            assert(pre.tensors[id].standby.contains(p));
        };
        assert(post.tensor_inv());
        assert(spec_scoped_step(pre, post)) by {
            assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) && ids.contains(id)
            implies spec_grant_ok(pre, p, post.tensors[id]) by {};
        };
    } else {
        assert(post.tensor_inv());
        assert(spec_scoped_step(pre, post));
    }

    // The step keeps every storage and every reservation, so it keeps every usage.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

pub(crate) proof fn lemma_step_reserve_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    gpu: LocationId,
    limit: Option<nat>,
    items: Map<ItemId, nat>,
)
    requires
        pre.spec_inv(),
        spec_reserve(pre, post, proc_id, gpu, limit, items),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let st = pre.procs[proc_id];
    let d0 = st.identity.deployment;
    let ret = pre.retainer_of(proc_id);
    assert(pre.deployments.contains_key(d0)) by {
        assert(pre.is_current(proc_id));
        if !pre.deployments.contains_key(d0) {
            assert(pre.dep_of(d0).claim == 0);
        }
    };
    lemma_map_finite(items.dom(), |it: ItemId| (gpu, it));
    let u = st.reservations.dom().union(items.dom().map(|it: ItemId| (gpu, it)));
    vstd::set_lib::lemma_len_subset(post.procs[proc_id].reservations.dom(), u);
    if post.lost.contains_key(ret) {
        vstd::set_lib::lemma_len_subset(post.lost[ret].dom(), pre.lost[ret].dom());
    }
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());

    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        if dd == d0 && g == gpu {
            assert(post.fits(d0, gpu));
        } else {
            assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
            assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
                post.worker_res_values(dd, g, sc, ep, it) =~= pre.worker_res_values(dd, g, sc, ep, it)
            by {
                let slot = (g, it);
                let r = (dd, sc, ep);
                if g != gpu {
                    assert(map_slot_bytes(post.procs[proc_id].reservations, slot)
                        == map_slot_bytes(pre.procs[proc_id].reservations, slot));
                    let pre_ps = pre.procs.dom().filter(|p: ProcId|
                        pre.procs[p].lifecycle == ProcLifecycle::Connected
                        && pre.procs[p].identity.deployment == dd
                        && pre.procs[p].identity.scope == sc
                        && pre.procs[p].epoch == ep
                        && pre.procs[p].reservations.contains_key(slot)
                        && pre.procs[p].reservations[slot] > 0);
                    let post_ps = post.procs.dom().filter(|p: ProcId|
                        post.procs[p].lifecycle == ProcLifecycle::Connected
                        && post.procs[p].identity.deployment == dd
                        && post.procs[p].identity.scope == sc
                        && post.procs[p].epoch == ep
                        && post.procs[p].reservations.contains_key(slot)
                        && post.procs[p].reservations[slot] > 0);
                    assert(post_ps =~= pre_ps);
                    assert(post_ps.map(|p: ProcId| post.procs[p].reservations[slot])
                        =~= pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot])) by {
                        assert forall|p: ProcId| pre_ps.contains(p) implies
                            post.procs[p].reservations[slot] == pre.procs[p].reservations[slot] by {};
                    };
                    if pre.lost.contains_key(r) && pre.lost[r].contains_key(slot) {
                        if r == ret {
                            let kept = pre.lost[ret].remove_keys(
                                pre.lost[ret].dom().filter(|sl: (LocationId, ItemId)|
                                    sl.0 == gpu && items.contains_key(sl.1)));
                            assert(kept.contains_key(slot));
                            assert(!kept.dom().is_empty());
                        }
                        assert(post.lost.contains_key(r) && post.lost[r].contains_key(slot));
                        assert(post.lost[r][slot] == pre.lost[r][slot]);
                    }
                    if post.lost.contains_key(r) && post.lost[r].contains_key(slot) {
                        assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot));
                        assert(post.lost[r][slot] == pre.lost[r][slot]);
                    }
                } else {
                    assert(dd != d0);
                    let pre_ps = pre.procs.dom().filter(|p: ProcId|
                        pre.procs[p].lifecycle == ProcLifecycle::Connected
                        && pre.procs[p].identity.deployment == dd
                        && pre.procs[p].identity.scope == sc
                        && pre.procs[p].epoch == ep
                        && pre.procs[p].reservations.contains_key(slot)
                        && pre.procs[p].reservations[slot] > 0);
                    let post_ps = post.procs.dom().filter(|p: ProcId|
                        post.procs[p].lifecycle == ProcLifecycle::Connected
                        && post.procs[p].identity.deployment == dd
                        && post.procs[p].identity.scope == sc
                        && post.procs[p].epoch == ep
                        && post.procs[p].reservations.contains_key(slot)
                        && post.procs[p].reservations[slot] > 0);
                    assert(post_ps =~= pre_ps);
                    assert(post_ps.map(|p: ProcId| post.procs[p].reservations[slot])
                        =~= pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot])) by {
                        assert forall|p: ProcId| pre_ps.contains(p) implies
                            post.procs[p].reservations[slot] == pre.procs[p].reservations[slot] by {
                            assert(p != proc_id);
                        };
                    };
                }
            };
            lemma_same_usage_if_same_res_and_sto(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };
}

pub(crate) proof fn lemma_step_ts_reserve_or_reset_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        (exists|g: LocationId, items: Map<ItemId, nat>| spec_ts_reserve(pre, post, g, items))
        || spec_ts_reset(pre, post),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
{
    if exists|g: LocationId, items: Map<ItemId, nat>| spec_ts_reserve(pre, post, g, items) {
        let (gpu, items) = choose|g: LocationId, items: Map<ItemId, nat>|
            spec_ts_reserve(pre, post, g, items);
        lemma_map_finite(items.dom(), |it: ItemId| (gpu, it));
        let u = pre.ts.res.dom().union(items.dom().map(|it: ItemId| (gpu, it)));
        vstd::set_lib::lemma_len_subset(post.ts.res.dom(), u);
        assert(post.dep_and_quota_inv());
        assert(post.proc_inv());
        assert(post.tensor_inv());
        assert(post.task_inv());
        assert(post.reserved_live()) by {
            assert forall|slot: (LocationId, ItemId)|
                #[trigger] post.ts.res.contains_key(slot) && post.ts.res[slot] > 0
            implies post.ts.conn by {
                assert(post.ts.res.dom().contains(slot));
                assert(!post.ts.res.dom().is_empty());
            };
        };
        assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
        implies post.fits(dd, g) by {
            if g == gpu {
                assert(post.fits(dd, gpu));
            } else {
                assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
                assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
                    post.worker_res_values(dd, g, sc, ep, it) =~= pre.worker_res_values(dd, g, sc, ep, it)
                by {};
                assert(post.ts_keys(g) =~= pre.ts_keys(g)) by {
                    assert(post.ts.res.dom().filter(|slot: (LocationId, ItemId)| slot.0 == g && post.ts.res[slot] > 0)
                        =~= pre.ts.res.dom().filter(|slot: (LocationId, ItemId)| slot.0 == g && pre.ts.res[slot] > 0));
                };
                assert forall|it: ItemId| post.ts_keys(g).contains(it) implies
                    post.ts.res[(g, it)] == pre.ts.res[(g, it)] by {};
                lemma_usage_monotone(pre, post, dd, g);
                assert(pre.fits(dd, g));
            }
        };
    } else {
        assert(post.dep_and_quota_inv());
        assert(post.proc_inv());
        assert(post.tensor_inv());
        assert(post.task_inv());
        assert(post.reserved_live()) by {
            assert forall|slot: (LocationId, ItemId)|
                #[trigger] post.ts.res.contains_key(slot) && post.ts.res[slot] > 0
            implies post.ts.conn by {
                assert(post.ts.res.dom().contains(slot));
                assert(!post.ts.res.dom().is_empty());
            };
        };
        assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
        implies post.fits(dd, g) by {
            assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
            assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
                post.worker_res_values(dd, g, sc, ep, it) =~= pre.worker_res_values(dd, g, sc, ep, it)
            by {};
            assert(post.ts_keys(g) =~= Set::<ItemId>::empty());
            lemma_usage_monotone(pre, post, dd, g);
            assert(pre.fits(dd, g));
        };
    }
}

pub(crate) proof fn lemma_step_misc_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        (exists|h: HeadId, d: DeploymentId| spec_head_connect(pre, post, h, d))
        || (exists|h: HeadId| spec_head_disconnect(pre, post, h))
        || (exists|h: HeadId| spec_claim_wait(pre, post, h))
        || (exists|h: HeadId, eps: Set<EpochId>| spec_publish(pre, post, h, eps))
        || (exists|p: ProcId, id: ProcIdentity, ep: EpochId, c: nat| spec_launch_proc(pre, post, p, id, ep, c))
        || (exists|p: ProcId| spec_connect_proc(pre, post, p))
        || (exists|p: ProcId| spec_proc_died(pre, post, p))
        || (exists|p: ProcId| spec_shoot_done(pre, post, p))
        || (exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_get_wait(pre, post, p, ks))
        || (exists|p: ProcId, ids: Set<(TensorKey, LocationId)>| spec_promote_wait(pre, post, p, ids))
        || (exists|t: u64, op: Option<ProcId>, oh: Option<HeadId>, reg: Set<(TensorKey, LocationId)>, pr: nat, dl: bool, ch: nat|
            spec_submit_task(pre, post, t, op, oh, reg, pr, dl, ch))
        || (exists|t: u64| spec_start_chunk(pre, post, t))
        || (exists|t: u64| spec_end_chunk(pre, post, t))
        || (exists|t: u64| spec_ts_report(pre, post, t))
        || spec_handover(pre, post),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res_values(dd, g, sc, ep, it) =~= pre.worker_res_values(dd, g, sc, ep, it)
        by {
            let slot = (g, it);
            let pre_ps = pre.procs.dom().filter(|p: ProcId|
                pre.procs[p].lifecycle == ProcLifecycle::Connected
                && pre.procs[p].identity.deployment == dd
                && pre.procs[p].identity.scope == sc
                && pre.procs[p].epoch == ep
                && pre.procs[p].reservations.contains_key(slot)
                && pre.procs[p].reservations[slot] > 0);
            let post_ps = post.procs.dom().filter(|p: ProcId|
                post.procs[p].lifecycle == ProcLifecycle::Connected
                && post.procs[p].identity.deployment == dd
                && post.procs[p].identity.scope == sc
                && post.procs[p].epoch == ep
                && post.procs[p].reservations.contains_key(slot)
                && post.procs[p].reservations[slot] > 0);
            assert(post_ps =~= pre_ps);
            assert(post_ps.map(|p: ProcId| post.procs[p].reservations[slot])
                =~= pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot])) by {
                assert forall|p: ProcId| pre_ps.contains(p) implies
                    post.procs[p].reservations[slot] == pre.procs[p].reservations[slot] by {};
            };
        };
        if spec_handover(pre, post) {
            assert(post.ts_keys(g) =~= Set::<ItemId>::empty());
            lemma_usage_monotone(pre, post, dd, g);
        } else {
            lemma_same_usage_if_same_res_and_sto(pre, post, dd, g);
        }
        assert(pre.fits(dd, g));
    };
}

/// Inductive step theorem: `spec_inv(pre) && spec_next(pre, post)` preserves `spec_inv`
/// and satisfies all action safety properties S2 (`Scoped`), S3 (`HandsOver`), S5 (`Retired`),
/// and S6 (`PriorityOrder`).
pub proof fn lemma_spec_next_preserves_inv_and_safety(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        spec_next(pre, post),
    ensures
        post.spec_inv(),
        post.quota_bound(),
        post.one_writer(),
        post.reserved_live(),
        post.task_end(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
        spec_session_scoped_step(pre, post),
{
    if exists|h: HeadId, cl: ClaimantId, scopes: Set<ScopeId>, ep: EpochId, ret: Set<EpochId>|
        spec_claim(pre, post, h, cl, scopes, ep, ret)
    {
        let (h, cl, scopes, ep, ret) = choose|h: HeadId, cl: ClaimantId, scopes: Set<ScopeId>, ep: EpochId, ret: Set<EpochId>|
            spec_claim(pre, post, h, cl, scopes, ep, ret);
        lemma_step_claim_preserves(pre, post, h, cl, scopes, ep, ret);
    } else if (exists|h: HeadId, ep: EpochId, scopes: Set<ScopeId>| spec_unclaim(pre, post, h, ep, scopes))
        || (exists|h: HeadId, eps: Set<EpochId>, kex: Set<TensorKey>| spec_keep_weights(pre, post, h, eps, kex))
    {
        lemma_step_unclaim_or_keep_weights_preserves(pre, post);
    } else if exists|p: ProcId| spec_disconnect_proc(pre, post, p) {
        let p = choose|p: ProcId| spec_disconnect_proc(pre, post, p);
        lemma_step_disconnect_preserves(pre, post, p);
    } else if exists|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>| spec_put(pre, post, p, puts) {
        let (p, puts) = choose|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>| spec_put(pre, post, p, puts);
        lemma_step_put_preserves(pre, post, p, puts);
    } else if (exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode| spec_get(pre, post, p, ks, m))
        || (exists|p: ProcId, ids: Set<(TensorKey, LocationId)>| spec_promote(pre, post, p, ids))
        || (exists|p: ProcId, ks: Set<TensorKey>| spec_release_write(pre, post, p, ks))
    {
        lemma_step_get_or_promote_preserves(pre, post);
    } else if exists|p: ProcId, g: LocationId, lim: Option<nat>, items: Map<ItemId, nat>|
        spec_reserve(pre, post, p, g, lim, items)
    {
        let (p, g, lim, items) = choose|p: ProcId, g: LocationId, lim: Option<nat>, items: Map<ItemId, nat>|
            spec_reserve(pre, post, p, g, lim, items);
        lemma_step_reserve_preserves(pre, post, p, g, lim, items);
    } else if (exists|g: LocationId, items: Map<ItemId, nat>| spec_ts_reserve(pre, post, g, items))
        || spec_ts_reset(pre, post)
    {
        lemma_step_ts_reserve_or_reset_preserves(pre, post);
    } else if exists|p: ProcId, sto: StorageId, loc: LocationId, b: nat| spec_allocate(pre, post, p, sto, loc, b) {
        let (p, sto, loc, b) = choose|p: ProcId, sto: StorageId, loc: LocationId, b: nat| spec_allocate(pre, post, p, sto, loc, b);
        lemma_step_allocate_preserves(pre, post, p, sto, loc, b);
    } else if exists|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b) {
        let (sto, b) = choose|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b);
        lemma_step_allocated_preserves(pre, post, sto, b);
    } else if exists|sto: StorageId| spec_unallocate(pre, post, sto) {
        let sto = choose|sto: StorageId| spec_unallocate(pre, post, sto);
        lemma_step_unallocate_preserves(pre, post, sto);
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks) {
        let (p, ks) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks);
        lemma_step_retain_preserves(pre, post, p, ks);
    } else if exists|p: ProcId| spec_fenced(pre, post, p) {
        let p = choose|p: ProcId| spec_fenced(pre, post, p);
        lemma_step_fenced_preserves(pre, post, p);
    } else if exists|p: ProcId| spec_shoot_failed(pre, post, p) {
        let p = choose|p: ProcId| spec_shoot_failed(pre, post, p);
        lemma_step_shoot_failed_preserves(pre, post, p);
    } else if exists|h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>| spec_move_begin(pre, post, h, ts) {
        let (h, ts) = choose|h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>| spec_move_begin(pre, post, h, ts);
        lemma_step_move_begin_preserves(pre, post, h, ts);
    } else if exists|src: StorageId, tgt: StorageId, b: nat| spec_relocate(pre, post, src, tgt, b) {
        let (src, tgt, b) = choose|src: StorageId, tgt: StorageId, b: nat| spec_relocate(pre, post, src, tgt, b);
        lemma_step_relocate_preserves(pre, post, src, tgt, b);
    } else if (exists|h: HeadId, e: EpochId, g: u64, c: nat| spec_open_session(pre, post, h, e, g, c))
        || (exists|h: HeadId, k: SessionId| spec_close_session(pre, post, h, k))
        || (exists|k: SessionId| spec_session_end(pre, post, k))
    {
        lemma_step_sessions_preserves(pre, post);
    } else if exists|ps: Set<ProcId>, hs: Set<HeadId>| spec_prune(pre, post, ps, hs) {
        let (ps, hs) = choose|ps: Set<ProcId>, hs: Set<HeadId>| spec_prune(pre, post, ps, hs);
        lemma_step_prune_preserves(pre, post, ps, hs);
    } else if exists|p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, srcs: Set<TensorId>|
        spec_derive(pre, post, p, sto, k, loc, b, srcs)
    {
        let (p, sto, k, loc, b, srcs) = choose|p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, srcs: Set<TensorId>|
            spec_derive(pre, post, p, sto, k, loc, b, srcs);
        lemma_step_derive_preserves(pre, post, p, sto, k, loc, b, srcs);
    } else if exists|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b) {
        let (sto, b) = choose|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b);
        lemma_step_derived_preserves(pre, post, sto, b);
    } else {
        lemma_step_misc_preserves(pre, post);
    }
    lemma_spec_inv_implies_safety(post);
    lemma_next_session_scoped(pre, post);
}

/// S7 `SessionScoped`: only `OpenSession` adds a session, which it opens for a connected head of
/// the session's deployment under that deployment's current claim, for an epoch the claim holds;
/// every other step keeps the sessions or ends or closes some.
pub(crate) proof fn lemma_next_session_scoped(pre: DeviceStorageSpec, post: DeviceStorageSpec)
    requires
        spec_next(pre, post),
    ensures
        spec_session_scoped_step(pre, post),
{
    if exists|h: HeadId, e: EpochId, g: u64, c: nat| spec_open_session(pre, post, h, e, g, c) {
        let (h, e, generation, c) = choose|h: HeadId, e: EpochId, g: u64, c: nat|
            spec_open_session(pre, post, h, e, g, c);
        let k0 = (pre.heads[h].0, e, generation);
        assert forall|k: SessionId| #[trigger] post.sessions.contains_key(k) && !pre.sessions.contains_key(k)
        implies {
            let hh = post.sessions[k].0;
            &&& pre.heads.contains_key(hh)
            &&& pre.heads[hh].1
            &&& pre.heads[hh].0 == k.0
            &&& pre.dep_of(k.0).claim > 0
            &&& pre.dep_of(k.0).epochs.contains(k.1)
        } by {
            assert(k == k0);
        };
    } else if exists|h: HeadId| spec_head_disconnect(pre, post, h) {
        let h = choose|h: HeadId| spec_head_disconnect(pre, post, h);
        assert(post.sessions.dom() =~= pre.sessions.dom());
    } else if exists|h: HeadId, k: SessionId| spec_close_session(pre, post, h, k) {
        let (h, k) = choose|h: HeadId, k: SessionId| spec_close_session(pre, post, h, k);
        assert(post.sessions.dom() =~= pre.sessions.dom());
    } else if exists|k: SessionId| spec_session_end(pre, post, k) {
        let k = choose|k: SessionId| spec_session_end(pre, post, k);
        assert(post.sessions.dom().subset_of(pre.sessions.dom()));
    } else if exists|p: ProcId| spec_fenced(pre, post, p) {
        let p = choose|p: ProcId| spec_fenced(pre, post, p);
        let mid = choose|mid: DeviceStorageSpec|
            spec_proc_died(pre, mid, p) && #[trigger] spec_shoot_done(mid, post, p);
        assert(post.sessions == pre.sessions);
    } else {
        assert(post.sessions == pre.sessions);
    }
}

// ---------------------------------------------------------------------------
// Steps of the allocations, retention, fences, moves, sessions and pruning
// ---------------------------------------------------------------------------

pub(crate) proof fn lemma_step_allocate_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    storage: StorageId,
    location: LocationId,
    bytes: nat,
)
    requires
        pre.spec_inv(),
        spec_allocate(pre, post, proc_id, storage, location, bytes),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let d = pre.procs[proc_id].identity.deployment;
    // Every storage before keeps its record; the new one is pending, so it holds no copy.
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies
        s != storage && post.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    // The quota of `d` at `location` holds the new storage by the action's guard; every other
    // usage is unchanged.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        if dd != d || g != location {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(s != storage);
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };
}

pub(crate) proof fn lemma_step_allocated_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storage: StorageId,
    observed: nat,
)
    requires
        pre.spec_inv(),
        spec_allocated(pre, post, storage, observed),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let d = pre.storages[storage].owner;
    let loc = pre.storages[storage].location;
    // The allocation stays pending at its location for its owner; no copy lies in it.
    assert(post.storages.contains_key(storage));
    assert(post.storages[storage].owner == d);
    assert(post.storages[storage].location == loc);
    assert(post.storages[storage].state != StorageState::Retained);
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
        pre.storages.contains_key(s) && (s != storage ==> post.storages[s] == pre.storages[s])
    by {};
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies post.storages.contains_key(s) by {};
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies
        pre.tensors[id].storage != storage
    by {};
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    // The quota of the owner at the location holds the observed size by the action's guard;
    // every other usage is unchanged.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        if dd != d || g != loc {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(s != storage);
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };
}

pub(crate) proof fn lemma_step_unallocate_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storage: StorageId,
)
    requires
        pre.spec_inv(),
        spec_unallocate(pre, post, storage),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    // No copy lies in a pending allocation, so freeing it keeps every copy's storage.
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies
        pre.tensors[id].storage != storage
    by {};
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
        pre.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

pub(crate) proof fn lemma_step_derive_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    storage: StorageId,
    key: TensorKey,
    location: LocationId,
    bytes: nat,
    sources: Set<TensorId>,
)
    requires
        pre.spec_inv(),
        spec_derive(pre, post, proc_id, storage, key, location, bytes, sources),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let d = pre.procs[proc_id].identity.deployment;
    // Every storage before keeps its record; the new one is pending, so it holds no copy.
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies
        s != storage && post.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    // The quota of `d` at `location` holds the new storage by the action's guard; every other
    // usage is unchanged.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        if dd != d || g != location {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(s != storage);
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };
}

pub(crate) proof fn lemma_step_derived_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storage: StorageId,
    observed: Option<nat>,
)
    requires
        pre.spec_inv(),
        spec_derived(pre, post, storage, observed),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let st = pre.storages[storage];
    let p = match st.state {
        StorageState::Allocating(StorageHolder::Derive(q)) => q,
        _ => 0,
    };
    let key = match st.derive {
        Some((k, _)) => k,
        None => arbitrary(),
    };
    let x = (key, st.location);
    // No copy lies in a pending storage.
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies
        pre.tensors[id].storage != storage
    by {};
    if post.storages == pre.storages.remove(storage) && spec_only_storages(pre, post) {
        // The derivation failed: its storage is freed, nothing else changes.
        assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
            pre.storages.contains_key(s) && post.storages[s] == pre.storages[s]
        by {};
        assert(post.dep_and_quota_inv());
        assert(post.proc_inv());
        assert(post.tensor_inv());
        assert(post.task_inv());
        assert(post.reserved_live());
        assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
        implies post.fits(dd, g) by {
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        };
    } else {
        // The derivation publishes: its key lies, read-only, in its storage, retained at the
        // observed size; every other copy and storage keeps its record.
        let b = match observed {
            Some(b) => b,
            None => 0,
        };
        let t = spec_derived_tensor(pre, storage, p);
        assert(spec_derive_ok(pre, storage, b));
        assert(post.tensors == pre.tensors.insert(x, t));
        assert(!pre.tensors.contains_key(x));
        let r = pre.retainer_of(p);
        assert(t.retainers =~= set![r]);
        assert(r.0 == t.publisher.0);
        assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) && s != storage implies
            pre.storages.contains_key(s) && post.storages[s] == pre.storages[s]
        by {};
        assert(post.storages[storage].state == StorageState::Retained);
        assert(post.storages[storage].location == st.location);
        assert(post.storages[storage].owner == st.owner);
        assert(post.storages[storage].size == b);
        assert(post.dep_and_quota_inv());
        assert(post.proc_inv());
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) && id != x implies
            post.tensors[id] == pre.tensors[id] && pre.tensors.contains_key(id)
            && post.tensors[id].storage != storage
        by {};
        assert forall|s: StorageId| #[trigger] post.storages.contains_key(s)
            && post.storages[s].state == StorageState::Retained implies
            exists|id: (TensorKey, LocationId)|
                #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == s
        by {
            if s == storage {
                assert(post.tensors.contains_key(x) && post.tensors[x].storage == s);
            } else {
                let id = choose|id: (TensorKey, LocationId)|
                    #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s;
                assert(id != x);
                assert(post.tensors.contains_key(id) && post.tensors[id].storage == s);
            }
        };
        assert(post.tensor_inv());
        assert(post.task_inv());
        assert(post.reserved_live());
        assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
        implies post.fits(dd, g) by {
            if dd != st.owner || g != st.location {
                assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                    pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
                by {
                    assert(s != storage);
                };
                lemma_usage_le_frame(pre, post, dd, g);
                assert(pre.fits(dd, g));
            }
        };
        // The one retainer the step grants is the worker's, which reads what its epoch published.
        assert(pre.procs.contains_key(p));
        assert(spec_grant_ok(pre, p, t));
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
            let tt = post.tensors[id];
            let pre_ret = if pre.tensors.contains_key(id) { pre.tensors[id].retainers } else { Set::empty() };
            let pre_writer = if pre.tensors.contains_key(id) { pre.tensors[id].writer } else { None };
            let pre_standby = if pre.tensors.contains_key(id) { pre.tensors[id].standby } else { Set::empty() };
            &&& forall|rr: Retainer| tt.retainers.contains(rr) && !pre_ret.contains(rr) ==> (
                (exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == rr && spec_grant_ok(pre, q, tt))
                || spec_carried_retainer(pre, post, id, rr))
            &&& match tt.writer {
                Some(w) => tt.writer != pre_writer ==> spec_grant_ok(pre, w, tt),
                None => true,
            }
            &&& forall|q: ProcId| tt.standby.contains(q) && !pre_standby.contains(q) ==>
                spec_grant_ok(pre, q, tt)
        } by {
            if id == x {
                assert forall|rr: Retainer| post.tensors[id].retainers.contains(rr) implies
                    (exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == rr
                        && spec_grant_ok(pre, q, post.tensors[id]))
                by {
                    assert(rr == r);
                };
            }
        };
    }
}

/// Adding the retainer of process `p` to copies `p` sees keeps `tensor_inv`: a copy `p` sees is
/// published by `p`'s deployment, whose retainers it may hold, and nothing else of it changes.
pub(crate) proof fn lemma_retain_listed_tensor_inv(
    pre: DeviceStorageSpec,
    p: ProcId,
    listed: Set<(TensorKey, LocationId)>,
)
    requires
        pre.spec_inv(),
        pre.procs.contains_key(p),
        listed.subset_of(spec_get_found(pre, p, listed)),
    ensures
        (DeviceStorageSpec { tensors: spec_retain_listed(pre.tensors, pre.retainer_of(p), listed), ..pre }).tensor_inv(),
{
    let ret = pre.retainer_of(p);
    let post = DeviceStorageSpec { tensors: spec_retain_listed(pre.tensors, ret, listed), ..pre };
    assert forall|id: (TensorKey, LocationId)| #[trigger] listed.contains(id) implies
        pre.tensors.contains_key(id) && pre.tensors[id].publisher.0 == ret.0
    by {
        assert(spec_get_found(pre, p, listed).contains(id));
    };
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
        &&& pre.tensors.contains_key(id)
        &&& post.tensors[id] == SpecTensor { retainers: post.tensors[id].retainers, ..pre.tensors[id] }
        &&& pre.tensors[id].retainers.subset_of(post.tensors[id].retainers)
        &&& forall|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) ==>
            r.0 == pre.tensors[id].publisher.0
    } by {
        if listed.contains(id) {
            assert(pre.tensors[id].publisher.0 == ret.0);
        }
    };
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s)
        && post.storages[s].state == StorageState::Retained
    implies exists|id: (TensorKey, LocationId)|
        #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == s
    by {
        let id = choose|id: (TensorKey, LocationId)|
            #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s;
        assert(post.tensors.contains_key(id) && post.tensors[id].storage == s);
    };
    assert(post.tensor_inv());
}

pub(crate) proof fn lemma_step_retain_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
)
    requires
        pre.spec_inv(),
        spec_retain(pre, post, proc_id, keys),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let ret = pre.retainer_of(proc_id);
    let listed = spec_get_found(pre, proc_id, keys);
    let mid = DeviceStorageSpec { tensors: spec_retain_listed(pre.tensors, ret, listed), ..pre };
    assert(listed.subset_of(spec_get_found(pre, proc_id, listed)));
    lemma_retain_listed_tensor_inv(pre, proc_id, listed);
    lemma_drop_settle_tensor_inv(mid, post, gone_retain(ret, listed));

    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };

    // The only retainer the step adds is `proc_id`'s, on a copy it sees; writers and standbys
    // stay.
    assert(spec_scoped_step(pre, post)) by {
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
            &&& pre.tensors.contains_key(id)
            &&& post.tensors[id] == SpecTensor { retainers: post.tensors[id].retainers, ..pre.tensors[id] }
            &&& forall|r: Retainer| post.tensors[id].retainers.contains(r) && !pre.tensors[id].retainers.contains(r)
                ==> r == ret && listed.contains(id)
        } by {
            assert(mid.tensors.contains_key(id));
        };
        assert forall|id: (TensorKey, LocationId), r: Retainer|
            #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors[id].retainers.contains(r)
            && !pre.tensors[id].retainers.contains(r)
        implies exists|q: ProcId|
            pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, post.tensors[id])
        by {
            assert(listed.contains(id));
            assert(pre.procs.contains_key(proc_id) && pre.retainer_of(proc_id) == r
                && spec_grant_ok(pre, proc_id, post.tensors[id]));
        };
    };
}

pub(crate) proof fn lemma_step_fenced_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
)
    requires
        pre.spec_inv(),
        spec_fenced(pre, post, proc_id),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    // `Fenced(p)` is `Die(p)` followed by `ShootDone(p)`.
    let mid = choose|mid: DeviceStorageSpec|
        spec_proc_died(pre, mid, proc_id) && #[trigger] spec_shoot_done(mid, post, proc_id);
    assert(spec_proc_died(pre, mid, proc_id));
    lemma_step_misc_preserves(pre, mid);
    assert(spec_shoot_done(mid, post, proc_id));
    lemma_step_misc_preserves(mid, post);

    // The step only clears `proc_id` from the copies and keeps every reservation and task.
    assert(spec_scoped_step(pre, post)) by {
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
            &&& pre.tensors.contains_key(id)
            &&& post.tensors[id].retainers == pre.tensors[id].retainers
            &&& (post.tensors[id].writer.is_none() || post.tensors[id].writer == pre.tensors[id].writer)
            &&& post.tensors[id].standby.subset_of(pre.tensors[id].standby)
        } by {};
        assert forall|p: ProcId| #[trigger] post.procs.contains_key(p) implies
            post.procs[p].reservations == pre.procs[p].reservations
        by {};
    };
}

pub(crate) proof fn lemma_step_shoot_failed_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
)
    requires
        pre.spec_inv(),
        spec_shoot_failed(pre, post, proc_id),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    // Only `proc_id`'s shoot-down state changes, to one that is not `Done`.
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

pub(crate) proof fn lemma_step_move_begin_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>,
)
    requires
        pre.spec_inv(),
        spec_move_begin(pre, post, head, targets),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let d = pre.heads[head].0;
    // Every storage before keeps its record; each target is a new pending storage of `d`.
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies
        !targets.contains_key(s) && post.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) && !pre.storages.contains_key(s)
    implies
        post.storages[s].owner == d
        && post.storages[s].state == StorageState::Allocating(StorageHolder::Move)
    by {
        assert(targets.contains_key(s));
    };
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    // The quotas of `d` hold the targets by the action's guard; every other deployment's usage
    // is unchanged.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        if dd != d {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(pre.storages.contains_key(s));
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        } else {
            assert(spec_fits_at(post, d, g));
        }
    };
}

pub(crate) proof fn lemma_step_relocate_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    observed: nat,
)
    requires
        pre.spec_inv(),
        spec_relocate(pre, post, source, target, observed),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let d = pre.storages[target].owner;
    let loc = pre.storages[target].location;
    let from = pre.storages[source].location;

    // Every copy in `source` is a read-only copy of `d` at `from`; no copy lies in the pending
    // `target`.
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies {
        &&& pre.tensors[id].storage != target
        &&& pre.tensors[id].storage == source ==> {
            &&& id.1 == from
            &&& pre.tensors[id].access == TensorAccess::Shared
            &&& pre.tensors[id].publisher.0 == d
        }
    } by {};

    // The copies after the move: those not in `source`, and each copy of `source` keyed anew
    // at `loc`.
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies
        (pre.tensors.contains_key(id) && pre.tensors[id].storage != source)
        || (id.1 == loc && pre.tensors.contains_key((id.0, from)) && pre.tensors[(id.0, from)].storage == source)
    by {
        if !(pre.tensors.contains_key(id) && pre.tensors[id].storage != source) {
            let m = choose|m: (TensorKey, LocationId)|
                pre.tensors.contains_key(m) && pre.tensors[m].storage == source && spec_moved_id(m, loc) == id;
            assert(m.1 == from);
            assert(m == (id.0, from));
        }
    };
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id)
        && pre.tensors[id].storage != source
    implies post.tensors.contains_key(id) by {};
    assert forall|fid: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(fid)
        && pre.tensors[fid].storage == source
    implies !post.tensors.contains_key(fid) by {
        assert(fid.1 == from);
    };

    // The storages after the move: `source` is freed, `target` is retained at its observed size
    // when a copy moved into it, and every other storage keeps its record.
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies {
        &&& s != source
        &&& s == target ==> post.storages[s] == SpecStorage {
            size: observed,
            state: StorageState::Retained,
            ..pre.storages[target]
        }
        &&& s == target ==> exists|id: (TensorKey, LocationId)|
            #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == target
        &&& s != target ==> pre.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    } by {};
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && s != source && s != target
    implies post.storages.contains_key(s) by {};

    // Each copy's record, by where it comes from.
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
        let t = post.tensors[id];
        let fid = (id.0, from);
        if id.1 == loc && pre.tensors.contains_key(fid) && pre.tensors[fid].storage == source {
            if pre.tensors.contains_key(id) {
                &&& pre.tensors[id].storage != source
                &&& t == SpecTensor {
                    retainers: pre.tensors[id].retainers.union(pre.tensors[fid].retainers),
                    ..pre.tensors[id]
                }
            } else {
                &&& t == SpecTensor { storage: target, ..pre.tensors[fid] }
                &&& post.storages.contains_key(target)
            }
        } else {
            &&& pre.tensors.contains_key(id)
            &&& pre.tensors[id].storage != source
            &&& t == pre.tensors[id]
        }
    } by {
        let fid = (id.0, from);
        if id.1 == loc && pre.tensors.contains_key(fid) && pre.tensors[fid].storage == source {
            if pre.tensors.contains_key(id) {
                assert(pre.storages[pre.tensors[id].storage].location == loc);
            } else {
                assert(post.tensors[id].storage == target);
            }
        }
    };

    // Every copy lies in a retained storage of its publisher, within its size.
    assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
        let t = post.tensors[id];
        &&& !t.retainers.is_empty()
        &&& forall|r: Retainer| #[trigger] t.retainers.contains(r) ==> r.0 == t.publisher.0
        &&& post.storages.contains_key(t.storage)
        &&& post.storages[t.storage].location == id.1
        &&& post.storages[t.storage].state == StorageState::Retained
        &&& post.storages[t.storage].owner == t.publisher.0
        &&& t.offset + t.len <= post.storages[t.storage].size
    } by {
        let fid = (id.0, from);
        if id.1 == loc && pre.tensors.contains_key(fid) && pre.tensors[fid].storage == source {
            assert(pre.tensors[fid].publisher.0 == d);
            if pre.tensors.contains_key(id) {
                assert(pre.tensors[id].publisher.0 == d);
                assert(pre.tensors[id].storage != target);
                assert(post.storages.contains_key(pre.tensors[id].storage));
            } else {
                assert(pre.tensors[fid].offset + pre.tensors[fid].len <= pre.storages[source].size);
            }
        } else {
            assert(post.storages.contains_key(pre.tensors[id].storage));
        }
    };

    // An exclusive copy is one that did not move, alone in its storage before and after.
    assert forall|id: (TensorKey, LocationId), id2: (TensorKey, LocationId)|
        #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors.contains_key(id2)
        && id2 != id && post.tensors[id].access == TensorAccess::Private
    implies post.tensors[id2].storage != post.tensors[id].storage by {
        let fid = (id.0, from);
        let fid2 = (id2.0, from);
        if id.1 == loc && pre.tensors.contains_key(fid) && pre.tensors[fid].storage == source {
            assert(pre.tensors.contains_key(id));
        }
        assert(pre.tensors.contains_key(id) && pre.tensors[id].access == TensorAccess::Private);
        if !(id2.1 == loc && pre.tensors.contains_key(fid2) && pre.tensors[fid2].storage == source
            && !pre.tensors.contains_key(id2)) {
            assert(pre.tensors.contains_key(id2));
        }
    };

    // A retained storage after the move holds a copy.
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s)
        && post.storages[s].state == StorageState::Retained
    implies exists|id: (TensorKey, LocationId)|
        #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == s
    by {
        if s != target {
            let id = choose|id: (TensorKey, LocationId)|
                #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s;
            assert(post.tensors.contains_key(id));
            assert(post.tensors[id].storage == s);
        }
    };

    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());

    // The quota of `d` at `loc` holds `target` by the action's guard; elsewhere the storages
    // only shrink.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        if dd != d || g != loc {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(s != target);
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };

    // A retainer a copy gains is carried from the copy of its key the move took away.
    assert(spec_scoped_step(pre, post)) by {
        assert forall|id: (TensorKey, LocationId), r: Retainer|
            #[trigger] post.tensors.contains_key(id) && #[trigger] post.tensors[id].retainers.contains(r)
            && !(if pre.tensors.contains_key(id) { pre.tensors[id].retainers } else { Set::empty() }).contains(r)
        implies spec_carried_retainer(pre, post, id, r) by {
            let fid = (id.0, from);
            assert(pre.tensors.contains_key(fid));
            assert(pre.tensors[fid].retainers.contains(r));
            assert(!post.tensors.contains_key(fid));
        };
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) && !pre.tensors.contains_key(id)
        implies post.tensors[id].writer.is_none() && post.tensors[id].standby.is_empty() by {
            assert(pre.tensors.contains_key((id.0, from)));
        };
    };
}

pub(crate) proof fn lemma_step_sessions_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        (exists|h: HeadId, e: EpochId, g: u64, c: nat| spec_open_session(pre, post, h, e, g, c))
        || (exists|h: HeadId, k: SessionId| spec_close_session(pre, post, h, k))
        || (exists|k: SessionId| spec_session_end(pre, post, k)),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
        spec_session_scoped_step(pre, post),
{
    // A session step changes the sessions alone.
    assert(spec_only_sessions(pre, post));
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    if exists|h: HeadId, e: EpochId, g: u64, c: nat| spec_open_session(pre, post, h, e, g, c) {
        let (h, e, generation, c) = choose|h: HeadId, e: EpochId, g: u64, c: nat|
            spec_open_session(pre, post, h, e, g, c);
        let k0 = (pre.heads[h].0, e, generation);
        assert forall|k: SessionId| #[trigger] post.sessions.contains_key(k) && !pre.sessions.contains_key(k)
        implies {
            let hh = post.sessions[k].0;
            &&& pre.heads.contains_key(hh)
            &&& pre.heads[hh].1
            &&& pre.heads[hh].0 == k.0
            &&& pre.dep_of(k.0).claim > 0
            &&& pre.dep_of(k.0).epochs.contains(k.1)
        } by {
            assert(k == k0);
        };
    } else {
        assert(post.sessions.dom().subset_of(pre.sessions.dom()));
    }
}

pub(crate) proof fn lemma_step_prune_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    procs: Set<ProcId>,
    heads: Set<HeadId>,
)
    requires
        pre.spec_inv(),
        spec_prune(pre, post, procs, heads),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    // No copy names a process the step forgets, so every process a copy names stays.
    assert forall|id: (TensorKey, LocationId), q: ProcId|
        #[trigger] pre.tensors.contains_key(id) && #[trigger] procs.contains(q)
    implies !tensor_refers(pre.tensors[id], q) by {
        assert(spec_forgettable_proc(pre, q));
        assert(!pre.refers(pre.tensors[id], q));
    };
    assert forall|q: ProcId| #[trigger] post.procs.contains_key(q) implies
        pre.procs.contains_key(q) && post.procs[q] == pre.procs[q]
    by {};
    assert forall|id: (TensorKey, LocationId), q: ProcId|
        #[trigger] pre.tensors.contains_key(id) && pre.procs.contains_key(q) && #[trigger] tensor_refers(pre.tensors[id], q)
    implies post.procs.contains_key(q) by {
        if procs.contains(q) {
            assert(!tensor_refers(pre.tensors[id], q));
        }
    };
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    // A forgotten process is closed, so it reserves nothing.
    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}


} // verus!
