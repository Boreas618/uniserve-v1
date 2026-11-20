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

proof fn lemma_set_sum_empty<K>(f: spec_fn(K) -> nat)
    ensures
        set_sum(Set::<K>::empty(), f) == 0,
{
}

proof fn lemma_set_sum_remove<K>(s: Set<K>, x: K, f: spec_fn(K) -> nat)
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

pub(super) proof fn lemma_set_sum_insert<K>(s: Set<K>, x: K, f: spec_fn(K) -> nat)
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

pub(super) proof fn lemma_set_sum_eq<K>(s1: Set<K>, s2: Set<K>, f1: spec_fn(K) -> nat, f2: spec_fn(K) -> nat)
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

pub(super) proof fn lemma_set_sum_subset<K>(s1: Set<K>, s2: Set<K>, f: spec_fn(K) -> nat)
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

proof fn lemma_set_sum_le<K>(s: Set<K>, f1: spec_fn(K) -> nat, f2: spec_fn(K) -> nat)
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

proof fn lemma_set_sum_subset_le<K>(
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

proof fn lemma_set_sum_filter_pos<K>(s: Set<K>, f: spec_fn(K) -> nat)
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

pub(super) proof fn lemma_seq_nodup_to_set_finite<K>(s: Seq<K>)
    ensures
        s.to_set().finite(),
{
}

proof fn lemma_map_finite<A, B>(s: Set<A>, f: spec_fn(A) -> B)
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
}

/// Abstract storage record matching `sto[s]` in `DeviceStorage.tla`.
pub ghost struct SpecStorage {
    pub location: LocationId,
    pub size: nat,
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

pub(super) proof fn lemma_set_max_nat_member(s: Set<nat>, x: nat)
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

pub(super) proof fn lemma_set_max_nat_bound(s: Set<nat>, b: nat)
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

pub(super) proof fn lemma_set_max_nat_in_set(s: Set<nat>)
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
            #[trigger] self.tensors.contains_key(id)
            && (self.tensors[id].writer == Some(p) || self.tensors[id].standby.contains(p))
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
            None => 0u32,
        })
    }

    /// `StoragesOf(d, g)` in `DeviceStorage.tla`.
    pub open spec fn storages_of(self, d: DeploymentId, g: LocationId) -> Set<StorageId> {
        self.storages.dom().filter(|s: StorageId|
            self.storages[s].location == g
            && exists|id: (TensorKey, LocationId)|
                #[trigger] self.tensors.contains_key(id)
                && self.tensors[id].storage == s
                && exists|r: Retainer|
                    #[trigger] self.tensors[id].retainers.contains(r) && r.0 == d)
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
        &&& forall|s: StorageId| #[trigger] self.storages.contains_key(s) ==>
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

    /// Deployment & quota map finiteness + D4 (`published <= epochs`).
    pub open spec fn dep_and_quota_inv(self) -> bool {
        &&& self.deployments.dom().finite()
        &&& self.limits.dom().finite()
        &&& self.lost.dom().finite()
        &&& self.ts.res.dom().finite()
        &&& forall|d: DeploymentId| #[trigger] self.deployments.contains_key(d) ==>
            self.deployments[d].published.subset_of(self.deployments[d].epochs)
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
}

/// `Settle(tens)` in `DeviceStorage.tla`: drop storages with no retaining tensor.
pub open spec fn spec_settled(
    sto0: Map<StorageId, SpecStorage>,
    tens1: Map<(TensorKey, LocationId), SpecTensor>,
    sto1: Map<StorageId, SpecStorage>,
) -> bool {
    &&& forall|s: StorageId| #[trigger] sto1.contains_key(s) <==> (
        sto0.contains_key(s)
        && exists|id: (TensorKey, LocationId)|
            #[trigger] tens1.contains_key(id) && tens1[id].storage == s)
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
    }
}

/// `ClaimWait(h)` in `DeviceStorage.tla`: shoot down previous claim's victims.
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
            SpecDep { published: dep0.published.union(epochs), ..dep0 },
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

/// `Disconnect(p)` in `DeviceStorage.tla`.
pub open spec fn spec_disconnect_proc(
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
    }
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
}

/// `Put(p, {<<key, storage>>}, {<<storage, location, size>>})` in `DeviceStorage.tla`.
pub open spec fn spec_put(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    key: TensorKey,
    access: TensorAccess,
    storage: StorageId,
    location: LocationId,
    size: nat,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& !pre.storages.contains_key(storage)
    &&& {
        let st = pre.procs[proc_id];
        let d = st.identity.deployment;
        let ret = pre.retainer_of(proc_id);
        let id = (key, location);
        let creating = !pre.tensors.contains_key(id);
        let replacing = !creating && !pre.sees(proc_id, pre.tensors[id]);
        &&& (!creating ==> (
            pre.tensors[id].access == TensorAccess::Shared
            && access == TensorAccess::Shared
            && pre.tensors[id].publisher.0 == d
        ))
        &&& ((creating || replacing) && pre.gpu_locations.contains(location) ==>
            forall|e: EpochId|
                #[trigger] pre.limits.contains_key((d, location, e)) && pre.limits[(d, location, e)] > 0
                    ==> pre.usage(d, location) + size <= pre.limits[(d, location, e)])
        &&& (if creating {
            let new_t = SpecTensor {
                access,
                retainers: Set::empty().insert(ret),
                publisher: (d, st.epoch),
                writer: if access == TensorAccess::Private { Some(proc_id) } else { None },
                standby: Set::empty(),
                storage,
                wrote: if access == TensorAccess::Private { Set::empty().insert(proc_id) } else { Set::empty() },
            };
            &&& post.tensors == pre.tensors.insert(id, new_t)
            &&& post.storages == pre.storages.insert(storage, SpecStorage { location, size })
        } else if replacing {
            let t0 = pre.tensors[id];
            let new_t = SpecTensor {
                retainers: t0.retainers.insert(ret),
                publisher: (d, st.epoch),
                storage,
                ..t0
            };
            let sto_mid = pre.storages.insert(storage, SpecStorage { location, size });
            &&& post.tensors == pre.tensors.insert(id, new_t)
            &&& spec_settled(sto_mid, post.tensors, post.storages)
        } else {
            let t0 = pre.tensors[id];
            &&& post.tensors == pre.tensors.insert(id, SpecTensor { retainers: t0.retainers.insert(ret), ..t0 })
            &&& post.storages == pre.storages
        })
        &&& post.heads == pre.heads
        &&& post.deployments == pre.deployments
        &&& post.procs == pre.procs
        &&& post.limits == pre.limits
        &&& post.lost == pre.lost
        &&& post.weights_only == pre.weights_only
        &&& post.ts == pre.ts
        &&& post.tasks == pre.tasks
        &&& post.gpu_locations == pre.gpu_locations
    }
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

/// `GetWait(p, K)` in `DeviceStorage.tla`.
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
    }
}

/// `PromoteWait(p, id)` in `DeviceStorage.tla`.
pub open spec fn spec_promote_wait(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    key: TensorKey,
    location: LocationId,
) -> bool {
    let id = (key, location);
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& pre.tensors.contains_key(id)
    &&& pre.tensors[id].standby.contains(proc_id)
    &&& pre.sees(proc_id, pre.tensors[id])
    &&& match pre.tensors[id].writer {
        Some(w) => {
            &&& w != proc_id
            &&& !(pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Done)
            &&& !(pre.is_held(w) && pre.is_connected(w)
                && pre.procs[w].identity.scope != pre.procs[proc_id].identity.scope)
            &&& post.procs == Map::new(
                pre.procs.dom(),
                |q: ProcId| if q == w && pre.procs[q].shoot == ShootState::None {
                    SpecProc { shoot: ShootState::Killing, ..pre.procs[q] }
                } else {
                    pre.procs[q]
                })
        }
        None => false,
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
}

/// `Promote(p, id)` in `DeviceStorage.tla`.
pub open spec fn spec_promote(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    key: TensorKey,
    location: LocationId,
) -> bool {
    let id = (key, location);
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& pre.tensors.contains_key(id)
    &&& pre.tensors[id].standby.contains(proc_id)
    &&& pre.sees(proc_id, pre.tensors[id])
    &&& match pre.tensors[id].writer {
        Some(w) => w == proc_id || (pre.procs.contains_key(w) && pre.procs[w].shoot == ShootState::Done),
        None => true,
    }
    &&& {
        let t = pre.tensors[id];
        post.tensors == pre.tensors.insert(
            id,
            SpecTensor {
                writer: Some(proc_id),
                standby: t.standby.remove(proc_id),
                wrote: t.wrote.insert(proc_id),
                ..t
            },
        )
    }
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
    ||| exists|p: ProcId, k: TensorKey, acc: TensorAccess, sto: StorageId, loc: LocationId, sz: nat|
            spec_put(pre, post, p, k, acc, sto, loc, sz)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_get_wait(pre, post, p, ks)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode|
            spec_get(pre, post, p, ks, m)
    ||| exists|p: ProcId, k: TensorKey, loc: LocationId| spec_promote_wait(pre, post, p, k, loc)
    ||| exists|p: ProcId, k: TensorKey, loc: LocationId| spec_promote(pre, post, p, k, loc)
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
}

// ---------------------------------------------------------------------------
// Action-level safety properties S2 (`Scoped`), S3 (`HandsOver`), S5 (`Retired`), S6 (`PriorityOrder`)
// ---------------------------------------------------------------------------

/// `GrantOK(q, t)` in `StorageSafety.tla`: `q` is held and reads `t`.
pub open spec fn spec_grant_ok(s: DeviceStorageSpec, q: ProcId, t: SpecTensor) -> bool {
    s.is_held(q) && s.sees(q, t)
}

/// S2 `ScopedStep` in `StorageSafety.tla`.
pub open spec fn spec_scoped_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    &&& forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) ==> {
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

// ===========================================================================
// 3. Pure Spec Proofs: Initiation, Quota Monotonicity, Induction, and S1–S6
// ===========================================================================

pub(super) proof fn lemma_worker_res_values_finite(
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

pub(super) proof fn lemma_finite_product_union_worker_keys(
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

pub(super) proof fn lemma_worker_keys_iff(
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
proof fn lemma_usage_monotone(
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

proof fn lemma_worker_res_le_if_values_bound(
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

pub(super) proof fn lemma_same_usage_if_same_res_and_sto(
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

/// Initiation: `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: DeviceStorageSpec)
    requires
        spec_init(s),
    ensures
        s.spec_inv(),
{
    assert forall|d: DeploymentId, g: LocationId| s.gpu_locations.contains(g) implies s.fits(d, g) by {};
}

/// Safety implication: `spec_inv(s)` implies all state safety invariants S1, S2 (`OneWriter`),
/// S3 (`ReservedLive`), and S4 (`TaskEnd`).
pub proof fn lemma_spec_inv_implies_safety(s: DeviceStorageSpec)
    requires
        s.spec_inv(),
    ensures
        s.quota_bound(),
        s.one_writer(),
        s.reserved_live(),
        s.task_end(),
{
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
proof fn lemma_drop_settle_preserves_tensor_inv(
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
    vstd::set_lib::lemma_len_subset(post.tensors.dom(), pre.tensors.dom());
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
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
        assert(pre.tensors.contains_key(id));
        vstd::set_lib::lemma_len_subset(post.tensors[id].retainers, pre.tensors[id].retainers);
        assert(pre.storages.contains_key(post.tensors[id].storage));
        assert(post.storages.contains_key(post.tensors[id].storage));
    };
    assert forall|d: DeploymentId, g: LocationId|
        post.storages_of(d, g).subset_of(pre.storages_of(d, g))
    by {
        assert forall|s: StorageId| post.storages_of(d, g).contains(s)
        implies pre.storages_of(d, g).contains(s) by {
            let id = choose|id: (TensorKey, LocationId)|
                #[trigger] post.tensors.contains_key(id)
                && post.tensors[id].storage == s
                && exists|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == d;
            let r = choose|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == d;
            assert(pre.tensors.contains_key(id));
            assert(pre.tensors[id].retainers.contains(r));
        };
    };
}

pub(super) proof fn lemma_step_claim_preserves(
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

pub(super) proof fn lemma_step_unclaim_or_keep_weights_preserves(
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

pub(super) proof fn lemma_step_disconnect_preserves(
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

pub(super) proof fn lemma_step_put_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    key: TensorKey,
    access: TensorAccess,
    storage: StorageId,
    location: LocationId,
    size: nat,
)
    requires
        pre.spec_inv(),
        spec_put(pre, post, proc_id, key, access, storage, location, size),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let st = pre.procs[proc_id];
    let d0 = st.identity.deployment;
    let id0 = (key, location);
    let creating = !pre.tensors.contains_key(id0);
    let replacing = !creating && !pre.sees(proc_id, pre.tensors[id0]);

    if replacing {
        let sto_mid = pre.storages.insert(storage, SpecStorage { location, size });
        vstd::set_lib::lemma_len_subset(post.storages.dom(), sto_mid.dom());
    }
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv()) by {
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
            let t = post.tensors[id];
            &&& !t.retainers.is_empty()
            &&& forall|r: Retainer| #[trigger] t.retainers.contains(r) ==> r.0 == t.publisher.0
            &&& post.storages.contains_key(t.storage)
            &&& post.storages[t.storage].location == id.1
            &&& (t.access == TensorAccess::Shared ==> t.writer.is_none() && t.standby.is_empty())
            &&& match t.writer {
                Some(w) => post.procs.contains_key(w) && !t.standby.contains(w),
                None => true,
            }
            &&& forall|q: ProcId| #[trigger] t.standby.contains(q) ==> post.procs.contains_key(q)
            &&& forall|q: ProcId| #[trigger] t.wrote.contains(q) ==>
                post.procs.contains_key(q)
                && (post.procs[q].alive ==> t.writer == Some(q))
        } by {
            if id == id0 {
                let ret = pre.retainer_of(proc_id);
                assert(post.tensors[id0].retainers.contains(ret));
                if !creating {
                    assert(pre.tensors[id0].publisher.0 == d0);
                }
                if replacing {
                    assert(post.tensors[id0].storage == storage);
                    assert(post.storages.contains_key(storage));
                }
            } else if replacing {
                assert(post.tensors[id] == pre.tensors[id]);
                assert(post.storages.contains_key(post.tensors[id].storage));
            }
        };
        assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
            exists|id: (TensorKey, LocationId)|
                #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == s
        by {
            if creating {
                if s == storage {
                    assert(post.tensors.contains_key(id0) && post.tensors[id0].storage == storage);
                } else {
                    let id = choose|id: (TensorKey, LocationId)|
                        #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s;
                    assert(post.tensors.contains_key(id) && post.tensors[id].storage == s);
                }
            } else if replacing {
            } else {
                let id = choose|id: (TensorKey, LocationId)|
                    #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s;
                assert(post.tensors.contains_key(id) && post.tensors[id].storage == s);
            }
        };
    };
    assert(post.task_inv());
    assert(post.reserved_live());

    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        lemma_finite_product_union_worker_keys(pre, dd, g);
        lemma_finite_product_union_worker_keys(post, dd, g);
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
        assert(post.worker_bytes(dd, g) == pre.worker_bytes(dd, g)) by {
            assert(post.worker_keys(dd, g) =~= pre.worker_keys(dd, g)) by {
                assert forall|k: (ScopeId, EpochId, ItemId)|
                    post.worker_keys(dd, g).contains(k) <==> pre.worker_keys(dd, g).contains(k)
                by {
                    lemma_worker_keys_iff(pre, dd, g, k);
                    lemma_worker_keys_iff(post, dd, g, k);
                };
            };
            lemma_set_sum_eq(
                post.worker_keys(dd, g),
                pre.worker_keys(dd, g),
                |k: (ScopeId, EpochId, ItemId)| post.worker_res(dd, g, k.0, k.1, k.2),
                |k: (ScopeId, EpochId, ItemId)| pre.worker_res(dd, g, k.0, k.1, k.2),
            );
        };
        assert(post.ts_bytes(g) == pre.ts_bytes(g)) by {
            assert(post.ts_keys(g) =~= pre.ts_keys(g));
            lemma_set_sum_eq(
                post.ts_keys(g),
                pre.ts_keys(g),
                |it: ItemId| post.ts.res[(g, it)],
                |it: ItemId| pre.ts.res[(g, it)],
            );
        };
        if (creating || replacing) && dd == d0 && g == location {
            let bound_s = pre.storages_of(dd, g).insert(storage);
            assert(post.storages_of(dd, g).subset_of(bound_s)) by {
                assert forall|s: StorageId| post.storages_of(dd, g).contains(s)
                implies bound_s.contains(s) by {
                    if s != storage {
                        let id = choose|id: (TensorKey, LocationId)|
                            #[trigger] post.tensors.contains_key(id)
                            && post.tensors[id].storage == s
                            && exists|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == dd;
                        assert(id != id0);
                        let r = choose|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == dd;
                        assert(pre.tensors.contains_key(id));
                        assert(pre.tensors[id].retainers.contains(r));
                        assert(pre.storages_of(dd, g).contains(s));
                    }
                };
            };
            assert(!pre.storages_of(dd, g).contains(storage));
            let f_post = |s: StorageId| if s == storage { size } else { pre.storages[s].size };
            lemma_set_sum_subset_le(
                post.storages_of(dd, g),
                bound_s,
                |s: StorageId| post.storages[s].size,
                f_post,
            );
            lemma_set_sum_insert(pre.storages_of(dd, g), storage, f_post);
            lemma_set_sum_eq(
                pre.storages_of(dd, g),
                pre.storages_of(dd, g),
                f_post,
                |s: StorageId| pre.storages[s].size,
            );
            assert(post.storage_bytes(dd, g) <= pre.storage_bytes(dd, g) + size);
            assert(post.usage(dd, g) <= pre.usage(dd, g) + size);
        } else {
            assert(post.storages_of(dd, g).subset_of(pre.storages_of(dd, g))) by {
                assert forall|s: StorageId| post.storages_of(dd, g).contains(s)
                implies pre.storages_of(dd, g).contains(s) by {
                    let id = choose|id: (TensorKey, LocationId)|
                        #[trigger] post.tensors.contains_key(id)
                        && post.tensors[id].storage == s
                        && exists|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == dd;
                    if id == id0 {
                        assert(!creating && !replacing);
                        let r0 = choose|r0: Retainer| pre.tensors[id0].retainers.contains(r0);
                        assert(r0.0 == pre.tensors[id0].publisher.0);
                        assert(dd == d0);
                        assert(pre.storages_of(dd, g).contains(s));
                    } else {
                        let r = choose|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == dd;
                        assert(pre.tensors.contains_key(id));
                        assert(pre.tensors[id].retainers.contains(r));
                        assert(pre.storages_of(dd, g).contains(s));
                    }
                };
            };
            lemma_set_sum_subset_le(
                post.storages_of(dd, g),
                pre.storages_of(dd, g),
                |s: StorageId| post.storages[s].size,
                |s: StorageId| pre.storages[s].size,
            );
            assert(pre.fits(dd, g));
        }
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
            if id == id0 {
                assert(spec_grant_ok(pre, proc_id, post.tensors[id0]));
                assert forall|r: Retainer|
                    post.tensors[id0].retainers.contains(r)
                    && !(if pre.tensors.contains_key(id0) { pre.tensors[id0].retainers } else { Set::empty() }).contains(r)
                implies exists|q: ProcId| pre.procs.contains_key(q) && pre.retainer_of(q) == r && spec_grant_ok(pre, q, post.tensors[id0])
                by {
                    assert(r == pre.retainer_of(proc_id));
                };
            }
        };
    };
}

pub(super) proof fn lemma_step_get_or_promote_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
)
    requires
        pre.spec_inv(),
        (exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode| spec_get(pre, post, p, ks, m))
        || (exists|p: ProcId, k: TensorKey, loc: LocationId| spec_promote(pre, post, p, k, loc))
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
    } else if exists|p: ProcId, k: TensorKey, loc: LocationId| spec_promote(pre, post, p, k, loc) {
        let (p, k, loc) = choose|p: ProcId, k: TensorKey, loc: LocationId|
            spec_promote(pre, post, p, k, loc);
        let id0 = (k, loc);
        assert(post.tensor_inv()) by {
            let t0 = pre.tensors[id0];
            let t = post.tensors[id0];
            assert(t0.access == TensorAccess::Private);
            assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
                let ti = post.tensors[id];
                &&& !ti.retainers.is_empty()
                &&& forall|r: Retainer| #[trigger] ti.retainers.contains(r) ==> r.0 == ti.publisher.0
                &&& post.storages.contains_key(ti.storage)
                &&& post.storages[ti.storage].location == id.1
                &&& (ti.access == TensorAccess::Shared ==> ti.writer.is_none() && ti.standby.is_empty())
                &&& match ti.writer {
                    Some(w) => post.procs.contains_key(w) && !ti.standby.contains(w),
                    None => true,
                }
                &&& forall|q: ProcId| #[trigger] ti.standby.contains(q) ==> post.procs.contains_key(q)
                &&& forall|q: ProcId| #[trigger] ti.wrote.contains(q) ==>
                    post.procs.contains_key(q)
                    && (post.procs[q].alive ==> ti.writer == Some(q))
            } by {
                if id == id0 {
                    assert forall|q: ProcId| #[trigger] t.wrote.contains(q) implies
                        post.procs.contains_key(q)
                        && (post.procs[q].alive ==> t.writer == Some(q))
                    by {
                        if q != p {
                            assert(t0.wrote.contains(q));
                            assert(pre.procs.contains_key(q));
                            if post.procs[q].alive {
                                assert(t0.writer == Some(q));
                                assert(pre.procs[q].shoot == ShootState::Done);
                                assert(!pre.procs[q].alive);
                            }
                        }
                    };
                }
            };
            assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
                exists|id: (TensorKey, LocationId)|
                    #[trigger] post.tensors.contains_key(id) && post.tensors[id].storage == s
            by {
                let id = choose|id: (TensorKey, LocationId)|
                    #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == s;
                assert(post.tensors.contains_key(id) && post.tensors[id].storage == s);
            };
        };
        assert(spec_scoped_step(pre, post)) by {
            assert(spec_grant_ok(pre, p, post.tensors[id0]));
        };
    } else {
        assert(post.tensor_inv());
        assert(spec_scoped_step(pre, post));
    }

    assert(post.tensors.dom() =~= pre.tensors.dom());
    assert(post.storages == pre.storages);
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies
        post.tensors[id].storage == pre.tensors[id].storage
        && post.tensors[id].publisher.0 == pre.tensors[id].publisher.0
    by {};

    assert forall|dd: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
    implies post.fits(dd, g) by {
        assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g)) by {
            assert forall|s: StorageId| post.storages_of(dd, g).contains(s) <==> pre.storages_of(dd, g).contains(s) by {
                if post.storages_of(dd, g).contains(s) {
                    let id = choose|id: (TensorKey, LocationId)|
                        #[trigger] post.tensors.contains_key(id)
                        && post.tensors[id].storage == s
                        && exists|r: Retainer| #[trigger] post.tensors[id].retainers.contains(r) && r.0 == dd;
                    let r = choose|r: Retainer| post.tensors[id].retainers.contains(r) && r.0 == dd;
                    assert(r.0 == post.tensors[id].publisher.0);
                    assert(pre.tensors.contains_key(id));
                    assert(pre.tensors[id].storage == s);
                    assert(pre.tensors[id].publisher.0 == dd);
                    assert(!pre.tensors[id].retainers.is_empty());
                    let r0 = pre.tensors[id].retainers.choose();
                    assert(pre.tensors[id].retainers.contains(r0));
                    assert(r0.0 == pre.tensors[id].publisher.0);
                    assert(r0.0 == dd);
                    assert(exists|rr: Retainer| #[trigger] pre.tensors[id].retainers.contains(rr) && rr.0 == dd);
                }
                if pre.storages_of(dd, g).contains(s) {
                    let id = choose|id: (TensorKey, LocationId)|
                        #[trigger] pre.tensors.contains_key(id)
                        && pre.tensors[id].storage == s
                        && exists|r: Retainer| #[trigger] pre.tensors[id].retainers.contains(r) && r.0 == dd;
                    let r = choose|r: Retainer| pre.tensors[id].retainers.contains(r) && r.0 == dd;
                    assert(r.0 == pre.tensors[id].publisher.0);
                    assert(post.tensors.contains_key(id));
                    assert(post.tensors[id].storage == s);
                    assert(post.tensors[id].publisher.0 == dd);
                    assert(!post.tensors[id].retainers.is_empty());
                    let r0 = post.tensors[id].retainers.choose();
                    assert(post.tensors[id].retainers.contains(r0));
                    assert(r0.0 == post.tensors[id].publisher.0);
                    assert(r0.0 == dd);
                    assert(exists|rr: Retainer| #[trigger] post.tensors[id].retainers.contains(rr) && rr.0 == dd);
                }
            };
        };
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
        lemma_same_usage_if_same_res_and_sto(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
}

pub(super) proof fn lemma_step_reserve_preserves(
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

pub(super) proof fn lemma_step_ts_reserve_or_reset_preserves(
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

pub(super) proof fn lemma_step_misc_preserves(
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
        || (exists|p: ProcId, k: TensorKey, loc: LocationId| spec_promote_wait(pre, post, p, k, loc))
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
    } else if exists|p: ProcId, k: TensorKey, acc: TensorAccess, sto: StorageId, loc: LocationId, sz: nat|
        spec_put(pre, post, p, k, acc, sto, loc, sz)
    {
        let (p, k, acc, sto, loc, sz) = choose|p: ProcId, k: TensorKey, acc: TensorAccess, sto: StorageId, loc: LocationId, sz: nat|
            spec_put(pre, post, p, k, acc, sto, loc, sz);
        lemma_step_put_preserves(pre, post, p, k, acc, sto, loc, sz);
    } else if (exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode| spec_get(pre, post, p, ks, m))
        || (exists|p: ProcId, k: TensorKey, loc: LocationId| spec_promote(pre, post, p, k, loc))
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
    } else {
        lemma_step_misc_preserves(pre, post);
    }
    lemma_spec_inv_implies_safety(post);
}


} // verus!
