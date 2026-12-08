use vstd::prelude::*;

use super::types::*;

mod actions;
mod proofs;
mod steps;

pub use actions::*;
// The proofs hold only specification items, which are erased outside Verus.
#[cfg(verus_keep_ghost)]
pub use {proofs::*, steps::*};

verus! {

broadcast use {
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
    if !s.is_empty() {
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
        s.contains(x),
    ensures
        set_sum(s, f) == f(x) + set_sum(s.remove(x), f),
    decreases s.len(),
{
    let y = s.choose();
    if y == x {
    } else {
        let s1 = s.remove(y);
        assert(s1.contains(x));
        assert(s1.len() < s.len());
        lemma_set_sum_remove(s1, x, f);
        let s2 = s.remove(x);
        assert(s2.contains(y));
        assert(s2.len() < s.len());
        lemma_set_sum_remove(s2, y, f);
        assert(s1.remove(x) =~= s2.remove(y));
    }
}

pub(crate) proof fn lemma_set_sum_insert<K>(s: Set<K>, x: K, f: spec_fn(K) -> nat)
    requires
        !s.contains(x),
    ensures
        set_sum(s.insert(x), f) == set_sum(s, f) + f(x),
{
    let s1 = s.insert(x);
    assert(s1.contains(x));
    lemma_set_sum_remove(s1, x, f);
    assert(s1.remove(x) =~= s);
}

pub(crate) proof fn lemma_set_sum_eq<K>(s1: Set<K>, s2: Set<K>, f1: spec_fn(K) -> nat, f2: spec_fn(K) -> nat)
    requires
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
        s1.subset_of(s2),
        forall|x: K| s1.contains(x) ==> f1(x) <= f2(x),
    ensures
        set_sum(s1, f1) <= set_sum(s2, f2),
{
    vstd::set_lib::lemma_len_subset(s1, s2);
    lemma_set_sum_le(s1, f1, f2);
    lemma_set_sum_subset(s1, s2, f2);
}

pub(crate) proof fn lemma_set_sum_zero_const<K>(s: Set<K>)
    ensures
        set_sum(s, |_x: K| 0nat) == 0,
    decreases s.len(),
{
    if !s.is_empty() {
        let x = s.choose();
        lemma_set_sum_zero_const(s.remove(x));
    }
}

pub(crate) proof fn lemma_set_sum_add<K>(s: Set<K>, f1: spec_fn(K) -> nat, f2: spec_fn(K) -> nat)
    ensures
        set_sum(s, |x: K| f1(x) + f2(x)) == set_sum(s, f1) + set_sum(s, f2),
    decreases s.len(),
{
    if !s.is_empty() {
        let x = s.choose();
        lemma_set_sum_add(s.remove(x), f1, f2);
    }
}

/// Groups a finite sum over pairs `(a, b)` by their first component `a` within `ds`.
pub(crate) proof fn lemma_set_sum_group_by_fst<A, B>(
    pairs: Set<(A, B)>,
    ds: Set<A>,
    f: spec_fn(A, B) -> nat,
)
    requires
        forall|p: (A, B)| pairs.contains(p) ==> ds.contains(p.0),
    ensures
        set_sum(pairs, |p: (A, B)| f(p.0, p.1))
            == set_sum(ds, |a: A| set_sum(
                pairs.filter(|p: (A, B)| p.0 == a).map(|p: (A, B)| p.1),
                |b: B| f(a, b),
            )),
    decreases pairs.len(),
{
    let h_pairs = |a: A| set_sum(
        pairs.filter(|p: (A, B)| p.0 == a).map(|p: (A, B)| p.1),
        |b: B| f(a, b),
    );
    if pairs.is_empty() {
        assert forall|a: A| ds.contains(a) implies h_pairs(a) == 0 by {
            assert(pairs.filter(|p: (A, B)| p.0 == a).map(|p: (A, B)| p.1) =~= Set::<B>::empty());
            lemma_set_sum_empty(|b: B| f(a, b));
        };
        lemma_set_sum_eq(ds, ds, h_pairs, |_a: A| 0nat);
        lemma_set_sum_zero_const(ds);
    } else {
        let p0 = pairs.choose();
        let a0 = p0.0;
        let b0 = p0.1;
        let rest = pairs.remove(p0);
        assert(ds.contains(a0));
        lemma_set_sum_group_by_fst(rest, ds, f);
        let h_rest = |a: A| set_sum(
            rest.filter(|p: (A, B)| p.0 == a).map(|p: (A, B)| p.1),
            |b: B| f(a, b),
        );
        lemma_set_sum_remove(ds, a0, h_pairs);
        lemma_set_sum_remove(ds, a0, h_rest);
        assert forall|a: A| ds.remove(a0).contains(a) implies h_pairs(a) == h_rest(a) by {
            assert(a != a0);
            let s1 = pairs.filter(|p: (A, B)| p.0 == a).map(|p: (A, B)| p.1);
            let s2 = rest.filter(|p: (A, B)| p.0 == a).map(|p: (A, B)| p.1);
            assert(s1 =~= s2) by {
                assert forall|b: B| s1.contains(b) <==> s2.contains(b) by {
                    if s1.contains(b) {
                        let p = choose|p: (A, B)| pairs.contains(p) && p.0 == a && p.1 == b;
                        assert(p != p0);
                        assert(rest.filter(|q: (A, B)| q.0 == a).contains(p));
                    }
                    if s2.contains(b) {
                        let p = choose|p: (A, B)| rest.contains(p) && p.0 == a && p.1 == b;
                        assert(pairs.filter(|q: (A, B)| q.0 == a).contains(p));
                    }
                };
            };
        };
        lemma_set_sum_eq(ds.remove(a0), ds.remove(a0), h_pairs, h_rest);
        let r0 = rest.filter(|p: (A, B)| p.0 == a0).map(|p: (A, B)| p.1);
        let q0 = pairs.filter(|p: (A, B)| p.0 == a0).map(|p: (A, B)| p.1);
        assert(!r0.contains(b0)) by {
            if r0.contains(b0) {
                let p = choose|p: (A, B)| rest.contains(p) && p.0 == a0 && p.1 == b0;
                assert(p == p0);
            }
        };
        assert(q0 =~= r0.insert(b0)) by {
            assert forall|b: B| q0.contains(b) <==> r0.insert(b0).contains(b) by {
                if q0.contains(b) {
                    let p = choose|p: (A, B)| pairs.contains(p) && p.0 == a0 && p.1 == b;
                    if p != p0 {
                        assert(rest.filter(|q: (A, B)| q.0 == a0).contains(p));
                    }
                }
                if r0.insert(b0).contains(b) {
                    if b == b0 {
                        assert(pairs.filter(|q: (A, B)| q.0 == a0).contains(p0));
                    } else {
                        let p = choose|p: (A, B)| rest.contains(p) && p.0 == a0 && p.1 == b;
                        assert(pairs.filter(|q: (A, B)| q.0 == a0).contains(p));
                    }
                }
            };
        };
        lemma_set_sum_insert(r0, b0, |b: B| f(a0, b));
        assert(h_pairs(a0) == h_rest(a0) + f(a0, b0));
    }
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
    /// `room` in `DeviceStorage.tla`: the bytes each GPU had free as the server started, the
    /// only device figure the ledger reads; a GPU it holds none for is not calibrated.
    pub device_room: Map<LocationId, nat>,
    /// `outsideLimits` in `DeviceStorage.tla`: per-deployment, per-GPU caps on outside-quota
    /// reservations (`StorageTag::Sanitizer`); absent means uncapped.
    pub outside_limits: Map<(DeploymentId, LocationId), nat>,
}

/// The reservation slot id of [`QuotaClass::DeviceRoomOnly`] ([`StorageTag::Sanitizer`]):
/// counted against the GPU's calibrated whole-device room and its deployment's outside-quota cap,
/// never against its deployment's quota.
pub const SANITIZER_ITEM: ItemId = 4;

/// `OutsideItems` in `DeviceStorage.tla`: whether an item lies outside its deployment's quota on
/// the device (`QuotaClass::DeviceRoomOnly`). A quota counts the items inside it; the device
/// counts both.
pub open spec fn item_outside(item: ItemId) -> bool {
    item == SANITIZER_ITEM
}

/// Projects a process reservation slot id onto its 3-class [`QuotaClass`].
///
/// Verus quota inequalities (`QuotaBound` and `DeviceBound`) inspect only whether a slot maps to
/// [`QuotaClass::DeviceRoomOnly`] (`item_outside`), never diagnostic [`StorageTag`] labels.
pub fn item_quota_class_exec(item: ItemId) -> (res: QuotaClass)
    ensures
        (res == QuotaClass::DeviceRoomOnly) == item_outside(item),
        res != QuotaClass::ServerRetained,
{
    if item == SANITIZER_ITEM {
        QuotaClass::DeviceRoomOnly
    } else {
        QuotaClass::ProcessQuota
    }
}

/// [`item_outside`], computed.
pub fn item_outside_exec(item: ItemId) -> (res: bool)
    ensures
        res == item_outside(item),
{
    !item_quota_class_exec(item).in_quota()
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
    if !s.is_empty() {
        let x = s.choose();
        let rest = set_max_nat(s.remove(x));
        if x >= rest { x } else { rest }
    } else {
        0
    }
}

pub(crate) proof fn lemma_set_max_nat_member(s: Set<nat>, x: nat)
    requires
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

    /// `Dropped(t)` in `DeviceStorage.tla`: the epoch that published `t` was discarded after a
    /// rolled-back trial, so no process reads `t` as its epoch's own any more.
    pub open spec fn dropped(self, t: SpecTensor) -> bool {
        self.dep_of(t.publisher.0).discarded.contains(t.publisher.1)
    }

    /// `SeenBy(t, c)` in `DeviceStorage.tla`: every retainer of `t` reads copy `c` of its
    /// deployment, because `c` is of the retainer's epoch or of an epoch that is not private, or
    /// the epoch that published `c` was discarded. A relocation merges `t` into `c` only then.
    pub open spec fn seen_by(self, t: SpecTensor, c: SpecTensor) -> bool {
        ||| self.dropped(c)
        ||| !self.dep_of(c.publisher.0).private_epochs().contains(c.publisher.1)
        ||| forall|r: Retainer| #[trigger] t.retainers.contains(r) ==> r.2 == c.publisher.1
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

    /// The keys of `worker_keys(d, g)` whose item lies inside the quota.
    pub open spec fn inside_keys(self, d: DeploymentId, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.worker_keys(d, g).filter(|k: (ScopeId, EpochId, ItemId)| !item_outside(k.2))
    }

    /// The keys of `worker_keys(d, g)` whose item lies outside the quota (`StorageTag::Sanitizer`).
    pub open spec fn outside_keys(self, d: DeploymentId, g: LocationId) -> Set<(ScopeId, EpochId, ItemId)> {
        self.worker_keys(d, g).filter(|k: (ScopeId, EpochId, ItemId)| item_outside(k.2))
    }

    /// Total worker + lost reservation bytes for `(d, g)` that its quota counts: the items
    /// inside it.
    pub open spec fn worker_bytes(self, d: DeploymentId, g: LocationId) -> nat {
        set_sum(self.inside_keys(d, g), |k: (ScopeId, EpochId, ItemId)|
            self.worker_res(d, g, k.0, k.1, k.2))
    }

    /// Total worker + lost outside-quota reservation bytes for `(d, g)` (`StorageTag::Sanitizer`).
    pub open spec fn worker_outside_bytes(self, d: DeploymentId, g: LocationId) -> nat {
        set_sum(self.outside_keys(d, g), |k: (ScopeId, EpochId, ItemId)|
            self.worker_res(d, g, k.0, k.1, k.2))
    }

    /// Total worker + lost reservation bytes for `(d, g)`, inside its quota and outside it.
    pub open spec fn worker_all_bytes(self, d: DeploymentId, g: LocationId) -> nat {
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

    /// The deployments that may hold anything on a device: every deployment a process, a lost
    /// reservation or a storage names. Every other deployment holds nothing on any device.
    pub open spec fn holders(self) -> Set<DeploymentId> {
        self.procs.dom().map(|p: ProcId| self.procs[p].identity.deployment)
            .union(self.lost.dom().map(|r: Retainer| r.0))
            .union(self.storages.dom().map(|s: StorageId| self.storages[s].owner))
    }

    /// What deployment `d` holds on `g`, inside its quota and outside it: its storages there
    /// and its reservations there of every item.
    pub open spec fn device_part(self, d: DeploymentId, g: LocationId) -> nat {
        self.storage_bytes(d, g) + self.worker_all_bytes(d, g)
    }

    /// `DeviceUsage(g)` in `DeviceStorage.tla`: everything the ledger counts on `g`, every
    /// deployment's storages and reservations of every item, and the Transfer Server's
    /// reservations.
    pub open spec fn device_usage(self, g: LocationId) -> nat {
        set_sum(self.holders(), |d: DeploymentId| self.device_part(d, g)) + self.ts_bytes(g)
    }

    /// `DeviceFits(g)` in `DeviceStorage.tla`: a calibrated GPU's usage is within its room.
    pub open spec fn device_fits(self, g: LocationId) -> bool {
        self.device_room.contains_key(g) ==> self.device_usage(g) <= self.device_room[g]
    }

    /// `OutsideFits(d, g)` in `DeviceStorage.tla`: when an outside-quota cap is set for `(d, g)`,
    /// deployment `d`'s outside-quota reservations on `g` stay within it.
    pub open spec fn outside_fits(self, d: DeploymentId, g: LocationId) -> bool {
        self.outside_limits.contains_key((d, g)) ==>
            self.worker_outside_bytes(d, g) <= self.outside_limits[(d, g)]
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

    /// S1 Device (`DeviceBound` in `StorageSafety.tla`): no GPU holds more than the room it
    /// had as the server started.
    pub open spec fn device_bound(self) -> bool {
        forall|g: LocationId| #[trigger] self.device_fits(g)
    }

    /// Outside-quota cap (`OutsideBound` in `StorageSafety.tla`): no deployment's outside-quota
    /// reservations on a GPU exceed its declared cap.
    #[verifier::opaque]
    pub open spec fn outside_bound(self) -> bool {
        forall|d: DeploymentId, g: LocationId| #[trigger] self.outside_fits(d, g)
    }

    /// No disconnected outside-quota leak (`NoLostOutside` in `StorageSafety.tla`): no lost
    /// reservation ever carries an outside-quota item (`StorageTag::Sanitizer`).
    #[verifier::opaque]
    pub open spec fn no_lost_outside(self) -> bool {
        forall|r: Retainer, slot: (LocationId, ItemId)|
            #[trigger] self.lost.contains_key(r)
            && #[trigger] self.lost[r].contains_key(slot)
                ==> !item_outside(slot.1)
    }

    /// Well-formedness of declared outside-quota caps (`outside_limits`): positive and on GPUs.
    #[verifier::opaque]
    pub open spec fn outside_limits_map_inv(
        outside_limits: Map<(DeploymentId, LocationId), nat>,
        gpu_locations: Set<LocationId>,
    ) -> bool {
        forall|k: (DeploymentId, LocationId)| #[trigger] outside_limits.contains_key(k) ==>
            outside_limits[k] > 0 && gpu_locations.contains(k.1)
    }

    /// Whether, from `pre` to `self`, what `d` holds on `g` and the Transfer Server's
    /// reservations there did not grow: a step that keeps this at every deployment and GPU,
    /// and its room, keeps `device_bound` and `outside_bound`.
    pub open spec fn shrinks_at(self, pre: DeviceStorageSpec, d: DeploymentId, g: LocationId) -> bool {
        &&& self.device_part(d, g) <= pre.device_part(d, g)
        &&& self.worker_outside_bytes(d, g) <= pre.worker_outside_bytes(d, g)
        &&& self.ts_bytes(g) <= pre.ts_bytes(g)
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
        forall|p: ProcId| #[trigger] self.procs.contains_key(p) ==> {
            let st = self.procs[p];
            &&& st.lifecycle != ProcLifecycle::Idle
            &&& (st.shoot == ShootState::Done ==> !st.alive)
            &&& forall|slot: (LocationId, ItemId)|
                #[trigger] st.reservations.contains_key(slot) ==> st.reservations[slot] > 0
        }
    }

    /// `TensorInv` in `StorageInductive.tla` + storage liveness / no-orphan invariant (D1/D3).
    pub open spec fn tensor_inv(self) -> bool {
        &&& forall|id: (TensorKey, LocationId)| #[trigger] self.tensors.contains_key(id) ==> {
            let t = self.tensors[id];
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
            &&& forall|q: ProcId| #[trigger] t.standby.contains(q) ==> self.procs.contains_key(q)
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

    /// Deployment & quota invariant + D4 (`published <= epochs` and `epochs` disjoint from
    /// `discarded`, so no active or published epoch is ever marked discarded).
    pub open spec fn dep_and_quota_inv(self) -> bool {
        &&& forall|d: DeploymentId| #[trigger] self.deployments.contains_key(d) ==> {
            &&& self.deployments[d].published.subset_of(self.deployments[d].epochs)
            &&& self.deployments[d].epochs.disjoint(self.deployments[d].discarded)
        }
        &&& forall|k: (DeploymentId, LocationId, EpochId)| #[trigger] self.limits.contains_key(k) ==>
            self.limits[k] > 0 && self.deployments.contains_key(k.0)
        &&& forall|r: Retainer| #[trigger] self.lost.contains_key(r) ==> {
            forall|slot: (LocationId, ItemId)|
                #[trigger] self.lost[r].contains_key(slot) ==> self.lost[r][slot] > 0
        }
        &&& forall|slot: (LocationId, ItemId)| #[trigger] self.ts.res.contains_key(slot) ==>
            self.ts.res[slot] > 0
        &&& forall|g: LocationId| #[trigger] self.device_room.contains_key(g) ==> self.gpu_locations.contains(g)
        &&& Self::outside_limits_map_inv(self.outside_limits, self.gpu_locations)
    }

    /// Full inductive invariant matching `IndInv` in `StorageInductive.tla`.
    pub open spec fn spec_inv(self) -> bool {
        &&& self.dep_and_quota_inv()
        &&& self.proc_inv()
        &&& self.tensor_inv()
        &&& self.task_inv()
        &&& self.reserved_live()
        &&& self.quota_bound()
        &&& self.device_bound()
        &&& self.outside_bound()
        &&& self.no_lost_outside()
    }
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

} // verus!
