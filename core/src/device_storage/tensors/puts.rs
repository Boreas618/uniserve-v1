//! Puts into allocated storages: the checks a put passes, the tensors it writes, and the
//! proofs that its step is `DeviceStorage.tla`'s `Put`.

use super::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// The id the tensor of put `t` takes in `s`: its key at its storage's location.
pub(crate) open spec fn put_id(s: DeviceStorageSpec, t: Put) -> TensorId {
    (t.key, s.storages[t.storage].location)
}

/// Put `t` as the spec states one.
pub(crate) open spec fn put_spec(t: Put) -> SpecPut {
    SpecPut { access: t.access, storage: t.storage, offset: t.offset as nat, len: t.len as nat }
}

/// Whether a tensor of `tens` lies in storage `s`.
pub(crate) open spec fn holds_tensor(tens: Map<TensorId, SpecTensor>, s: StorageId) -> bool {
    exists|x: TensorId| #[trigger] tens.contains_key(x) && tens[x].storage == s
}

/// Tensor `id` once `p` put it with put `pt` (`spec_put_tensors` at an id the put names).
pub(crate) open spec fn put_tensor_value(pre: DeviceStorageSpec, p: ProcId, id: TensorId, pt: SpecPut) -> SpecTensor {
    let st = pre.procs[p];
    let ret = pre.retainer_of(p);
    if !pre.tensors.contains_key(id) {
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
    }
}

/// What checking the puts `given` of `p` (deployment `d`) in `sv` established: `ids[j]` is the
/// id of `given[j]`, each once, each put fits an allocation `p` holds, an existing id is a
/// read-only copy of `d` put read-only that `p` sees or a discarded epoch published, an
/// exclusive tensor is alone in its allocation, each storage of `listed`, which the put names
/// besides its tensors' storages, is an allocation `p` holds and has not put yet, and `named`
/// lists once each storage the puts lie in or `listed` names.
pub(crate) open spec fn puts_checked(
    sv: DeviceStorageSpec,
    p: ProcId,
    d: DeploymentId,
    given: Seq<Put>,
    listed: Seq<StorageId>,
    ids: Seq<TensorId>,
    named: Seq<StorageId>,
) -> bool {
    &&& ids.len() == given.len()
    &&& seq_unique(ids)
    &&& seq_unique(named)
    &&& forall|j: int| 0 <= j < ids.len() ==> #[trigger] ids[j] == put_id(sv, given[j])
    &&& forall|j: int| 0 <= j < ids.len() ==> spec_put_fits(sv, p, #[trigger] ids[j], put_spec(given[j]))
    &&& forall|j: int| 0 <= j < ids.len() && sv.tensors.contains_key(#[trigger] ids[j]) ==> (
        sv.tensors[ids[j]].access == TensorAccess::Shared
        && given[j].access == TensorAccess::Shared
        && sv.tensors[ids[j]].publisher.0 == d
        && (sv.sees(p, sv.tensors[ids[j]]) || sv.dropped(sv.tensors[ids[j]])))
    &&& forall|j: int, m: int|
        #![trigger given[j], given[m]]
        0 <= j < given.len() && 0 <= m < given.len() && j != m && given[j].storage == given[m].storage
            ==> given[j].access == TensorAccess::Shared && given[m].access == TensorAccess::Shared
    &&& forall|s: StorageId| #[trigger] listed.contains(s) ==> spec_put_names(sv, p, s)
    &&& forall|s: StorageId| #[trigger] named.contains(s) <==>
        (listed.contains(s) || exists|j: int| 0 <= j < given.len() && given[j].storage == s)
}

/// The puts of `given` as the spec reads them (`puts_view`): one per id, each the put of its
/// index, meeting `spec_put`'s guards.
pub(crate) proof fn lemma_puts_view(
    pre: DeviceStorageSpec,
    p: ProcId,
    d: DeploymentId,
    given: Seq<Put>,
    listed: Seq<StorageId>,
    ids: Seq<TensorId>,
    named: Seq<StorageId>,
)
    requires
        puts_checked(pre, p, d, given, listed, ids, named),
        pre.procs.contains_key(p),
        d == pre.procs[p].identity.deployment,
    ensures
        puts_view(pre, given).dom() == ids.to_set(),
        forall|j: int| 0 <= j < ids.len() ==> #[trigger] puts_view(pre, given)[ids[j]] == put_spec(given[j]),
        forall|id: TensorId| #[trigger] puts_view(pre, given).contains_key(id) ==>
            spec_put_fits(pre, p, id, puts_view(pre, given)[id]),
        forall|id: TensorId| #[trigger] puts_view(pre, given).contains_key(id) && pre.tensors.contains_key(id) ==> (
            pre.tensors[id].access == TensorAccess::Shared
            && puts_view(pre, given)[id].access == TensorAccess::Shared
            && pre.tensors[id].publisher.0 == pre.procs[p].identity.deployment
            && (pre.sees(p, pre.tensors[id]) || pre.dropped(pre.tensors[id]))),
        forall|id: TensorId, id2: TensorId|
            #[trigger] puts_view(pre, given).contains_key(id) && #[trigger] puts_view(pre, given).contains_key(id2) && id != id2
            && puts_view(pre, given)[id].access == TensorAccess::Private
                ==> puts_view(pre, given)[id2].storage != puts_view(pre, given)[id].storage,
{
    let puts = puts_view(pre, given);
    let m = given.map_values(|t: Put| (t.key, pre.storages[t.storage].location));
    assert(m =~= ids) by {
        assert forall|j: int| 0 <= j < ids.len() implies m[j] == ids[j] by {
            assert(ids[j] == put_id(pre, given[j]));
        };
    };
    assert(puts.dom() =~= ids.to_set());
    assert forall|j: int| 0 <= j < ids.len() implies #[trigger] puts[ids[j]] == put_spec(given[j]) by {
        let x = ids[j];
        assert(ids[j] == put_id(pre, given[j]));
        let i = choose|i: int| 0 <= i < given.len() && x == (given[i].key, pre.storages[given[i].storage].location);
        assert(ids[i] == put_id(pre, given[i]));
        assert(ids[i] == x);
    };
    assert forall|id: TensorId| #[trigger] puts.contains_key(id) implies spec_put_fits(pre, p, id, puts[id]) by {
        let j = lemma_seq_index(ids, id);
        assert(puts[ids[j]] == put_spec(given[j]));
        assert(spec_put_fits(pre, p, ids[j], put_spec(given[j])));
    };
    assert forall|id: TensorId| #[trigger] puts.contains_key(id) && pre.tensors.contains_key(id) implies (
        pre.tensors[id].access == TensorAccess::Shared
        && puts[id].access == TensorAccess::Shared
        && pre.tensors[id].publisher.0 == pre.procs[p].identity.deployment
        && (pre.sees(p, pre.tensors[id]) || pre.dropped(pre.tensors[id]))) by {
        let j = lemma_seq_index(ids, id);
        assert(puts[ids[j]] == put_spec(given[j]));
        assert(pre.tensors.contains_key(ids[j]));
    };
    assert forall|id: TensorId, id2: TensorId|
        #[trigger] puts.contains_key(id) && #[trigger] puts.contains_key(id2) && id != id2
        && puts[id].access == TensorAccess::Private
        implies puts[id2].storage != puts[id].storage by {
        let j = lemma_seq_index(ids, id);
        let k = lemma_seq_index(ids, id2);
        assert(puts[ids[j]] == put_spec(given[j]));
        assert(puts[ids[k]] == put_spec(given[k]));
        assert(j != k);
        if given[j].storage == given[k].storage {
            assert(given[j].access == TensorAccess::Shared);
        }
    };
}

/// The tensors once every put's tensor was put are those `spec_put_tensors` states.
pub(crate) proof fn lemma_put_tensors(
    pre: DeviceStorageSpec,
    p: ProcId,
    puts: Map<TensorId, SpecPut>,
    tens: Map<TensorId, SpecTensor>,
)
    requires
        forall|y: TensorId| #[trigger] tens.contains_key(y) <==> (pre.tensors.contains_key(y) || puts.contains_key(y)),
        forall|y: TensorId| #[trigger] tens.contains_key(y) ==> tens[y] == (
            if puts.contains_key(y) { put_tensor_value(pre, p, y, puts[y]) } else { pre.tensors[y] }),
    ensures
        tens == spec_put_tensors(pre, p, puts),
{
    assert(tens =~= spec_put_tensors(pre, p, puts));
}

/// The facts about the storages of a put the settling of its storages keeps: `target` is
/// `spec_put_storages` of the puts and the storages `listed` names besides, the named storages
/// are allocations becoming retained, and the storages replaced copies left are retained
/// storages the put does not name.
pub(crate) open spec fn put_storages_facts(
    pre: DeviceStorageSpec,
    puts: Map<TensorId, SpecPut>,
    listed: Set<StorageId>,
    target: Map<StorageId, SpecStorage>,
    named: Seq<StorageId>,
    vacated: Seq<StorageId>,
) -> bool {
    &&& target == spec_put_storages(pre.storages, puts, listed)
    &&& target.dom() == pre.storages.dom()
    &&& forall|s: StorageId| #[trigger] named.contains(s) ==> (
        pre.storages.contains_key(s)
        && pre.storages[s].pending()
        && target[s] == (SpecStorage { state: StorageState::Retained, ..pre.storages[s] }))
    &&& forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !named.contains(s) ==> target[s] == pre.storages[s]
    &&& forall|s: StorageId| #[trigger] vacated.contains(s) ==> (
        pre.storages.contains_key(s)
        && pre.storages[s].state == StorageState::Retained
        && !named.contains(s))
}

/// The storages a put names and leaves meet `put_storages_facts`.
pub(crate) proof fn lemma_put_storages(
    pre: DeviceStorageSpec,
    p: ProcId,
    d: DeploymentId,
    given: Seq<Put>,
    listed: Seq<StorageId>,
    ids: Seq<TensorId>,
    named: Seq<StorageId>,
    vacated: Seq<StorageId>,
)
    requires
        pre.spec_inv(),
        puts_checked(pre, p, d, given, listed, ids, named),
        puts_view(pre, given).dom() == ids.to_set(),
        forall|j: int| 0 <= j < ids.len() ==> #[trigger] puts_view(pre, given)[ids[j]] == put_spec(given[j]),
        forall|s: StorageId| #[trigger] vacated.contains(s) ==> exists|y: TensorId|
            #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s,
    ensures
        put_storages_facts(
            pre,
            puts_view(pre, given),
            listed.to_set(),
            spec_put_storages(pre.storages, puts_view(pre, given), listed.to_set()),
            named,
            vacated,
        ),
{
    let puts = puts_view(pre, given);
    let target = spec_put_storages(pre.storages, puts, listed.to_set());
    // A storage is named exactly when the put lists it or a put of `puts` lies in it.
    assert forall|s: StorageId| named.contains(s) <==> (listed.to_set().contains(s)
        || exists|id: TensorId| #[trigger] puts.contains_key(id) && puts[id].storage == s) by {
        if named.contains(s) && !listed.contains(s) {
            let j = choose|j: int| 0 <= j < given.len() && given[j].storage == s;
            assert(puts.contains_key(ids[j]));
            assert(puts[ids[j]] == put_spec(given[j]));
        }
        if exists|id: TensorId| #[trigger] puts.contains_key(id) && puts[id].storage == s {
            let id = choose|id: TensorId| #[trigger] puts.contains_key(id) && puts[id].storage == s;
            assert(ids.to_set().contains(id));
            assert(ids.contains(id));
            let j = choose|j: int| 0 <= j < ids.len() && ids[j] == id;
            assert(puts[ids[j]] == put_spec(given[j]));
        }
    };
    assert(target.dom() =~= pre.storages.dom());
    assert forall|s: StorageId| #[trigger] named.contains(s) implies (
        pre.storages.contains_key(s)
        && pre.storages[s].pending()
        && target[s] == (SpecStorage { state: StorageState::Retained, ..pre.storages[s] })) by {
        if listed.contains(s) {
            assert(spec_put_names(pre, p, s));
        } else {
            let j = choose|j: int| 0 <= j < given.len() && given[j].storage == s;
            assert(spec_put_fits(pre, p, ids[j], put_spec(given[j])));
            assert(puts.contains_key(ids[j]) && puts[ids[j]].storage == s);
        }
    };
    assert forall|s: StorageId| #[trigger] vacated.contains(s) implies (
        pre.storages.contains_key(s)
        && pre.storages[s].state == StorageState::Retained
        && !named.contains(s)) by {
        let y = choose|y: TensorId| #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s;
        if listed.contains(s) {
            assert(spec_put_names(pre, p, s));
        } else if named.contains(s) {
            let j = choose|j: int| 0 <= j < given.len() && given[j].storage == s;
            assert(spec_put_fits(pre, p, ids[j], put_spec(given[j])));
        }
    };
}

/// Every storage retained before a put holds a tensor after it, or a replaced copy left it.
pub(crate) proof fn lemma_put_retained(
    pre: DeviceStorageSpec,
    p: ProcId,
    puts: Map<TensorId, SpecPut>,
    vacated: Seq<StorageId>,
)
    requires
        pre.spec_inv(),
        forall|s: StorageId| #[trigger] vacated.contains(s) <==> exists|y: TensorId| #[trigger] puts.dom().contains(y)
            && pre.tensors.contains_key(y) && !pre.sees(p, pre.tensors[y]) && pre.tensors[y].storage == s,
    ensures
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && pre.storages[s].state == StorageState::Retained ==>
            holds_tensor(spec_put_tensors(pre, p, puts), s) || vacated.contains(s),
{
    let tens = spec_put_tensors(pre, p, puts);
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && pre.storages[s].state == StorageState::Retained implies
        holds_tensor(tens, s) || vacated.contains(s) by {
        let y = choose|y: TensorId| #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s;
        if puts.contains_key(y) && !pre.sees(p, pre.tensors[y]) {
            assert(puts.dom().contains(y));
        } else {
            assert(tens.contains_key(y));
            assert(tens[y].storage == s);
        }
    };
}

/// The storages once a put's named storages were retained or freed, and the storages replaced
/// copies left were freed when empty, are those `spec_settled` states.
pub(crate) proof fn lemma_put_settled(
    pre: DeviceStorageSpec,
    tens: Map<TensorId, SpecTensor>,
    target: Map<StorageId, SpecStorage>,
    post: Map<StorageId, SpecStorage>,
)
    requires
        target.dom() == pre.storages.dom(),
        forall|s: StorageId| #[trigger] post.contains_key(s) ==> pre.storages.contains_key(s) && post[s] == target[s],
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !post.contains_key(s) ==>
            !target[s].pending() && !holds_tensor(tens, s),
        forall|s: StorageId| #[trigger] post.contains_key(s) && post[s].state == StorageState::Retained ==> holds_tensor(tens, s),
    ensures
        spec_settled(target, tens, post),
{
    assert forall|s: StorageId| #[trigger] post.contains_key(s) <==> (
        target.contains_key(s)
        && (target[s].pending() || exists|id: TensorId| #[trigger] tens.contains_key(id) && tens[id].storage == s)) by {
        if post.contains_key(s) {
            if !post[s].pending() {
                assert(holds_tensor(tens, s));
            }
        }
        if target.contains_key(s) && !post.contains_key(s) {
            assert(pre.storages.contains_key(s));
            assert(!holds_tensor(tens, s));
        }
    };
}

/// A storage's owner counts at most `u64::MAX` bytes at its location: the ledger keeps the sum
/// in a counter.
pub(crate) proof fn lemma_storage_bytes_bounded(m: DeviceStorage, d: DeploymentId, g: LocationId)
    requires
        m.wf_ledger(),
    ensures
        m.spec_view().storage_bytes(d, g) <= u64::MAX,
{
    assert(count_of(m.indexes.bytes.map_view(), (d, g)) == owned_bytes(storages_view(m.storages), d, g));
    assert(m.spec_view().storages_of(d, g) =~= owned(storages_view(m.storages), d, g));
}

/// `released_ok` depends on which storages a state holds alone.
pub(crate) proof fn lemma_released_same_dom(
    pre: DeviceStorageSpec,
    before: DeviceStorageSpec,
    after: DeviceStorageSpec,
    rel: Seq<StorageId>,
    len0: nat,
)
    requires
        released_ok(pre, before, rel, len0),
        forall|s: StorageId| #[trigger] after.storages.contains_key(s) <==> before.storages.contains_key(s),
    ensures
        released_ok(pre, after, rel, len0),
{
}

impl DeviceStorage {
    /// Adds location `l` to the locations the copies of a key are looked for at.
    pub(crate) fn ensure_location(&mut self, l: LocationId)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == old(self).spec_view(),
            final(self).devices.locations@.contains(l),
            final(self).queued() == old(self).queued(),
            forall|m: LocationId| #[trigger] old(self).devices.locations@.contains(m) ==> final(self).devices.locations@.contains(m),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).indexes.retained == old(self).indexes.retained,
            final(self).indexes.refs == old(self).indexes.refs,
            final(self).indexes.bytes == old(self).indexes.bytes,
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).procs@ == old(self).procs@,
            final(self).deployments@ == old(self).deployments@,
    {
        if !vec_set_contains(&self.devices.locations, l) {
            vec_set_insert(&mut self.devices.locations, l);
            proof {
                assert forall|m: LocationId| #[trigger] old(self).devices.locations@.contains(m) implies self.devices.locations@.contains(m) by {
                    assert(old(self).devices.locations@.to_set().contains(m));
                    assert(self.devices.locations@.to_set().contains(m));
                };
                assert(self.ledger_view_ok()) by {
                    assert forall|x: TensorId| #[trigger] tensors_view(self.tensors).contains_key(x) implies
                        self.devices.locations@.contains(x.1) by {
                        assert(old(self).devices.locations@.contains(x.1));
                    };
                };
                assert forall|g: LocationId| #[trigger] self.devices.gpu_locations@.contains(g) implies self.devices.locations@.contains(g) by {
                    assert(old(self).devices.locations@.contains(g));
                };
                assert(self.devices.locations@.to_set().contains(l));
            }
        }
    }

    /// Checks the puts `tensors` of `p`, of deployment `d`: each lies in an allocation `p` holds
    /// and has not put yet, at its location and within its observed size; no id repeats; an id
    /// that exists is a read-only copy of `d` put read-only again, which `p` sees or a discarded
    /// epoch published ([`Refusal::HiddenCopy`] otherwise); an exclusive tensor is alone in its
    /// allocation. Returns the ids in order and the storages the puts name, each once.
    pub(crate) fn check_puts(
        &self,
        p: ProcId,
        d: DeploymentId,
        tensors: &Vec<Put>,
        storages: &Vec<StorageId>,
    ) -> (res: Result<(Vec<TensorId>, Vec<StorageId>), Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().procs.contains_key(p),
            d == self.spec_view().procs[p].identity.deployment,
        ensures
            match res {
                Ok((ids, named)) => puts_checked(self.spec_view(), p, d, tensors@, storages@, ids@, named@),
                Err(_) => true,
            },
    {
        let ghost sv = self.spec_view();
        let mut ids: Vec<TensorId> = Vec::new();
        let mut seen: DenseMap<TensorId, ()> = DenseMap::new();
        // The index of the first put in each storage named so far.
        let mut first: DenseMap<StorageId, usize> = DenseMap::new();
        let mut named: Vec<StorageId> = Vec::new();
        let mut i: usize = 0;
        while i < tensors.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                sv.procs.contains_key(p),
                d == sv.procs[p].identity.deployment,
                0 <= i <= tensors@.len(),
                ids@.len() == i,
                seq_unique(ids@),
                seen.wf(),
                seen.dom_spec() =~= ids@.to_set(),
                first.wf(),
                seq_unique(named@),
                first.dom_spec() =~= named@.to_set(),
                forall|j: int| 0 <= j < i ==> #[trigger] ids@[j] == put_id(sv, tensors@[j]),
                forall|j: int| 0 <= j < i ==> spec_put_fits(sv, p, #[trigger] ids@[j], put_spec(tensors@[j])),
                forall|j: int| 0 <= j < i && sv.tensors.contains_key(#[trigger] ids@[j]) ==> (
                    sv.tensors[ids@[j]].access == TensorAccess::Shared
                    && tensors@[j].access == TensorAccess::Shared
                    && sv.tensors[ids@[j]].publisher.0 == d
                    && (sv.sees(p, sv.tensors[ids@[j]]) || sv.dropped(sv.tensors[ids@[j]]))),
                forall|j: int, m: int|
                    #![trigger tensors@[j], tensors@[m]]
                    0 <= j < i && 0 <= m < i && j != m && tensors@[j].storage == tensors@[m].storage
                        ==> tensors@[j].access == TensorAccess::Shared && tensors@[m].access == TensorAccess::Shared,
                forall|s: StorageId| #[trigger] named@.contains(s) <==> exists|j: int| 0 <= j < i && tensors@[j].storage == s,
                forall|s: StorageId| #[trigger] first.dom_spec().contains(s) ==> {
                    let j = first.map_view()[s] as int;
                    &&& 0 <= j < i
                    &&& tensors@[j].storage == s
                },
            decreases tensors@.len() - i,
        {
            let t = &tensors[i];
            proof {
                assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            }
            let loc = match self.storages.get(&t.storage) {
                Some(rec) => {
                    let held = match rec.state {
                        StorageState::Allocated(StorageHolder::Proc(q)) => q == p,
                        _ => false,
                    };
                    if !held || rec.owner != d || t.offset > rec.size || t.len > rec.size - t.offset {
                        return Err(Refusal::NotAllocated);
                    }
                    rec.location
                }
                None => {
                    return Err(Refusal::NotAllocated);
                }
            };
            let x = (t.key, loc);
            if seen.contains_key(&x) {
                return Err(Refusal::Repeated);
            }
            proof {
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            match self.tensors.get(&x) {
                Some(existing) => {
                    if !matches!(existing.access, TensorAccess::Shared) || !matches!(t.access, TensorAccess::Shared) {
                        return Err(Refusal::ExclusivePutExists);
                    }
                    if existing.publisher.0 != d {
                        return Err(Refusal::ForeignDeployment);
                    }
                    proof {
                        assert(self.tensors.map_view()[x].wf());
                    }
                    // A copy the caller does not see is taken over only once the epoch that
                    // published it was discarded. An epoch held and not published reads its
                    // copy: its retainers stay on the storage its processes map.
                    if !self.sees(p, existing) && !self.dropped(existing) {
                        return Err(Refusal::HiddenCopy);
                    }
                }
                None => {}
            }
            proof {
                assert(first.map_view().dom() =~= first.dom_spec());
            }
            let ghost first0 = first;
            let ghost named0 = named@;
            // An exclusive tensor is alone in its allocation: a storage named twice holds
            // read-only tensors alone.
            match first.get(&t.storage) {
                Some(j) => {
                    let j = *j;
                    if matches!(t.access, TensorAccess::Private) || matches!(tensors[j].access, TensorAccess::Private) {
                        return Err(Refusal::NotAllocated);
                    }
                }
                None => {
                    first.insert(t.storage, i);
                    named.push(t.storage);
                    proof {
                        assert(first.map_view().dom() =~= first.dom_spec());
                        assert(!named0.contains(t.storage)) by {
                            assert(!named0.to_set().contains(t.storage));
                        };
                        assert forall|a: int, b: int| 0 <= a < named@.len() && 0 <= b < named@.len() && a != b
                            implies named@[a] != named@[b] by {
                            if a == named0.len() {
                                assert(named0.contains(named@[b]));
                            } else if b == named0.len() {
                                assert(named0.contains(named@[a]));
                            }
                        };
                    }
                }
            }
            let ghost ids0 = ids@;
            seen.insert(x, ());
            ids.push(x);
            proof {
                assert(seen.map_view().dom() =~= seen.dom_spec());
                assert(first.map_view().dom() =~= first.dom_spec());
                assert(ids@[i as int] == put_id(sv, tensors@[i as int]));
                assert(!ids0.contains(x)) by {
                    assert(!ids0.to_set().contains(x));
                };
                assert(seq_unique(ids@)) by {
                    assert forall|a: int, b: int| 0 <= a < ids@.len() && 0 <= b < ids@.len() && a != b implies ids@[a] != ids@[b] by {
                        if a == i as int {
                            assert(ids0.contains(ids@[b]));
                        } else if b == i as int {
                            assert(ids0.contains(ids@[a]));
                        }
                    };
                };
                assert forall|j: int, m: int|
                    #![trigger tensors@[j], tensors@[m]]
                    0 <= j < i + 1 && 0 <= m < i + 1 && j != m && tensors@[j].storage == tensors@[m].storage
                    implies tensors@[j].access == TensorAccess::Shared && tensors@[m].access == TensorAccess::Shared by {
                    if j == i || m == i {
                        let other = if j == i { m } else { j };
                        let s = tensors@[i as int].storage;
                        assert(0 <= other < i && tensors@[other].storage == s);
                        assert(named0.contains(s));
                        assert(first0.dom_spec().contains(s)) by {
                            assert(named0.to_set().contains(s));
                        };
                        let f = first0.map_view()[s] as int;
                        if f != other {
                            assert(tensors@[f].storage == tensors@[other].storage);
                        }
                    }
                };
                assert forall|s: StorageId| #[trigger] named@.contains(s) <==> exists|j: int| 0 <= j < i + 1 && tensors@[j].storage == s by {
                    if exists|j: int| 0 <= j < i + 1 && tensors@[j].storage == s {
                        let j = choose|j: int| 0 <= j < i + 1 && tensors@[j].storage == s;
                        if j < i {
                            assert(named0.contains(s));
                        } else {
                            assert(first.dom_spec().contains(s));
                            assert(named@.to_set().contains(s));
                        }
                    }
                    if named@.contains(s) && !named0.contains(s) {
                        assert(s == tensors@[i as int].storage);
                    }
                };
                assert forall|s: StorageId| #[trigger] first.dom_spec().contains(s) implies {
                    let j = first.map_view()[s] as int;
                    &&& 0 <= j < i + 1
                    &&& tensors@[j].storage == s
                } by {
                    if s != tensors@[i as int].storage {
                        assert(first0.dom_spec().contains(s));
                    }
                };
            }
            i += 1;
        }

        // The storages the put names besides its tensors' are allocations the caller holds and
        // has not put yet, of its deployment, as its tensors' are; each joins `named` once, and
        // one no tensor lies in is freed with the put's other empty storages ([`Self::do_put`]).
        let ghost from_tensors = named@;
        let mut k: usize = 0;
        while k < storages.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                sv.procs.contains_key(p),
                d == sv.procs[p].identity.deployment,
                0 <= k <= storages@.len(),
                first.wf(),
                seq_unique(named@),
                first.dom_spec() =~= named@.to_set(),
                forall|s: StorageId| #[trigger] from_tensors.contains(s) <==>
                    exists|j: int| 0 <= j < tensors@.len() && tensors@[j].storage == s,
                forall|s: StorageId| #[trigger] named@.contains(s) <==>
                    (from_tensors.contains(s) || storages@.subrange(0, k as int).contains(s)),
                forall|s: StorageId| #[trigger] storages@.subrange(0, k as int).contains(s) ==> spec_put_names(sv, p, s),
            decreases storages@.len() - k,
        {
            let s = storages[k];
            proof {
                assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            }
            match self.storages.get(&s) {
                Some(rec) => {
                    let held = match rec.state {
                        StorageState::Allocated(StorageHolder::Proc(q)) => q == p,
                        _ => false,
                    };
                    if !held || rec.owner != d {
                        return Err(Refusal::NotAllocated);
                    }
                }
                None => {
                    return Err(Refusal::NotAllocated);
                }
            }
            proof {
                assert(first.map_view().dom() =~= first.dom_spec());
            }
            let ghost named0 = named@;
            if !first.contains_key(&s) {
                first.insert(s, k);
                named.push(s);
                proof {
                    assert(first.map_view().dom() =~= first.dom_spec());
                    assert(!named0.contains(s)) by {
                        assert(!named0.to_set().contains(s));
                    };
                    assert forall|a: int, b: int| 0 <= a < named@.len() && 0 <= b < named@.len() && a != b
                        implies named@[a] != named@[b] by {
                        if a == named0.len() {
                            assert(named0.contains(named@[b]));
                        } else if b == named0.len() {
                            assert(named0.contains(named@[a]));
                        }
                    };
                }
            } else {
                proof {
                    assert(named0.to_set().contains(s));
                }
            }
            proof {
                assert(storages@.subrange(0, k + 1) =~= storages@.subrange(0, k as int).push(s));
                assert(spec_put_names(sv, p, s));
                assert forall|t: StorageId| #[trigger] named@.contains(t) <==>
                    (from_tensors.contains(t) || storages@.subrange(0, k + 1).contains(t)) by {
                    if named@.contains(t) && !named0.contains(t) {
                        assert(t == s);
                        assert(storages@.subrange(0, k + 1)[k as int] == s);
                    }
                    if storages@.subrange(0, k + 1).contains(t) && !storages@.subrange(0, k as int).contains(t) {
                        let m = choose|m: int| 0 <= m < k + 1 && #[trigger] storages@.subrange(0, k + 1)[m] == t;
                        if m < k {
                            assert(storages@.subrange(0, k as int)[m] == t);
                        }
                        assert(t == s);
                        assert(named0.contains(s) || named@.contains(s));
                    }
                };
                assert forall|t: StorageId| #[trigger] storages@.subrange(0, k + 1).contains(t) implies spec_put_names(sv, p, t) by {
                    let m = choose|m: int| 0 <= m < k + 1 && #[trigger] storages@.subrange(0, k + 1)[m] == t;
                    if m < k {
                        assert(storages@.subrange(0, k as int)[m] == t);
                    }
                };
            }
            k += 1;
        }
        proof {
            assert(storages@.subrange(0, storages@.len() as int) =~= storages@);
        }
        Ok((ids, named))
    }

    /// Puts tensor `x` of put `t` for `p` (retainer `ret`, publisher `(d, ep)`) in a ledger whose
    /// tensor `x` is as in `pre`: a new key lies in `t`'s storage; a read-only copy `p` does not
    /// see, which a discarded epoch published ([`Self::check_puts`]), takes `t`'s storage, range
    /// and record, and the storage it left is returned; a copy `p` sees gains `ret` alone.
    pub(crate) fn put_tensor(
        &mut self,
        x: TensorId,
        t: &Put,
        p: ProcId,
        ret: Retainer,
        Ghost(pre): Ghost<DeviceStorageSpec>,
    ) -> (vacated: Option<StorageId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().procs == pre.procs,
            old(self).spec_view().deployments == pre.deployments,
            old(self).spec_view().storages == pre.storages,
            pre.procs.contains_key(p),
            ret == pre.retainer_of(p),
            pre.storages.contains_key(t.storage),
            x.1 == pre.storages[t.storage].location,
            old(self).spec_view().tensors.contains_key(x) <==> pre.tensors.contains_key(x),
            pre.tensors.contains_key(x) ==> old(self).spec_view().tensors[x] == pre.tensors[x],
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: old(self).spec_view().tensors.insert(x, put_tensor_value(pre, p, x, put_spec(*t))),
                ..old(self).spec_view()
            }),
            final(self).queued() == old(self).queued(),
            vacated == (if pre.tensors.contains_key(x) && !pre.sees(p, pre.tensors[x]) {
                Some(pre.tensors[x].storage)
            } else {
                None
            }),
    {
        let (d, _, ep) = ret;
        let ghost cur = self.spec_view();
        proof {
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        if !self.tensors.contains_key(&x) {
            let mut retainers: Vec<Retainer> = Vec::new();
            retainers.push(ret);
            let mut wrote: Vec<ProcId> = Vec::new();
            let writer = if matches!(t.access, TensorAccess::Private) {
                wrote.push(p);
                Some(p)
            } else {
                None
            };
            let rec = TensorRecord {
                access: t.access,
                retainers,
                publisher: (d, ep),
                writer,
                standby: Vec::new(),
                storage: t.storage,
                wrote,
                offset: t.offset,
                len: t.len,
                meta: copy_vec(&t.meta),
            };
            proof {
                assert(rec.retainers@ =~= seq![ret]);
                assert(rec.retainers@.to_set() =~= Set::<Retainer>::empty().insert(ret));
                assert(rec.standby@.to_set() =~= Set::<ProcId>::empty());
                if matches!(t.access, TensorAccess::Private) {
                    assert(rec.wrote@ =~= seq![p]);
                    assert(rec.wrote@.to_set() =~= Set::<ProcId>::empty().insert(p));
                } else {
                    assert(rec.wrote@.to_set() =~= Set::<ProcId>::empty());
                }
                assert(rec.spec_view() =~~= put_tensor_value(pre, p, x, put_spec(*t)));
            }
            // The copies of a key are looked for at every location a tensor lies at.
            self.ensure_location(x.1);
            self.insert_tensor(x, rec);
            proof {
                assert(self.spec_view() =~~= DeviceStorageSpec {
                    tensors: cur.tensors.insert(x, put_tensor_value(pre, p, x, put_spec(*t))),
                    ..cur
                });
            }
            None
        } else {
            let seen_by = match self.tensors.get(&x) {
                Some(existing) => {
                    proof {
                        assert(self.tensors.map_view()[x].wf());
                    }
                    self.sees(p, existing)
                }
                None => true,
            };
            let mut rec = self.remove_tensor(x);
            let ghost removed = self.spec_view();
            proof {
                assert(removed.tensors =~= cur.tensors.remove(x));
                assert(removed == (DeviceStorageSpec { tensors: removed.tensors, ..cur }));
            }
            vec_set_insert(&mut rec.retainers, ret);
            let mut vacated: Option<StorageId> = None;
            if !seen_by {
                vacated = Some(rec.storage);
                rec.publisher = (d, ep);
                rec.storage = t.storage;
                rec.offset = t.offset;
                rec.len = t.len;
                rec.meta = copy_vec(&t.meta);
            }
            proof {
                assert(rec.spec_view() =~~= put_tensor_value(pre, p, x, put_spec(*t)));
                assert(self.ledger_view_ok());
                assert(self.devices.locations@.contains(x.1));
            }
            self.insert_tensor(x, rec);
            proof {
                let v = put_tensor_value(pre, p, x, put_spec(*t));
                assert(self.spec_view().tensors =~= removed.tensors.insert(x, v));
                assert(self.spec_view().tensors =~= cur.tensors.insert(x, v));
                assert(self.spec_view() == (DeviceStorageSpec { tensors: self.spec_view().tensors, ..removed }));
            }
            vacated
        }
    }

    /// Whether no tensor lies in storage `s`, and its size; `None` when the ledger holds no `s`.
    pub(crate) fn storage_empty(&self, s: StorageId) -> (res: Option<(bool, u64)>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some((empty, size)) => {
                    &&& self.spec_view().storages.contains_key(s)
                    &&& size as nat == self.spec_view().storages[s].size
                    &&& (empty <==> members_view(self.indexes.members)[s].is_empty())
                    &&& (empty <==> !holds_tensor(self.spec_view().tensors, s))
                }
                None => !self.spec_view().storages.contains_key(s),
            },
    {
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
        }
        match self.storages.get(&s) {
            Some(rec) => {
                let members = match self.indexes.members.get(&s) {
                    Some(m) => m,
                    None => {
                        proof { assert(false); }
                        return None;
                    }
                };
                let empty = members.is_empty();
                proof {
                    let mem = members_view(self.indexes.members);
                    let sv = self.spec_view();
                    assert(mem[s] == members.dom_spec());
                    members.lemma_wf_facts();
                    if empty {
                        assert(members.dom_spec() =~= Set::<TensorId>::empty());
                        assert forall|x: TensorId| !(#[trigger] sv.tensors.contains_key(x) && sv.tensors[x].storage == s) by {
                            if sv.tensors.contains_key(x) && sv.tensors[x].storage == s {
                                assert(mem[sv.tensors[x].storage].contains(x));
                            }
                        };
                    } else {
                        let x = members.keys_spec()[0];
                        assert(members.dom_spec().contains(x));
                        assert(mem.contains_key(s) && mem[s].contains(x));
                        assert(sv.tensors.contains_key(x) && sv.tensors[x].storage == s);
                    }
                }
                Some((empty, rec.size))
            }
            None => None,
        }
    }

    pub(crate) fn do_put(&mut self, proc_id: ProcId, tensors: Vec<Put>, storages: Vec<StorageId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Put { proc_id, tensors, storages }),
    {
        let ghost given = tensors@;
        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        if !self.is_held(proc_id) {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                self.refuse(Refusal::UnknownProcess);
                return;
            }
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let ep = self.procs[p_idx].1.epoch;
        let ret: Retainer = (d, self.procs[p_idx].1.identity.scope, ep);
        let ghost pre = old(self).spec_view();
        let ghost puts = puts_view(pre, given);
        proof {
            assert(pre.procs[proc_id].identity.deployment == d);
            assert(pre.procs[proc_id].epoch == ep);
            assert(pre.retainer_of(proc_id) == ret);
        }
        let ghost listed = storages@.to_set();
        let (ids, named) = match self.check_puts(proc_id, d, &tensors, &storages) {
            Ok(checked) => checked,
            Err(reason) => {
                self.refuse(reason);
                return;
            }
        };
        let ghost target = spec_put_storages(pre.storages, puts, listed);
        proof {
            lemma_puts_view(pre, proc_id, d, given, storages@, ids@, named@);
            assert(ids@.subrange(0, 0) =~= Seq::<TensorId>::empty());
            assert(ids@.subrange(0, 0).to_set() =~= Set::<TensorId>::empty());
        }
        // Every put's tensor, in order; `vacated` gathers the storages replaced copies left.
        let mut vacated: Vec<StorageId> = Vec::new();
        let mut vac: DenseMap<StorageId, ()> = DenseMap::new();
        let ghost mut done: Set<TensorId> = Set::empty();
        proof {
            assert(vac.dom_spec() =~= vacated@.to_set());
        }
        let mut k: usize = 0;
        while k < tensors.len()
            invariant
                self.wf_struct(),
                pre == old(self).spec_view(),
                pre.spec_inv(),
                given == tensors@,
                puts == puts_view(pre, given),
                puts_checked(pre, proc_id, d, given, storages@, ids@, named@),
                puts.dom() == ids@.to_set(),
                forall|j: int| 0 <= j < ids@.len() ==> #[trigger] puts[ids@[j]] == put_spec(given[j]),
                pre.procs.contains_key(proc_id),
                ret == pre.retainer_of(proc_id),
                d == pre.procs[proc_id].identity.deployment,
                ep == pre.procs[proc_id].epoch,
                0 <= k <= tensors@.len(),
                done == ids@.subrange(0, k as int).to_set(),
                self.spec_view() == (DeviceStorageSpec { tensors: self.spec_view().tensors, ..pre }),
                forall|y: TensorId| #[trigger] self.spec_view().tensors.contains_key(y) <==> (pre.tensors.contains_key(y) || done.contains(y)),
                forall|y: TensorId| #[trigger] self.spec_view().tensors.contains_key(y) ==> self.spec_view().tensors[y] == (
                    if done.contains(y) { put_tensor_value(pre, proc_id, y, puts[y]) } else { pre.tensors[y] }),
                vac.wf(),
                seq_unique(vacated@),
                vac.dom_spec() =~= vacated@.to_set(),
                forall|s: StorageId| #[trigger] vacated@.contains(s) <==> exists|y: TensorId| #[trigger] done.contains(y)
                    && pre.tensors.contains_key(y) && !pre.sees(proc_id, pre.tensors[y]) && pre.tensors[y].storage == s,
                self.queued() == old(self).queued(),
            decreases tensors@.len() - k,
        {
            let x = ids[k];
            let ghost done0 = done;
            proof {
                assert(ids@.subrange(0, k + 1) =~= ids@.subrange(0, k as int).push(x));
                assert(!done.contains(x)) by {
                    if done.contains(x) {
                        assert(ids@.subrange(0, k as int).contains(x));
                        let m = choose|m: int| 0 <= m < k && ids@.subrange(0, k as int)[m] == x;
                        assert(ids@[m] == ids@[k as int]);
                    }
                };
                assert(x == put_id(pre, given[k as int]));
                assert(spec_put_fits(pre, proc_id, ids@[k as int], put_spec(given[k as int])));
                assert(puts[x] == put_spec(given[k as int]));
                assert(self.spec_view().tensors.contains_key(x) <==> pre.tensors.contains_key(x));
                if pre.tensors.contains_key(x) {
                    assert(self.spec_view().tensors[x] == pre.tensors[x]);
                }
            }
            let left = self.put_tensor(x, &tensors[k], proc_id, ret, Ghost(pre));
            proof {
                done = done.insert(x);
                assert(done =~= ids@.subrange(0, k + 1).to_set());
            }
            let ghost vac_before = vacated@;
            match left {
                Some(s0) => {
                    proof {
                        assert(vac.map_view().dom() =~= vac.dom_spec());
                    }
                    if !vac.contains_key(&s0) {
                        vac.insert(s0, ());
                        vacated.push(s0);
                        proof {
                            assert(vac.map_view().dom() =~= vac.dom_spec());
                            assert(!vac_before.contains(s0)) by {
                                assert(!vac_before.to_set().contains(s0));
                            };
                            assert(seq_unique(vacated@)) by {
                                assert forall|a: int, b: int| 0 <= a < vacated@.len() && 0 <= b < vacated@.len() && a != b
                                    implies vacated@[a] != vacated@[b] by {
                                    if a == vac_before.len() {
                                        assert(vac_before.contains(vacated@[b]));
                                    } else if b == vac_before.len() {
                                        assert(vac_before.contains(vacated@[a]));
                                    }
                                };
                            };
                            assert forall|s: StorageId| #[trigger] vacated@.contains(s) <==> (vac_before.contains(s) || left == Some(s)) by {
                                if vacated@.contains(s) && s != s0 {
                                    let a = choose|a: int| 0 <= a < vacated@.len() && vacated@[a] == s;
                                    assert(vac_before[a] == s);
                                }
                            };
                        }
                    } else {
                        proof {
                            assert(vac_before.to_set().contains(s0));
                            assert(vac_before.contains(s0));
                            assert forall|s: StorageId| #[trigger] vacated@.contains(s) <==> (vac_before.contains(s) || left == Some(s)) by {};
                        }
                    }
                }
                None => {
                    proof {
                        assert forall|s: StorageId| #[trigger] vacated@.contains(s) <==> (vac_before.contains(s) || left == Some(s)) by {};
                    }
                }
            }
            proof {
                assert forall|s: StorageId| #[trigger] vacated@.contains(s) <==> exists|y: TensorId| #[trigger] done.contains(y)
                    && pre.tensors.contains_key(y) && !pre.sees(proc_id, pre.tensors[y]) && pre.tensors[y].storage == s by {
                    if vacated@.contains(s) {
                        if vac_before.contains(s) {
                            let y = choose|y: TensorId| #[trigger] done0.contains(y)
                                && pre.tensors.contains_key(y) && !pre.sees(proc_id, pre.tensors[y]) && pre.tensors[y].storage == s;
                            assert(done.contains(y));
                        } else {
                            assert(left == Some(s));
                            assert(done.contains(x));
                        }
                    }
                    if exists|y: TensorId| #[trigger] done.contains(y)
                        && pre.tensors.contains_key(y) && !pre.sees(proc_id, pre.tensors[y]) && pre.tensors[y].storage == s {
                        let y = choose|y: TensorId| #[trigger] done.contains(y)
                            && pre.tensors.contains_key(y) && !pre.sees(proc_id, pre.tensors[y]) && pre.tensors[y].storage == s;
                        if y == x {
                            assert(left == Some(s));
                        } else {
                            assert(done0.contains(y));
                            assert(vac_before.contains(s));
                        }
                    }
                };
            }
            k += 1;
        }
        let ghost mid = self.spec_view();
        proof {
            assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
            assert(done == puts.dom());
            lemma_put_tensors(pre, proc_id, puts, mid.tensors);
            lemma_put_retained(pre, proc_id, puts, vacated@);
            assert forall|s: StorageId| #[trigger] vacated@.contains(s) implies exists|y: TensorId|
                #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s by {
                let y = choose|y: TensorId| #[trigger] done.contains(y)
                    && pre.tensors.contains_key(y) && !pre.sees(proc_id, pre.tensors[y]) && pre.tensors[y].storage == s;
                assert(pre.tensors.contains_key(y));
            };
            lemma_put_storages(pre, proc_id, d, given, storages@, ids@, named@, vacated@);
            assert(named@.subrange(0, 0).to_set() =~= Set::<StorageId>::empty());
        }
        // The allocations the put names, its tensors' and those it lists, are retained from now
        // on; one no tensor lies in goes.
        let mut released: Vec<StorageId> = Vec::new();
        let ghost mut settled: Set<StorageId> = Set::empty();
        proof {
            assert(self.spec_view().storages == pre.storages);
            assert(released_ok(pre, self.spec_view(), released@, 0));
        }
        let mut n: usize = 0;
        while n < named.len()
            invariant
                self.wf_struct(),
                pre == old(self).spec_view(),
                self.spec_view() == (DeviceStorageSpec { storages: self.spec_view().storages, ..mid }),
                mid.tensors == spec_put_tensors(pre, proc_id, puts),
                mid == (DeviceStorageSpec { tensors: mid.tensors, ..pre }),
                put_storages_facts(pre, puts, listed, target, named@, vacated@),
                0 <= n <= named@.len(),
                seq_unique(named@),
                settled == named@.subrange(0, n as int).to_set(),
                released_ok(pre, self.spec_view(), released@, 0),
                forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s) ==>
                    pre.storages.contains_key(s)
                    && self.spec_view().storages[s] == (if settled.contains(s) { target[s] } else { pre.storages[s] }),
                forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !self.spec_view().storages.contains_key(s) ==>
                    settled.contains(s) && !holds_tensor(mid.tensors, s),
                forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s)
                    && self.spec_view().storages[s].state == StorageState::Retained ==>
                    holds_tensor(mid.tensors, s) || vacated@.contains(s),
                self.queued() == old(self).queued(),
            decreases named@.len() - n,
        {
            let s = named[n];
            let ghost before = self.spec_view();
            let ghost rel_before = released@;
            proof {
                assert(named@.subrange(0, n + 1) =~= named@.subrange(0, n as int).push(s));
                assert(!settled.contains(s)) by {
                    if settled.contains(s) {
                        assert(named@.subrange(0, n as int).contains(s));
                        let m = choose|m: int| 0 <= m < n && named@.subrange(0, n as int)[m] == s;
                        assert(named@[m] == named@[n as int]);
                    }
                };
                assert(named@.contains(s));
                assert(before.storages.contains_key(s));
            }
            let (empty, size) = match self.storage_empty(s) {
                Some(found) => found,
                None => {
                    proof { assert(false); }
                    return;
                }
            };
            if empty {
                self.remove_storage(s);
                released.push(s);
                proof {
                    lemma_released_step(pre, before, self.spec_view(), rel_before, released@, 0, Some(s));
                }
            } else {
                proof {
                    lemma_storage_bytes_bounded(*self, before.storages[s].owner, before.storages[s].location);
                }
                self.update_storage(s, size, StorageState::Retained);
                proof {
                    lemma_released_same_dom(pre, before, self.spec_view(), released@, 0);
                }
            }
            proof {
                settled = settled.insert(s);
                assert(settled =~= named@.subrange(0, n + 1).to_set());
                let cur = self.spec_view();
                assert(target[s] == (SpecStorage { state: StorageState::Retained, ..pre.storages[s] }));
                assert forall|t: StorageId| #[trigger] cur.storages.contains_key(t) implies
                    pre.storages.contains_key(t)
                    && cur.storages[t] == (if settled.contains(t) { target[t] } else { pre.storages[t] }) by {
                    if t != s {
                        assert(before.storages.contains_key(t));
                    }
                };
                assert forall|t: StorageId| #[trigger] pre.storages.contains_key(t) && !cur.storages.contains_key(t) implies
                    settled.contains(t) && !holds_tensor(mid.tensors, t) by {
                    if t != s {
                        assert(!before.storages.contains_key(t));
                    }
                };
                assert forall|t: StorageId| #[trigger] cur.storages.contains_key(t)
                    && cur.storages[t].state == StorageState::Retained implies
                    holds_tensor(mid.tensors, t) || vacated@.contains(t) by {
                    if t != s {
                        assert(before.storages.contains_key(t));
                    }
                };
            }
            n += 1;
        }
        proof {
            assert(named@.subrange(0, named@.len() as int) =~= named@);
            assert(settled == named@.to_set());
            assert(vacated@.subrange(0, vacated@.len() as int) =~= vacated@);
            let cur = self.spec_view();
            assert forall|t: StorageId| #[trigger] cur.storages.contains_key(t) implies
                pre.storages.contains_key(t) && cur.storages[t] == target[t] by {
                if !named@.contains(t) {
                    assert(!settled.contains(t));
                }
            };
            assert forall|t: StorageId| #[trigger] pre.storages.contains_key(t) && !cur.storages.contains_key(t) implies
                !target[t].pending() && !holds_tensor(mid.tensors, t) by {
                assert(settled.contains(t));
                assert(named@.contains(t));
            };
        }
        // A storage a replaced copy left goes once no tensor lies in it.
        let mut v: usize = 0;
        while v < vacated.len()
            invariant
                self.wf_struct(),
                pre == old(self).spec_view(),
                self.spec_view() == (DeviceStorageSpec { storages: self.spec_view().storages, ..mid }),
                mid.tensors == spec_put_tensors(pre, proc_id, puts),
                put_storages_facts(pre, puts, listed, target, named@, vacated@),
                0 <= v <= vacated@.len(),
                seq_unique(vacated@),
                released_ok(pre, self.spec_view(), released@, 0),
                forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s) ==>
                    pre.storages.contains_key(s) && self.spec_view().storages[s] == target[s],
                forall|s: StorageId| #[trigger] pre.storages.contains_key(s) && !self.spec_view().storages.contains_key(s) ==>
                    !target[s].pending() && !holds_tensor(mid.tensors, s),
                forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s)
                    && self.spec_view().storages[s].state == StorageState::Retained ==>
                    holds_tensor(mid.tensors, s) || vacated@.subrange(v as int, vacated@.len() as int).contains(s),
                self.queued() == old(self).queued(),
            decreases vacated@.len() - v,
        {
            let s = vacated[v];
            let ghost before = self.spec_view();
            let ghost rel_before = released@;
            proof {
                assert(vacated@.contains(s));
            }
            match self.storage_empty(s) {
                Some((empty, _)) => {
                    if empty {
                        self.remove_storage(s);
                        released.push(s);
                        proof {
                            lemma_released_step(pre, before, self.spec_view(), rel_before, released@, 0, Some(s));
                        }
                    }
                }
                None => {}
            }
            proof {
                let cur = self.spec_view();
                assert(vacated@.contains(s) && !named@.contains(s));
                assert forall|t: StorageId| #[trigger] cur.storages.contains_key(t) implies
                    pre.storages.contains_key(t) && cur.storages[t] == target[t] by {
                    assert(before.storages.contains_key(t));
                };
                assert forall|t: StorageId| #[trigger] pre.storages.contains_key(t) && !cur.storages.contains_key(t) implies
                    !target[t].pending() && !holds_tensor(mid.tensors, t) by {
                    if t == s && before.storages.contains_key(t) {
                        assert(target[t] == pre.storages[t]);
                    }
                };
                assert forall|t: StorageId| #[trigger] cur.storages.contains_key(t) && cur.storages[t].state == StorageState::Retained implies
                    holds_tensor(mid.tensors, t) || vacated@.subrange(v + 1, vacated@.len() as int).contains(t) by {
                    assert(before.storages.contains_key(t) && before.storages[t] == cur.storages[t]);
                    if !holds_tensor(mid.tensors, t) {
                        assert(vacated@.subrange(v as int, vacated@.len() as int).contains(t));
                        let m = choose|m: int| 0 <= m < vacated@.len() - v && vacated@.subrange(v as int, vacated@.len() as int)[m] == t;
                        if m == 0 {
                            assert(t == s);
                        } else {
                            assert(vacated@.subrange(v + 1, vacated@.len() as int)[m - 1] == t);
                        }
                    }
                };
            }
            v += 1;
        }
        let ghost rel = released@;
        self.answer(Output::Done(Done::Put), released);
        proof {
            let post = self.spec_view();
            assert(vacated@.subrange(vacated@.len() as int, vacated@.len() as int) =~= Seq::<StorageId>::empty());
            lemma_put_settled(pre, mid.tensors, target, post.storages);
            assert forall|t: StorageId| #[trigger] listed.contains(t) implies spec_put_names(pre, proc_id, t) by {
                assert(storages@.contains(t));
            };
            assert(spec_put(pre, post, proc_id, puts, listed));
            lemma_step_put_preserves(pre, post, proc_id, puts, listed);
            lemma_effects_released(pre, post, pre, rel, appended(old(self).queued(), self.queued()));
        }
    }
}

} // verus!
