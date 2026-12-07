//! The invariant kept by the steps of the allocations, retention, fences, moves, sessions
//! and pruning.

// The specification's imports, state and views.
use super::*;

verus! {

broadcast use {
    group_btree_axioms,
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && (location != g ==> post.shrinks_at(pre, dd, g)) by {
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
    lemma_device_kept(pre, post, Some(location));
    lemma_outside_unchanged(pre, post);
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && (loc != g ==> post.shrinks_at(pre, dd, g)) by {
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
    lemma_device_kept(pre, post, Some(loc));
    lemma_outside_unchanged(pre, post);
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_unchanged(pre, post);
}

pub(crate) proof fn lemma_step_allocate_batch_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    location: LocationId,
    batch: Map<StorageId, nat>,
)
    requires
        pre.spec_inv(),
        spec_allocate_batch(pre, post, proc_id, location, batch),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
        spec_batch_atomicity_step(pre, post),
{
    let d = pre.procs[proc_id].identity.deployment;
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies
        !batch.contains_key(s) && post.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) && !pre.storages.contains_key(s)
    implies {
        &&& batch.contains_key(s)
        &&& post.storages[s].location == location
        &&& post.storages[s].owner == d
        &&& post.storages[s].state == StorageState::Allocating(StorageHolder::Proc(proc_id))
    } by {
        assert(batch.contains_key(s));
    };
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && (location != g ==> post.shrinks_at(pre, dd, g)) by {
        if dd != d || g != location {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(!batch.contains_key(s));
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };
    lemma_device_kept(pre, post, Some(location));
    lemma_outside_unchanged(pre, post);
}

pub(crate) proof fn lemma_step_allocated_batch_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    batch: Map<StorageId, nat>,
)
    requires
        pre.spec_inv(),
        spec_allocated_batch(pre, post, batch),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
        spec_batch_atomicity_step(pre, post),
{
    let (p, d, loc) = choose|p: ProcId, d: DeploymentId, loc: LocationId| {
        &&& pre.is_connected(p)
        &&& forall|s: StorageId| #[trigger] batch.contains_key(s) ==> {
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(p))
            &&& pre.storages[s].owner == d
            &&& pre.storages[s].location == loc
            &&& pre.storages[s].size <= batch[s]
        }
        &&& post.storages == pre.storages.union_prefer_right(
            Map::new(
                batch.dom(),
                |s: StorageId| SpecStorage {
                    size: batch[s],
                    state: StorageState::Allocated(StorageHolder::Proc(p)),
                    ..pre.storages[s]
                },
            ),
        )
        &&& spec_fits_at(post, d, loc)
        &&& post.device_fits(loc)
    };
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
        pre.storages.contains_key(s)
        && (!batch.contains_key(s) ==> post.storages[s] == pre.storages[s])
    by {};
    assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies
        post.storages.contains_key(s)
    by {};
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies
        !batch.contains_key(pre.tensors[id].storage)
    by {
        let s = pre.tensors[id].storage;
        if batch.contains_key(s) {
            assert(pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(p)));
        }
    };
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && (loc != g ==> post.shrinks_at(pre, dd, g)) by {
        if dd != d || g != loc {
            assert forall|s: StorageId| #[trigger] post.storages_of(dd, g).contains(s) implies
                pre.storages_of(dd, g).contains(s) && post.storages[s].size <= pre.storages[s].size
            by {
                assert(!batch.contains_key(s));
            };
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        }
    };
    lemma_device_kept(pre, post, Some(loc));
    lemma_outside_unchanged(pre, post);
}

pub(crate) proof fn lemma_step_unallocate_batch_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storages: Set<StorageId>,
)
    requires
        pre.spec_inv(),
        spec_unallocate_batch(pre, post, storages),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
        spec_batch_atomicity_step(pre, post),
{
    assert forall|id: (TensorKey, LocationId)| #[trigger] pre.tensors.contains_key(id) implies
        !storages.contains(pre.tensors[id].storage)
    by {
        let s = pre.tensors[id].storage;
        if storages.contains(s) {
            assert(pre.storages[s].pending());
        }
    };
    assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies
        pre.storages.contains_key(s) && post.storages[s] == pre.storages[s]
    by {};
    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_unchanged(pre, post);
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && (location != g ==> post.shrinks_at(pre, dd, g)) by {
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
    lemma_device_kept(pre, post, Some(location));
    lemma_outside_unchanged(pre, post);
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
        assert forall|dd: DeploymentId, g: LocationId|
            #![trigger post.fits(dd, g)]
            #![trigger post.shrinks_at(pre, dd, g)]
            post.gpu_locations.contains(g)
        implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
            lemma_usage_le_frame(pre, post, dd, g);
            assert(pre.fits(dd, g));
        };
        lemma_device_kept(pre, post, None);
        lemma_outside_unchanged(pre, post);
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
        assert forall|dd: DeploymentId, g: LocationId|
            #![trigger post.fits(dd, g)]
            #![trigger post.shrinks_at(pre, dd, g)]
            post.gpu_locations.contains(g)
        implies post.fits(dd, g) && (st.location != g ==> post.shrinks_at(pre, dd, g)) by {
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
        lemma_device_kept(pre, post, Some(st.location));
        lemma_outside_unchanged(pre, post);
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_unchanged(pre, post);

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

pub(crate) proof fn lemma_step_unretain_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    dropped: Set<(TensorKey, LocationId)>,
)
    requires
        pre.spec_inv(),
        spec_unretain(pre, post, proc_id, dropped),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    let ret = pre.retainer_of(proc_id);
    lemma_drop_settle_tensor_inv(pre, post, gone_unretain(ret, dropped));

    assert(post.dep_and_quota_inv());
    assert(post.proc_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_unchanged(pre, post);

    // Unretain only removes `ret` and never adds any retainer.
    assert(spec_scoped_step(pre, post)) by {
        assert forall|id: (TensorKey, LocationId)| #[trigger] post.tensors.contains_key(id) implies {
            &&& pre.tensors.contains_key(id)
            &&& post.tensors[id] == SpecTensor { retainers: post.tensors[id].retainers, ..pre.tensors[id] }
            &&& forall|r: Retainer| post.tensors[id].retainers.contains(r) ==> pre.tensors[id].retainers.contains(r)
        } by {};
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_shrunk(pre, post);
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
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
    assert(post.device_bound());
    lemma_outside_unchanged(pre, post);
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && (loc != g ==> post.shrinks_at(pre, dd, g)) by {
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
    lemma_device_kept(pre, post, Some(loc));
    lemma_outside_unchanged(pre, post);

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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_unchanged(pre, post);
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
        lemma_usage_le_frame(pre, post, dd, g);
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_shrunk(pre, post);
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
    };
}

} // verus!
