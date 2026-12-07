//! The specification's proofs: initiation, quota monotonicity, the induction of the
//! invariant over `spec_next`, and the safety properties S1 to S6.

// The specification's imports, state and views.
use super::*;

verus! {

broadcast use {
    group_btree_axioms,
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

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
        post.shrinks_at(pre, d, g),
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
    // The quota counts the keys of the items inside it, a subset of the same keys before.
    assert(post.inside_keys(d, g).subset_of(pre.inside_keys(d, g)));
    lemma_set_sum_subset_le(
        post.inside_keys(d, g),
        pre.inside_keys(d, g),
        |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
        |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
    );
    // Outside-quota reservations are likewise a subset of the keys before.
    assert(post.outside_keys(d, g).subset_of(pre.outside_keys(d, g)));
    lemma_set_sum_subset_le(
        post.outside_keys(d, g),
        pre.outside_keys(d, g),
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
        post.shrinks_at(pre, d, g),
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
        post.shrinks_at(pre, d, g),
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

/// A sum over a set is the sum over any larger set whose extra elements count nothing.
pub(crate) proof fn lemma_set_sum_zero_extend<K>(a: Set<K>, b: Set<K>, f: spec_fn(K) -> nat)
    requires
        b.finite(),
        a.subset_of(b),
        forall|x: K| #[trigger] b.contains(x) && !a.contains(x) ==> f(x) == 0,
    ensures
        set_sum(a, f) == set_sum(b, f),
    decreases b.len(),
{
    vstd::set_lib::lemma_len_subset(a, b);
    if b.difference(a).is_empty() {
        assert(a =~= b) by {
            assert forall|x: K| b.contains(x) implies a.contains(x) by {
                assert(!b.difference(a).contains(x));
            };
        };
        lemma_set_sum_eq(a, b, f, f);
    } else {
        let x = b.difference(a).choose();
        assert(b.difference(a).contains(x));
        lemma_set_sum_remove(b, x, f);
        vstd::set_lib::lemma_len_subset(b.remove(x), b);
        lemma_set_sum_zero_extend(a, b.remove(x), f);
    }
}

/// The deployments that may hold anything on a device form a finite set.
pub(crate) proof fn lemma_holders_finite(s: DeviceStorageSpec)
    requires
        s.procs.dom().finite(),
        s.lost.dom().finite(),
        s.storages.dom().finite(),
    ensures
        s.holders().finite(),
{
    lemma_map_finite(s.procs.dom(), |p: ProcId| s.procs[p].identity.deployment);
    lemma_map_finite(s.lost.dom(), |r: Retainer| r.0);
    lemma_map_finite(s.storages.dom(), |t: StorageId| s.storages[t].owner);
}

/// A deployment no process, lost reservation or storage names holds nothing on any device.
pub(crate) proof fn lemma_device_part_zero(s: DeviceStorageSpec, d: DeploymentId, g: LocationId)
    requires
        !s.holders().contains(d),
    ensures
        s.device_part(d, g) == 0,
{
    assert(s.storages_of(d, g) =~= Set::<StorageId>::empty()) by {
        assert forall|x: StorageId| !s.storages_of(d, g).contains(x) by {
            if s.storages_of(d, g).contains(x) {
                assert(s.storages.dom().map(|t: StorageId| s.storages[t].owner).contains(d));
            }
        };
    };
    assert(s.dep_connected_procs(d) =~= Set::<ProcId>::empty()) by {
        assert forall|p: ProcId| !s.dep_connected_procs(d).contains(p) by {
            if s.dep_connected_procs(d).contains(p) {
                assert(s.procs.dom().map(|q: ProcId| s.procs[q].identity.deployment).contains(d));
            }
        };
    };
    assert(s.dep_lost_retainers(d) =~= Set::<Retainer>::empty()) by {
        assert forall|r: Retainer| !s.dep_lost_retainers(d).contains(r) by {
            if s.dep_lost_retainers(d).contains(r) {
                assert(s.lost.dom().map(|rr: Retainer| rr.0).contains(d));
            }
        };
    };
    assert(s.worker_proc_keys(d, g) =~= Set::<(ScopeId, EpochId, ItemId)>::empty()) by {
        assert(s.dep_connected_procs(d).map(|p: ProcId| s.proc_res_keys(p, g))
            =~= Set::<Set<(ScopeId, EpochId, ItemId)>>::empty());
    };
    assert(s.worker_lost_keys(d, g) =~= Set::<(ScopeId, EpochId, ItemId)>::empty()) by {
        assert(s.dep_lost_retainers(d).map(|r: Retainer| s.lost_res_keys(r, g))
            =~= Set::<Set<(ScopeId, EpochId, ItemId)>>::empty());
    };
    assert(s.worker_keys(d, g) =~= Set::<(ScopeId, EpochId, ItemId)>::empty());
    lemma_set_sum_empty(|x: StorageId| s.storages[x].size);
    lemma_set_sum_empty(|k: (ScopeId, EpochId, ItemId)| s.worker_res(d, g, k.0, k.1, k.2));
}

/// What the ledger counts on `g` does not grow across a step where nothing any deployment holds
/// there, nor the Transfer Server's reservations there, grows.
pub(crate) proof fn lemma_device_usage_le(pre: DeviceStorageSpec, post: DeviceStorageSpec, g: LocationId)
    requires
        pre.procs.dom().finite(),
        pre.lost.dom().finite(),
        pre.storages.dom().finite(),
        post.procs.dom().finite(),
        post.lost.dom().finite(),
        post.storages.dom().finite(),
        forall|d: DeploymentId| #[trigger] post.shrinks_at(pre, d, g),
    ensures
        post.device_usage(g) <= pre.device_usage(g),
{
    lemma_holders_finite(pre);
    lemma_holders_finite(post);
    let u = pre.holders().union(post.holders());
    let fpost = |d: DeploymentId| post.device_part(d, g);
    let fpre = |d: DeploymentId| pre.device_part(d, g);
    assert forall|d: DeploymentId| #[trigger] u.contains(d) && !post.holders().contains(d) implies fpost(d) == 0 by {
        lemma_device_part_zero(post, d, g);
    };
    assert forall|d: DeploymentId| #[trigger] u.contains(d) && !pre.holders().contains(d) implies fpre(d) == 0 by {
        lemma_device_part_zero(pre, d, g);
    };
    lemma_set_sum_zero_extend(post.holders(), u, fpost);
    lemma_set_sum_zero_extend(pre.holders(), u, fpre);
    assert forall|d: DeploymentId| u.contains(d) implies fpost(d) <= fpre(d) by {
        assert(post.shrinks_at(pre, d, g));
    };
    lemma_set_sum_le(u, fpost, fpre);
    assert(post.shrinks_at(pre, 0, g));
}

/// Changing only the tensors and the storages keeps every deployment's reservations (inside and
/// outside its quota) and the Transfer Server's reservations unchanged.
pub(crate) proof fn lemma_res_unchanged_by_sto(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
)
    requires
        pre.proc_inv(),
        pre.dep_and_quota_inv(),
        post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }),
    ensures
        post.worker_bytes(d, g) == pre.worker_bytes(d, g),
        post.worker_outside_bytes(d, g) == pre.worker_outside_bytes(d, g),
        post.worker_all_bytes(d, g) == pre.worker_all_bytes(d, g),
        post.ts_bytes(g) == pre.ts_bytes(g),
{
    assert forall|k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2) == pre.worker_res(d, g, k.0, k.1, k.2) by {
        let slot = (g, k.2);
        let pre_ps = pre.procs.dom().filter(|p: ProcId|
            pre.procs[p].lifecycle == ProcLifecycle::Connected
            && pre.procs[p].identity.deployment == d
            && pre.procs[p].identity.scope == k.0
            && pre.procs[p].epoch == k.1
            && pre.procs[p].reservations.contains_key(slot)
            && pre.procs[p].reservations[slot] > 0);
        let post_ps = post.procs.dom().filter(|p: ProcId|
            post.procs[p].lifecycle == ProcLifecycle::Connected
            && post.procs[p].identity.deployment == d
            && post.procs[p].identity.scope == k.0
            && post.procs[p].epoch == k.1
            && post.procs[p].reservations.contains_key(slot)
            && post.procs[p].reservations[slot] > 0);
        assert(post_ps =~= pre_ps);
        assert(post_ps.map(|p: ProcId| post.procs[p].reservations[slot])
            =~= pre_ps.map(|p: ProcId| pre.procs[p].reservations[slot]));
        assert(post.worker_res_values(d, g, k.0, k.1, k.2) =~= pre.worker_res_values(d, g, k.0, k.1, k.2));
    };
    assert(post.worker_keys(d, g) =~= pre.worker_keys(d, g)) by {
        assert forall|k: (ScopeId, EpochId, ItemId)| post.worker_keys(d, g).contains(k) <==> pre.worker_keys(d, g).contains(k) by {
            lemma_worker_keys_iff(post, d, g, k);
            lemma_worker_keys_iff(pre, d, g, k);
        };
    };
    assert(post.inside_keys(d, g) =~= pre.inside_keys(d, g));
    assert(post.outside_keys(d, g) =~= pre.outside_keys(d, g));
    assert(post.ts_bytes(g) == pre.ts_bytes(g)) by {
        assert(post.ts_keys(g) =~= pre.ts_keys(g)) by {
            assert(post.ts_key_slots(g) =~= pre.ts_key_slots(g));
        };
        lemma_set_sum_eq(post.ts_keys(g), pre.ts_keys(g), |item: ItemId| post.ts.res[(g, item)], |item: ItemId| pre.ts.res[(g, item)]);
    };
    lemma_finite_product_union_worker_keys(pre, d, g);
    assert(post.worker_all_bytes(d, g) == pre.worker_all_bytes(d, g)) by {
        lemma_set_sum_eq(
            post.worker_keys(d, g),
            pre.worker_keys(d, g),
            |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
            |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
        );
    };
    assert(post.worker_outside_bytes(d, g) == pre.worker_outside_bytes(d, g)) by {
        vstd::set_lib::lemma_len_subset(post.outside_keys(d, g), post.worker_keys(d, g));
        lemma_set_sum_eq(
            post.outside_keys(d, g),
            pre.outside_keys(d, g),
            |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
            |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
        );
    };
    assert(post.worker_bytes(d, g) == pre.worker_bytes(d, g)) by {
        vstd::set_lib::lemma_len_subset(post.inside_keys(d, g), post.worker_keys(d, g));
        lemma_set_sum_eq(
            post.inside_keys(d, g),
            pre.inside_keys(d, g),
            |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
            |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
        );
    };
}

/// What a GPU counts is at least the size of any storage on it.
pub(crate) proof fn lemma_storage_device_member(pre: DeviceStorageSpec, s: StorageId)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(s),
    ensures
        pre.storages[s].size <= pre.device_usage(pre.storages[s].location),
{
    let d = pre.storages[s].owner;
    let g = pre.storages[s].location;
    assert(pre.storages_of(d, g).contains(s));
    lemma_set_sum_remove(pre.storages_of(d, g), s, |t: StorageId| pre.storages[t].size);
    lemma_holders_finite(pre);
    assert(pre.storages.dom().map(|t: StorageId| pre.storages[t].owner).contains(d));
    assert(pre.holders().contains(d));
    lemma_set_sum_remove(pre.holders(), d, |dd: DeploymentId| pre.device_part(dd, g));
}

/// Changing only the tensors and the storages, with only deployment `d`'s storage bytes at `g`
/// changing by `new_b - old_b`, changes `device_usage(g)` by the same difference.
pub(crate) proof fn lemma_device_usage_one_dep(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    d: DeploymentId,
    g: LocationId,
    old_b: nat,
    new_b: nat,
)
    requires
        pre.spec_inv(),
        post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }),
        post.storages.dom().finite(),
        post.storage_bytes(d, g) + old_b == pre.storage_bytes(d, g) + new_b,
        forall|dd: DeploymentId| dd != d ==> #[trigger] post.storage_bytes(dd, g) == pre.storage_bytes(dd, g),
    ensures
        post.device_usage(g) + old_b == pre.device_usage(g) + new_b,
{
    lemma_holders_finite(pre);
    lemma_holders_finite(post);
    let u = pre.holders().union(post.holders()).insert(d);
    let fpre = |dd: DeploymentId| pre.device_part(dd, g);
    let fpost = |dd: DeploymentId| post.device_part(dd, g);
    assert forall|dd: DeploymentId| #[trigger] u.contains(dd) && !pre.holders().contains(dd) implies fpre(dd) == 0 by {
        lemma_device_part_zero(pre, dd, g);
    };
    assert forall|dd: DeploymentId| #[trigger] u.contains(dd) && !post.holders().contains(dd) implies fpost(dd) == 0 by {
        lemma_device_part_zero(post, dd, g);
    };
    lemma_set_sum_zero_extend(pre.holders(), u, fpre);
    lemma_set_sum_zero_extend(post.holders(), u, fpost);
    lemma_set_sum_remove(u, d, fpre);
    lemma_set_sum_remove(u, d, fpost);
    assert forall|dd: DeploymentId| u.remove(d).contains(dd) implies fpost(dd) == fpre(dd) by {
        assert(dd != d);
        lemma_res_unchanged_by_sto(pre, post, dd, g);
    };
    lemma_set_sum_eq(u.remove(d), u.remove(d), fpost, fpre);
    lemma_res_unchanged_by_sto(pre, post, d, g);
}

/// If every deployment outside finite `hs` holds nothing on `g`, summing `device_part` over `hs`
/// matches `device_usage(g)` less the Transfer Server's reservations.
pub(crate) proof fn lemma_device_holders_sum(
    s: DeviceStorageSpec,
    hs: Set<DeploymentId>,
    g: LocationId,
    f: spec_fn(DeploymentId) -> nat,
)
    requires
        s.procs.dom().finite(),
        s.lost.dom().finite(),
        s.storages.dom().finite(),
        hs.finite(),
        forall|d: DeploymentId| f(d) == s.device_part(d, g),
        forall|d: DeploymentId| !hs.contains(d) ==> s.device_part(d, g) == 0,
    ensures
        set_sum(hs, f) + s.ts_bytes(g) == s.device_usage(g),
{
    lemma_holders_finite(s);
    let g_fn = |d: DeploymentId| s.device_part(d, g);
    let u = s.holders().union(hs);
    assert forall|d: DeploymentId| #[trigger] u.contains(d) && !s.holders().contains(d) implies g_fn(d) == 0 by {
        lemma_device_part_zero(s, d, g);
    };
    assert forall|d: DeploymentId| #[trigger] u.contains(d) && !hs.contains(d) implies g_fn(d) == 0 by {};
    lemma_set_sum_zero_extend(s.holders(), u, g_fn);
    lemma_set_sum_zero_extend(hs, u, g_fn);
    lemma_set_sum_eq(hs, hs, f, g_fn);
}

/// Two states with the same processes, lost reservations, storages and Transfer Server
/// reservations count the same bytes on `g`.
pub(crate) proof fn lemma_same_device_usage(
    a: DeviceStorageSpec,
    b: DeviceStorageSpec,
    g: LocationId,
)
    requires
        a.proc_inv(),
        a.dep_and_quota_inv(),
        a.storages.dom().finite(),
        b.proc_inv(),
        b.dep_and_quota_inv(),
        b.storages.dom().finite(),
        a.procs == b.procs,
        a.lost == b.lost,
        a.storages == b.storages,
        a.ts.res == b.ts.res,
    ensures
        a.device_usage(g) == b.device_usage(g),
{
    assert forall|d: DeploymentId| #[trigger] a.shrinks_at(b, d, g) by {
        assert(a.storages_of(d, g) =~= b.storages_of(d, g));
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            a.worker_res_values(d, g, sc, ep, it) =~= b.worker_res_values(d, g, sc, ep, it)
        by {};
        lemma_same_usage_if_same_res_and_sto(b, a, d, g);
    };
    assert forall|d: DeploymentId| #[trigger] b.shrinks_at(a, d, g) by {
        assert(b.storages_of(d, g) =~= a.storages_of(d, g));
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            b.worker_res_values(d, g, sc, ep, it) =~= a.worker_res_values(d, g, sc, ep, it)
        by {};
        lemma_same_usage_if_same_res_and_sto(a, b, d, g);
    };
    lemma_device_usage_le(b, a, g);
    lemma_device_usage_le(a, b, g);
}

/// A step keeps `device_bound` when it keeps every GPU's room and, at every GPU but `grown`,
/// nothing any deployment holds grows; at `grown`, if any, the step states the GPU's room holds
/// what the ledger counts there.
pub(crate) proof fn lemma_device_kept(pre: DeviceStorageSpec, post: DeviceStorageSpec, grown: Option<LocationId>)
    requires
        pre.spec_inv(),
        post.dep_and_quota_inv(),
        post.proc_inv(),
        post.tensor_inv(),
        post.device_room == pre.device_room,
        forall|d: DeploymentId, g: LocationId| post.gpu_locations.contains(g) && grown != Some(g)
            ==> #[trigger] post.shrinks_at(pre, d, g),
        match grown {
            Some(g) => post.device_fits(g),
            None => true,
        },
    ensures
        post.device_bound(),
{
    assert forall|g: LocationId| #[trigger] post.device_fits(g) by {
        if post.device_room.contains_key(g) && grown != Some(g) {
            assert(post.gpu_locations.contains(g));
            assert forall|d: DeploymentId| #[trigger] post.shrinks_at(pre, d, g) by {};
            lemma_device_usage_le(pre, post, g);
            assert(pre.device_fits(g));
        }
    };
}

/// A step that leaves `lost` unchanged keeps `no_lost_outside`.
pub(crate) proof fn lemma_no_lost_outside_kept(pre: DeviceStorageSpec, post: DeviceStorageSpec)
    requires
        pre.spec_inv(),
        post.lost == pre.lost,
    ensures
        post.no_lost_outside(),
{
    reveal(DeviceStorageSpec::no_lost_outside);
}

/// A step that keeps `outside_limits` unchanged and never grows `worker_outside_bytes` on any GPU
/// keeps `outside_bound`.
pub(crate) proof fn lemma_outside_shrunk(pre: DeviceStorageSpec, post: DeviceStorageSpec)
    requires
        pre.spec_inv(),
        post.dep_and_quota_inv(),
        post.outside_limits == pre.outside_limits,
        forall|d: DeploymentId, g: LocationId| post.gpu_locations.contains(g)
            ==> #[trigger] post.shrinks_at(pre, d, g),
    ensures
        post.outside_bound(),
{
    reveal(DeviceStorageSpec::outside_bound);
    reveal(DeviceStorageSpec::outside_limits_map_inv);
    assert forall|d: DeploymentId, g: LocationId| #[trigger] post.outside_fits(d, g) by {
        if post.outside_limits.contains_key((d, g)) {
            assert(post.gpu_locations.contains(g));
            assert(post.shrinks_at(pre, d, g));
            assert(pre.outside_fits(d, g));
        }
    };
}

/// A step that leaves processes, lost reservations, and outside-quota limits unchanged keeps
/// `outside_bound` and `no_lost_outside`.
pub(crate) proof fn lemma_outside_unchanged(pre: DeviceStorageSpec, post: DeviceStorageSpec)
    requires
        pre.spec_inv(),
        post.dep_and_quota_inv(),
        post.proc_inv(),
        post.procs == pre.procs,
        post.lost == pre.lost,
        post.outside_limits == pre.outside_limits,
    ensures
        post.outside_bound(),
        post.no_lost_outside(),
{
    reveal(DeviceStorageSpec::outside_bound);
    reveal(DeviceStorageSpec::no_lost_outside);
    assert forall|d: DeploymentId, g: LocationId| #[trigger] post.outside_fits(d, g) by {
        if post.outside_limits.contains_key((d, g)) {
            assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
                post.worker_res_values(d, g, sc, ep, it) =~= pre.worker_res_values(d, g, sc, ep, it)
            by {};
            assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
                post.worker_res(d, g, sc, ep, it) <= pre.worker_res(d, g, sc, ep, it)
            by {
                lemma_worker_res_le_if_values_bound(pre, post, d, g, sc, ep, it);
            };
            assert(post.worker_keys(d, g).subset_of(pre.worker_keys(d, g))) by {
                assert forall|k: (ScopeId, EpochId, ItemId)| post.worker_keys(d, g).contains(k)
                implies pre.worker_keys(d, g).contains(k) by {
                    lemma_worker_keys_iff(post, d, g, k);
                    lemma_worker_keys_iff(pre, d, g, k);
                };
            };
            lemma_finite_product_union_worker_keys(pre, d, g);
            lemma_finite_product_union_worker_keys(post, d, g);
            assert(post.outside_keys(d, g).subset_of(pre.outside_keys(d, g)));
            lemma_set_sum_subset_le(
                post.outside_keys(d, g),
                pre.outside_keys(d, g),
                |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
                |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
            );
            assert(pre.outside_fits(d, g));
        }
    };
}

/// `SetOutsideLimit(d, g, b)` keeps the invariant: it updates `(d, g)`'s outside-quota cap when
/// current outside-quota usage fits (or clears it for `b == 0`), and changes nothing else.
pub(crate) proof fn lemma_step_set_outside_limit_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    deployment: DeploymentId,
    gpu: LocationId,
    bytes: nat,
)
    requires
        pre.spec_inv(),
        spec_set_outside_limit(pre, post, deployment, gpu, bytes),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_hands_over_step(pre, post),
        spec_retired_step(pre, post),
        spec_priority_order_step(pre, post),
{
    assert(post.dep_and_quota_inv()) by {
        reveal(DeviceStorageSpec::outside_limits_map_inv);
    };
    assert(post.proc_inv());
    assert(post.tensor_inv());
    assert(post.task_inv());
    assert(post.reserved_live());
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
    };
    assert forall|d: DeploymentId, g: LocationId| #[trigger] post.shrinks_at(pre, d, g) && post.usage(d, g) == pre.usage(d, g) by {
        assert(post.storages_of(d, g) =~= pre.storages_of(d, g));
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res_values(d, g, sc, ep, it) =~= pre.worker_res_values(d, g, sc, ep, it)
        by {};
        lemma_same_usage_if_same_res_and_sto(pre, post, d, g);
    };
    assert forall|d: DeploymentId, g: LocationId| post.gpu_locations.contains(g) implies post.fits(d, g) by {
        assert(post.shrinks_at(pre, d, g));
        assert(pre.fits(d, g));
    };
    assert(post.outside_bound()) by {
        reveal(DeviceStorageSpec::outside_bound);
        assert forall|d: DeploymentId, g: LocationId| #[trigger] post.outside_fits(d, g) by {
            assert(post.shrinks_at(pre, d, g));
            if (d, g) != (deployment, gpu) {
                assert(pre.outside_fits(d, g));
            }
        };
    };
    lemma_device_kept(pre, post, None);
}

/// `Calibrate(g, b)` keeps the invariant: it sets the room of a GPU that had none, at no less
/// than what the ledger counts there, and changes nothing else.
pub(crate) proof fn lemma_step_calibrate_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    gpu: LocationId,
    bytes: nat,
)
    requires
        pre.spec_inv(),
        spec_calibrate(pre, post, gpu, bytes),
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
    // Nothing any deployment or the Transfer Server holds changes.
    assert forall|d: DeploymentId, g: LocationId| #[trigger] post.shrinks_at(pre, d, g) && post.usage(d, g) == pre.usage(d, g) by {
        assert(post.storages_of(d, g) =~= pre.storages_of(d, g));
        assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
            post.worker_res_values(d, g, sc, ep, it) =~= pre.worker_res_values(d, g, sc, ep, it)
        by {};
        lemma_same_usage_if_same_res_and_sto(pre, post, d, g);
    };
    assert forall|d: DeploymentId, g: LocationId| post.gpu_locations.contains(g) implies post.fits(d, g) by {
        assert(post.shrinks_at(pre, d, g));
        assert(pre.fits(d, g));
    };
    assert forall|g: LocationId| #[trigger] post.device_fits(g) by {
        lemma_device_usage_le(pre, post, g);
        if g != gpu {
            assert(pre.device_fits(g));
        }
    };
    lemma_outside_unchanged(pre, post);
}

/// Initiation: `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: DeviceStorageSpec)
    requires
        spec_init(s),
    ensures
        s.spec_inv(),
{
    reveal(DeviceStorageSpec::outside_bound);
    reveal(DeviceStorageSpec::outside_limits_map_inv);
    reveal(DeviceStorageSpec::no_lost_outside);
    assert forall|d: DeploymentId, g: LocationId| s.gpu_locations.contains(g) implies s.fits(d, g) by {};
    assert forall|g: LocationId| #[trigger] s.device_fits(g) by {};
    assert forall|d: DeploymentId, g: LocationId| #[trigger] s.outside_fits(d, g) by {};
}

/// Safety implication: `spec_inv(s)` implies all state safety invariants S1, S2 (`OneWriter`,
/// `PublishedReadable`), S3 (`ReservedLive`), S4 (`TaskEnd`), `OutsideBound`, and `NoLostOutside`.
pub proof fn lemma_spec_inv_implies_safety(s: DeviceStorageSpec)
    requires
        s.spec_inv(),
    ensures
        s.quota_bound(),
        s.device_bound(),
        s.outside_bound(),
        s.no_lost_outside(),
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
        let s = post.tensors[id].storage;
        assert(s == pre.tensors[id].storage);
        assert(pre.storages.contains_key(s));
        assert(post.tensors.contains_key(id) && post.tensors[id].storage == s);
        assert(post.storages.contains_key(s));
        assert(post.storages[s] == pre.storages[s]);
        assert forall|r: Retainer| post.tensors[id].retainers.contains(r) implies
            pre.tensors[id].retainers.contains(r) by {};
        assert(post.tensors[id].retainers.subset_of(pre.tensors[id].retainers));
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

    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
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
    lemma_device_kept(pre, post, None);
    lemma_outside_shrunk(pre, post);
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
        assert forall|r: Retainer, slot: (LocationId, ItemId)|
            #[trigger] post.lost.contains_key(r) && #[trigger] post.lost[r].contains_key(slot)
        implies !item_outside(slot.1) by {
            assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot));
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
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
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
    lemma_device_kept(pre, post, None);
    lemma_outside_shrunk(pre, post);
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
        assert forall|r: Retainer, slot: (LocationId, ItemId)|
            #[trigger] post.lost.contains_key(r) && #[trigger] post.lost[r].contains_key(slot)
        implies !item_outside(slot.1) by {
            assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot));
        };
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
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
        assert forall|r: Retainer, slot: (LocationId, ItemId)|
            #[trigger] post.lost.contains_key(r) && #[trigger] post.lost[r].contains_key(slot)
        implies !item_outside(slot.1) by {
            if keep && r == ret {
                assert(spec_disconnect_lost_slot(pre, proc_id, slot) > 0);
                if item_outside(slot.1) {
                    let old_lost = if pre.lost.contains_key(ret) { pre.lost[ret] } else { Map::empty() };
                    assert(map_slot_bytes(old_lost, slot) == 0);
                    assert(spec_disconnect_lost_slot(pre, proc_id, slot) == 0);
                }
            } else {
                assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot));
            }
        };
    };

    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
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
    lemma_device_kept(pre, post, None);
    lemma_outside_shrunk(pre, post);
}

pub(crate) proof fn lemma_step_put_preserves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    puts: Map<(TensorKey, LocationId), SpecPut>,
    named: Set<StorageId>,
)
    requires
        pre.spec_inv(),
        spec_put(pre, post, proc_id, puts, named),
    ensures
        post.spec_inv(),
        spec_scoped_step(pre, post),
        spec_retired_step(pre, post),
{
    let d = pre.procs[proc_id].identity.deployment;
    let ret = pre.retainer_of(proc_id);
    let ps = spec_put_storages(pre.storages, puts, named);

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
            // A storage the put names besides is a pending allocation, not this retained one.
            assert(!named.contains(t.storage)) by {
                if named.contains(t.storage) {
                    assert(spec_put_names(pre, proc_id, t.storage));
                }
            };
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
    assert(post.no_lost_outside()) by {
        reveal(DeviceStorageSpec::no_lost_outside);
        assert forall|r: Retainer, slot: (LocationId, ItemId)|
            #[trigger] post.lost.contains_key(r) && #[trigger] post.lost[r].contains_key(slot)
        implies !item_outside(slot.1) by {
            assert(pre.lost.contains_key(r) && pre.lost[r].contains_key(slot));
        };
    };

    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.outside_fits(dd, g) && (gpu != g ==> post.shrinks_at(pre, dd, g)) by {
        if dd == d0 && g == gpu {
            assert(post.fits(d0, gpu));
            assert(post.outside_fits(d0, gpu));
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
            reveal(DeviceStorageSpec::outside_bound);
            assert(pre.outside_fits(dd, g));
        }
    };
    assert(post.outside_bound()) by {
        reveal(DeviceStorageSpec::outside_bound);
        reveal(DeviceStorageSpec::outside_limits_map_inv);
        assert forall|dd: DeploymentId, g: LocationId| #[trigger] post.outside_fits(dd, g) by {
            if post.outside_limits.contains_key((dd, g)) {
                assert(post.gpu_locations.contains(g));
                assert(post.fits(dd, g));
            }
        };
    };
    lemma_device_kept(pre, post, Some(gpu));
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
        assert forall|dd: DeploymentId, g: LocationId|
            #![trigger post.fits(dd, g)]
            #![trigger post.shrinks_at(pre, dd, g)]
            post.gpu_locations.contains(g)
        implies post.fits(dd, g) && (gpu != g ==> post.shrinks_at(pre, dd, g)) by {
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
        lemma_device_kept(pre, post, Some(gpu));
        lemma_outside_unchanged(pre, post);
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
        assert forall|dd: DeploymentId, g: LocationId|
            #![trigger post.fits(dd, g)]
            #![trigger post.shrinks_at(pre, dd, g)]
            post.gpu_locations.contains(g)
        implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
            assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
            assert forall|sc: ScopeId, ep: EpochId, it: ItemId|
                post.worker_res_values(dd, g, sc, ep, it) =~= pre.worker_res_values(dd, g, sc, ep, it)
            by {};
            assert(post.ts_keys(g) =~= Set::<ItemId>::empty());
            lemma_usage_monotone(pre, post, dd, g);
            assert(pre.fits(dd, g));
        };
        lemma_device_kept(pre, post, None);
        lemma_outside_unchanged(pre, post);
    }
}

proof fn lemma_step_misc_finish(pre: DeviceStorageSpec, post: DeviceStorageSpec)
    requires
        pre.spec_inv(),
        post.dep_and_quota_inv(),
        post.proc_inv(),
        post.tensor_inv(),
        post.task_inv(),
        post.reserved_live(),
        post.gpu_locations == pre.gpu_locations,
        post.limits == pre.limits,
        post.device_room == pre.device_room,
        post.outside_limits == pre.outside_limits,
        post.lost == pre.lost,
        post.storages == pre.storages,
        post.ts.res == pre.ts.res || post.ts.res == Map::<(LocationId, ItemId), nat>::empty(),
        forall|p: ProcId, slot: (LocationId, ItemId)|
            (post.procs.contains_key(p)
                && post.procs[p].lifecycle == ProcLifecycle::Connected
                && post.procs[p].reservations.contains_key(slot)
                && post.procs[p].reservations[slot] > 0)
                ==> (pre.procs.contains_key(p)
                    && pre.procs[p].lifecycle == ProcLifecycle::Connected
                    && post.procs[p].identity == pre.procs[p].identity
                    && post.procs[p].epoch == pre.procs[p].epoch
                    && pre.procs[p].reservations.contains_key(slot)
                    && post.procs[p].reservations[slot] == pre.procs[p].reservations[slot]),
        forall|p: ProcId, slot: (LocationId, ItemId)|
            (pre.procs.contains_key(p)
                && pre.procs[p].lifecycle == ProcLifecycle::Connected
                && pre.procs[p].reservations.contains_key(slot)
                && pre.procs[p].reservations[slot] > 0)
                ==> (post.procs.contains_key(p)
                    && post.procs[p].lifecycle == ProcLifecycle::Connected
                    && post.procs[p].identity == pre.procs[p].identity
                    && post.procs[p].epoch == pre.procs[p].epoch
                    && post.procs[p].reservations.contains_key(slot)
                    && post.procs[p].reservations[slot] == pre.procs[p].reservations[slot]),
    ensures
        post.spec_inv(),
{
    assert forall|dd: DeploymentId, g: LocationId|
        #![trigger post.fits(dd, g)]
        #![trigger post.shrinks_at(pre, dd, g)]
        post.gpu_locations.contains(g)
    implies post.fits(dd, g) && post.shrinks_at(pre, dd, g) by {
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
        if post.ts.res == pre.ts.res {
            lemma_same_usage_if_same_res_and_sto(pre, post, dd, g);
        } else {
            assert(post.ts_keys(g) =~= Set::<ItemId>::empty());
            lemma_usage_monotone(pre, post, dd, g);
        }
        assert(pre.fits(dd, g));
    };
    lemma_device_kept(pre, post, None);
    lemma_outside_shrunk(pre, post);
    lemma_no_lost_outside_kept(pre, post);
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
    lemma_step_misc_finish(pre, post);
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
    } else if exists|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
        spec_put(pre, post, p, puts, named)
    {
        let (p, puts, named) = choose|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
            spec_put(pre, post, p, puts, named);
        lemma_step_put_preserves(pre, post, p, puts, named);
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
    } else if exists|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>| spec_allocate_batch(pre, post, p, loc, batch) {
        let (p, loc, batch) = choose|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>|
            spec_allocate_batch(pre, post, p, loc, batch);
        lemma_step_allocate_batch_preserves(pre, post, p, loc, batch);
    } else if exists|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch) {
        let batch = choose|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch);
        lemma_step_allocated_batch_preserves(pre, post, batch);
    } else if exists|stos: Set<StorageId>| spec_unallocate_batch(pre, post, stos) {
        let stos = choose|stos: Set<StorageId>| spec_unallocate_batch(pre, post, stos);
        lemma_step_unallocate_batch_preserves(pre, post, stos);
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks) {
        let (p, ks) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks);
        lemma_step_retain_preserves(pre, post, p, ks);
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_unretain(pre, post, p, ks) {
        let (p, ks) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_unretain(pre, post, p, ks);
        lemma_step_unretain_preserves(pre, post, p, ks);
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
    } else if exists|g: LocationId, b: nat| spec_calibrate(pre, post, g, b) {
        let (g, b) = choose|g: LocationId, b: nat| spec_calibrate(pre, post, g, b);
        lemma_step_calibrate_preserves(pre, post, g, b);
    } else if exists|d: DeploymentId, g: LocationId, b: nat| spec_set_outside_limit(pre, post, d, g, b) {
        let (d, g, b) = choose|d: DeploymentId, g: LocationId, b: nat| spec_set_outside_limit(pre, post, d, g, b);
        lemma_step_set_outside_limit_preserves(pre, post, d, g, b);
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

} // verus!
