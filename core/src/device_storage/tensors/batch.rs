//! Atomic multi-storage batch allocation and settlement (`AllocateBatch` and `AllocatedBatch`):
//! admits all requested storages against deployment quota (S1) and calibrated GPU room (S10) in
//! one transition, and settles all observed sizes all-or-nothing (S11 `BatchAtomicity`).

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::seq_sum;

#[cfg(verus_keep_ghost)]
use super::super::actions::*;
#[cfg(verus_keep_ghost)]
use super::super::ledger::*;
#[cfg(verus_keep_ghost)]
use super::super::ops::*;
#[cfg(verus_keep_ghost)]
use super::super::spec::*;
use super::super::types::*;
#[cfg(verus_keep_ghost)]
use super::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// Sum of the first `n` byte lengths of `sizes`, delegating to [`crate::collections::seq_sum`].
#[verifier::opaque]
pub(crate) open spec fn seq_u64_sum(sizes: Seq<u64>, n: int) -> nat {
    seq_sum(sizes.take(n), |b: u64| b as nat)
}

/// Zero-length unfolding of `seq_u64_sum`.
proof fn lemma_seq_u64_sum_zero(sizes: Seq<u64>)
    ensures
        seq_u64_sum(sizes, 0) == 0,
{
    reveal(seq_u64_sum);
    assert(sizes.take(0).len() == 0);
}

/// Step unfolding of `seq_u64_sum` via `seq_sum`.
proof fn lemma_seq_u64_sum_step(sizes: Seq<u64>, i: int)
    requires
        0 <= i < sizes.len(),
    ensures
        seq_u64_sum(sizes, i + 1) == seq_u64_sum(sizes, i) + sizes[i] as nat,
{
    reveal(seq_u64_sum);
    assert(sizes.take(i + 1).drop_last() =~= sizes.take(i));
    assert(sizes.take(i + 1).last() == sizes[i]);
}

/// Monotonicity of prefix sums of byte lengths.
pub(crate) proof fn lemma_seq_u64_sum_mono(sizes: Seq<u64>, m: int, n: int)
    requires
        0 <= m <= n <= sizes.len(),
    ensures
        seq_u64_sum(sizes, m) <= seq_u64_sum(sizes, n),
    decreases n - m,
{
    if m < n {
        lemma_seq_u64_sum_mono(sizes, m, n - 1);
        lemma_seq_u64_sum_step(sizes, n - 1);
    }
}

/// Sum of the asked sizes of the first `n` storages of `ids` in `pre`.
#[verifier::opaque]
pub(crate) open spec fn batch_asked_sum(pre: DeviceStorageSpec, ids: Seq<StorageId>, n: int) -> nat {
    seq_sum(ids.take(n), |s: StorageId| pre.storages[s].size)
}

/// Zero-length unfolding of `batch_asked_sum`.
proof fn lemma_batch_asked_sum_zero(pre: DeviceStorageSpec, ids: Seq<StorageId>)
    ensures
        batch_asked_sum(pre, ids, 0) == 0,
{
    reveal(batch_asked_sum);
    assert(ids.take(0).len() == 0);
}

/// Step unfolding of `batch_asked_sum` via `seq_sum`.
proof fn lemma_batch_asked_sum_step(pre: DeviceStorageSpec, ids: Seq<StorageId>, i: int)
    requires
        0 <= i < ids.len(),
    ensures
        batch_asked_sum(pre, ids, i + 1) == batch_asked_sum(pre, ids, i) + pre.storages[ids[i]].size,
{
    reveal(batch_asked_sum);
    assert(ids.take(i + 1).drop_last() =~= ids.take(i));
    assert(ids.take(i + 1).last() == ids[i]);
}

/// When every observed size is at least the asked size, prefix asked sum <= prefix observed sum.
pub(crate) proof fn lemma_batch_asked_le_obs(
    pre: DeviceStorageSpec,
    ids: Seq<StorageId>,
    obs: Seq<u64>,
    n: int,
)
    requires
        0 <= n <= ids.len(),
        ids.len() == obs.len(),
        forall|j: int| 0 <= j < ids.len() ==> {
            let s = #[trigger] ids[j];
            pre.storages.contains_key(s) && pre.storages[s].size <= obs[j] as nat
        },
    ensures
        batch_asked_sum(pre, ids, n) <= seq_u64_sum(obs, n),
    decreases n,
{
    if n > 0 {
        lemma_batch_asked_le_obs(pre, ids, obs, n - 1);
        lemma_batch_asked_sum_step(pre, ids, n - 1);
        lemma_seq_u64_sum_step(obs, n - 1);
        assert(ids[n - 1] == ids[n - 1]);
    } else {
        lemma_batch_asked_sum_zero(pre, ids);
        lemma_seq_u64_sum_zero(obs);
    }
}

/// Monotonicity of prefix deltas `observed - asked` when every `asked[j] <= observed[j]`.
pub(crate) proof fn lemma_batch_delta_mono(
    pre: DeviceStorageSpec,
    ids: Seq<StorageId>,
    obs: Seq<u64>,
    m: int,
    n: int,
)
    requires
        0 <= m <= n <= ids.len(),
        ids.len() == obs.len(),
        forall|j: int| 0 <= j < ids.len() ==> {
            let s = #[trigger] ids[j];
            pre.storages.contains_key(s) && pre.storages[s].size <= obs[j] as nat
        },
    ensures
        batch_asked_sum(pre, ids, m) <= seq_u64_sum(obs, m),
        batch_asked_sum(pre, ids, n) <= seq_u64_sum(obs, n),
        seq_u64_sum(obs, m) - batch_asked_sum(pre, ids, m)
            <= seq_u64_sum(obs, n) - batch_asked_sum(pre, ids, n),
    decreases n - m,
{
    lemma_batch_asked_le_obs(pre, ids, obs, m);
    lemma_batch_asked_le_obs(pre, ids, obs, n);
    if m < n {
        lemma_batch_delta_mono(pre, ids, obs, m, n - 1);
        lemma_batch_asked_sum_step(pre, ids, n - 1);
        lemma_seq_u64_sum_step(obs, n - 1);
        assert(ids[n - 1] == ids[n - 1]);
    }
}

/// What a GPU counts is at least any single deployment's storage bytes there (when the deployment
/// owns at least one storage `s0` there).
pub(crate) proof fn lemma_storage_bytes_le_device_usage(pre: DeviceStorageSpec, s0: StorageId)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(s0),
    ensures
        pre.storage_bytes(pre.storages[s0].owner, pre.storages[s0].location)
            <= pre.device_usage(pre.storages[s0].location),
{
    let d = pre.storages[s0].owner;
    let g = pre.storages[s0].location;
    assert(pre.storages.dom().map(|t: StorageId| pre.storages[t].owner).contains(d));
    assert(pre.holders().contains(d));
    lemma_set_sum_remove(pre.holders(), d, |dd: DeploymentId| pre.device_part(dd, g));
}

/// The sum of the asked sizes of `n` distinct storages of `(d, g)` is bounded by
/// `pre.storage_bytes(d, g)`.
pub(crate) proof fn lemma_batch_asked_le_storage_bytes(
    pre: DeviceStorageSpec,
    ids: Seq<StorageId>,
    n: int,
    d: DeploymentId,
    g: LocationId,
)
    requires
        pre.spec_inv(),
        0 <= n <= ids.len(),
        seq_unique(ids),
        forall|j: int| 0 <= j < ids.len() ==> {
            let s = #[trigger] ids[j];
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].owner == d
            &&& pre.storages[s].location == g
        },
    ensures
        batch_asked_sum(pre, ids, n)
            == set_sum(ids.subrange(0, n).to_set(), |t: StorageId| pre.storages[t].size),
        ids.subrange(0, n).to_set().subset_of(pre.storages_of(d, g)),
        batch_asked_sum(pre, ids, n) <= pre.storage_bytes(d, g),
    decreases n,
{
    let f = |t: StorageId| pre.storages[t].size;
    if n == 0 {
        lemma_batch_asked_sum_zero(pre, ids);
        assert(ids.subrange(0, 0).to_set() =~= Set::<StorageId>::empty());
        lemma_set_sum_empty(f);
    } else {
        lemma_batch_asked_le_storage_bytes(pre, ids, n - 1, d, g);
        lemma_batch_asked_sum_step(pre, ids, n - 1);
        let prev = ids.subrange(0, n - 1).to_set();
        let x = ids[n - 1];
        assert(ids.subrange(0, n) =~= ids.subrange(0, n - 1).push(x));
        assert(ids.subrange(0, n).to_set() =~= prev.insert(x));
        assert(!prev.contains(x)) by {
            if prev.contains(x) {
                let m = choose|m: int| 0 <= m < n - 1 && ids[m] == x;
                assert(ids[m] == ids[n - 1]);
            }
        };
        lemma_set_sum_insert(prev, x, f);
        assert(pre.storages_of(d, g).contains(x));
        assert(ids.subrange(0, n).to_set().subset_of(pre.storages_of(d, g)));
        lemma_set_sum_subset(ids.subrange(0, n).to_set(), pre.storages_of(d, g), f);
    }
}

/// The `StorageId` sequence extracted from `(StorageId, u64)` entries.
pub(crate) open spec fn entry_ids(entries: Seq<(StorageId, u64)>) -> Seq<StorageId> {
    Seq::new(entries.len(), |k: int| entries[k].0)
}

/// The contiguous `(first + k, sizes[k])` batch entries for `0 <= k < i`.
pub(crate) open spec fn batch_entries(first: u64, sizes: Seq<u64>, i: int) -> Seq<(StorageId, u64)> {
    Seq::new(i as nat, |k: int| ((first + k) as StorageId, sizes[k]))
}

/// The storages after inserting the first `i` fresh storages of a batch starting at `first`.
pub(crate) open spec fn allocating_storages(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    proc_id: ProcId,
    location: LocationId,
    first: u64,
    sizes: Seq<u64>,
    i: int,
) -> Map<StorageId, SpecStorage>
    decreases i,
{
    if i <= 0 {
        pre.storages
    } else {
        allocating_storages(pre, d, proc_id, location, first, sizes, i - 1).insert(
            (first + (i - 1)) as StorageId,
            SpecStorage {
                location,
                size: sizes[i - 1] as nat,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                origin: None,
                derive: None,
            },
        )
    }
}

/// The storages after updating the first `i` storages of `ids` to `Allocated` with sizes `obs`.
pub(crate) open spec fn granted_storages(
    pre: DeviceStorageSpec,
    holder: ProcId,
    ids: Seq<StorageId>,
    obs: Seq<u64>,
    i: int,
) -> Map<StorageId, SpecStorage>
    decreases i,
{
    if i <= 0 {
        pre.storages
    } else {
        granted_storages(pre, holder, ids, obs, i - 1).insert(
            ids[i - 1],
            SpecStorage {
                size: obs[i - 1] as nat,
                state: StorageState::Allocated(StorageHolder::Proc(holder)),
                ..pre.storages[ids[i - 1]]
            },
        )
    }
}

/// `batch_map` evaluated at the `k`-th unique entry equals `sizes[k]`.
pub(crate) proof fn lemma_batch_map_index(ids: Seq<StorageId>, sizes: Seq<u64>, k: int)
    requires
        ids.len() == sizes.len(),
        seq_unique(ids),
        0 <= k < ids.len(),
    ensures
        batch_map(ids, sizes).contains_key(ids[k]),
        batch_map(ids, sizes)[ids[k]] == sizes[k] as nat,
{
    let s = ids[k];
    assert(ids.contains(s));
    let j = choose|j: int| 0 <= j < ids.len() && ids[j] == s;
    assert(j == k);
}

/// Keys at or above `first + i` are absent from `allocating_storages(..., i)`.
pub(crate) proof fn lemma_allocating_storages_upper(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    proc_id: ProcId,
    location: LocationId,
    first: u64,
    sizes: Seq<u64>,
    i: int,
    t: StorageId,
)
    requires
        0 <= i <= sizes.len(),
        first as int + sizes.len() <= u64::MAX as int,
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < first,
        t as int >= first as int + i,
    ensures
        !allocating_storages(pre, d, proc_id, location, first, sizes, i).contains_key(t),
    decreases i,
{
    if i > 0 {
        lemma_allocating_storages_upper(pre, d, proc_id, location, first, sizes, i - 1, t);
    }
}

/// Pointwise characterization of `allocating_storages`.
pub(crate) proof fn lemma_allocating_storages_lookup(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    proc_id: ProcId,
    location: LocationId,
    first: u64,
    sizes: Seq<u64>,
    i: int,
    t: StorageId,
)
    requires
        0 <= i <= sizes.len(),
        first as int + sizes.len() <= u64::MAX as int,
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < first,
    ensures
        allocating_storages(pre, d, proc_id, location, first, sizes, i).contains_key(t)
            <==> (pre.storages.contains_key(t) || ((first as int) <= (t as int) && (t as int) < (first as int) + i)),
        pre.storages.contains_key(t) ==>
            allocating_storages(pre, d, proc_id, location, first, sizes, i)[t] == pre.storages[t],
        ((first as int) <= (t as int) && (t as int) < (first as int) + i) ==>
            allocating_storages(pre, d, proc_id, location, first, sizes, i)[t] == (SpecStorage {
                location,
                size: sizes[t as int - first as int] as nat,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                origin: None,
                derive: None,
            }),
    decreases i,
{
    if i > 0 {
        lemma_allocating_storages_lookup(pre, d, proc_id, location, first, sizes, i - 1, t);
    }
}

/// Pointwise characterization of `granted_storages`.
pub(crate) proof fn lemma_granted_storages_lookup(
    pre: DeviceStorageSpec,
    holder: ProcId,
    ids: Seq<StorageId>,
    obs: Seq<u64>,
    i: int,
    t: StorageId,
)
    requires
        0 <= i <= ids.len(),
        ids.len() == obs.len(),
        seq_unique(ids),
        forall|k: int| 0 <= k < ids.len() ==> pre.storages.contains_key(#[trigger] ids[k]),
    ensures
        granted_storages(pre, holder, ids, obs, i).contains_key(t) <==> pre.storages.contains_key(t),
        forall|k: int| 0 <= k < i && ids[k] == t ==>
            granted_storages(pre, holder, ids, obs, i)[t] == (SpecStorage {
                size: obs[k] as nat,
                state: StorageState::Allocated(StorageHolder::Proc(holder)),
                ..pre.storages[t]
            }),
        (pre.storages.contains_key(t) && !ids.subrange(0, i).contains(t)) ==>
            granted_storages(pre, holder, ids, obs, i)[t] == pre.storages[t],
    decreases i,
{
    if i > 0 {
        lemma_granted_storages_lookup(pre, holder, ids, obs, i - 1, t);
        assert(ids.subrange(0, i) =~= ids.subrange(0, i - 1).push(ids[i - 1]));
        if t == ids[i - 1] {
            assert forall|k: int| 0 <= k < i && ids[k] == t implies k == i - 1 by {};
        }
    }
}

/// Proves `spec_effects` for an `AllocateBatch` step.
pub(crate) proof fn lemma_effects_allocate_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    out: Seq<Output>,
    ab: AllocateBatch,
)
    requires
        ab.storages@.len() > 0,
        seq_unique(entry_ids(ab.storages@)),
        forall|k: int| 0 <= k < ab.storages@.len() ==> {
            let entry = #[trigger] ab.storages@[k];
            &&& !pre.storages.contains_key(entry.0)
            &&& post.storages.contains_key(entry.0)
            &&& post.storages[entry.0].location == ab.location
            &&& post.storages[entry.0].size == entry.1 as nat
            &&& match post.storages[entry.0].state {
                StorageState::Allocating(StorageHolder::Proc(_)) => true,
                _ => false,
            }
        },
        forall|t: StorageId| #[trigger] pre.storages.contains_key(t) ==> post.storages.contains_key(t),
        forall|t: StorageId| #[trigger] post.storages.contains_key(t) && !pre.storages.contains_key(t) ==>
            batch_contains_storage(ab.storages@, t),
        post.procs == pre.procs,
        post.sessions == pre.sessions,
        out == seq![Output::AllocateBatch(ab)],
    ensures
        spec_effects(pre, post, out),
{
    assert(out[0] == Output::AllocateBatch(ab));
    assert forall|a: int, b: int| 0 <= a < b < ab.storages@.len() implies
        ab.storages@[a].0 != ab.storages@[b].0
    by {
        assert(entry_ids(ab.storages@)[a] == ab.storages@[a].0);
        assert(entry_ids(ab.storages@)[b] == ab.storages@[b].0);
    };
    assert forall|t: StorageId| created_for(pre, post, t, false) implies
        exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
            Output::Allocate(x) => x.storage == t,
            Output::AllocateBatch(x) => batch_contains_storage(x.storages@, t),
            _ => false,
        }
    by {
        assert(batch_contains_storage(ab.storages@, t));
        assert(out[0] == Output::AllocateBatch(ab));
    };
    assert forall|t: StorageId| !created_for(pre, post, t, true) && !created_deriving(pre, post, t) && !freed(pre, post, t) by {
        if post.storages.contains_key(t) && !pre.storages.contains_key(t) {
            assert(batch_contains_storage(ab.storages@, t));
            let k = choose|k: int| 0 <= k < ab.storages@.len() && ab.storages@[k].0 == t;
            assert(match post.storages[ab.storages@[k].0].state {
                StorageState::Allocating(StorageHolder::Proc(_)) => true,
                _ => false,
            });
        }
    };
    assert forall|p: ProcId| !newly_killing(pre, post, p) by {};
}

/// Proves `spec_effects` for a `GrantingBatch` step.
pub(crate) proof fn lemma_effects_granting_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    out: Seq<Output>,
    gb: GrantingBatch,
)
    requires
        gb.storages@.len() > 0,
        seq_unique(entry_ids(gb.storages@)),
        forall|k: int| 0 <= k < gb.storages@.len() ==> {
            let entry = #[trigger] gb.storages@[k];
            &&& pre.storages.contains_key(entry.0)
            &&& post.storages.contains_key(entry.0)
            &&& post.storages[entry.0].location == gb.location
            &&& post.storages[entry.0].size == entry.1 as nat
            &&& match (pre.storages[entry.0].state, post.storages[entry.0].state) {
                (StorageState::Allocating(StorageHolder::Proc(p)), StorageState::Allocated(StorageHolder::Proc(q))) => p == q,
                _ => false,
            }
        },
        post.storages.dom() == pre.storages.dom(),
        post.procs == pre.procs,
        post.sessions == pre.sessions,
        out == seq![Output::GrantingBatch(gb)],
    ensures
        spec_effects(pre, post, out),
{
    assert(out[0] == Output::GrantingBatch(gb));
    assert forall|a: int, b: int| 0 <= a < b < gb.storages@.len() implies
        gb.storages@[a].0 != gb.storages@[b].0
    by {
        assert(entry_ids(gb.storages@)[a] == gb.storages@[a].0);
        assert(entry_ids(gb.storages@)[b] == gb.storages@[b].0);
    };
    assert forall|t: StorageId| !created_for(pre, post, t, true)
        && !created_for(pre, post, t, false)
        && !created_deriving(pre, post, t)
        && !freed(pre, post, t)
    by {
        assert(post.storages.contains_key(t) <==> pre.storages.contains_key(t));
    };
    assert forall|p: ProcId| !newly_killing(pre, post, p) by {};
}

/// Proves `spec_take` for an `AllocateBatch` step.
pub(crate) proof fn lemma_take_allocate_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    location: LocationId,
    sizes: Vec<u64>,
    tag: u64,
    ids: Seq<StorageId>,
)
    requires
        ids.len() == sizes@.len(),
        seq_unique(ids),
        spec_allocate_batch(pre, post, proc_id, location, batch_map(ids, sizes@)),
    ensures
        spec_take(pre, post, Input::AllocateBatch { proc_id, location, sizes, tag }),
{
    let input = Input::AllocateBatch { proc_id, location, sizes, tag };
    match input {
        Input::AllocateBatch { proc_id: p, location: l, sizes: sz, .. } => {
            assert(ids.len() == sz@.len()
                && seq_unique(ids)
                && spec_allocate_batch(pre, post, p, l, batch_map(ids, sz@)));
        }
        _ => {}
    }
}

/// Proves `spec_take` for an `AllocatedBatch` step (grant or all-or-nothing rollback).
pub(crate) proof fn lemma_take_allocated_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    ab: AllocatedBatch,
)
    requires
        match ab.bytes {
            Some(obs) => (
                obs@.len() == ab.storages@.len()
                && seq_unique(ab.storages@)
                && spec_allocated_batch(pre, post, batch_map(ab.storages@, obs@))
            ) || spec_unallocate_batch(pre, post, ab.storages@.to_set()),
            None => spec_unallocate_batch(pre, post, ab.storages@.to_set()),
        },
    ensures
        spec_take(pre, post, Input::AllocatedBatch(ab)),
{
    let input = Input::AllocatedBatch(ab);
    match input {
        Input::AllocatedBatch(x) => {
            match x.bytes {
                Some(obs) => {
                    assert((obs@.len() == x.storages@.len()
                        && seq_unique(x.storages@)
                        && spec_allocated_batch(pre, post, batch_map(x.storages@, obs@)))
                        || spec_unallocate_batch(pre, post, x.storages@.to_set()));
                }
                None => {
                    assert(spec_unallocate_batch(pre, post, x.storages@.to_set()));
                }
            }
        }
        _ => {}
    }
}

/// Pure spec-only finish proof for `do_allocate_batch`.
proof fn lemma_do_allocate_batch_finish(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    d: DeploymentId,
    location: LocationId,
    first: u64,
    sizes: Vec<u64>,
    tag: u64,
    ab: AllocateBatch,
    q0: Seq<Output>,
    q1: Seq<Output>,
)
    requires
        pre.spec_inv(),
        post.spec_inv(),
        pre.is_connected(proc_id),
        pre.is_held(proc_id),
        pre.procs[proc_id].identity.deployment == d,
        sizes@.len() > 0,
        first as int + sizes@.len() <= u64::MAX as int,
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < first,
        ab.storages@ == batch_entries(first, sizes@, sizes@.len() as int),
        ab.location == location,
        ab.tag == tag,
        post == (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes@, sizes@.len() as int),
            ..pre
        }),
        q1 == q0.push(Output::AllocateBatch(ab)),
    ensures
        grew(q0, q1),
        spec_effects(pre, post, appended(q0, q1)),
        spec_take(pre, post, Input::AllocateBatch { proc_id, location, sizes, tag }),
{
    let n = sizes@.len() as int;
    let ids = entry_ids(ab.storages@);
    assert(seq_unique(ids)) by {
        assert forall|a: int, b: int| 0 <= a < b < n implies ids[a] != ids[b] by {
            assert(ab.storages@[a].0 as int == first as int + a);
            assert(ab.storages@[b].0 as int == first as int + b);
        };
    };
    let bm = batch_map(ids, sizes@);
    let rhs = pre.storages.union_prefer_right(
        Map::new(
            bm.dom(),
            |s: StorageId| SpecStorage {
                location,
                size: bm[s],
                owner: d,
                state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                origin: None,
                derive: None,
            },
        ),
    );
    assert(post.storages.dom() =~= rhs.dom()) by {
        assert forall|t: StorageId| post.storages.contains_key(t) <==> rhs.contains_key(t) by {
            lemma_allocating_storages_lookup(pre, d, proc_id, location, first, sizes@, n, t);
            if (first as int) <= (t as int) && (t as int) < (first as int) + n {
                let k = t as int - first as int;
                assert(ids[k] == t);
                assert(ids.contains(t));
            }
            if bm.contains_key(t) {
                let k = choose|k: int| 0 <= k < n && ids[k] == t;
                assert(ab.storages@[k].0 as int == first as int + k);
            }
        };
    };
    assert forall|t: StorageId| #[trigger] post.storages.contains_key(t) implies post.storages[t] == rhs[t] by {
        lemma_allocating_storages_lookup(pre, d, proc_id, location, first, sizes@, n, t);
        if bm.contains_key(t) {
            let k = choose|k: int| 0 <= k < n && ids[k] == t;
            lemma_batch_map_index(ids, sizes@, k);
            assert(ab.storages@[k].0 as int == first as int + k);
        }
    };
    assert(post.storages =~= rhs);
    assert(!bm.dom().is_empty()) by {
        assert(bm.contains_key(ids[0]));
    };
    assert forall|s: StorageId| #[trigger] bm.contains_key(s) implies !pre.storages.contains_key(s) by {
        let k = choose|k: int| 0 <= k < n && ids[k] == s;
        assert(ab.storages@[k].0 as int == first as int + k);
    };
    assert(spec_fits_at(post, d, location));
    assert(post.device_fits(location));
    assert(spec_allocate_batch(pre, post, proc_id, location, bm));
    let out0 = Output::AllocateBatch(ab);
    lemma_grew_refl(q0);
    lemma_grew_push(q0, q0, out0);
    let out = appended(q0, q1);
    assert(out =~= seq![out0]);
    assert forall|k: int| 0 <= k < n implies {
        let entry = #[trigger] ab.storages@[k];
        &&& !pre.storages.contains_key(entry.0)
        &&& post.storages.contains_key(entry.0)
        &&& post.storages[entry.0].location == ab.location
        &&& post.storages[entry.0].size == entry.1 as nat
        &&& match post.storages[entry.0].state {
            StorageState::Allocating(StorageHolder::Proc(_)) => true,
            _ => false,
        }
    } by {
        let s = ab.storages@[k].0;
        lemma_allocating_storages_lookup(pre, d, proc_id, location, first, sizes@, n, s);
    };
    assert forall|t: StorageId| #[trigger] pre.storages.contains_key(t) implies post.storages.contains_key(t) by {
        lemma_allocating_storages_lookup(pre, d, proc_id, location, first, sizes@, n, t);
    };
    assert forall|t: StorageId| #[trigger] post.storages.contains_key(t) && !pre.storages.contains_key(t)
    implies batch_contains_storage(ab.storages@, t) by {
        lemma_allocating_storages_lookup(pre, d, proc_id, location, first, sizes@, n, t);
        let k = t as int - first as int;
        assert(ab.storages@[k].0 == t);
    };
    lemma_effects_allocate_batch(pre, post, out, ab);
    lemma_take_allocate_batch(pre, post, proc_id, location, sizes, tag, ids);
}

/// Pure spec-only finish proof for the rollback branch of `do_allocated_batch`.
proof fn lemma_do_allocated_batch_refuse_finish(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    holder: ProcId,
    ab: AllocatedBatch,
    rel: Seq<StorageId>,
    out: Seq<Output>,
)
    requires
        pre.spec_inv(),
        post.spec_inv(),
        ab.storages@.len() > 0,
        seq_unique(ab.storages@),
        forall|k: int| 0 <= k < ab.storages@.len() ==> {
            let s = #[trigger] ab.storages@[k];
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
        },
        rel == ab.storages@,
        post == (DeviceStorageSpec {
            storages: pre.storages.remove_keys(ab.storages@.to_set()),
            ..pre
        }),
        out.len() == 2,
        out[0] is Refused,
        match out[1] {
            Output::Release(r) => r.storages@ == rel,
            _ => false,
        },
    ensures
        spec_effects(pre, post, out),
        spec_take(pre, post, Input::AllocatedBatch(ab)),
{
    assert(!ab.storages@.to_set().is_empty()) by {
        assert(ab.storages@.to_set().contains(ab.storages@[0]));
    };
    assert forall|s: StorageId| #[trigger] ab.storages@.to_set().contains(s) implies {
        &&& pre.storages.contains_key(s)
        &&& match pre.storages[s].state {
            StorageState::Allocating(StorageHolder::Proc(_)) => true,
            _ => false,
        }
    } by {
        let k = choose|k: int| 0 <= k < ab.storages@.len() && ab.storages@[k] == s;
        assert(pre.storages[ab.storages@[k]].state == StorageState::Allocating(StorageHolder::Proc(holder)));
    };
    assert(spec_unallocate_batch(pre, post, ab.storages@.to_set()));
    assert(released_ok(pre, post, rel, 0)) by {
        assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t)
        implies exists|k: int| 0 <= k < rel.len() && #[trigger] rel[k] == t by {
            assert(ab.storages@.to_set().contains(t));
            let k = choose|k: int| 0 <= k < rel.len() && rel[k] == t;
            assert(rel[k] == t);
        };
    };
    lemma_effects_released(pre, post, pre, rel, out);
    lemma_take_allocated_batch(pre, post, ab);
}

/// Pure spec-only finish proof for the grant branch of `do_allocated_batch`.
proof fn lemma_do_allocated_batch_grant_finish(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    holder: ProcId,
    owner: DeploymentId,
    location: LocationId,
    ab: AllocatedBatch,
    obs: Vec<u64>,
    gb: GrantingBatch,
    q0: Seq<Output>,
    q1: Seq<Output>,
)
    requires
        pre.spec_inv(),
        post.spec_inv(),
        pre.is_connected(holder),
        ab.bytes == Some(obs),
        ab.storages@.len() > 0,
        obs@.len() == ab.storages@.len(),
        seq_unique(ab.storages@),
        gb.location == location,
        gb.storages@ == Seq::new(ab.storages@.len(), |k: int| (ab.storages@[k], obs@[k])),
        forall|k: int| 0 <= k < ab.storages@.len() ==> {
            let s = #[trigger] ab.storages@[k];
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
            &&& pre.storages[s].owner == owner
            &&& pre.storages[s].location == location
            &&& pre.storages[s].size <= obs@[k] as nat
        },
        post == (DeviceStorageSpec {
            storages: granted_storages(pre, holder, ab.storages@, obs@, ab.storages@.len() as int),
            ..pre
        }),
        q1 == q0.push(Output::GrantingBatch(gb)),
    ensures
        grew(q0, q1),
        spec_effects(pre, post, appended(q0, q1)),
        spec_take(pre, post, Input::AllocatedBatch(ab)),
{
    let n = ab.storages@.len() as int;
    let bm = batch_map(ab.storages@, obs@);
    let rhs = pre.storages.union_prefer_right(
        Map::new(
            bm.dom(),
            |s: StorageId| SpecStorage {
                size: bm[s],
                state: StorageState::Allocated(StorageHolder::Proc(holder)),
                ..pre.storages[s]
            },
        ),
    );
    assert(post.storages.dom() =~= pre.storages.dom()) by {
        assert forall|t: StorageId| post.storages.contains_key(t) <==> pre.storages.contains_key(t) by {
            lemma_granted_storages_lookup(pre, holder, ab.storages@, obs@, n, t);
        };
    };
    assert(post.storages.dom() =~= rhs.dom()) by {
        assert forall|t: StorageId| bm.contains_key(t) implies pre.storages.contains_key(t) by {
            let k = choose|k: int| 0 <= k < n && ab.storages@[k] == t;
            assert(ab.storages@[k] == t);
        };
    };
    assert forall|t: StorageId| #[trigger] post.storages.contains_key(t) implies post.storages[t] == rhs[t] by {
        lemma_granted_storages_lookup(pre, holder, ab.storages@, obs@, n, t);
        assert(ab.storages@.subrange(0, n) =~= ab.storages@);
        if bm.contains_key(t) {
            let k = choose|k: int| 0 <= k < n && ab.storages@[k] == t;
            lemma_batch_map_index(ab.storages@, obs@, k);
            assert(ab.storages@[k] == t);
        } else {
            assert(!ab.storages@.contains(t));
        }
    };
    assert(post.storages =~= rhs);
    assert(!bm.dom().is_empty()) by {
        assert(bm.contains_key(ab.storages@[0]));
    };
    assert forall|s: StorageId| #[trigger] bm.contains_key(s) implies {
        &&& pre.storages.contains_key(s)
        &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
        &&& pre.storages[s].owner == owner
        &&& pre.storages[s].location == location
        &&& pre.storages[s].size <= bm[s]
    } by {
        let k = choose|k: int| 0 <= k < n && ab.storages@[k] == s;
        lemma_batch_map_index(ab.storages@, obs@, k);
    };
    assert(spec_fits_at(post, owner, location));
    assert(post.device_fits(location));
    assert(spec_allocated_batch(pre, post, bm));
    let out0 = Output::GrantingBatch(gb);
    lemma_grew_refl(q0);
    lemma_grew_push(q0, q0, out0);
    let out = appended(q0, q1);
    assert(out =~= seq![out0]);
    assert(entry_ids(gb.storages@) =~= ab.storages@);
    assert forall|k: int| 0 <= k < n implies {
        let entry = #[trigger] gb.storages@[k];
        &&& pre.storages.contains_key(entry.0)
        &&& post.storages.contains_key(entry.0)
        &&& post.storages[entry.0].location == gb.location
        &&& post.storages[entry.0].size == entry.1 as nat
        &&& match (pre.storages[entry.0].state, post.storages[entry.0].state) {
            (StorageState::Allocating(StorageHolder::Proc(p)),
             StorageState::Allocated(StorageHolder::Proc(q))) => p == q,
            _ => false,
        }
    } by {
        let s = ab.storages@[k];
        assert(gb.storages@[k].0 == s);
        lemma_granted_storages_lookup(pre, holder, ab.storages@, obs@, n, s);
    };
    lemma_effects_granting_batch(pre, post, out, gb);
    lemma_take_allocated_batch(pre, post, ab);
}

/// Single-iteration preservation step for `alloc_batch_storages`, keeping the loop's SMT
/// context free of `spec_allocate` and `lemma_step_allocate_preserves`.
proof fn lemma_alloc_batch_step(
    pre: DeviceStorageSpec,
    cur: DeviceStorageSpec,
    next_sv: DeviceStorageSpec,
    d: DeploymentId,
    proc_id: ProcId,
    location: LocationId,
    first: u64,
    sizes: Seq<u64>,
    total: u64,
    i: int,
    s: StorageId,
)
    requires
        cur.spec_inv(),
        0 <= i < sizes.len(),
        total as nat == seq_u64_sum(sizes, sizes.len() as int),
        pre.is_connected(proc_id),
        pre.is_held(proc_id),
        pre.procs[proc_id].identity.deployment == d,
        pre.storage_bytes(d, location) + total <= u64::MAX,
        pre.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((d, location, e)) && pre.limits[(d, location, e)] > 0
                ==> pre.usage(d, location) + total <= pre.limits[(d, location, e)],
        pre.device_room.contains_key(location) ==>
            pre.device_usage(location) + total <= pre.device_room[location],
        first as int + sizes.len() <= u64::MAX as int,
        forall|t: StorageId| #[trigger] pre.storages.contains_key(t) ==> t < first,
        s as int == first as int + i,
        !cur.storages.contains_key(s),
        cur == (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        }),
        cur.storage_bytes(d, location) == pre.storage_bytes(d, location) + seq_u64_sum(sizes, i),
        cur.usage(d, location) == pre.usage(d, location) + seq_u64_sum(sizes, i),
        cur.device_usage(location) == pre.device_usage(location) + seq_u64_sum(sizes, i),
        next_sv == (DeviceStorageSpec {
            storages: cur.storages.insert(
                s,
                SpecStorage {
                    location,
                    size: sizes[i] as nat,
                    owner: d,
                    state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                    origin: None,
                    derive: None,
                },
            ),
            ..cur
        }),
    ensures
        next_sv.spec_inv(),
        next_sv == (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i + 1),
            ..pre
        }),
        next_sv.storage_bytes(d, location) == pre.storage_bytes(d, location) + seq_u64_sum(sizes, i + 1),
        next_sv.usage(d, location) == pre.usage(d, location) + seq_u64_sum(sizes, i + 1),
        next_sv.device_usage(location) == pre.device_usage(location) + seq_u64_sum(sizes, i + 1),
{
    let b = sizes[i];
    let st = SpecStorage {
        location,
        size: b as nat,
        owner: d,
        state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
        origin: None,
        derive: None,
    };
    lemma_seq_u64_sum_mono(sizes, i + 1, sizes.len() as int);
    lemma_seq_u64_sum_step(sizes, i);
    assert(seq_u64_sum(sizes, i + 1) == seq_u64_sum(sizes, i) + b as nat);
    assert(next_sv.storages =~= allocating_storages(pre, d, proc_id, location, first, sizes, i + 1));
    assert(next_sv == (DeviceStorageSpec {
        storages: allocating_storages(pre, d, proc_id, location, first, sizes, i + 1),
        ..pre
    }));
    lemma_storage_fits(cur, next_sv, s, st, 0);
    lemma_usage_storages(cur, next_sv, d, location);
    assert(spec_allocate(cur, next_sv, proc_id, s, location, b as nat));
    lemma_step_allocate_preserves(cur, next_sv, proc_id, s, location, b as nat);
}

/// Single-iteration preservation step for `grant_batch_storages`, keeping the loop's SMT
/// context free of `spec_allocated` and `lemma_step_allocated_preserves`.
proof fn lemma_grant_batch_step(
    pre: DeviceStorageSpec,
    cur: DeviceStorageSpec,
    next_sv: DeviceStorageSpec,
    holder: ProcId,
    owner: DeploymentId,
    location: LocationId,
    storages: Seq<StorageId>,
    obs: Seq<u64>,
    asked_total: u64,
    i: int,
)
    requires
        cur.spec_inv(),
        0 <= i < storages.len(),
        obs.len() == storages.len(),
        seq_unique(storages),
        pre.is_connected(holder),
        asked_total as nat == batch_asked_sum(pre, storages, storages.len() as int),
        forall|k: int| 0 <= k < storages.len() ==> {
            let s = #[trigger] storages[k];
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
            &&& pre.storages[s].owner == owner
            &&& pre.storages[s].location == location
            &&& pre.storages[s].size <= obs[k] as nat
        },
        pre.storage_bytes(owner, location) - asked_total + seq_u64_sum(obs, obs.len() as int) <= u64::MAX,
        pre.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((owner, location, e))
            && pre.limits[(owner, location, e)] > 0
                ==> pre.usage(owner, location) - asked_total + seq_u64_sum(obs, obs.len() as int)
                    <= pre.limits[(owner, location, e)],
        pre.device_room.contains_key(location) ==>
            pre.device_usage(location) - asked_total + seq_u64_sum(obs, obs.len() as int)
                <= pre.device_room[location],
        cur == (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        }),
        cur.storage_bytes(owner, location) + batch_asked_sum(pre, storages, i)
            == pre.storage_bytes(owner, location) + seq_u64_sum(obs, i),
        cur.usage(owner, location) + batch_asked_sum(pre, storages, i)
            == pre.usage(owner, location) + seq_u64_sum(obs, i),
        cur.device_usage(location) + batch_asked_sum(pre, storages, i)
            == pre.device_usage(location) + seq_u64_sum(obs, i),
        cur.storages.contains_key(storages[i]),
        cur.storages[storages[i]] == pre.storages[storages[i]],
        next_sv == (DeviceStorageSpec {
            storages: cur.storages.insert(
                storages[i],
                SpecStorage {
                    size: obs[i] as nat,
                    state: StorageState::Allocated(StorageHolder::Proc(holder)),
                    ..cur.storages[storages[i]]
                },
            ),
            ..cur
        }),
    ensures
        next_sv.spec_inv(),
        next_sv == (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i + 1),
            ..pre
        }),
        next_sv.storage_bytes(owner, location) + batch_asked_sum(pre, storages, i + 1)
            == pre.storage_bytes(owner, location) + seq_u64_sum(obs, i + 1),
        next_sv.usage(owner, location) + batch_asked_sum(pre, storages, i + 1)
            == pre.usage(owner, location) + seq_u64_sum(obs, i + 1),
        next_sv.device_usage(location) + batch_asked_sum(pre, storages, i + 1)
            == pre.device_usage(location) + seq_u64_sum(obs, i + 1),
{
    let s = storages[i];
    let b = obs[i];
    let old_sz = pre.storages[s].size;
    let st = SpecStorage {
        size: b as nat,
        state: StorageState::Allocated(StorageHolder::Proc(holder)),
        ..cur.storages[s]
    };
    lemma_batch_delta_mono(pre, storages, obs, i + 1, storages.len() as int);
    lemma_batch_asked_sum_step(pre, storages, i);
    lemma_seq_u64_sum_step(obs, i);
    assert(batch_asked_sum(pre, storages, i + 1) == batch_asked_sum(pre, storages, i) + old_sz);
    assert(seq_u64_sum(obs, i + 1) == seq_u64_sum(obs, i) + b as nat);
    assert(next_sv.storages =~= granted_storages(pre, holder, storages, obs, i + 1));
    assert(next_sv == (DeviceStorageSpec {
        storages: granted_storages(pre, holder, storages, obs, i + 1),
        ..pre
    }));
    lemma_storage_fits(cur, next_sv, s, st, old_sz);
    lemma_usage_storages(cur, next_sv, owner, location);
    assert(spec_allocated(cur, next_sv, s, b as nat));
    lemma_step_allocated_preserves(cur, next_sv, s, b as nat);
}

/// Pure `storage_bytes` accumulation for `allocating_storages` without touching `spec_inv`.
proof fn lemma_allocating_storage_bytes(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    proc_id: ProcId,
    location: LocationId,
    first: u64,
    sizes: Seq<u64>,
    i: int,
)
    requires
        0 <= i <= sizes.len(),
        first as int + sizes.len() <= u64::MAX as int,
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < first,
    ensures
        (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        }).storage_bytes(d, location) == pre.storage_bytes(d, location) + seq_u64_sum(sizes, i),
    decreases i,
{
    let sv_i = DeviceStorageSpec {
        storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
        ..pre
    };
    if i == 0 {
        lemma_seq_u64_sum_zero(sizes);
        assert(sv_i.storages =~= pre.storages);
        assert(sv_i.storages_of(d, location) =~= pre.storages_of(d, location));
        lemma_set_sum_eq(
            sv_i.storages_of(d, location),
            pre.storages_of(d, location),
            |s: StorageId| sv_i.storages[s].size,
            |s: StorageId| pre.storages[s].size,
        );
    } else {
        lemma_allocating_storage_bytes(pre, d, proc_id, location, first, sizes, i - 1);
        let sv_prev = DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i - 1),
            ..pre
        };
        let s = (first as int + (i - 1)) as StorageId;
        let st = SpecStorage {
            location,
            size: sizes[i - 1] as nat,
            owner: d,
            state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
            origin: None,
            derive: None,
        };
        lemma_allocating_storages_upper(pre, d, proc_id, location, first, sizes, i - 1, s);
        assert(sv_i.storages =~= sv_prev.storages.insert(s, st));
        assert(sv_prev.storages_of(d, location) =~= owned(sv_prev.storages, d, location));
        assert(sv_i.storages_of(d, location) =~= owned(sv_i.storages, d, location));
        lemma_owned_bytes_insert(sv_prev.storages, s, st, d, location);
        lemma_seq_u64_sum_step(sizes, i - 1);
    }
}

/// Pure `storage_bytes` update for `granted_storages` without touching `spec_inv`.
proof fn lemma_granted_storage_bytes(
    pre: DeviceStorageSpec,
    holder: ProcId,
    owner: DeploymentId,
    location: LocationId,
    storages: Seq<StorageId>,
    obs: Seq<u64>,
    i: int,
)
    requires
        0 <= i <= storages.len(),
        obs.len() == storages.len(),
        seq_unique(storages),
        forall|k: int| 0 <= k < storages.len() ==> {
            let s = #[trigger] storages[k];
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].owner == owner
            &&& pre.storages[s].location == location
        },
    ensures
        (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        }).storage_bytes(owner, location) + batch_asked_sum(pre, storages, i)
            == pre.storage_bytes(owner, location) + seq_u64_sum(obs, i),
    decreases i,
{
    let sv_i = DeviceStorageSpec {
        storages: granted_storages(pre, holder, storages, obs, i),
        ..pre
    };
    if i == 0 {
        lemma_batch_asked_sum_zero(pre, storages);
        lemma_seq_u64_sum_zero(obs);
        assert(sv_i.storages =~= pre.storages);
        assert(sv_i.storages_of(owner, location) =~= pre.storages_of(owner, location));
        lemma_set_sum_eq(
            sv_i.storages_of(owner, location),
            pre.storages_of(owner, location),
            |s: StorageId| sv_i.storages[s].size,
            |s: StorageId| pre.storages[s].size,
        );
    } else {
        lemma_granted_storage_bytes(pre, holder, owner, location, storages, obs, i - 1);
        let sv_prev = DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i - 1),
            ..pre
        };
        let s = storages[i - 1];
        let st = SpecStorage {
            size: obs[i - 1] as nat,
            state: StorageState::Allocated(StorageHolder::Proc(holder)),
            ..pre.storages[s]
        };
        assert(!storages.subrange(0, i - 1).contains(s)) by {
            if storages.subrange(0, i - 1).contains(s) {
                let m = choose|m: int| 0 <= m < i - 1 && storages[m] == s;
                assert(storages[m] == storages[i - 1]);
            }
        };
        lemma_granted_storages_lookup(pre, holder, storages, obs, i - 1, s);
        assert(sv_prev.storages.contains_key(s));
        assert(sv_prev.storages[s] == pre.storages[s]);
        let removed = sv_prev.storages.remove(s);
        assert(sv_i.storages =~= removed.insert(s, st));
        assert(sv_prev.storages_of(owner, location) =~= owned(sv_prev.storages, owner, location));
        assert(sv_i.storages_of(owner, location) =~= owned(sv_i.storages, owner, location));
        lemma_owned_bytes_remove(sv_prev.storages, s, owner, location);
        lemma_owned_bytes_insert(removed, s, st, owner, location);
        lemma_batch_asked_sum_step(pre, storages, i - 1);
        lemma_seq_u64_sum_step(obs, i - 1);
    }
}

/// Pure spec-only induction proving `allocating_storages` preserves `spec_inv`.
proof fn lemma_alloc_batch_preserves_inv(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    proc_id: ProcId,
    location: LocationId,
    first: u64,
    sizes: Seq<u64>,
    total: u64,
    i: int,
)
    requires
        pre.spec_inv(),
        0 <= i <= sizes.len(),
        total as nat == seq_u64_sum(sizes, sizes.len() as int),
        pre.is_connected(proc_id),
        pre.is_held(proc_id),
        pre.procs[proc_id].identity.deployment == d,
        pre.storage_bytes(d, location) + total <= u64::MAX,
        pre.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((d, location, e)) && pre.limits[(d, location, e)] > 0
                ==> pre.usage(d, location) + total <= pre.limits[(d, location, e)],
        pre.device_room.contains_key(location) ==>
            pre.device_usage(location) + total <= pre.device_room[location],
        first as int + sizes.len() <= u64::MAX as int,
        forall|t: StorageId| #[trigger] pre.storages.contains_key(t) ==> t < first,
    ensures
        (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        }).spec_inv(),
        (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        }).storage_bytes(d, location) == pre.storage_bytes(d, location) + seq_u64_sum(sizes, i),
        (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        }).usage(d, location) == pre.usage(d, location) + seq_u64_sum(sizes, i),
        (DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        }).device_usage(location) == pre.device_usage(location) + seq_u64_sum(sizes, i),
    decreases i,
{
    if i == 0 {
        lemma_seq_u64_sum_zero(sizes);
        let sv0 = DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, 0),
            ..pre
        };
        assert(sv0 == pre);
    } else {
        lemma_alloc_batch_preserves_inv(pre, d, proc_id, location, first, sizes, total, i - 1);
        let cur = DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i - 1),
            ..pre
        };
        let next_sv = DeviceStorageSpec {
            storages: allocating_storages(pre, d, proc_id, location, first, sizes, i),
            ..pre
        };
        let s = (first as int + (i - 1)) as StorageId;
        lemma_allocating_storages_upper(pre, d, proc_id, location, first, sizes, i - 1, s);
        lemma_alloc_batch_step(pre, cur, next_sv, d, proc_id, location, first, sizes, total, i - 1, s);
    }
}

/// Pure spec-only induction proving `granted_storages` preserves `spec_inv`.
proof fn lemma_grant_batch_preserves_inv(
    pre: DeviceStorageSpec,
    holder: ProcId,
    owner: DeploymentId,
    location: LocationId,
    storages: Seq<StorageId>,
    obs: Seq<u64>,
    asked_total: u64,
    i: int,
)
    requires
        pre.spec_inv(),
        0 <= i <= storages.len(),
        obs.len() == storages.len(),
        seq_unique(storages),
        pre.is_connected(holder),
        asked_total as nat == batch_asked_sum(pre, storages, storages.len() as int),
        forall|k: int| 0 <= k < storages.len() ==> {
            let s = #[trigger] storages[k];
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
            &&& pre.storages[s].owner == owner
            &&& pre.storages[s].location == location
            &&& pre.storages[s].size <= obs[k] as nat
        },
        pre.storage_bytes(owner, location) - asked_total + seq_u64_sum(obs, obs.len() as int) <= u64::MAX,
        pre.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((owner, location, e))
            && pre.limits[(owner, location, e)] > 0
                ==> pre.usage(owner, location) - asked_total + seq_u64_sum(obs, obs.len() as int)
                    <= pre.limits[(owner, location, e)],
        pre.device_room.contains_key(location) ==>
            pre.device_usage(location) - asked_total + seq_u64_sum(obs, obs.len() as int)
                <= pre.device_room[location],
    ensures
        (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        }).spec_inv(),
        (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        }).storage_bytes(owner, location) + batch_asked_sum(pre, storages, i)
            == pre.storage_bytes(owner, location) + seq_u64_sum(obs, i),
        (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        }).usage(owner, location) + batch_asked_sum(pre, storages, i)
            == pre.usage(owner, location) + seq_u64_sum(obs, i),
        (DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        }).device_usage(location) + batch_asked_sum(pre, storages, i)
            == pre.device_usage(location) + seq_u64_sum(obs, i),
    decreases i,
{
    if i == 0 {
        lemma_batch_asked_sum_zero(pre, storages);
        lemma_seq_u64_sum_zero(obs);
        let sv0 = DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, 0),
            ..pre
        };
        assert(sv0 == pre);
    } else {
        lemma_grant_batch_preserves_inv(pre, holder, owner, location, storages, obs, asked_total, i - 1);
        let cur = DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i - 1),
            ..pre
        };
        let next_sv = DeviceStorageSpec {
            storages: granted_storages(pre, holder, storages, obs, i),
            ..pre
        };
        let s = storages[i - 1];
        assert(!storages.subrange(0, i - 1).contains(s)) by {
            if storages.subrange(0, i - 1).contains(s) {
                let m = choose|m: int| 0 <= m < i - 1 && storages[m] == s;
                assert(storages[m] == storages[i - 1]);
            }
        };
        lemma_granted_storages_lookup(pre, holder, storages, obs, i - 1, s);
        lemma_grant_batch_step(pre, cur, next_sv, holder, owner, location, storages, obs, asked_total, i - 1);
    }
}

impl DeviceStorage {
    /// Checks that `sizes` is non-empty and returns the exact `u64` sum of its elements, or `None`
    /// if empty or overflowing `u64`.
    fn sum_u64_checked(sizes: &Vec<u64>) -> (res: Option<u64>)
        ensures
            match res {
                Some(total) => sizes@.len() > 0 && total as nat == seq_u64_sum(sizes@, sizes@.len() as int),
                None => true,
            },
    {
        if sizes.len() == 0 {
            return None;
        }
        let mut total: u64 = 0;
        let mut i: usize = 0;
        proof {
            lemma_seq_u64_sum_zero(sizes@);
        }
        while i < sizes.len()
            invariant
                0 <= i <= sizes@.len(),
                total as nat == seq_u64_sum(sizes@, i as int),
            decreases sizes@.len() - i,
        {
            let b = sizes[i];
            if total > u64::MAX - b {
                return None;
            }
            total = total + b;
            proof {
                lemma_seq_u64_sum_step(sizes@, i as int);
            }
            i += 1;
        }
        Some(total)
    }

    /// Appends one output to `self.outputs` without changing `self.spec_view()`.
    fn push_output(&mut self, out: Output)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == old(self).spec_view(),
            final(self).queued() == old(self).queued().push(out),
    {
        self.outputs.push_back(out);
    }

    /// Inserts all `sizes` as fresh `Allocating(Proc(proc_id))` storages at `location` after
    /// combined admission checks have succeeded.
    fn alloc_batch_storages(
        &mut self,
        proc_id: ProcId,
        d: DeploymentId,
        location: LocationId,
        sizes: &Vec<u64>,
        _total: u64,
    ) -> (entries: Vec<(StorageId, u64)>)
        requires
            old(self).wf_struct(),
            sizes@.len() > 0,
            _total as nat == seq_u64_sum(sizes@, sizes@.len() as int),
            old(self).spec_view().storage_bytes(d, location) + _total <= u64::MAX,
            sizes@.len() as int <= u64::MAX as int - old(self).next_storage as int,
        ensures
            final(self).wf_struct(),
            final(self).queued() == old(self).queued(),
            entries@ == batch_entries(old(self).next_storage, sizes@, sizes@.len() as int),
            final(self).spec_view() == (DeviceStorageSpec {
                storages: allocating_storages(
                    old(self).spec_view(),
                    d,
                    proc_id,
                    location,
                    old(self).next_storage,
                    sizes@,
                    sizes@.len() as int,
                ),
                ..old(self).spec_view()
            }),
    {
        let ghost pre = old(self).spec_view();
        let ghost first = self.next_storage;
        let n = sizes.len();
        self.ensure_location(location);
        let mut entries: Vec<(StorageId, u64)> = Vec::new();
        proof {
            assert(entries@ =~= batch_entries(first, sizes@, 0));
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf_struct(),
                0 <= i <= n,
                n == sizes@.len(),
                _total as nat == seq_u64_sum(sizes@, n as int),
                pre.storage_bytes(d, location) + _total <= u64::MAX,
                first as int + n as int <= u64::MAX as int,
                self.next_storage as int == first as int + i as int,
                forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < first,
                entries@ == batch_entries(first, sizes@, i as int),
                self.spec_view() == (DeviceStorageSpec {
                    storages: allocating_storages(pre, d, proc_id, location, first, sizes@, i as int),
                    ..pre
                }),
                self.queued() == old(self).queued(),
            decreases n - i,
        {
            let b = sizes[i];
            let ghost cur = self.spec_view();
            let s = match self.fresh_storage() {
                Some(s) => s,
                None => {
                    proof { assert(false); }
                    return entries;
                }
            };
            proof {
                lemma_allocating_storage_bytes(pre, d, proc_id, location, first, sizes@, i as int);
                lemma_seq_u64_sum_mono(sizes@, i as int + 1, n as int);
                lemma_seq_u64_sum_step(sizes@, i as int);
                assert(seq_u64_sum(sizes@, i as int + 1) == seq_u64_sum(sizes@, i as int) + b as nat);
                assert(cur.storage_bytes(d, location) + b <= u64::MAX);
                lemma_allocating_storages_upper(pre, d, proc_id, location, first, sizes@, i as int, s);
                assert(!cur.storages.contains_key(s));
            }
            self.add_storage(
                s,
                (location, b, d),
                StorageState::Allocating(StorageHolder::Proc(proc_id)),
                None,
                None,
            );
            entries.push((s, b));
            proof {
                let next_sv = self.spec_view();
                let st = SpecStorage {
                    location,
                    size: b as nat,
                    owner: d,
                    state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                    origin: None,
                    derive: None,
                };
                assert(next_sv.storages =~= cur.storages.insert(s, st));
                assert(next_sv.storages =~= allocating_storages(pre, d, proc_id, location, first, sizes@, i as int + 1));
                assert(next_sv == (DeviceStorageSpec { storages: next_sv.storages, ..cur }));
                assert(next_sv == (DeviceStorageSpec {
                    storages: allocating_storages(pre, d, proc_id, location, first, sizes@, i as int + 1),
                    ..pre
                }));
                assert(entries@ =~= batch_entries(first, sizes@, i as int + 1));
            }
            i += 1;
        }
        entries
    }

    /// Validates `AllocateBatch` preconditions and returns `(deployment, combined_bytes)`.
    fn check_allocate_batch(
        &self,
        proc_id: ProcId,
        location: LocationId,
        sizes: &Vec<u64>,
    ) -> (res: Result<(DeploymentId, u64), Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
        ensures
            match res {
                Ok((d, total)) => {
                    let sv = self.spec_view();
                    &&& sv.is_connected(proc_id)
                    &&& sv.is_held(proc_id)
                    &&& sv.procs[proc_id].identity.deployment == d
                    &&& sizes@.len() > 0
                    &&& total as nat == seq_u64_sum(sizes@, sizes@.len() as int)
                    &&& sv.storage_bytes(d, location) + total <= u64::MAX
                    &&& sv.gpu_locations.contains(location) ==> forall|e: EpochId|
                        #[trigger] sv.limits.contains_key((d, location, e))
                        && sv.limits[(d, location, e)] > 0
                            ==> sv.usage(d, location) + total <= sv.limits[(d, location, e)]
                    &&& sv.device_room.contains_key(location) ==>
                        sv.device_usage(location) + total <= sv.device_room[location]
                    &&& sizes@.len() as int <= u64::MAX as int - self.next_storage as int
                }
                Err(_) => true,
            },
    {
        if !self.is_connected(proc_id) {
            return Err(Refusal::UnknownProcess);
        }
        if !self.is_held(proc_id) {
            return Err(Refusal::UnheldEpoch);
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => return Err(Refusal::UnknownProcess),
        };
        let d = self.procs[p_idx].1.identity.deployment;
        if sizes.len() == 0 {
            return Err(Refusal::InvalidBatch);
        }
        let total = match Self::sum_u64_checked(sizes) {
            Some(t) => t,
            None => return Err(Refusal::Overflow),
        };
        if !self.admits(d, location, 0, total) {
            return Err(Refusal::QuotaExceeded);
        }
        if !self.device_admits(location, 0, total) {
            return Err(Refusal::DeviceExceeded);
        }
        if sizes.len() as u64 > u64::MAX - self.next_storage {
            return Err(Refusal::Overflow);
        }
        Ok((d, total))
    }

    /// Atomically admits a non-empty batch of allocations at `location` for `proc_id`, checking
    /// combined quota (S1) and calibrated GPU room (S10) once before inserting any storage.
    pub(crate) fn do_allocate_batch(
        &mut self,
        proc_id: ProcId,
        location: LocationId,
        sizes: Vec<u64>,
        tag: u64,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::AllocateBatch { proc_id, location, sizes, tag }),
    {
        let (d, total) = match self.check_allocate_batch(proc_id, location, &sizes) {
            Ok(pair) => pair,
            Err(reason) => {
                self.refuse(reason);
                return;
            }
        };
        let ghost pre = old(self).spec_view();
        let ghost q0 = self.queued();
        let ghost first = self.next_storage;
        let entries = self.alloc_batch_storages(proc_id, d, location, &sizes, total);
        proof {
            lemma_alloc_batch_preserves_inv(pre, d, proc_id, location, first, sizes@, total, sizes@.len() as int);
        }
        let ab = AllocateBatch { storages: entries, location, tag };
        let ghost ab_ghost = ab;
        self.push_output(Output::AllocateBatch(ab));
        proof {
            lemma_do_allocate_batch_finish(
                pre,
                self.spec_view(),
                proc_id,
                d,
                location,
                first,
                sizes,
                tag,
                ab_ghost,
                q0,
                self.queued(),
            );
        }
    }

    /// Checks whether `storages` is a valid non-empty batch of distinct `Allocating(Proc(p))`
    /// storages sharing one `(holder, owner, location)` and returns `(holder, owner, location,
    /// asked_total)`.
    fn inspect_allocating_batch(
        &self,
        storages: &Vec<StorageId>,
    ) -> (res: Option<(ProcId, DeploymentId, LocationId, u64)>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
        ensures
            match res {
                Some((holder, owner, location, asked_total)) => {
                    let sv = self.spec_view();
                    &&& storages@.len() > 0
                    &&& seq_unique(storages@)
                    &&& forall|k: int| 0 <= k < storages@.len() ==> {
                        let s = #[trigger] storages@[k];
                        &&& sv.storages.contains_key(s)
                        &&& sv.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
                        &&& sv.storages[s].owner == owner
                        &&& sv.storages[s].location == location
                    }
                    &&& asked_total as nat == batch_asked_sum(sv, storages@, storages@.len() as int)
                    &&& asked_total as nat <= sv.storage_bytes(owner, location)
                    &&& asked_total as nat <= sv.device_usage(location)
                }
                None => true,
            },
    {
        if storages.len() == 0 {
            return None;
        }
        let ghost sv = self.spec_view();
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let s0 = storages[0];
        let (holder, owner, location) = match self.storages.get(&s0) {
            Some(rec) => match rec.state {
                StorageState::Allocating(StorageHolder::Proc(p)) => (p, rec.owner, rec.location),
                _ => return None,
            },
            None => return None,
        };
        let mut seen: DenseMap<StorageId, ()> = DenseMap::new();
        let mut asked_total: u64 = 0;
        let mut i: usize = 0;
        proof {
            lemma_batch_asked_sum_zero(sv, storages@);
        }
        while i < storages.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                sv.spec_inv(),
                self.storages.map_view().dom() =~= self.storages.dom_spec(),
                0 <= i <= storages@.len(),
                seen.wf(),
                seen.dom_spec() =~= storages@.subrange(0, i as int).to_set(),
                seq_unique(storages@.subrange(0, i as int)),
                forall|k: int| 0 <= k < i ==> {
                    let s = #[trigger] storages@[k];
                    &&& sv.storages.contains_key(s)
                    &&& sv.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
                    &&& sv.storages[s].owner == owner
                    &&& sv.storages[s].location == location
                },
                asked_total as nat == batch_asked_sum(sv, storages@, i as int),
            decreases storages@.len() - i,
        {
            let s = storages[i];
            if seen.contains_key(&s) {
                return None;
            }
            let size = match self.storages.get(&s) {
                Some(rec) => match rec.state {
                    StorageState::Allocating(StorageHolder::Proc(p))
                        if p == holder && rec.owner == owner && rec.location == location =>
                    {
                        rec.size
                    }
                    _ => return None,
                },
                None => return None,
            };
            if asked_total > u64::MAX - size {
                return None;
            }
            seen.insert(s, ());
            asked_total = asked_total + size;
            proof {
                lemma_batch_asked_sum_step(sv, storages@, i as int);
                assert(storages@.subrange(0, i as int + 1) =~= storages@.subrange(0, i as int).push(s));
                assert(!storages@.subrange(0, i as int).contains(s));
                assert(seen.dom_spec() =~= storages@.subrange(0, i as int + 1).to_set());
                assert(seq_unique(storages@.subrange(0, i as int + 1))) by {
                    let sub = storages@.subrange(0, i as int + 1);
                    assert forall|a: int, b: int| 0 <= a < b < sub.len() implies sub[a] != sub[b] by {
                        if b == i {
                            assert(sub[a] == storages@.subrange(0, i as int)[a]);
                            assert(storages@.subrange(0, i as int).contains(sub[a]));
                        }
                    };
                };
            }
            i += 1;
        }
        proof {
            assert(storages@.subrange(0, storages@.len() as int) =~= storages@);
            lemma_batch_asked_le_storage_bytes(sv, storages@, storages@.len() as int, owner, location);
            lemma_storage_bytes_le_device_usage(sv, s0);
        }
        Some((holder, owner, location, asked_total))
    }

    /// Decides whether the observed sizes of a batch allocation can be granted together, or gives
    /// the refusal reason triggering atomic all-or-nothing rollback.
    pub(crate) fn batch_allocation_refusal(
        &self,
        storages: &Vec<StorageId>,
        holder: ProcId,
        owner: DeploymentId,
        location: LocationId,
        asked_total: u64,
        bytes: &Option<Vec<u64>>,
    ) -> (res: Option<Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            storages@.len() > 0,
            seq_unique(storages@),
            forall|k: int| 0 <= k < storages@.len() ==> {
                let s = #[trigger] storages@[k];
                &&& self.spec_view().storages.contains_key(s)
                &&& self.spec_view().storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
                &&& self.spec_view().storages[s].owner == owner
                &&& self.spec_view().storages[s].location == location
            },
            asked_total as nat == batch_asked_sum(self.spec_view(), storages@, storages@.len() as int),
            asked_total as nat <= self.spec_view().storage_bytes(owner, location),
            asked_total as nat <= self.spec_view().device_usage(location),
        ensures
            res is None ==> match bytes {
                Some(obs) => {
                    let sv = self.spec_view();
                    let obs_total = seq_u64_sum(obs@, obs@.len() as int);
                    &&& obs@.len() == storages@.len()
                    &&& sv.is_connected(holder)
                    &&& forall|k: int| 0 <= k < storages@.len() ==>
                        sv.storages[#[trigger] storages@[k]].size <= obs@[k] as nat
                    &&& obs_total <= u64::MAX
                    &&& sv.storage_bytes(owner, location) - asked_total + obs_total <= u64::MAX
                    &&& sv.gpu_locations.contains(location) ==> forall|e: EpochId|
                        #[trigger] sv.limits.contains_key((owner, location, e))
                        && sv.limits[(owner, location, e)] > 0
                            ==> sv.usage(owner, location) - asked_total + obs_total
                                <= sv.limits[(owner, location, e)]
                    &&& sv.device_room.contains_key(location) ==>
                        sv.device_usage(location) - asked_total + obs_total <= sv.device_room[location]
                }
                None => false,
            },
    {
        let obs = match bytes {
            None => return Some(Refusal::NotAllocated),
            Some(v) => v,
        };
        if obs.len() != storages.len() {
            return Some(Refusal::InvalidBatch);
        }
        if !self.is_connected(holder) {
            return Some(Refusal::UnknownProcess);
        }
        let ghost sv = self.spec_view();
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let mut obs_total: u64 = 0;
        let mut i: usize = 0;
        proof {
            lemma_seq_u64_sum_zero(obs@);
        }
        while i < storages.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                self.storages.map_view().dom() =~= self.storages.dom_spec(),
                0 <= i <= storages@.len(),
                obs@.len() == storages@.len(),
                forall|k: int| 0 <= k < storages@.len() ==> sv.storages.contains_key(#[trigger] storages@[k]),
                forall|k: int| 0 <= k < i ==> sv.storages[#[trigger] storages@[k]].size <= obs@[k] as nat,
                obs_total as nat == seq_u64_sum(obs@, i as int),
            decreases storages@.len() - i,
        {
            let s = storages[i];
            let asked = match self.storages.get(&s) {
                Some(rec) => rec.size,
                None => {
                    proof { assert(false); }
                    0
                }
            };
            let b = obs[i];
            if b < asked {
                return Some(Refusal::NotAllocated);
            }
            if obs_total > u64::MAX - b {
                return Some(Refusal::Overflow);
            }
            obs_total = obs_total + b;
            proof {
                lemma_seq_u64_sum_step(obs@, i as int);
            }
            i += 1;
        }
        if !self.admits(owner, location, asked_total, obs_total) {
            Some(Refusal::QuotaExceeded)
        } else if !self.device_admits(location, asked_total, obs_total) {
            Some(Refusal::DeviceExceeded)
        } else {
            None
        }
    }

    /// Removes every pending storage of `storages` atomically and returns them in order.
    fn rollback_batch_storages(
        &mut self,
        storages: &Vec<StorageId>,
        _holder: ProcId,
    ) -> (freed: Vec<StorageId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            storages@.len() > 0,
            seq_unique(storages@),
            forall|k: int| 0 <= k < storages@.len() ==> {
                let s = #[trigger] storages@[k];
                &&& old(self).spec_view().storages.contains_key(s)
                &&& old(self).spec_view().storages[s].state == StorageState::Allocating(StorageHolder::Proc(_holder))
            },
        ensures
            final(self).wf_struct(),
            final(self).spec_view().spec_inv(),
            final(self).queued() == old(self).queued(),
            freed@ == storages@,
            final(self).spec_view() == (DeviceStorageSpec {
                storages: old(self).spec_view().storages.remove_keys(storages@.to_set()),
                ..old(self).spec_view()
            }),
    {
        let ghost pre = old(self).spec_view();
        let n = storages.len();
        let mut freed: Vec<StorageId> = Vec::new();
        proof {
            assert(storages@.subrange(0, 0).to_set() =~= Set::<StorageId>::empty());
            assert(pre.storages.remove_keys(Set::<StorageId>::empty()) =~= pre.storages);
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf_struct(),
                self.spec_view().spec_inv(),
                0 <= i <= n,
                n == storages@.len(),
                seq_unique(storages@),
                forall|k: int| 0 <= k < n ==> {
                    let s = #[trigger] storages@[k];
                    &&& pre.storages.contains_key(s)
                    &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(_holder))
                },
                freed@ == storages@.subrange(0, i as int),
                self.spec_view() == (DeviceStorageSpec {
                    storages: pre.storages.remove_keys(storages@.subrange(0, i as int).to_set()),
                    ..pre
                }),
                self.queued() == old(self).queued(),
            decreases n - i,
        {
            let s = storages[i];
            let ghost cur = self.spec_view();
            proof {
                assert(!storages@.subrange(0, i as int).to_set().contains(s)) by {
                    if storages@.subrange(0, i as int).contains(s) {
                        let m = choose|m: int| 0 <= m < i && storages@[m] == s;
                        assert(storages@[m] == storages@[i as int]);
                    }
                };
                assert(cur.storages.contains_key(s));
                assert(cur.storages[s] == pre.storages[s]);
                lemma_pending_empty(*self, s);
            }
            self.remove_storage(s);
            freed.push(s);
            proof {
                let next_sv = self.spec_view();
                assert(next_sv.storages =~= cur.storages.remove(s));
                assert(next_sv == (DeviceStorageSpec { storages: next_sv.storages, ..cur }));
                assert(spec_unallocate(cur, next_sv, s));
                lemma_step_unallocate_preserves(cur, next_sv, s);
                assert(storages@.subrange(0, i as int + 1) =~= storages@.subrange(0, i as int).push(s));
                assert(storages@.subrange(0, i as int + 1).to_set()
                    =~= storages@.subrange(0, i as int).to_set().insert(s));
                assert(next_sv.storages =~= pre.storages.remove_keys(
                    storages@.subrange(0, i as int + 1).to_set()
                ));
            }
            i += 1;
        }
        proof {
            assert(storages@.subrange(0, n as int) =~= storages@);
        }
        freed
    }

    /// Transitions every pending storage of `storages` to `Allocated` with its observed size.
    fn grant_batch_storages(
        &mut self,
        storages: &Vec<StorageId>,
        obs: &Vec<u64>,
        holder: ProcId,
        _owner: DeploymentId,
        _location: LocationId,
        _asked_total: u64,
    ) -> (granted: Vec<(StorageId, u64)>)
        requires
            old(self).wf_struct(),
            storages@.len() > 0,
            obs@.len() == storages@.len(),
            seq_unique(storages@),
            _asked_total as nat == batch_asked_sum(old(self).spec_view(), storages@, storages@.len() as int),
            forall|k: int| 0 <= k < storages@.len() ==> {
                let s = #[trigger] storages@[k];
                &&& old(self).spec_view().storages.contains_key(s)
                &&& old(self).spec_view().storages[s].owner == _owner
                &&& old(self).spec_view().storages[s].location == _location
                &&& old(self).spec_view().storages[s].size <= obs@[k] as nat
                &&& members_view(old(self).indexes.members)[s].is_empty()
            },
            old(self).spec_view().storage_bytes(_owner, _location) - _asked_total
                + seq_u64_sum(obs@, obs@.len() as int) <= u64::MAX,
        ensures
            final(self).wf_struct(),
            final(self).queued() == old(self).queued(),
            granted@ == Seq::new(storages@.len(), |k: int| (storages@[k], obs@[k])),
            final(self).spec_view() == (DeviceStorageSpec {
                storages: granted_storages(
                    old(self).spec_view(),
                    holder,
                    storages@,
                    obs@,
                    storages@.len() as int,
                ),
                ..old(self).spec_view()
            }),
    {
        let ghost pre = old(self).spec_view();
        let ghost pre_members = members_view(old(self).indexes.members);
        let n = storages.len();
        let ghost obs_total = seq_u64_sum(obs@, n as int);
        let mut granted: Vec<(StorageId, u64)> = Vec::new();
        proof {
            assert(granted@ =~= Seq::new(0, |k: int| (storages@[k], obs@[k])));
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf_struct(),
                0 <= i <= n,
                n == storages@.len(),
                obs@.len() == n,
                seq_unique(storages@),
                _asked_total as nat == batch_asked_sum(pre, storages@, n as int),
                obs_total == seq_u64_sum(obs@, n as int),
                forall|k: int| 0 <= k < n ==> {
                    let s = #[trigger] storages@[k];
                    &&& pre.storages.contains_key(s)
                    &&& pre.storages[s].owner == _owner
                    &&& pre.storages[s].location == _location
                    &&& pre.storages[s].size <= obs@[k] as nat
                    &&& pre_members[s].is_empty()
                },
                pre.storage_bytes(_owner, _location) - _asked_total + obs_total <= u64::MAX,
                members_view(self.indexes.members) =~= pre_members,
                granted@ == Seq::new(i as nat, |k: int| (storages@[k], obs@[k])),
                self.spec_view() == (DeviceStorageSpec {
                    storages: granted_storages(pre, holder, storages@, obs@, i as int),
                    ..pre
                }),
                self.queued() == old(self).queued(),
            decreases n - i,
        {
            let s = storages[i];
            let b = obs[i];
            let ghost cur = self.spec_view();
            let ghost old_sz = pre.storages[s].size;
            proof {
                assert(!storages@.subrange(0, i as int).contains(s)) by {
                    if storages@.subrange(0, i as int).contains(s) {
                        let m = choose|m: int| 0 <= m < i && storages@[m] == s;
                        assert(storages@[m] == storages@[i as int]);
                    }
                };
                lemma_granted_storages_lookup(pre, holder, storages@, obs@, i as int, s);
                assert(cur.storages.contains_key(s));
                assert(cur.storages[s] == pre.storages[s]);
                lemma_granted_storage_bytes(pre, holder, _owner, _location, storages@, obs@, i as int);
                lemma_batch_delta_mono(pre, storages@, obs@, i as int + 1, n as int);
                lemma_batch_asked_sum_step(pre, storages@, i as int);
                lemma_seq_u64_sum_step(obs@, i as int);
                assert(batch_asked_sum(pre, storages@, i as int + 1)
                    == batch_asked_sum(pre, storages@, i as int) + old_sz);
                assert(seq_u64_sum(obs@, i as int + 1)
                    == seq_u64_sum(obs@, i as int) + b as nat);
                assert(cur.storage_bytes(_owner, _location) - old_sz + b as nat <= u64::MAX);
            }
            self.update_storage(s, b, StorageState::Allocated(StorageHolder::Proc(holder)));
            granted.push((s, b));
            proof {
                let next_sv = self.spec_view();
                let st = SpecStorage {
                    size: b as nat,
                    state: StorageState::Allocated(StorageHolder::Proc(holder)),
                    ..cur.storages[s]
                };
                assert(next_sv.storages =~= cur.storages.insert(s, st));
                assert(next_sv.storages =~= granted_storages(pre, holder, storages@, obs@, i as int + 1));
                assert(next_sv == (DeviceStorageSpec { storages: next_sv.storages, ..cur }));
                assert(next_sv == (DeviceStorageSpec {
                    storages: granted_storages(pre, holder, storages@, obs@, i as int + 1),
                    ..pre
                }));
                assert(granted@ =~= Seq::new((i + 1) as nat, |k: int| (storages@[k], obs@[k])));
            }
            i += 1;
        }
        granted
    }

    /// Rolls back every storage in `ab` atomically and emits `Refused` + `Release`.
    fn finish_allocated_batch_refuse(
        &mut self,
        ab: AllocatedBatch,
        holder: ProcId,
        reason: Refusal,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            ab.storages@.len() > 0,
            seq_unique(ab.storages@),
            forall|k: int| 0 <= k < ab.storages@.len() ==> {
                let s = #[trigger] ab.storages@[k];
                &&& old(self).spec_view().storages.contains_key(s)
                &&& old(self).spec_view().storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
            },
        ensures
            stepped(*old(self), *final(self), Input::AllocatedBatch(ab)),
    {
        let ghost pre = old(self).spec_view();
        let ghost q0 = self.queued();
        let ghost ab_ghost = ab;
        // Atomic all-or-nothing rollback: every pending storage of the batch is removed
        // and released together in one step.
        let freed = self.rollback_batch_storages(&ab.storages, holder);
        let ghost rel = freed@;
        self.answer(Output::Refused { reason }, freed);
        proof {
            lemma_do_allocated_batch_refuse_finish(
                pre,
                self.spec_view(),
                holder,
                ab_ghost,
                rel,
                appended(q0, self.queued()),
            );
        }
    }

    /// Grants every storage in `ab` atomically at its observed size and emits `GrantingBatch`.
    fn finish_allocated_batch_grant(
        &mut self,
        storages: Vec<StorageId>,
        obs: Vec<u64>,
        _ab_ghost: Ghost<AllocatedBatch>,
        holder: ProcId,
        batch_meta: (DeploymentId, LocationId, u64),
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            _ab_ghost@ == (AllocatedBatch { storages, bytes: Some(obs) }),
            storages@.len() > 0,
            obs@.len() == storages@.len(),
            seq_unique(storages@),
            old(self).spec_view().is_connected(holder),
            batch_meta.2 as nat == batch_asked_sum(old(self).spec_view(), storages@, storages@.len() as int),
            forall|k: int| 0 <= k < storages@.len() ==> {
                let s = #[trigger] storages@[k];
                &&& old(self).spec_view().storages.contains_key(s)
                &&& old(self).spec_view().storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder))
                &&& old(self).spec_view().storages[s].owner == batch_meta.0
                &&& old(self).spec_view().storages[s].location == batch_meta.1
                &&& old(self).spec_view().storages[s].size <= obs@[k] as nat
            },
            old(self).spec_view().storage_bytes(batch_meta.0, batch_meta.1) - batch_meta.2
                + seq_u64_sum(obs@, obs@.len() as int) <= u64::MAX,
            old(self).spec_view().gpu_locations.contains(batch_meta.1) ==> forall|e: EpochId|
                #[trigger] old(self).spec_view().limits.contains_key((batch_meta.0, batch_meta.1, e))
                && old(self).spec_view().limits[(batch_meta.0, batch_meta.1, e)] > 0
                    ==> old(self).spec_view().usage(batch_meta.0, batch_meta.1) - batch_meta.2
                        + seq_u64_sum(obs@, obs@.len() as int)
                        <= old(self).spec_view().limits[(batch_meta.0, batch_meta.1, e)],
            old(self).spec_view().device_room.contains_key(batch_meta.1) ==>
                old(self).spec_view().device_usage(batch_meta.1) - batch_meta.2
                    + seq_u64_sum(obs@, obs@.len() as int)
                    <= old(self).spec_view().device_room[batch_meta.1],
        ensures
            stepped(*old(self), *final(self), Input::AllocatedBatch(_ab_ghost@)),
    {
        let (owner, location, asked_total) = batch_meta;
        let ghost pre = old(self).spec_view();
        let ghost q0 = self.queued();
        proof {
            assert forall|k: int| 0 <= k < storages@.len() implies members_view(self.indexes.members)[#[trigger] storages@[k]].is_empty() by {
                lemma_pending_empty(*self, storages@[k]);
            };
        }
        let granted = self.grant_batch_storages(
            &storages,
            &obs,
            holder,
            owner,
            location,
            asked_total,
        );
        proof {
            lemma_grant_batch_preserves_inv(
                pre,
                holder,
                owner,
                location,
                storages@,
                obs@,
                asked_total,
                storages@.len() as int,
            );
        }
        let gb = GrantingBatch { storages: granted, location };
        let ghost gb_ghost = gb;
        self.push_output(Output::GrantingBatch(gb));
        proof {
            lemma_do_allocated_batch_grant_finish(
                pre,
                self.spec_view(),
                holder,
                owner,
                location,
                _ab_ghost@,
                obs,
                gb_ghost,
                q0,
                self.queued(),
            );
        }
    }

    /// Atomically settles a batch allocation: either every storage transitions to `Allocated` with
    /// its observed size (`Output::GrantingBatch`), or every storage of the batch is removed and
    /// released together (`Output::Refused` + `Output::Release`).
    pub(crate) fn do_allocated_batch(&mut self, ab: AllocatedBatch)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::AllocatedBatch(ab)),
    {
        let (holder, owner, location, asked_total) = match self.inspect_allocating_batch(&ab.storages) {
            Some(info) => info,
            None => {
                self.refuse(Refusal::Unanswered);
                return;
            }
        };
        let refusal = self.batch_allocation_refusal(
            &ab.storages,
            holder,
            owner,
            location,
            asked_total,
            &ab.bytes,
        );
        match refusal {
            Some(reason) => {
                self.finish_allocated_batch_refuse(ab, holder, reason);
            }
            None => {
                let ghost ab_ghost = ab;
                let AllocatedBatch {
                    storages: batch_storages,
                    bytes: batch_bytes,
                } = ab;
                let obs = match batch_bytes {
                    Some(v) => v,
                    None => {
                        proof { assert(false); }
                        return;
                    }
                };
                self.finish_allocated_batch_grant(
                    batch_storages,
                    obs,
                    Ghost(ab_ghost),
                    holder,
                    (owner, location, asked_total),
                );
            }
        }
    }
}

} // verus!
