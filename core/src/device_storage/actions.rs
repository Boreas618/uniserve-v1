//! What one input does: the spec step it names (`spec_take`), the outputs that step allows
//! (`spec_effects`), and the machine's `take`, which dispatches to the input's step.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::ledger::*;
#[cfg(verus_keep_ghost)]
use super::moves::*;
use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::retention::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// The outputs a step allows
// ===========================================================================

/// Whether `p` starts being shot down in the step from `pre` to `post`.
pub(crate) open spec fn newly_killing(pre: DeviceStorageSpec, post: DeviceStorageSpec, p: ProcId) -> bool {
    &&& post.procs.contains_key(p)
    &&& post.procs[p].shoot == RevocationState::Killing
    &&& !(pre.procs.contains_key(p) && pre.procs[p].shoot == RevocationState::Killing)
}

/// Whether storage `s` is freed in the step.
pub(crate) open spec fn freed(pre: DeviceStorageSpec, post: DeviceStorageSpec, s: StorageId) -> bool {
    pre.storages.contains_key(s) && !post.storages.contains_key(s)
}

/// Whether storage `s` is created in the step, for `holder`.
pub(crate) open spec fn created_for(pre: DeviceStorageSpec, post: DeviceStorageSpec, s: StorageId, move_target: bool) -> bool {
    &&& !pre.storages.contains_key(s)
    &&& post.storages.contains_key(s)
    &&& match post.storages[s].state {
        StorageState::Allocating(StorageHolder::Move) => move_target,
        StorageState::Allocating(StorageHolder::Proc(_)) => !move_target,
        _ => false,
    }
}

/// Whether storage `s` is created in the step for a derivation.
pub(crate) open spec fn created_deriving(pre: DeviceStorageSpec, post: DeviceStorageSpec, s: StorageId) -> bool {
    &&& !pre.storages.contains_key(s)
    &&& post.storages.contains_key(s)
    &&& spec_deriving(post.storages[s].state)
}

/// Whether `s` appears as the storage id of some entry in `entries`.
pub(crate) open spec fn batch_contains_storage(entries: Seq<(StorageId, u64)>, s: StorageId) -> bool {
    exists|k: int| 0 <= k < entries.len() && (#[trigger] entries[k]).0 == s
}

/// Every effect the outputs `out` of the step from `pre` to `post` name is a change of that step,
/// and every fence, allocation, copy and release the step makes has its output, once.
pub(crate) open spec fn spec_effects(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>) -> bool {
    // Fences: each for a process the step starts shooting down, once.
    &&& forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
        Output::Kill(k) => newly_killing(pre, post, k.proc_id) && pre.procs[k.proc_id].shoot == RevocationState::None,
        _ => true,
    }
    &&& forall|i: int, j: int| 0 <= i < j < out.len() ==> match (#[trigger] out[i], #[trigger] out[j]) {
        (Output::Kill(a), Output::Kill(b)) => a.proc_id != b.proc_id,
        _ => true,
    }
    &&& forall|p: ProcId| newly_killing(pre, post, p) ==>
        exists|i: int| 0 <= i < out.len() && #[trigger] out[i] == Output::Kill(Kill { proc_id: p })
    // Releases: one output at most, naming each storage the step frees once.
    &&& forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
        Output::Release(rel) => {
            &&& forall|a: int| 0 <= a < rel.storages@.len() ==> freed(pre, post, #[trigger] rel.storages@[a])
            &&& seq_unique(rel.storages@)
        }
        _ => true,
    }
    &&& forall|i: int, j: int| 0 <= i < j < out.len() ==> match (#[trigger] out[i], #[trigger] out[j]) {
        (Output::Release(_), Output::Release(_)) => false,
        _ => true,
    }
    &&& forall|s: StorageId| freed(pre, post, s) ==> exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Release(rel) => rel.storages@.contains(s),
        _ => false,
    }
    // Allocations and moves: one each per storage the step begins creating.
    &&& forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
        Output::Allocate(a) => {
            &&& created_for(pre, post, a.storage, false)
            &&& post.storages[a.storage].location == a.location
            &&& post.storages[a.storage].size == a.bytes as nat
        }
        Output::AllocateBatch(ab) => {
            &&& ab.storages@.len() > 0
            &&& forall|k: int| 0 <= k < ab.storages@.len() ==> {
                let entry = #[trigger] ab.storages@[k];
                &&& created_for(pre, post, entry.0, false)
                &&& post.storages[entry.0].location == ab.location
                &&& post.storages[entry.0].size == entry.1 as nat
            }
            &&& forall|a: int, b: int| 0 <= a < b < ab.storages@.len() ==>
                ab.storages@[a].0 != ab.storages@[b].0
        }
        Output::Move(m) => {
            &&& created_for(pre, post, m.target, true)
            &&& post.storages[m.target].location == m.location
            &&& post.storages[m.target].size == m.bytes as nat
            &&& pre.storages.contains_key(m.source)
            &&& pre.storages[m.source].size == m.bytes as nat
        }
        _ => true,
    }
    &&& forall|s: StorageId| created_for(pre, post, s, false) ==> exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Allocate(a) => a.storage == s,
        Output::AllocateBatch(ab) => batch_contains_storage(ab.storages@, s),
        _ => false,
    }
    &&& forall|s: StorageId| created_for(pre, post, s, true) ==> exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Move(m) => m.target == s,
        _ => false,
    }
    // Derivations: one per storage the step creates for a derivation.
    &&& forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
        Output::Derive(dv) => {
            &&& created_deriving(pre, post, dv.storage)
            &&& post.storages[dv.storage].location == dv.location
            &&& post.storages[dv.storage].size == dv.bytes as nat
        }
        _ => true,
    }
    &&& forall|s: StorageId| created_deriving(pre, post, s) ==> exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Derive(dv) => dv.storage == s,
        _ => false,
    }
    // A granted allocation is one the step completed; a mapping names tensors and storages the
    // ledger holds after the step, as it holds them.
    &&& forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
        Output::Granting(g) => {
            &&& pre.storages.contains_key(g.storage)
            &&& post.storages.contains_key(g.storage)
            &&& post.storages[g.storage].location == g.location
            &&& post.storages[g.storage].size == g.bytes as nat
            &&& match (pre.storages[g.storage].state, post.storages[g.storage].state) {
                (StorageState::Allocating(StorageHolder::Proc(p)), StorageState::Allocated(StorageHolder::Proc(q))) => p == q,
                _ => false,
            }
        }
        Output::GrantingBatch(gb) => {
            &&& gb.storages@.len() > 0
            &&& forall|k: int| 0 <= k < gb.storages@.len() ==> {
                let entry = #[trigger] gb.storages@[k];
                &&& pre.storages.contains_key(entry.0)
                &&& post.storages.contains_key(entry.0)
                &&& post.storages[entry.0].location == gb.location
                &&& post.storages[entry.0].size == entry.1 as nat
                &&& match (pre.storages[entry.0].state, post.storages[entry.0].state) {
                    (StorageState::Allocating(StorageHolder::Proc(p)), StorageState::Allocated(StorageHolder::Proc(q))) => p == q,
                    _ => false,
                }
            }
            &&& forall|a: int, b: int| 0 <= a < b < gb.storages@.len() ==>
                gb.storages@[a].0 != gb.storages@[b].0
        }
        Output::Grant(g) => {
            &&& forall|a: int| 0 <= a < g.tensors@.len() ==> {
                let t = #[trigger] g.tensors@[a];
                &&& post.tensors.contains_key((t.key, t.location))
                &&& post.tensors[(t.key, t.location)].storage == t.storage
                &&& post.tensors[(t.key, t.location)].offset == t.offset as nat
                &&& post.tensors[(t.key, t.location)].len == t.len as nat
                &&& post.tensors[(t.key, t.location)].access == t.access
            }
            &&& forall|a: int| 0 <= a < g.storages@.len() ==> {
                let s = #[trigger] g.storages@[a];
                &&& post.storages.contains_key(s.0)
                &&& post.storages[s.0].location == s.1
                &&& post.storages[s.0].size == s.2 as nat
            }
        }
        // Sessions: opened, or begun closing, by this step.
        Output::Open(o) => {
            &&& !pre.sessions.contains_key(o.session)
            &&& post.sessions.contains_key(o.session)
            &&& post.sessions[o.session] == (o.head, false)
        }
        Output::Close(c) => {
            &&& pre.sessions.contains_key(c.session)
            &&& pre.sessions[c.session] == (c.head, false)
            &&& post.sessions.contains_key(c.session)
            &&& post.sessions[c.session] == (c.head, true)
        }
        _ => true,
    }
}

/// Outputs that make no effect: responses.
pub(crate) open spec fn responses_only(out: Seq<Output>) -> bool {
    forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
        Output::Done(_) | Output::Refused { .. } | Output::Wait => true,
        _ => false,
    }
}

/// A step that starts no fence, frees and creates no storage and touches no session, with
/// responses alone, makes the effects it states.
pub(crate) proof fn lemma_effects_quiet(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>)
    requires
        responses_only(out),
        forall|p: ProcId| !newly_killing(pre, post, p),
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> post.storages.contains_key(s),
        forall|s: StorageId| #[trigger] post.storages.contains_key(s) && post.storages[s].pending() ==>
            pre.storages.contains_key(s),
    ensures
        spec_effects(pre, post, out),
{
    assert forall|i: int| 0 <= i < out.len() implies match #[trigger] out[i] {
        Output::Done(_) | Output::Refused { .. } | Output::Wait => true,
        _ => false,
    } by {};
}

/// The effects a step's outputs state depend on the processes, tensors, storages and sessions
/// before it alone.
pub(crate) proof fn lemma_effects_frame(pre1: DeviceStorageSpec, pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>)
    requires
        spec_effects(pre1, post, out),
        pre1.procs == pre.procs,
        pre1.tensors == pre.tensors,
        pre1.storages == pre.storages,
        pre1.sessions == pre.sessions,
    ensures
        spec_effects(pre, post, out),
{
    assert forall|p: ProcId| newly_killing(pre, post, p) <==> newly_killing(pre1, post, p) by {};
    assert forall|s: StorageId| freed(pre, post, s) <==> freed(pre1, post, s) by {};
    assert forall|s: StorageId, m: bool| created_for(pre, post, s, m) <==> created_for(pre1, post, s, m) by {};
    assert forall|s: StorageId| created_deriving(pre, post, s) <==> created_deriving(pre1, post, s) by {};
}

/// A step that frees the storages `rel`, creates none and starts no fence, answered by a
/// response and the release of `rel`, makes the effects it states.
pub(crate) proof fn lemma_effects_released(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    mid: DeviceStorageSpec,
    rel: Seq<StorageId>,
    out: Seq<Output>,
)
    requires
        mid.storages == pre.storages,
        released_ok(mid, post, rel, 0),
        forall|s: StorageId| #[trigger] post.storages.contains_key(s) ==> pre.storages.contains_key(s),
        forall|p: ProcId| !newly_killing(pre, post, p),
        post.sessions == pre.sessions,
        out.len() >= 1,
        out[0] is Done || out[0] is Refused,
        rel.len() == 0 ==> out.len() == 1,
        rel.len() > 0 ==> out.len() == 2 && (match out[1] {
            Output::Release(r) => r.storages@ == rel,
            _ => false,
        }),
    ensures
        spec_effects(pre, post, out),
{
    assert(seq_unique(rel)) by {
        assert forall|a: int, b: int| 0 <= a < rel.len() && 0 <= b < rel.len() && a != b implies rel[a] != rel[b] by {
            if a < b {
            } else {
            }
        };
    };
    assert forall|s: StorageId| freed(pre, post, s) implies exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Release(r) => r.storages@.contains(s),
        _ => false,
    } by {
        let a = choose|a: int| 0 <= a < rel.len() && #[trigger] rel[a] == s;
        assert(rel.len() > 0);
        assert(rel.contains(s));
        match out[1] {
            Output::Release(r) => { assert(r.storages@.contains(s)); }
            _ => {}
        }
    };
    assert forall|i: int| 0 <= i < out.len() implies match #[trigger] out[i] {
        Output::Release(r) => {
            &&& forall|a: int| 0 <= a < r.storages@.len() ==> freed(pre, post, #[trigger] r.storages@[a])
            &&& seq_unique(r.storages@)
        }
        Output::Done(_) | Output::Refused { .. } => true,
        _ => false,
    } by {
        if i == 1 {
            match out[1] {
                Output::Release(r) => {
                    assert forall|a: int| 0 <= a < r.storages@.len() implies freed(pre, post, #[trigger] r.storages@[a]) by {
                        assert(rel[a] == r.storages@[a]);
                    };
                }
                _ => {}
            }
        }
    };
}

/// A step that changes sessions alone, answered by responses and the session outputs it allows,
/// makes the effects it states.
pub(crate) proof fn lemma_effects_sessions(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>)
    requires
        post.procs == pre.procs,
        post.storages == pre.storages,
        post.tensors == pre.tensors,
        forall|i: int| 0 <= i < out.len() ==> match #[trigger] out[i] {
            Output::Done(_) | Output::Refused { .. } | Output::Wait => true,
            Output::Open(o) => {
                &&& !pre.sessions.contains_key(o.session)
                &&& post.sessions.contains_key(o.session)
                &&& post.sessions[o.session] == (o.head, false)
            }
            Output::Close(c) => {
                &&& pre.sessions.contains_key(c.session)
                &&& pre.sessions[c.session] == (c.head, false)
                &&& post.sessions.contains_key(c.session)
                &&& post.sessions[c.session] == (c.head, true)
            }
            _ => false,
        },
    ensures
        spec_effects(pre, post, out),
{
}

/// Pushing an output grows the queue by it.
pub(crate) proof fn lemma_grew_push(a: Seq<Output>, b: Seq<Output>, x: Output)
    requires
        grew(a, b),
    ensures
        grew(a, b.push(x)),
        appended(a, b.push(x)) =~= appended(a, b).push(x),
{
    assert(b.push(x).subrange(0, a.len() as int) =~= b.subrange(0, a.len() as int));
}

/// The queue grew by nothing from itself.
pub(crate) proof fn lemma_grew_refl(a: Seq<Output>)
    ensures
        grew(a, a),
        appended(a, a) =~= Seq::<Output>::empty(),
{
    assert(a.subrange(0, a.len() as int) =~= a);
}

/// Growth composes.
pub(crate) proof fn lemma_grew_trans(a: Seq<Output>, b: Seq<Output>, c: Seq<Output>)
    requires
        grew(a, b),
        grew(b, c),
    ensures
        grew(a, c),
        appended(a, c) =~= appended(a, b) + appended(b, c),
{
    assert(c.subrange(0, a.len() as int) =~= b.subrange(0, a.len() as int)) by {
        assert forall|i: int| 0 <= i < a.len() implies c[i] == b[i] by {
            assert(c.subrange(0, b.len() as int)[i] == b[i]);
        };
    };
}

/// The step's outputs, appended to the queue.
pub(crate) open spec fn appended(pre: Seq<Output>, post: Seq<Output>) -> Seq<Output> {
    post.subrange(pre.len() as int, post.len() as int)
}

/// The queue only grew at its end.
pub(crate) open spec fn grew(pre: Seq<Output>, post: Seq<Output>) -> bool {
    post.len() >= pre.len() && post.subrange(0, pre.len() as int) == pre
}

// ===========================================================================
// The step an input names
// ===========================================================================

/// The copies `pre` holds that an input names: of `keys` at each location of `at`, or at every
/// location when `at` is empty.
pub(crate) open spec fn named_ids(pre: DeviceStorageSpec, keys: Seq<TensorKey>, at: Seq<LocationId>) -> Set<TensorId> {
    pre.tensors.dom().filter(|x: TensorId| keys.contains(x.0) && (at.len() == 0 || at.contains(x.1)))
}

/// The put records of `tensors`, each at its storage's location in `pre`.
pub(crate) open spec fn puts_view(pre: DeviceStorageSpec, tensors: Seq<Put>) -> Map<TensorId, SpecPut> {
    Map::new(
        tensors.map_values(|t: Put| (t.key, pre.storages[t.storage].location)).to_set(),
        |x: TensorId| {
            let i = choose|i: int| 0 <= i < tensors.len() && x == (tensors[i].key, pre.storages[tensors[i].storage].location);
            SpecPut {
                access: tensors[i].access,
                storage: tensors[i].storage,
                offset: tensors[i].offset as nat,
                len: tensors[i].len as nat,
            }
        },
    )
}

/// The items of a reservation, as the spec states them (an input naming an item twice is
/// refused).
pub(crate) open spec fn items_view(items: Seq<(ItemId, u64)>) -> Map<ItemId, nat> {
    item_map_nat_view(items)
}

/// The map from each storage of `ids` to its corresponding byte length in `sizes`.
pub(crate) open spec fn batch_map(ids: Seq<StorageId>, sizes: Seq<u64>) -> Map<StorageId, nat> {
    Map::new(ids.to_set(), |s: StorageId| {
        let i = choose|i: int| 0 <= i < ids.len() && ids[i] == s;
        sizes[i] as nat
    })
}

/// The step `input` names from `pre` to `post`, or none (a refusal, or a notification that
/// changes nothing).
pub(crate) open spec fn spec_take(pre: DeviceStorageSpec, post: DeviceStorageSpec, input: Input) -> bool {
    post == pre || match input {
        Input::HeadConnect { head, deployment } => spec_head_connect(pre, post, head, deployment),
        Input::HeadDisconnect { head } => spec_head_disconnect(pre, post, head),
        Input::HeadMove { from, to } => spec_head_move(pre, post, from, to),
        Input::Claim { head, claimant, scopes, epoch, retire, .. } =>
            spec_claim(pre, post, head, claimant, scopes@.to_set(), epoch, retire@.to_set()) || spec_claim_wait(pre, post, head),
        Input::Unclaim { head, epoch, scopes } => spec_unclaim(pre, post, head, epoch, scopes@.to_set()),
        Input::Publish { head, epochs } => spec_publish(pre, post, head, epochs@.to_set()),
        Input::KeepWeights { head, epochs, keep_exclusive } =>
            spec_keep_weights(pre, post, head, epochs@.to_set(), keep_exclusive@.to_set()),
        Input::LaunchProc { proc_id, identity, epoch, .. } =>
            exists|c: nat| spec_launch_proc(pre, post, proc_id, identity, epoch, c),
        Input::ConnectProc { proc_id } => spec_connect_proc(pre, post, proc_id),
        Input::DisconnectProc { proc_id } => spec_disconnect_proc(pre, post, proc_id),
        Input::ProcDied { proc_id } => spec_proc_died(pre, post, proc_id),
        Input::Fenced(f) => if f.exited {
            spec_fenced(pre, post, f.proc_id)
        } else {
            spec_shoot_failed(pre, post, f.proc_id)
        },
        Input::Allocate { proc_id, location, bytes, .. } =>
            exists|s: StorageId| spec_allocate(pre, post, proc_id, s, location, bytes as nat),
        Input::Allocated(a) => match a.bytes {
            Some(b) => spec_allocated(pre, post, a.storage, b as nat) || spec_unallocate(pre, post, a.storage),
            None => spec_unallocate(pre, post, a.storage),
        },
        Input::AllocateBatch { proc_id, location, sizes, .. } =>
            exists|ids: Seq<StorageId>|
                ids.len() == sizes@.len()
                && seq_unique(ids)
                && spec_allocate_batch(pre, post, proc_id, location, batch_map(ids, sizes@)),
        Input::AllocatedBatch(ab) => match ab.bytes {
            Some(obs) => (
                obs@.len() == ab.storages@.len()
                && seq_unique(ab.storages@)
                && spec_allocated_batch(pre, post, batch_map(ab.storages@, obs@))
            ) || spec_unallocate_batch(pre, post, ab.storages@.to_set()),
            None => spec_unallocate_batch(pre, post, ab.storages@.to_set()),
        },
        Input::Put { proc_id, tensors, storages } =>
            spec_put(pre, post, proc_id, puts_view(pre, tensors@), storages@.to_set()),
        Input::Get { proc_id, keys, at, mode } =>
            spec_get(pre, post, proc_id, named_ids(pre, keys@, at@), mode)
            || spec_get_wait(pre, post, proc_id, named_ids(pre, keys@, at@)),
        Input::Retain { proc_id, keys, at } => spec_retain(pre, post, proc_id, named_ids(pre, keys@, at@)),
        Input::Unretain { proc_id, keys, at } => spec_unretain(pre, post, proc_id, named_ids(pre, keys@, at@)),
        Input::Promote { proc_id, keys } => exists|ids: Set<TensorId>|
            (ids.subset_of(named_ids(pre, keys@, Seq::empty())))
            && (spec_promote(pre, post, proc_id, ids) || spec_promote_wait(pre, post, proc_id, ids)),
        Input::ReleaseWrite { proc_id, keys } => spec_release_write(pre, post, proc_id, keys@.to_set()),
        Input::Reserve { proc_id, gpu, limit, items } => spec_reserve(
            pre,
            post,
            proc_id,
            gpu,
            match limit { Some(l) => Some(l as nat), None => None },
            items_view(items@),
        ),
        Input::TransferServerReserve { gpu, items } => spec_ts_reserve(pre, post, gpu, items_view(items@)),
        Input::TransferServerReset => spec_ts_reset(pre, post),
        Input::Offload { head, .. } =>
            exists|targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
                spec_move_begin(pre, post, head, targets),
        Input::Restore { head, .. } =>
            exists|targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
                spec_move_begin(pre, post, head, targets),
        Input::Moved(m) => match m.bytes {
            Some(b) => spec_relocate(pre, post, m.source, m.target, b as nat) || spec_unallocate(pre, post, m.target),
            None => spec_unallocate(pre, post, m.target),
        },
        Input::Derive { proc_id, key, location, bytes, len, sources, .. } =>
            exists|s: StorageId| spec_derive(pre, post, proc_id, s, key, location, bytes as nat, len as nat, sources@.to_set()),
        Input::Derived(dv) => spec_derived(pre, post, dv.storage, match dv.bytes {
            Some(b) => Some(b as nat),
            None => None,
        }),
        Input::OpenSession { head, epoch, generation, .. } =>
            exists|c: nat| spec_open_session(pre, post, head, epoch, generation, c),
        Input::CloseSession { head, epoch, generation } =>
            pre.heads.contains_key(head)
            && spec_close_session(pre, post, head, (pre.heads[head].0, epoch, generation)),
        Input::Session(e) => spec_session_end(pre, post, e.session),
        Input::Calibrate { gpu, bytes } => spec_calibrate(pre, post, gpu, bytes as nat),
        Input::SetOutsideLimit { deployment, gpu, bytes } =>
            spec_set_outside_limit(pre, post, deployment, gpu, bytes as nat),
        Input::Prune => exists|ps: Set<ProcId>, hs: Set<HeadId>| spec_prune(pre, post, ps, hs),
    }
}

/// A step of the machine from `pre` to `post` on `input`: the invariant holds after it, the
/// queue grew by the outputs the step allows, and the state moved by the step `input` names.
pub(crate) open spec fn stepped(pre: DeviceStorage, post: DeviceStorage, input: Input) -> bool {
    &&& post.wf_struct()
    &&& post.spec_view().spec_inv()
    &&& grew(pre.queued(), post.queued())
    &&& spec_take(pre.spec_view(), post.spec_view(), input)
    &&& spec_effects(pre.spec_view(), post.spec_view(), appended(pre.queued(), post.queued()))
}

impl DeviceStorage {
    /// Refuses the input being taken: nothing changes, and the one output is the refusal.
    pub(crate) fn refuse(&mut self, reason: Refusal)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == old(self).spec_view(),
            grew(old(self).queued(), final(self).queued()),
            appended(old(self).queued(), final(self).queued()) == seq![Output::Refused { reason }],
            spec_effects(old(self).spec_view(), final(self).spec_view(), appended(old(self).queued(), final(self).queued())),
    {
        self.outputs.push_back(Output::Refused { reason });
        proof {
            lemma_grew_refl(old(self).queued());
            lemma_grew_push(old(self).queued(), old(self).queued(), Output::Refused { reason });
            let out = appended(old(self).queued(), self.queued());
            assert(out =~= seq![Output::Refused { reason }]);
            lemma_effects_quiet(old(self).spec_view(), self.spec_view(), out);
        }
    }

    /// Answers the input being taken with `done`, its only output.
    pub(crate) fn respond(&mut self, done: Done)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == old(self).spec_view(),
            final(self).same_small_but_outputs(old(self)),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).indexes.retained == old(self).indexes.retained,
            final(self).indexes.refs == old(self).indexes.refs,
            final(self).indexes.bytes == old(self).indexes.bytes,
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).queued() == old(self).queued().push(Output::Done(done)),
            grew(old(self).queued(), final(self).queued()),
            appended(old(self).queued(), final(self).queued()) == seq![Output::Done(done)],
    {
        let ghost out = Output::Done(done);
        self.outputs.push_back(Output::Done(done));
        proof {
            lemma_grew_refl(old(self).queued());
            lemma_grew_push(old(self).queued(), old(self).queued(), out);
            assert(appended(old(self).queued(), self.queued()) =~= seq![out]);
        }
    }
}

// ===========================================================================
// The machine
// ===========================================================================

impl DeviceStorage {
    /// The invariant every input keeps: well-formed structures over a state of the spec's
    /// inductive invariant `spec_inv`.
    pub closed spec fn machine_inv(&self) -> bool {
        self.wf_struct() && self.spec_view().spec_inv()
    }

    /// One step from `pre` to `post` on `input`: the spec step `input` names (or none, for a
    /// refusal or a notification that changes nothing), with the outputs that step allows
    /// appended to the queue.
    pub closed spec fn machine_step(pre: DeviceStorage, post: DeviceStorage, input: Input) -> bool {
        &&& grew(pre.queued(), post.queued())
        &&& spec_take(pre.spec_view(), post.spec_view(), input)
        &&& spec_effects(pre.spec_view(), post.spec_view(), appended(pre.queued(), post.queued()))
    }

    /// Whether no output waits to be taken.
    pub closed spec fn drained(&self) -> bool {
        self.queued().len() == 0
    }

    /// `machine_inv`, unfolded for the other parts of the machine.
    pub(crate) proof fn lemma_inv(&self)
        ensures
            self.machine_inv() <==> (self.wf_struct() && self.spec_view().spec_inv()),
            self.drained() <==> self.queued().len() == 0,
    {
    }

    /// `machine_step`, unfolded to its `spec_take` relation for refinement proofs.
    pub(crate) proof fn lemma_machine_step(pre: DeviceStorage, post: DeviceStorage, input: Input)
        requires
            DeviceStorage::machine_step(pre, post, input),
        ensures
            spec_take(pre.spec_view(), post.spec_view(), input),
    {
    }

    /// A machine with no state over the GPUs `gpu_locations` (`Init` of `DeviceStorage.tla`).
    pub fn new(gpu_locations: Vec<LocationId>) -> (res: Self)
        ensures
            res.machine_inv(),
            spec_init(res.abstract_state()),
            res.abstract_state().gpu_locations == gpu_locations@.to_set(),
            res.drained(),
    {
        let gpus = unique_vec(&gpu_locations);
        let locations = copy_vec(&gpus);
        let res = DeviceStorage {
            heads: Vec::new(),
            deployments: Vec::new(),
            procs: Vec::new(),
            tensors: DenseMap::new(),
            storages: DenseMap::new(),
            indexes: LedgerIndexes {
                retained: DenseMap::new(),
                refs: DenseMap::new(),
                members: DenseMap::new(),
                bytes: DenseMap::new(),
                pending: DenseMap::new(),
            },
            limits: Vec::new(),
            lost: Vec::new(),
            weights_only: Vec::new(),
            ts_reservations: Vec::new(),
            devices: DeviceTopology {
                gpu_locations: gpus,
                locations,
                device_room: Vec::new(),
                outside_limits: DenseMap::new(),
            },
            sessions: Vec::new(),
            next_storage: 0,
            outputs: FifoQueue::new(),
            changes: ChangeLog::new(),
        };
        proof {
            reveal(outside_limits_wf);
            res.lemma_abstract_state();
            let sv = res.spec_view();
            assert(res.heads@ =~= Seq::<(HeadId, (DeploymentId, bool))>::empty());
            assert(kv_map(res.heads@) =~= Map::empty());
            assert(kv_map(res.deployments@) =~= Map::empty());
            assert(kv_map(res.procs@) =~= Map::empty());
            assert(kv_map(res.limits@) =~= Map::empty());
            assert(kv_map(res.lost@) =~= Map::empty());
            assert(kv_map(res.devices.device_room@) =~= Map::empty());
            assert(kv_map(res.sessions@) =~= Map::empty());
            assert(sv.heads =~= Map::empty());
            assert(sv.deployments =~= Map::empty());
            assert(sv.procs =~= Map::empty());
            assert(sv.tensors =~= Map::empty());
            assert(sv.storages =~= Map::empty());
            assert(sv.limits =~= Map::empty());
            assert(sv.lost =~= Map::empty());
            assert(sv.weights_only =~= Set::empty());
            assert(sv.ts_res =~= Map::empty());
            assert(sv.device_room =~= Map::empty());
            assert(sv.outside_limits =~= Map::empty());
            assert(sv.sessions =~= Map::empty());
            assert(retained_view(res.indexes.retained) =~= Map::empty()) by {
                assert forall|k: (Retainer, u8)| !retained_view(res.indexes.retained).contains_key(k) by {
                    lemma_retained_dom_iff(res.indexes.retained, k);
                };
            };
            assert(index_view(res.indexes.refs) =~= Map::empty());
            assert(members_view(res.indexes.members) =~= Map::empty());
            assert forall|d: DeploymentId, g: LocationId|
                #![trigger count_of(res.indexes.bytes.map_view(), (d, g))]
                #![trigger owned_bytes(storages_view(res.storages), d, g)]
                count_of(res.indexes.bytes.map_view(), (d, g)) == owned_bytes(storages_view(res.storages), d, g) by {
                assert(owned(storages_view(res.storages), d, g) =~= Set::empty());
                lemma_set_sum_empty(|s: StorageId| storages_view(res.storages)[s].size);
            };
            assert(spec_init(sv));
            lemma_spec_init_implies_inv(sv);
            assert forall|g: LocationId| #[trigger] res.devices.gpu_locations@.contains(g) implies res.devices.locations@.contains(g) by {};
            assert(res.queued() =~= Seq::<Output>::empty());
        }
        res
    }
}

impl Machine for DeviceStorage {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.machine_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        DeviceStorage::machine_step(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            Input::HeadConnect { head, deployment } => self.do_head_connect(head, deployment),
            Input::HeadDisconnect { head } => self.do_head_disconnect(head),
            Input::HeadMove { from, to } => self.do_head_move(from, to),
            Input::Claim { head, claimant, scopes, epoch, retire, secret } =>
                self.do_claim(head, claimant, &scopes, epoch, &retire, secret),
            Input::Unclaim { head, epoch, scopes } => self.do_unclaim(head, epoch, &scopes),
            Input::Publish { head, epochs } => self.do_publish(head, &epochs),
            Input::KeepWeights { head, epochs, keep_exclusive } =>
                self.do_keep_weights(head, &epochs, &keep_exclusive),
            Input::LaunchProc { proc_id, identity, epoch, token } =>
                self.do_launch_proc(proc_id, identity, epoch, token),
            Input::ConnectProc { proc_id } => self.do_connect_proc(proc_id),
            Input::DisconnectProc { proc_id } => self.do_disconnect_proc(proc_id),
            Input::ProcDied { proc_id } => self.do_proc_died(proc_id),
            Input::Fenced(f) => self.do_fenced(f),
            Input::Allocate { proc_id, location, bytes, tag } => self.do_allocate(proc_id, location, bytes, tag),
            Input::Allocated(a) => self.do_allocated(a),
            Input::AllocateBatch { proc_id, location, sizes, tag } =>
                self.do_allocate_batch(proc_id, location, sizes, tag),
            Input::AllocatedBatch(ab) => self.do_allocated_batch(ab),
            Input::Put { proc_id, tensors, storages } => self.do_put(proc_id, tensors, storages),
            Input::Get { proc_id, keys, at, mode } => self.do_get(proc_id, &keys, &at, mode),
            Input::Retain { proc_id, keys, at } => self.do_retain(proc_id, &keys, &at),
            Input::Unretain { proc_id, keys, at } => self.do_unretain(proc_id, &keys, &at),
            Input::Promote { proc_id, keys } => self.do_promote(proc_id, &keys),
            Input::ReleaseWrite { proc_id, keys } => self.do_release_write(proc_id, &keys),
            Input::Reserve { proc_id, gpu, limit, items } => self.do_reserve(proc_id, gpu, limit, &items),
            Input::TransferServerReserve { gpu, items } => self.do_ts_reserve(gpu, &items),
            Input::TransferServerReset => self.do_ts_reset(),
            Input::Offload { head, epoch, host, tag } => self.do_move(head, epoch, Some(host), tag),
            Input::Restore { head, epoch, tag } => self.do_move(head, epoch, None, tag),
            Input::Moved(m) => self.do_moved(m),
            Input::Derive { proc_id, key, location, bytes, len, sources, meta, tag } =>
                self.do_derive(proc_id, (key, location, bytes, len), sources, meta, tag),
            Input::Derived(dv) => self.do_derived(dv),
            Input::OpenSession { head, epoch, generation, token } =>
                self.do_open_session(head, epoch, generation, token),
            Input::CloseSession { head, epoch, generation } => self.do_close_session(head, epoch, generation),
            Input::Session(e) => self.do_session_end(e),
            Input::Calibrate { gpu, bytes } => self.do_calibrate(gpu, bytes),
            Input::SetOutsideLimit { deployment, gpu, bytes } =>
                self.do_set_outside_limit(deployment, gpu, bytes),
            Input::Prune => self.do_prune(),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!
