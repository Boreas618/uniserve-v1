//! The 1-to-1 `DeviceStorage.tla` actions: each relates the specification state before and
//! after one step of the machine, and `spec_next` is their disjunction.

// The specification's imports, state and views.
use super::*;

verus! {

broadcast use {
    group_btree_axioms,
    vstd::laws_cmp::group_laws_cmp,
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& s.device_room == Map::<LocationId, nat>::empty()
    &&& s.outside_limits == Map::<(DeploymentId, LocationId), nat>::empty()
}

/// `Calibrate(g, b)` in `DeviceStorage.tla`: GPU `gpu`, not calibrated yet, takes `bytes` as its
/// room, the bytes the server found free on it as it started; only while what the ledger counts
/// on it fits them. Nothing else changes.
pub open spec fn spec_calibrate(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    gpu: LocationId,
    bytes: nat,
) -> bool {
    &&& pre.gpu_locations.contains(gpu)
    &&& !pre.device_room.contains_key(gpu)
    &&& pre.device_usage(gpu) <= bytes
    &&& post == DeviceStorageSpec { device_room: pre.device_room.insert(gpu, bytes), ..pre }
}

/// `SetOutsideLimit(d, g, b)` in `DeviceStorage.tla`: sets deployment `d`'s outside-quota cap on
/// GPU `gpu` to `bytes` (`0` clears it; a positive cap is admitted while current outside-quota
/// usage for `(d, gpu)` fits). Nothing else changes.
pub open spec fn spec_set_outside_limit(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    deployment: DeploymentId,
    gpu: LocationId,
    bytes: nat,
) -> bool {
    &&& pre.gpu_locations.contains(gpu)
    &&& (bytes > 0 ==> pre.worker_outside_bytes(deployment, gpu) <= bytes)
    &&& post == DeviceStorageSpec {
        outside_limits: if bytes == 0 {
            pre.outside_limits.remove((deployment, gpu))
        } else {
            pre.outside_limits.insert((deployment, gpu), bytes)
        },
        ..pre
    }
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    if keep && !item_outside(slot.1) && !another && old_b > cur { old_b } else { cur }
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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

/// The tensors once `p` put `puts`: a new key lies in its put's storage; a read-only key that a
/// discarded epoch published, which `p` does not see, takes `p`'s storage (`spec_put` refuses a
/// copy of an epoch held and not published); a read-only key `p` sees keeps its copy and adds
/// `p`'s retainer.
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

/// Whether storage `s`, which a put of `p` names, is an allocation `p` holds and has not put
/// yet, owned by `p`'s deployment.
pub open spec fn spec_put_names(pre: DeviceStorageSpec, p: ProcId, s: StorageId) -> bool {
    &&& pre.storages.contains_key(s)
    &&& pre.storages[s].state == StorageState::Allocated(StorageHolder::Proc(p))
    &&& pre.storages[s].owner == pre.procs[p].identity.deployment
}

/// The storages a put names, retained from then on: those its tensors lie in and those it
/// names besides (`named`). The settle that follows drops those no tensor lies in.
pub open spec fn spec_put_storages(
    storages: Map<StorageId, SpecStorage>,
    puts: Map<(TensorKey, LocationId), SpecPut>,
    named: Set<StorageId>,
) -> Map<StorageId, SpecStorage> {
    Map::new(
        storages.dom(),
        |s: StorageId| if named.contains(s) || exists|id: (TensorKey, LocationId)| #[trigger] puts.contains_key(id) && puts[id].storage == s {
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
    named: Set<StorageId>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& puts.dom().finite()
    &&& forall|s: StorageId| #[trigger] named.contains(s) ==> spec_put_names(pre, proc_id, s)
    &&& forall|id: (TensorKey, LocationId)| #[trigger] puts.contains_key(id) ==>
        spec_put_fits(pre, proc_id, id, puts[id])
    &&& forall|id: (TensorKey, LocationId)| #[trigger] puts.contains_key(id) && pre.tensors.contains_key(id) ==> (
        pre.tensors[id].access == TensorAccess::Shared
        && puts[id].access == TensorAccess::Shared
        && pre.tensors[id].publisher.0 == pre.procs[proc_id].identity.deployment
        && (pre.sees(proc_id, pre.tensors[id]) || pre.dropped(pre.tensors[id])))
    &&& forall|id: (TensorKey, LocationId), id2: (TensorKey, LocationId)|
        #[trigger] puts.contains_key(id) && #[trigger] puts.contains_key(id2) && id != id2
        && puts[id].access == TensorAccess::Private ==> puts[id2].storage != puts[id].storage
    &&& post.tensors == spec_put_tensors(pre, proc_id, puts)
    &&& spec_settled(spec_put_storages(pre.storages, puts, named), post.tensors, post.storages)
    &&& post.heads == pre.heads
    &&& post.deployments == pre.deployments
    &&& post.procs == pre.procs
    &&& post.limits == pre.limits
    &&& post.lost == pre.lost
    &&& post.weights_only == pre.weights_only
    &&& post.ts == pre.ts
    &&& post.tasks == pre.tasks
    &&& post.gpu_locations == pre.gpu_locations
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
        &&& post.sessions == pre.sessions
        &&& post.fits(d, gpu)
        &&& post.outside_fits(d, gpu)
        &&& post.device_fits(gpu)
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
        &&& post.device_room == pre.device_room
        &&& post.outside_limits == pre.outside_limits
        &&& post.sessions == pre.sessions
        &&& forall|d: DeploymentId| post.fits(d, gpu)
        &&& post.device_fits(gpu)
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_fits(location)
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
    &&& post.device_fits(pre.storages[storage].location)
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

/// `AllocateBatch(p, l, B)` in `DeviceStorage.tla`: a non-empty batch of fresh storages `batch`
/// is created for `proc_id` at `location`, counted on its deployment's quota and `location`'s
/// room together; refused whole past either.
pub open spec fn spec_allocate_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    location: LocationId,
    batch: Map<StorageId, nat>,
) -> bool {
    let d = pre.procs[proc_id].identity.deployment;
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& batch.dom().finite()
    &&& !batch.dom().is_empty()
    &&& forall|s: StorageId| #[trigger] batch.contains_key(s) ==> !pre.storages.contains_key(s)
    &&& post.storages == pre.storages.union_prefer_right(
        Map::new(
            batch.dom(),
            |s: StorageId| SpecStorage {
                location,
                size: batch[s],
                owner: d,
                state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                origin: None,
                derive: None,
            },
        ),
    )
    &&& spec_fits_at(post, d, location)
    &&& post.device_fits(location)
    &&& spec_only_storages(pre, post)
}

/// `AllocatedBatch(B)` in `DeviceStorage.tla`: the allocator created every storage of the
/// non-empty batch `batch` (mapping each storage to its observed size, at least the asked size)
/// for a connected worker at one location; its quota and location room count all observed sizes
/// together, or every storage of the batch is freed atomically (`spec_unallocate_batch`).
pub open spec fn spec_allocated_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    batch: Map<StorageId, nat>,
) -> bool {
    &&& batch.dom().finite()
    &&& !batch.dom().is_empty()
    &&& exists|p: ProcId, d: DeploymentId, loc: LocationId| {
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
    }
    &&& spec_only_storages(pre, post)
}

/// `UnallocateBatch(S)` in `DeviceStorage.tla`: a non-empty batch of pending worker allocations
/// `storages` is freed atomically.
pub open spec fn spec_unallocate_batch(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    storages: Set<StorageId>,
) -> bool {
    &&& storages.finite()
    &&& !storages.is_empty()
    &&& forall|s: StorageId| #[trigger] storages.contains(s) ==> {
        &&& pre.storages.contains_key(s)
        &&& match pre.storages[s].state {
            StorageState::Allocating(StorageHolder::Proc(_)) => true,
            _ => false,
        }
    }
    &&& post.storages == pre.storages.remove_keys(storages)
    &&& spec_only_storages(pre, post)
}

/// S11 Batch atomicity (`BatchAtomicityStep` in `StorageSafety.tla`): no step transitions one
/// pending worker allocation to `Allocated` while dropping another pending allocation of the same
/// worker in the same step.
pub open spec fn spec_batch_atomicity_step(pre: DeviceStorageSpec, post: DeviceStorageSpec) -> bool {
    forall|s1: StorageId, s2: StorageId|
        #[trigger] pre.storages.contains_key(s1)
        && #[trigger] pre.storages.contains_key(s2)
        && match (pre.storages[s1].state, pre.storages[s2].state) {
            (StorageState::Allocating(StorageHolder::Proc(p1)),
             StorageState::Allocating(StorageHolder::Proc(p2))) => p1 == p2,
            _ => false,
        }
        && post.storages.contains_key(s1)
        && match post.storages[s1].state {
            StorageState::Allocated(StorageHolder::Proc(_)) => true,
            _ => false,
        }
        ==> post.storages.contains_key(s2)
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
    &&& post.sessions == pre.sessions
}

/// Retainer predicate dropped by `spec_unretain`: `ret`'s retention of every tensor in `dropped`.
pub open spec fn gone_unretain(
    ret: Retainer,
    dropped: Set<(TensorKey, LocationId)>,
) -> spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool {
    |id: (TensorKey, LocationId), _rec: SpecTensor, r: Retainer| r == ret && dropped.contains(id)
}

/// Ends `proc_id`'s scope+epoch retention of `dropped` alone, keeping every other retained tensor
/// untouched and freeing any tensor left with no retainer and any storage left with no tensor.
pub open spec fn spec_unretain(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    dropped: Set<(TensorKey, LocationId)>,
) -> bool {
    &&& pre.is_connected(proc_id)
    &&& pre.is_held(proc_id)
    &&& {
        let ret = pre.retainer_of(proc_id);
        &&& spec_dropped(pre.tensors, post.tensors, gone_unretain(ret, dropped))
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
        &&& forall|g: LocationId| #[trigger] post.device_fits(g)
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
/// (`spec_relocated`), a copy merging into one of its key already at the location only when its
/// retainers read that copy (`seen_by`); `source` is freed, and `target` is retained at its
/// observed size, or freed when no copy moved into it.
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
                && pre.tensors[spec_moved_id(id, loc)].access == TensorAccess::Shared
                && pre.seen_by(pre.tensors[id], pre.tensors[spec_moved_id(id, loc)]))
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
        &&& post.device_fits(loc)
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_fits(location)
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
                    &&& post.device_fits(st.location)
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    &&& post.device_room == pre.device_room
    &&& post.outside_limits == pre.outside_limits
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
    ||| exists|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
            spec_put(pre, post, p, puts, named)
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
    ||| exists|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>|
            spec_allocate_batch(pre, post, p, loc, batch)
    ||| exists|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch)
    ||| exists|stos: Set<StorageId>| spec_unallocate_batch(pre, post, stos)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks)
    ||| exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_unretain(pre, post, p, ks)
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
    ||| exists|g: LocationId, b: nat| spec_calibrate(pre, post, g, b)
    ||| exists|d: DeploymentId, g: LocationId, b: nat| spec_set_outside_limit(pre, post, d, g, b)
}

} // verus!
