//! Weight moves: a head offloads the read-only weights an epoch alone retains on GPUs to host
//! storage, or restores the weights an offload left in host storage to their GPUs; once a move's
//! copy ended, the copies of its source lie in its target. Each step visits only the storages it
//! moves and the tensors that lie in them.

use vstd::prelude::*;

use crate::collections::DenseMap;

#[cfg(verus_keep_ghost)]
use super::actions::*;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::retention::*;
use super::spec::*;
#[cfg(verus_keep_ghost)]
use super::tensors::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// One copy a move makes: its source, the location and origin of its target, and the source's
/// size (the size its target is asked for).
pub(crate) type Planned = (StorageId, LocationId, Option<LocationId>, u64);

/// Whether `p` is a copy a move of deployment `d` may make in `pre`: its source holds read-only
/// tensors of `d` alone (`spec_movable`) and lies elsewhere than its target.
pub(crate) open spec fn planned_ok(pre: DeviceStorageSpec, d: DeploymentId, p: Planned) -> bool {
    &&& spec_movable(pre, d, p.0)
    &&& pre.storages[p.0].location != p.1
    &&& pre.storages[p.0].size == p.3 as nat
}

/// The bytes the first `n` copies of `plan` add at location `g`.
pub(crate) open spec fn added_at(plan: Seq<Planned>, n: int, g: LocationId) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        added_at(plan, n - 1, g) + (if plan[n - 1].1 == g { plan[n - 1].3 as nat } else { 0nat })
    }
}

pub(crate) proof fn lemma_added_at_mono(plan: Seq<Planned>, m: int, n: int, g: LocationId)
    requires
        0 <= m <= n,
    ensures
        added_at(plan, m, g) <= added_at(plan, n, g),
    decreases n - m,
{
    if m < n {
        lemma_added_at_mono(plan, m, n - 1, g);
    }
}

/// The count `m` holds for `g`, 0 when it holds none.
pub(crate) open spec fn count_at(m: DenseMap<LocationId, u64>, g: LocationId) -> nat {
    if m.dom_spec().contains(g) { m.map_view()[g] as nat } else { 0 }
}

/// Whether the storages of `d` at `g` take `a` more bytes in `pre`: the ledger's counter holds
/// them, when `g` is a GPU every limit `d` states there holds its usage with them, and when `g`
/// is calibrated its room holds what the ledger counts there with them.
pub(crate) open spec fn admitted(pre: DeviceStorageSpec, d: DeploymentId, g: LocationId, a: nat) -> bool {
    &&& pre.storage_bytes(d, g) + a <= u64::MAX
    &&& pre.gpu_locations.contains(g) ==> forall|e: EpochId|
        #[trigger] pre.limits.contains_key((d, g, e)) && pre.limits[(d, g, e)] > 0
            ==> pre.usage(d, g) + a <= pre.limits[(d, g, e)]
    &&& pre.device_room.contains_key(g) ==> pre.device_usage(g) + a <= pre.device_room[g]
}

/// The storages a move's `targets` create: each the size of its source, pending for the move.
pub(crate) open spec fn target_storages(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>,
) -> Map<StorageId, SpecStorage> {
    Map::new(
        targets.dom(),
        |t: StorageId| SpecStorage {
            location: targets[t].1,
            size: pre.storages[targets[t].0].size,
            owner: d,
            state: StorageState::Allocating(StorageHolder::Move),
            origin: targets[t].2,
            derive: None,
        },
    )
}

/// The `n` storage numbers from `first` on, in order.
pub(crate) open spec fn numbered(first: u64, n: int) -> Seq<StorageId> {
    Seq::new(n as nat, |j: int| (first + j) as StorageId)
}

/// The targets of the copies `plan`: the `j`-th copy's target is `made[j]`, numbered
/// `first + j`.
pub(crate) open spec fn plan_targets(
    plan: Seq<Planned>,
    made: Seq<StorageId>,
    first: u64,
) -> Map<StorageId, (StorageId, LocationId, Option<LocationId>)> {
    Map::new(made.to_set(), |t: StorageId| {
        let j = t - first;
        (plan[j].0, plan[j].1, plan[j].2)
    })
}

/// The next target, numbered after every storage and every target before it, is fresh.
pub(crate) proof fn lemma_target_fresh(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    plan: Seq<Planned>,
    made: Seq<StorageId>,
    first: u64,
    cur: Map<StorageId, SpecStorage>,
    t: StorageId,
)
    requires
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < first,
        forall|j: int| 0 <= j < made.len() ==> #[trigger] made[j] as int == first as int + j,
        t as int == first as int + made.len(),
        cur == pre.storages.union_prefer_right(target_storages(pre, d, plan_targets(plan, made, first))),
    ensures
        !cur.contains_key(t),
        !made.contains(t),
{
    assert(!made.contains(t)) by {
        if made.contains(t) {
            let j = choose|j: int| 0 <= j < made.len() && made[j] == t;
            assert(made[j] as int == first as int + j);
        }
    };
    assert(!plan_targets(plan, made, first).contains_key(t));
}

/// Adding the next target `t` of the copies `plan`, record `st`, extends the storages by it.
pub(crate) proof fn lemma_target_added(
    pre: DeviceStorageSpec,
    d: DeploymentId,
    plan: Seq<Planned>,
    made: Seq<StorageId>,
    first: u64,
    cur: Map<StorageId, SpecStorage>,
    t: StorageId,
    st: SpecStorage,
)
    requires
        made.len() < plan.len(),
        forall|j: int| 0 <= j < made.len() ==> #[trigger] made[j] as int == first as int + j,
        t as int == first as int + made.len(),
        !made.contains(t),
        cur == pre.storages.union_prefer_right(target_storages(pre, d, plan_targets(plan, made, first))),
        planned_ok(pre, d, plan[made.len() as int]),
        st == (SpecStorage {
            location: plan[made.len() as int].1,
            size: plan[made.len() as int].3 as nat,
            owner: d,
            state: StorageState::Allocating(StorageHolder::Move),
            origin: plan[made.len() as int].2,
            derive: None,
        }),
    ensures
        cur.insert(t, st) =~= pre.storages.union_prefer_right(target_storages(pre, d, plan_targets(plan, made.push(t), first))),
        forall|j: int| 0 <= j < made.len() + 1 ==> #[trigger] made.push(t)[j] as int == first as int + j,
{
    let made1 = made.push(t);
    let k = made.len() as int;
    assert(made1.to_set() =~= made.to_set().insert(t));
    assert(t - first == k);
    let m0 = plan_targets(plan, made, first);
    let m1 = plan_targets(plan, made1, first);
    assert(m1 =~= m0.insert(t, (plan[k].0, plan[k].1, plan[k].2)));
    assert(target_storages(pre, d, m1) =~= target_storages(pre, d, m0).insert(t, st));
    assert forall|j: int| 0 <= j < made.len() + 1 implies #[trigger] made1[j] as int == first as int + j by {
        if j < made.len() {
            assert(made1[j] == made[j]);
        }
    };
}

/// The input a move names: an offload to `host`, or a restore.
pub(crate) open spec fn move_input(head: HeadId, epoch: EpochId, host: Option<LocationId>, tag: u64) -> Input {
    match host {
        Some(h) => Input::Offload { head, epoch, host: h, tag },
        None => Input::Restore { head, epoch, tag },
    }
}

/// A move's begin creating `targets` is the step its input names.
pub(crate) proof fn lemma_take_move(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    epoch: EpochId,
    host: Option<LocationId>,
    tag: u64,
    targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>,
)
    requires
        spec_move_begin(pre, post, head, targets),
    ensures
        spec_take(pre, post, move_input(head, epoch, host, tag)),
{
    // `spec_take` reads the input's fields through its pattern: name them the same way so the
    // witness matches the existential's trigger.
    let input = move_input(head, epoch, host, tag);
    match input {
        Input::Offload { head: h, .. } => {
            assert(spec_move_begin(pre, post, h, targets));
        }
        Input::Restore { head: h, .. } => {
            assert(spec_move_begin(pre, post, h, targets));
        }
        _ => {}
    }
}

/// A step that creates the targets `made` of the copies `plan` for a move, frees none and starts
/// no fence, answered by one copy per target, makes the effects it states.
pub(crate) proof fn lemma_effects_moves(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    out: Seq<Output>,
    plan: Seq<Planned>,
    made: Seq<StorageId>,
    tag: u64,
)
    requires
        post.procs == pre.procs,
        post.sessions == pre.sessions,
        made.len() == plan.len(),
        out.len() == plan.len(),
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> post.storages.contains_key(s),
        forall|s: StorageId| #[trigger] post.storages.contains_key(s) && !pre.storages.contains_key(s) ==> made.contains(s),
        forall|j: int| 0 <= j < made.len() ==> {
            let t = #[trigger] made[j];
            &&& !pre.storages.contains_key(t)
            &&& post.storages.contains_key(t)
            &&& post.storages[t].location == plan[j].1
            &&& post.storages[t].size == plan[j].3 as nat
            &&& post.storages[t].state == StorageState::Allocating(StorageHolder::Move)
            &&& pre.storages.contains_key(plan[j].0)
            &&& pre.storages[plan[j].0].size == plan[j].3 as nat
        },
        forall|j: int| 0 <= j < out.len() ==> #[trigger] out[j] == Output::Move(Move {
            source: plan[j].0,
            target: made[j],
            location: plan[j].1,
            bytes: plan[j].3,
            tag,
        }),
    ensures
        spec_effects(pre, post, out),
{
    assert forall|p: ProcId| !newly_killing(pre, post, p) by {};
    assert forall|s: StorageId| !freed(pre, post, s) && !created_for(pre, post, s, false) by {
        if post.storages.contains_key(s) && !pre.storages.contains_key(s) {
            let j = choose|j: int| 0 <= j < made.len() && made[j] == s;
            assert(post.storages[made[j]].state == StorageState::Allocating(StorageHolder::Move));
        }
    };
    assert forall|i: int| 0 <= i < out.len() implies match #[trigger] out[i] {
        Output::Move(m) => {
            &&& created_for(pre, post, m.target, true)
            &&& post.storages[m.target].location == m.location
            &&& post.storages[m.target].size == m.bytes as nat
            &&& pre.storages.contains_key(m.source)
            &&& pre.storages[m.source].size == m.bytes as nat
        }
        _ => false,
    } by {
        let t = made[i];
        assert(post.storages[t].state == StorageState::Allocating(StorageHolder::Move));
    };
    assert forall|s: StorageId| created_for(pre, post, s, true) implies exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Move(m) => m.target == s,
        _ => false,
    } by {
        let j = choose|j: int| 0 <= j < made.len() && made[j] == s;
        assert(out[j] == Output::Move(Move { source: plan[j].0, target: made[j], location: plan[j].1, bytes: plan[j].3, tag }));
    };
}

// ===========================================================================
// Relocation of a source's copies
// ===========================================================================

/// The tensors once the copies `done` of `source` lie at `loc` (`spec_relocated` for the copies
/// relocated so far): each is keyed anew by `loc` and lies in `target`, or merges its retainers
/// into the copy of its key already at `loc`.
pub(crate) open spec fn relocating(
    pre: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    done: Set<TensorId>,
) -> Map<TensorId, SpecTensor> {
    let from = |id: TensorId| (id.0, pre.storages[source].location);
    Map::new(
        pre.tensors.dom().filter(|id: TensorId| !done.contains(id)).union(
            done.map(|id: TensorId| spec_moved_id(id, loc))),
        |id: TensorId| if id.1 == loc && done.contains(from(id)) {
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

/// Whether `done` are copies of `source`, which lies elsewhere than `loc`.
pub(crate) open spec fn relocation_scope(pre: DeviceStorageSpec, source: StorageId, loc: LocationId, done: Set<TensorId>) -> bool {
    &&& pre.spec_inv()
    &&& pre.storages.contains_key(source)
    &&& pre.storages[source].location != loc
    &&& forall|x: TensorId| #[trigger] done.contains(x) ==> pre.tensors.contains_key(x) && pre.tensors[x].storage == source
}

/// A copy of `source` lies at the source's location.
pub(crate) proof fn lemma_copy_at_source(pre: DeviceStorageSpec, source: StorageId, x: TensorId)
    requires
        pre.spec_inv(),
        pre.tensors.contains_key(x),
        pre.tensors[x].storage == source,
    ensures
        pre.storages.contains_key(source),
        x.1 == pre.storages[source].location,
        x == (x.0, pre.storages[source].location),
{
}

/// Before any copy is relocated, the tensors are those of `pre`.
pub(crate) proof fn lemma_relocating_empty(pre: DeviceStorageSpec, source: StorageId, target: StorageId, loc: LocationId)
    ensures
        relocating(pre, source, target, loc, Set::empty()) =~= pre.tensors,
{
    let none = Set::<TensorId>::empty();
    let mv = |id: TensorId| spec_moved_id(id, loc);
    assert(none.map(mv) =~= Set::<TensorId>::empty()) by {
        assert forall|b: TensorId| !#[trigger] none.map(mv).contains(b) by {
            none.lemma_map_contains(mv, b);
        };
    };
    assert(pre.tensors.dom().filter(|id: TensorId| !none.contains(id)) =~= pre.tensors.dom());
}

/// Relocating one more copy `x` of `source`: it goes from the source's location, and its key at
/// `loc` lies in `target`, or the copy already there takes over its retainers.
pub(crate) proof fn lemma_relocating_step(
    pre: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    done: Set<TensorId>,
    x: TensorId,
)
    requires
        relocation_scope(pre, source, loc, done),
        !done.contains(x),
        pre.tensors.contains_key(x),
        pre.tensors[x].storage == source,
    ensures
        ({
            let cur = relocating(pre, source, target, loc, done);
            let nxt = relocating(pre, source, target, loc, done.insert(x));
            let z = spec_moved_id(x, loc);
            &&& cur.contains_key(x)
            &&& cur[x] == pre.tensors[x]
            &&& cur.contains_key(z) <==> pre.tensors.contains_key(z)
            &&& pre.tensors.contains_key(z) ==> cur[z] == pre.tensors[z]
            &&& pre.tensors.contains_key(z) ==> nxt =~= cur.remove(x).insert(z, SpecTensor {
                retainers: pre.tensors[z].retainers.union(pre.tensors[x].retainers),
                ..pre.tensors[z]
            })
            &&& !pre.tensors.contains_key(z) ==> nxt =~= cur.remove(x).insert(z, SpecTensor { storage: target, ..pre.tensors[x] })
        }),
{
    let from_loc = pre.storages[source].location;
    let from = |id: TensorId| (id.0, from_loc);
    let mv = |id: TensorId| spec_moved_id(id, loc);
    let cur = relocating(pre, source, target, loc, done);
    let done2 = done.insert(x);
    let nxt = relocating(pre, source, target, loc, done2);
    let z = spec_moved_id(x, loc);
    lemma_copy_at_source(pre, source, x);
    assert(x.1 == from_loc);
    assert(from(z) == x);
    // Every relocated copy lies at the source's location, so a key at `loc` is no relocated copy,
    // and the only copy relocated to `z` is `x`.
    assert forall|w: TensorId| #[trigger] done2.contains(w) implies w.1 == from_loc by {
        if w != x {
            lemma_copy_at_source(pre, source, w);
        }
    };
    assert(!done2.contains(z));
    assert forall|id: TensorId| done.map(mv).contains(id) <==> (id.1 == loc && done.contains(from(id))) by {
        done.lemma_map_contains(mv, id);
        if done.map(mv).contains(id) {
            let w = choose|w: TensorId| done.contains(w) && id == mv(w);
            assert(w.1 == from_loc);
            assert(from(id) == w);
        }
        if id.1 == loc && done.contains(from(id)) {
            assert(id == mv(from(id)));
        }
    };
    assert forall|id: TensorId| done2.map(mv).contains(id) <==> (id.1 == loc && done2.contains(from(id))) by {
        done2.lemma_map_contains(mv, id);
        if done2.map(mv).contains(id) {
            let w = choose|w: TensorId| done2.contains(w) && id == mv(w);
            assert(w.1 == from_loc);
            assert(from(id) == w);
        }
        if id.1 == loc && done2.contains(from(id)) {
            assert(id == mv(from(id)));
        }
    };
    assert(cur.contains_key(x));
    assert(cur[x] == pre.tensors[x]);
    assert(!done.contains(from(z)));
    assert(cur.contains_key(z) <==> pre.tensors.contains_key(z));
    if pre.tensors.contains_key(z) {
        let v = SpecTensor { retainers: pre.tensors[z].retainers.union(pre.tensors[x].retainers), ..pre.tensors[z] };
        assert(nxt.contains_key(z));
        assert(nxt[z] == v);
        assert forall|id: TensorId| #[trigger] nxt.contains_key(id) <==> cur.remove(x).insert(z, v).contains_key(id) by {
            if id != z && id.1 == loc {
                assert(from(id) != x) by {
                    if from(id) == x {
                        assert(id == z);
                    }
                };
            }
        };
        assert forall|id: TensorId| #[trigger] nxt.contains_key(id) implies nxt[id] == cur.remove(x).insert(z, v)[id] by {
            if id != z && id.1 == loc {
                assert(from(id) != x) by {
                    if from(id) == x {
                        assert(id == z);
                    }
                };
            }
        };
    } else {
        let v = SpecTensor { storage: target, ..pre.tensors[x] };
        assert(nxt.contains_key(z));
        assert(nxt[z] == v);
        assert forall|id: TensorId| #[trigger] nxt.contains_key(id) <==> cur.remove(x).insert(z, v).contains_key(id) by {
            if id != z && id.1 == loc {
                assert(from(id) != x) by {
                    if from(id) == x {
                        assert(id == z);
                    }
                };
            }
        };
        assert forall|id: TensorId| #[trigger] nxt.contains_key(id) implies nxt[id] == cur.remove(x).insert(z, v)[id] by {
            if id != z && id.1 == loc {
                assert(from(id) != x) by {
                    if from(id) == x {
                        assert(id == z);
                    }
                };
            }
        };
    }
}

/// Once every copy of `source` is relocated, the tensors are `spec_relocated`.
pub(crate) proof fn lemma_relocating_all(
    pre: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    done: Set<TensorId>,
)
    requires
        forall|x: TensorId| #[trigger] done.contains(x) <==> (pre.tensors.contains_key(x) && pre.tensors[x].storage == source),
    ensures
        relocating(pre, source, target, loc, done) =~= spec_relocated(pre, source, target, loc),
{
    let moved = |id: TensorId| pre.tensors.contains_key(id) && pre.tensors[id].storage == source;
    let mv = |id: TensorId| spec_moved_id(id, loc);
    assert(pre.tensors.dom().filter(|id: TensorId| moved(id)) =~= done);
    assert(pre.tensors.dom().filter(|id: TensorId| !done.contains(id))
        =~= pre.tensors.dom().filter(|id: TensorId| !moved(id)));
}

// ===========================================================================
// Steps
// ===========================================================================

/// Whether the copies `ids` of `source`, at a location other than `loc`, can lie in `target`
/// once its copy ended with `observed` bytes: a move's check of its end (`spec_relocate`'s
/// guard). `moves` tells whether any copy lies in `target` afterwards (a key with no copy at
/// `loc` yet), and then the quota of `d` at `loc` holds `target` at its observed size.
pub(crate) open spec fn relocation_ok(
    pre: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    d: DeploymentId,
    tsize: nat,
    observed: nat,
    ids: Seq<TensorId>,
    moves: bool,
) -> bool {
    &&& source != target
    &&& spec_movable(pre, d, source)
    &&& pre.storages[source].location != loc
    &&& pre.storages[source].size <= observed
    &&& seq_unique(ids)
    &&& forall|x: TensorId| #[trigger] ids.contains(x) <==> (pre.tensors.contains_key(x) && pre.tensors[x].storage == source)
    &&& forall|x: TensorId| #[trigger] ids.contains(x) && pre.tensors.contains_key(spec_moved_id(x, loc)) ==> (
        pre.tensors[spec_moved_id(x, loc)].publisher.0 == d
        && pre.tensors[spec_moved_id(x, loc)].access == TensorAccess::Shared
        && pre.seen_by(pre.tensors[x], pre.tensors[spec_moved_id(x, loc)]))
    &&& moves <==> exists|x: TensorId| #[trigger] ids.contains(x) && !pre.tensors.contains_key(spec_moved_id(x, loc))
    &&& moves ==> pre.storage_bytes(d, loc) - tsize + observed <= u64::MAX
    &&& moves && pre.gpu_locations.contains(loc) ==> forall|e: EpochId|
        #[trigger] pre.limits.contains_key((d, loc, e)) && pre.limits[(d, loc, e)] > 0
            ==> pre.usage(d, loc) - tsize + observed <= pre.limits[(d, loc, e)]
    &&& moves && pre.device_room.contains_key(loc) ==>
        pre.device_usage(loc) - tsize + observed <= pre.device_room[loc]
}

/// Proves a `MoveBegin` step's invariant and `spec_take` from pure spec states.
proof fn lemma_do_move_step(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    head: HeadId,
    d: DeploymentId,
    epoch: EpochId,
    host: Option<LocationId>,
    tag: u64,
    plan: Seq<Planned>,
    next0: u64,
)
    requires
        pre.spec_inv(),
        pre.is_head(head),
        pre.heads[head].0 == d,
        forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < next0,
        next0 + plan.len() <= u64::MAX,
        forall|j: int| 0 <= j < plan.len() ==> planned_ok(pre, d, #[trigger] plan[j]),
        forall|g: LocationId| admitted(pre, d, g, added_at(plan, plan.len() as int, g)),
        post == (DeviceStorageSpec { storages: post.storages, ..pre }),
        post.storages == pre.storages.union_prefer_right(target_storages(
            pre, d, plan_targets(plan, numbered(next0, plan.len() as int), next0))),
        forall|g: LocationId| #[trigger] post.storage_bytes(d, g)
            == pre.storage_bytes(d, g) + added_at(plan, plan.len() as int, g),
        forall|dd: DeploymentId, g: LocationId| dd != d ==>
            #[trigger] post.storage_bytes(dd, g) == pre.storage_bytes(dd, g),
    ensures
        post.spec_inv(),
        spec_take(pre, post, move_input(head, epoch, host, tag)),
{
    let n = plan.len() as int;
    let made = numbered(next0, n);
    let targets = plan_targets(plan, made, next0);
    assert forall|t: StorageId| #[trigger] targets.contains_key(t) implies {
        &&& !pre.storages.contains_key(t)
        &&& spec_movable(pre, d, targets[t].0)
        &&& pre.storages[targets[t].0].location != targets[t].1
    } by {
        assert(made.to_set().contains(t));
        let j = choose|j: int| 0 <= j < made.len() && made[j] == t;
        assert(t - next0 == j);
        assert(planned_ok(pre, d, plan[j]));
    };
    assert(post.storages =~= pre.storages.union_prefer_right(Map::new(
        targets.dom(),
        |t: StorageId| SpecStorage {
            location: targets[t].1,
            size: pre.storages[targets[t].0].size,
            owner: d,
            state: StorageState::Allocating(StorageHolder::Move),
            origin: targets[t].2,
            derive: None,
        },
    )));
    assert(targets.dom() =~= made.to_set());
    assert forall|g: LocationId| spec_fits_at(post, d, g) by {
        lemma_usage_storages(pre, post, d, g);
        assert(admitted(pre, d, g, added_at(plan, n, g)));
        assert(post.storage_bytes(d, g) == pre.storage_bytes(d, g) + added_at(plan, n, g));
    };
    assert forall|g: LocationId| #[trigger] post.device_fits(g) by {
        assert(admitted(pre, d, g, added_at(plan, n, g)));
        assert(post.storage_bytes(d, g) == pre.storage_bytes(d, g) + added_at(plan, n, g));
        lemma_device_usage_one_dep(pre, post, d, g, 0, added_at(plan, n, g));
    };
    assert(spec_move_begin(pre, post, head, targets));
    lemma_take_move(pre, post, head, epoch, host, tag, targets);
    lemma_step_move_begin_preserves(pre, post, head, targets);
}

impl DeviceStorage {
    /// Whether every retainer of `t` is an epoch `epoch` of `d`.
    pub(crate) fn retained_alone(t: &TensorRecord, d: DeploymentId, epoch: EpochId) -> bool {
        let mut i: usize = 0;
        while i < t.retainers.len()
            invariant
                0 <= i <= t.retainers@.len(),
            decreases t.retainers@.len() - i,
        {
            let r = t.retainers[i];
            if r.0 != d || r.2 != epoch {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The copy a move of `epoch` of `d` makes of storage `s`, if it moves it: to `host` when
    /// `s` lies on a GPU and holds read-only tensors the epoch alone retains (an offload), or to
    /// the GPU an offload took `s` from (a restore, `host` none).
    pub(crate) fn move_source(&self, s: StorageId, d: DeploymentId, epoch: EpochId, host: Option<LocationId>) -> (res: Option<Planned>)
        requires
            self.wf_struct(),
        ensures
            match res {
                Some(p) => p.0 == s && planned_ok(self.spec_view(), d, p),
                None => true,
            },
    {
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let rec = match self.storages.get(&s) {
            Some(r) => r,
            None => return None,
        };
        if !matches!(rec.state, StorageState::Retained) || rec.owner != d {
            return None;
        }
        let (loc, origin) = match host {
            Some(h) => {
                if rec.location == h || !vec_set_contains(&self.devices.gpu_locations, rec.location) {
                    return None;
                }
                (h, Some(rec.location))
            }
            None => match rec.origin {
                Some(g) => {
                    if g == rec.location {
                        return None;
                    }
                    (g, None)
                }
                None => return None,
            },
        };
        // Every tensor in `s` is read-only, and for an offload retained by the epoch alone.
        proof {
            assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
            assert(members_view(self.indexes.members).dom() =~= self.indexes.members.dom_spec());
            assert(storages_view(self.storages).dom() =~= self.storages.dom_spec());
        }
        let members = match self.indexes.members.get(&s) {
            Some(m) => m,
            None => {
                proof { assert(false); }
                return None;
            }
        };
        let mut i: usize = 0;
        proof {
            members.lemma_wf_facts();
        }
        while i < members.len()
            invariant
                self.wf_struct(),
                members.wf(),
                self.storages.dom_spec().contains(s),
                self.indexes.members.dom_spec().contains(s),
                *rec == self.storages.map_view()[s],
                *members == self.indexes.members.map_view()[s],
                0 <= i <= members.keys_spec().len(),
                forall|j: int| 0 <= j < i ==> {
                    let x = #[trigger] members.keys_spec()[j];
                    &&& tensors_view(self.tensors).contains_key(x)
                    &&& tensors_view(self.tensors)[x].access == TensorAccess::Shared
                },
            decreases members.keys_spec().len() - i,
        {
            let x = *members.key_at(i);
            proof {
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            match self.tensors.get(&x) {
                Some(t) => {
                    if !matches!(t.access, TensorAccess::Shared) {
                        return None;
                    }
                    if host.is_some() && !Self::retained_alone(t, d, epoch) {
                        return None;
                    }
                }
                None => return None,
            }
            i += 1;
        }
        proof {
            let sv = self.spec_view();
            let mem = members_view(self.indexes.members);
            assert(mem[s] == members.dom_spec());
            assert forall|id: TensorId| #[trigger] sv.tensors.contains_key(id) && sv.tensors[id].storage == s
                implies sv.tensors[id].access == TensorAccess::Shared by {
                assert(mem[sv.tensors[id].storage].contains(id));
                assert(members.keys_spec().contains(id));
                let j = choose|j: int| 0 <= j < members.keys_spec().len() && members.keys_spec()[j] == id;
            };
        }
        Some((s, loc, origin, rec.size))
    }

    /// The copies a move of `epoch` of `d` makes: one per storage of a read-only tensor the
    /// epoch retains that the move moves (`move_source`), found via O(1) lookup in the
    /// `(deployment, epoch)` bucket of `self.indexes.retained`.
    pub(crate) fn plan_move(&self, d: DeploymentId, epoch: EpochId, host: Option<LocationId>) -> (plan: Vec<Planned>)
        requires
            self.wf_struct(),
        ensures
            forall|j: int| 0 <= j < plan@.len() ==> planned_ok(self.spec_view(), d, #[trigger] plan@[j]),
    {
        let mut plan: Vec<Planned> = Vec::new();
        let mut seen: DenseMap<StorageId, ()> = DenseMap::new();
        proof {
            assert(self.indexes.retained.map_view().dom() =~= self.indexes.retained.dom_spec());
        }
        let ep_map = match self.indexes.retained.get(&(d, epoch)) {
            Some(m) => m,
            None => return plan,
        };
        proof {
            ep_map.lemma_wf_facts();
        }
        let mut i: usize = 0;
        while i < ep_map.len()
            invariant
                self.wf_struct(),
                self.indexes.retained.dom_spec().contains((d, epoch)),
                *ep_map == self.indexes.retained.map_view()[(d, epoch)],
                index_wf(*ep_map),
                0 <= i <= ep_map.keys_spec().len(),
                seen.wf(),
                forall|j: int| 0 <= j < plan@.len() ==> planned_ok(self.spec_view(), d, #[trigger] plan@[j]),
            decreases ep_map.keys_spec().len() - i,
        {
            let sa = *ep_map.key_at(i);
            if sa.1 == 0 {
                proof {
                    ep_map.lemma_map_view_at(i as int);
                }
                let inner = ep_map.val_at(i);
                let mut j: usize = 0;
                while j < inner.len()
                    invariant
                        self.wf_struct(),
                        inner.wf(),
                        seen.wf(),
                        0 <= j <= inner.keys_spec().len(),
                        forall|k: int| 0 <= k < plan@.len() ==> planned_ok(self.spec_view(), d, #[trigger] plan@[k]),
                    decreases inner.keys_spec().len() - j,
                {
                    let x = *inner.key_at(j);
                    let s = match self.tensors.get(&x) {
                        Some(t) => Some(t.storage),
                        None => None,
                    };
                    match s {
                        Some(s) => {
                            if !seen.contains_key(&s) {
                                seen.insert(s, ());
                                match self.move_source(s, d, epoch, host) {
                                    Some(m) => plan.push(m),
                                    None => {}
                                }
                            }
                        }
                        None => {}
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        plan
    }

    /// Whether the quotas of `d` take every target of `plan` at once: `None` when they do, else
    /// the refusal.
    pub(crate) fn admit_plan(&self, d: DeploymentId, plan: &Vec<Planned>) -> (res: Option<Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
        ensures
            res.is_none() ==> forall|g: LocationId| admitted(self.spec_view(), d, g, added_at(plan@, plan@.len() as int, g)),
    {
        let ghost pre = self.spec_view();
        // The bytes the targets add at each location.
        let mut adds: DenseMap<LocationId, u64> = DenseMap::new();
        let mut i: usize = 0;
        while i < plan.len()
            invariant
                0 <= i <= plan@.len(),
                adds.wf(),
                forall|g: LocationId| count_at(adds, g) == added_at(plan@, i as int, g),
            decreases plan@.len() - i,
        {
            let (_, loc, _, size) = plan[i];
            proof {
                assert(adds.map_view().dom() =~= adds.dom_spec());
            }
            let cur = match adds.get(&loc) {
                Some(c) => *c,
                None => 0,
            };
            if cur > u64::MAX - size {
                return Some(Refusal::Overflow);
            }
            let ghost adds0 = adds;
            adds.insert(loc, cur + size);
            proof {
                assert(adds.map_view().dom() =~= adds.dom_spec());
                assert(adds0.map_view().dom() =~= adds0.dom_spec());
                assert forall|g: LocationId| count_at(adds, g) == added_at(plan@, i + 1, g) by {
                    if g != loc {
                        assert(count_at(adds, g) == count_at(adds0, g));
                    }
                };
            }
            i += 1;
        }
        let mut j: usize = 0;
        proof {
            adds.lemma_wf_facts();
        }
        while j < adds.len()
            invariant
                self.wf_struct(),
                self.spec_view().spec_inv(),
                pre == self.spec_view(),
                adds.wf(),
                0 <= j <= adds.keys_spec().len(),
                adds.vals_spec().len() == adds.keys_spec().len(),
                forall|g: LocationId| count_at(adds, g) == added_at(plan@, plan@.len() as int, g),
                forall|k: int| 0 <= k < j ==> admitted(pre, d, #[trigger] adds.keys_spec()[k], adds.vals_spec()[k] as nat),
            decreases adds.keys_spec().len() - j,
        {
            let g = *adds.key_at(j);
            let a = *adds.val_at(j);
            if !self.admits(d, g, 0, a) {
                return Some(Refusal::QuotaExceeded);
            }
            if !self.device_admits(g, 0, a) {
                return Some(Refusal::DeviceExceeded);
            }
            j += 1;
        }
        proof {
            assert forall|g: LocationId| admitted(pre, d, g, added_at(plan@, plan@.len() as int, g)) by {
                lemma_storage_bytes_bounded(*self, d, g);
                assert(count_at(adds, g) == added_at(plan@, plan@.len() as int, g));
                assert(adds.map_view().dom() =~= adds.dom_spec());
                if adds.dom_spec().contains(g) {
                    assert(adds.keys_spec().contains(g));
                    let k = choose|k: int| 0 <= k < adds.keys_spec().len() && adds.keys_spec()[k] == g;
                    adds.lemma_map_view_at(k);
                    assert(admitted(pre, d, adds.keys_spec()[k], adds.vals_spec()[k] as nat));
                } else {
                    if pre.gpu_locations.contains(g) {
                        assert(pre.fits(d, g));
                    }
                    assert(pre.device_fits(g));
                }
            };
        }
        None
    }

    /// `Offload` (`host` some) or `Restore` (`host` none): a head moves the storages of `epoch`
    /// its move moves (`plan_move`) to their targets, created at once on the quota of its
    /// deployment, which refuses the whole move when it does not hold every target.
    pub(crate) fn do_move(&mut self, head: HeadId, epoch: EpochId, host: Option<LocationId>, tag: u64)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), move_input(head, epoch, host, tag)),
    {
        let ghost pre = old(self).spec_view();
        let h_idx = match self.find_head(head) {
            Some(i) if self.heads[i].1.1 => i,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let headed = match self.find_dep(d) {
            Some(idx) => self.deployments[idx].1.head == Some(head),
            None => false,
        };
        if !headed {
            self.refuse(Refusal::NotHead);
            return;
        }
        proof {
            assert(pre.is_head(head));
        }
        let plan = self.plan_move(d, epoch, host);
        if plan.len() == 0 {
            self.respond(Done::Moved { tag });
            proof {
                lemma_effects_quiet(pre, self.spec_view(), appended(old(self).queued(), self.queued()));
            }
            return;
        }
        match self.admit_plan(d, &plan) {
            Some(reason) => {
                self.refuse(reason);
                return;
            }
            None => {}
        }
        if self.next_storage > u64::MAX - plan.len() as u64 {
            self.refuse(Refusal::Overflow);
            return;
        }
        let ghost next0 = self.next_storage;
        proof {
            assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies s < next0 by {
                assert(storages_view(self.storages).contains_key(s));
            };
        }
        self.create_targets(d, &plan, tag, Ghost(pre));
        proof {
            let post = self.spec_view();
            self.storages.lemma_wf_facts();
            lemma_do_move_step(pre, post, head, d, epoch, host, tag, plan@, next0);
        }
    }

    /// Creates the targets of the copies `plan` of a move of `d`: the `j`-th a fresh storage
    /// numbered `next_storage + j`, pending for the move, the size of its source, with its copy's
    /// output.
    pub(crate) fn create_targets(
        &mut self,
        d: DeploymentId,
        plan: &Vec<Planned>,
        tag: u64,
        Ghost(pre): Ghost<DeviceStorageSpec>,
    )
        requires
            old(self).wf_struct(),
            pre == old(self).spec_view(),
            old(self).next_storage + plan@.len() <= u64::MAX,
            forall|j: int| 0 <= j < plan@.len() ==> planned_ok(pre, d, #[trigger] plan@[j]),
            forall|g: LocationId| pre.storage_bytes(d, g) + added_at(plan@, plan@.len() as int, g) <= u64::MAX,
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec { storages: final(self).spec_view().storages, ..pre }),
            final(self).spec_view().storages == pre.storages.union_prefer_right(target_storages(
                pre, d, plan_targets(plan@, numbered(old(self).next_storage, plan@.len() as int), old(self).next_storage))),
            forall|g: LocationId| #[trigger] final(self).spec_view().storage_bytes(d, g)
                == pre.storage_bytes(d, g) + added_at(plan@, plan@.len() as int, g),
            forall|dd: DeploymentId, g: LocationId| dd != d ==>
                #[trigger] final(self).spec_view().storage_bytes(dd, g) == pre.storage_bytes(dd, g),
            grew(old(self).queued(), final(self).queued()),
            spec_effects(pre, final(self).spec_view(), appended(old(self).queued(), final(self).queued())),
    {
        let ghost next0 = self.next_storage;
        let ghost q0 = self.queued();
        let ghost mut made: Seq<StorageId> = Seq::empty();
        proof {
            lemma_grew_refl(q0);
            assert forall|s: StorageId| #[trigger] pre.storages.contains_key(s) implies s < next0 by {
                assert(storages_view(self.storages).contains_key(s));
            };
            assert(made.to_set() =~= Set::<StorageId>::empty());
            assert(target_storages(pre, d, plan_targets(plan@, made, next0)) =~= Map::empty());
            assert(pre.storages.union_prefer_right(target_storages(pre, d, plan_targets(plan@, made, next0))) =~= pre.storages);
        }
        let mut k: usize = 0;
        while k < plan.len()
            invariant
                self.wf_struct(),
                pre == old(self).spec_view(),
                q0 == old(self).queued(),
                next0 == old(self).next_storage,
                0 <= k <= plan@.len(),
                next0 + plan@.len() <= u64::MAX,
                self.next_storage == next0 + k,
                forall|s: StorageId| #[trigger] pre.storages.contains_key(s) ==> s < next0,
                forall|j: int| 0 <= j < plan@.len() ==> planned_ok(pre, d, #[trigger] plan@[j]),
                forall|g: LocationId| pre.storage_bytes(d, g) + added_at(plan@, plan@.len() as int, g) <= u64::MAX,
                self.spec_view() == (DeviceStorageSpec { storages: self.spec_view().storages, ..pre }),
                made.len() == k,
                forall|j: int| 0 <= j < k ==> #[trigger] made[j] as int == next0 as int + j,
                self.spec_view().storages == pre.storages.union_prefer_right(target_storages(pre, d, plan_targets(plan@, made, next0))),
                forall|g: LocationId| #[trigger] self.spec_view().storage_bytes(d, g)
                    == pre.storage_bytes(d, g) + added_at(plan@, k as int, g),
                forall|dd: DeploymentId, g: LocationId| dd != d ==>
                    #[trigger] self.spec_view().storage_bytes(dd, g) == pre.storage_bytes(dd, g),
                grew(q0, self.queued()),
                appended(q0, self.queued()).len() == k,
                forall|j: int| 0 <= j < k ==> #[trigger] appended(q0, self.queued())[j] == Output::Move(Move {
                    source: plan@[j].0,
                    target: made[j],
                    location: plan@[j].1,
                    bytes: plan@[j].3,
                    tag,
                }),
            decreases plan@.len() - k,
        {
            let (source, loc, origin, size) = plan[k];
            let ghost cur = self.spec_view().storages;
            let ghost q1 = self.queued();
            let t = match self.fresh_storage() {
                Some(t) => t,
                None => {
                    proof {
                        assert(false);
                    }
                    return;
                }
            };
            proof {
                lemma_added_at_mono(plan@, k + 1, plan@.len() as int, loc);
                lemma_target_fresh(pre, d, plan@, made, next0, cur, t);
                assert(self.spec_view().storage_bytes(d, loc) == pre.storage_bytes(d, loc) + added_at(plan@, k as int, loc));
            }
            self.add_storage(t, (loc, size, d), StorageState::Allocating(StorageHolder::Move), origin, None);
            let ghost out = Output::Move(Move { source, target: t, location: loc, bytes: size, tag });
            self.outputs.push_back(Output::Move(Move { source, target: t, location: loc, bytes: size, tag }));
            proof {
                let st = SpecStorage {
                    location: loc,
                    size: size as nat,
                    owner: d,
                    state: StorageState::Allocating(StorageHolder::Move),
                    origin,
                    derive: None,
                };
                let made0 = made;
                made = made.push(t);
                lemma_target_added(pre, d, plan@, made0, next0, cur, t, st);
                let now = self.spec_view();
                assert(now.storages =~= cur.insert(t, st));
                assert forall|g: LocationId| #[trigger] now.storage_bytes(d, g) == pre.storage_bytes(d, g) + added_at(plan@, k + 1, g) by {
                    lemma_owned_bytes_insert(cur, t, st, d, g);
                    let pv = DeviceStorageSpec { storages: cur, ..pre };
                    assert(pv.storage_bytes(d, g) == pre.storage_bytes(d, g) + added_at(plan@, k as int, g));
                    assert(pv.storages_of(d, g) =~= owned(cur, d, g));
                    assert(now.storages_of(d, g) =~= owned(now.storages, d, g));
                };
                assert forall|dd: DeploymentId, g: LocationId| dd != d implies
                    #[trigger] now.storage_bytes(dd, g) == pre.storage_bytes(dd, g) by {
                    lemma_owned_bytes_insert(cur, t, st, dd, g);
                    let pv = DeviceStorageSpec { storages: cur, ..pre };
                    assert(pv.storage_bytes(dd, g) == pre.storage_bytes(dd, g));
                    assert(pv.storages_of(dd, g) =~= owned(cur, dd, g));
                    assert(now.storages_of(dd, g) =~= owned(now.storages, dd, g));
                };
                lemma_grew_push(q0, q1, out);
                assert forall|j: int| 0 <= j < k + 1 implies #[trigger] appended(q0, self.queued())[j] == Output::Move(Move {
                    source: plan@[j].0,
                    target: made[j],
                    location: plan@[j].1,
                    bytes: plan@[j].3,
                    tag,
                }) by {
                    if j < k {
                        assert(appended(q0, self.queued())[j] == appended(q0, q1)[j]);
                        assert(made[j] == made0[j]);
                    }
                };
            }
            k += 1;
        }
        proof {
            let post = self.spec_view();
            let out = appended(q0, self.queued());
            let targets = plan_targets(plan@, made, next0);
            assert forall|j: int| 0 <= j < made.len() implies {
                let t = #[trigger] made[j];
                &&& !pre.storages.contains_key(t)
                &&& post.storages.contains_key(t)
                &&& post.storages[t].location == plan@[j].1
                &&& post.storages[t].size == plan@[j].3 as nat
                &&& post.storages[t].state == StorageState::Allocating(StorageHolder::Move)
                &&& pre.storages.contains_key(plan@[j].0)
                &&& pre.storages[plan@[j].0].size == plan@[j].3 as nat
            } by {
                let t = made[j];
                assert(made.to_set().contains(t));
                assert(targets.contains_key(t));
                assert(t - next0 == j);
                assert(planned_ok(pre, d, plan@[j]));
            };
            assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) && !pre.storages.contains_key(s) implies made.contains(s) by {
                assert(targets.contains_key(s));
            };
            lemma_effects_moves(pre, post, out, plan@, made, tag);
            assert(made =~= numbered(next0, plan@.len() as int));
        }
    }

    /// The tensors that lie in storage `s`, each once.
    pub(crate) fn member_ids(&self, s: StorageId) -> (res: Vec<TensorId>)
        requires
            self.wf_struct(),
            self.spec_view().storages.contains_key(s),
        ensures
            seq_unique(res@),
            forall|x: TensorId| #[trigger] res@.contains(x) <==> (
                self.spec_view().tensors.contains_key(x) && self.spec_view().tensors[x].storage == s),
    {
        proof {
            assert(self.indexes.members.map_view().dom() =~= self.indexes.members.dom_spec());
            assert(members_view(self.indexes.members).dom() =~= self.indexes.members.dom_spec());
            assert(storages_view(self.storages).dom() =~= self.storages.dom_spec());
        }
        let members = match self.indexes.members.get(&s) {
            Some(m) => m,
            None => {
                proof {
                    assert(false);
                }
                return Vec::new();
            }
        };
        let mut out: Vec<TensorId> = Vec::new();
        let mut i: usize = 0;
        proof {
            members.lemma_wf_facts();
        }
        while i < members.len()
            invariant
                members.wf(),
                0 <= i <= members.keys_spec().len(),
                out@ =~= members.keys_spec().subrange(0, i as int),
            decreases members.keys_spec().len() - i,
        {
            out.push(*members.key_at(i));
            i += 1;
        }
        proof {
            members.lemma_wf_facts();
            assert(out@ =~= members.keys_spec());
            let sv = self.spec_view();
            let mem = members_view(self.indexes.members);
            assert(mem[s] == members.dom_spec());
            assert forall|x: TensorId| #[trigger] out@.contains(x) <==> (sv.tensors.contains_key(x) && sv.tensors[x].storage == s) by {
                if out@.contains(x) {
                    assert(mem[s].contains(x));
                }
                if sv.tensors.contains_key(x) && sv.tensors[x].storage == s {
                    assert(mem[sv.tensors[x].storage].contains(x));
                }
            };
        }
        out
    }

    /// Checks the end of a move's copy of `source` into `target` (of `d` at `loc`, asked for
    /// `tsize` bytes), `observed` bytes long: the copies of `source` and whether any of them lies
    /// in `target` once relocated, or the refusal.
    pub(crate) fn relocation(
        &self,
        source: StorageId,
        target: StorageId,
        loc: LocationId,
        d: DeploymentId,
        tsize: u64,
        observed: u64,
    ) -> (res: Result<(Vec<TensorId>, bool), Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            self.spec_view().storages.contains_key(target),
            self.spec_view().storages[target].location == loc,
            self.spec_view().storages[target].owner == d,
            self.spec_view().storages[target].size == tsize as nat,
        ensures
            match res {
                Ok((ids, moves)) => relocation_ok(self.spec_view(), source, target, loc, d, tsize as nat, observed as nat, ids@, moves),
                Err(_) => true,
            },
    {
        let ghost pre = self.spec_view();
        if source == target {
            return Err(Refusal::NotAllocated);
        }
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let (from, ssize) = match self.storages.get(&source) {
            Some(rec) => {
                if !matches!(rec.state, StorageState::Retained) || rec.owner != d {
                    return Err(Refusal::NotAllocated);
                }
                (rec.location, rec.size)
            }
            None => return Err(Refusal::NotAllocated),
        };
        if from == loc {
            return Err(Refusal::NotAllocated);
        }
        if observed < ssize {
            return Err(Refusal::CopyFailed);
        }
        let ids = self.member_ids(source);
        let mut moves = false;
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                self.wf_struct(),
                pre == self.spec_view(),
                0 <= i <= ids@.len(),
                forall|x: TensorId| #[trigger] ids@.contains(x) <==> (pre.tensors.contains_key(x) && pre.tensors[x].storage == source),
                forall|j: int| 0 <= j < i ==> pre.tensors[#[trigger] ids@[j]].access == TensorAccess::Shared,
                forall|j: int| 0 <= j < i && pre.tensors.contains_key(spec_moved_id(#[trigger] ids@[j], loc)) ==> (
                    pre.tensors[spec_moved_id(ids@[j], loc)].publisher.0 == d
                    && pre.tensors[spec_moved_id(ids@[j], loc)].access == TensorAccess::Shared
                    && pre.seen_by(pre.tensors[ids@[j]], pre.tensors[spec_moved_id(ids@[j], loc)])),
                moves <==> exists|j: int| 0 <= j < i && !pre.tensors.contains_key(spec_moved_id(#[trigger] ids@[j], loc)),
            decreases ids@.len() - i,
        {
            let x = ids[i];
            proof {
                assert(ids@.contains(x));
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            let t = match self.tensors.get(&x) {
                Some(t) => {
                    if !matches!(t.access, TensorAccess::Shared) {
                        return Err(Refusal::ExclusivePutExists);
                    }
                    t
                }
                None => {
                    proof {
                        assert(false);
                    }
                    return Err(Refusal::NotAllocated);
                }
            };
            let z = (x.0, loc);
            match self.tensors.get(&z) {
                Some(c) => {
                    if !matches!(c.access, TensorAccess::Shared) {
                        return Err(Refusal::ExclusivePutExists);
                    }
                    if c.publisher.0 != d {
                        return Err(Refusal::ForeignDeployment);
                    }
                    proof {
                        assert(self.tensors.map_view()[x].wf());
                        assert(self.tensors.map_view()[z].wf());
                    }
                    // A copy merges into the copy of its key at the location only when its
                    // retainers read that copy. An epoch held and not published reads its
                    // copy alone: the move fails and its target is freed.
                    if !self.seen_by(t, c) {
                        return Err(Refusal::HiddenCopy);
                    }
                }
                None => {
                    moves = true;
                }
            }
            proof {
                assert(spec_moved_id(x, loc) == z);
                if moves {
                    if !pre.tensors.contains_key(z) {
                        assert(!pre.tensors.contains_key(spec_moved_id(ids@[i as int], loc)));
                    }
                }
            }
            i += 1;
        }
        if moves {
            proof {
                lemma_storage_bytes_member(pre, target);
                lemma_storage_device_member(pre, target);
            }
            if !self.admits(d, loc, tsize, observed) {
                return Err(Refusal::QuotaExceeded);
            }
            if !self.device_admits(loc, tsize, observed) {
                return Err(Refusal::DeviceExceeded);
            }
        }
        proof {
            assert forall|id: TensorId| #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == source
                implies pre.tensors[id].access == TensorAccess::Shared by {
                assert(ids@.contains(id));
                let j = choose|j: int| 0 <= j < ids@.len() && ids@[j] == id;
            };
            assert(spec_movable(pre, d, source));
            assert forall|x: TensorId| #[trigger] ids@.contains(x) && pre.tensors.contains_key(spec_moved_id(x, loc)) implies (
                pre.tensors[spec_moved_id(x, loc)].publisher.0 == d
                && pre.tensors[spec_moved_id(x, loc)].access == TensorAccess::Shared
                && pre.seen_by(pre.tensors[x], pre.tensors[spec_moved_id(x, loc)])) by {
                let j = choose|j: int| 0 <= j < ids@.len() && ids@[j] == x;
            };
            if moves {
                let j = choose|j: int| 0 <= j < ids@.len() && !pre.tensors.contains_key(spec_moved_id(#[trigger] ids@[j], loc));
                assert(ids@.contains(ids@[j]));
            }
            if exists|x: TensorId| #[trigger] ids@.contains(x) && !pre.tensors.contains_key(spec_moved_id(x, loc)) {
                let x = choose|x: TensorId| #[trigger] ids@.contains(x) && !pre.tensors.contains_key(spec_moved_id(x, loc));
                let j = choose|j: int| 0 <= j < ids@.len() && ids@[j] == x;
                assert(!pre.tensors.contains_key(spec_moved_id(ids@[j], loc)));
            }
        }
        Ok((ids, moves))
    }

    /// Adds every retainer of `other` to `t`.
    pub(crate) fn merge_retainers(t: &mut TensorRecord, other: &TensorRecord)
        requires
            old(t).wf(),
        ensures
            final(t).wf(),
            final(t).spec_view() == (SpecTensor {
                retainers: old(t).spec_view().retainers.union(other.spec_view().retainers),
                ..old(t).spec_view()
            }),
    {
        let ghost t0 = t.spec_view();
        let mut r: usize = 0;
        proof {
            assert(other.retainers@.subrange(0, 0).to_set() =~= Set::<Retainer>::empty());
            assert(t0.retainers.union(Set::<Retainer>::empty()) =~= t0.retainers);
            assert(t.spec_view() =~~= SpecTensor { retainers: t0.retainers.union(other.retainers@.subrange(0, 0).to_set()), ..t0 });
        }
        while r < other.retainers.len()
            invariant
                t.wf(),
                0 <= r <= other.retainers@.len(),
                t.spec_view() == (SpecTensor {
                    retainers: t0.retainers.union(other.retainers@.subrange(0, r as int).to_set()),
                    ..t0
                }),
            decreases other.retainers@.len() - r,
        {
            vec_set_insert(&mut t.retainers, other.retainers[r]);
            proof {
                assert(other.retainers@.subrange(0, r + 1) =~= other.retainers@.subrange(0, r as int).push(other.retainers@[r as int]));
                assert(t.spec_view().retainers =~= t0.retainers.union(other.retainers@.subrange(0, r + 1).to_set()));
                assert(t.spec_view() =~~= SpecTensor {
                    retainers: t0.retainers.union(other.retainers@.subrange(0, r + 1).to_set()),
                    ..t0
                });
            }
            r += 1;
        }
        proof {
            assert(other.retainers@.subrange(0, other.retainers@.len() as int) =~= other.retainers@);
        }
    }

    /// Relocates the copies `ids` of `source` to `loc` (`relocating`): each is keyed anew at
    /// `loc` and lies in `target`, or merges its retainers into the copy of its key already
    /// there.
    pub(crate) fn relocate_copies(
        &mut self,
        ids: &Vec<TensorId>,
        Ghost(source): Ghost<StorageId>,
        target: StorageId,
        loc: LocationId,
        Ghost(pre): Ghost<DeviceStorageSpec>,
    )
        requires
            old(self).wf_struct(),
            pre == old(self).spec_view(),
            pre.spec_inv(),
            pre.storages.contains_key(target),
            pre.storages.contains_key(source),
            pre.storages[source].location != loc,
            seq_unique(ids@),
            forall|x: TensorId| #[trigger] ids@.contains(x) ==> pre.tensors.contains_key(x) && pre.tensors[x].storage == source,
            old(self).devices.locations@.contains(loc),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec { tensors: final(self).spec_view().tensors, ..pre }),
            final(self).spec_view().tensors == relocating(pre, source, target, loc, ids@.to_set()),
            final(self).queued() == old(self).queued(),
            final(self).next_storage == old(self).next_storage,
    {
        proof {
            lemma_relocating_empty(pre, source, target, loc);
            assert(ids@.subrange(0, 0).to_set() =~= Set::<TensorId>::empty());
        }
        let mut k: usize = 0;
        while k < ids.len()
            invariant
                self.wf_struct(),
                pre == old(self).spec_view(),
                pre.spec_inv(),
                pre.storages.contains_key(target),
                pre.storages.contains_key(source),
                pre.storages[source].location != loc,
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> pre.tensors.contains_key(x) && pre.tensors[x].storage == source,
                self.devices.locations@.contains(loc),
                0 <= k <= ids@.len(),
                self.spec_view() == (DeviceStorageSpec { tensors: self.spec_view().tensors, ..pre }),
                self.spec_view().tensors == relocating(pre, source, target, loc, ids@.subrange(0, k as int).to_set()),
                self.queued() == old(self).queued(),
                self.next_storage == old(self).next_storage,
            decreases ids@.len() - k,
        {
            let x = ids[k];
            let ghost done = ids@.subrange(0, k as int).to_set();
            proof {
                assert(ids@.contains(x));
                assert(!done.contains(x)) by {
                    if done.contains(x) {
                        let j = choose|j: int| 0 <= j < k && ids@.subrange(0, k as int)[j] == x;
                        assert(ids@[j] == ids@[k as int]);
                    }
                };
                assert forall|y: TensorId| #[trigger] done.contains(y) implies pre.tensors.contains_key(y) && pre.tensors[y].storage == source by {
                    let j = choose|j: int| 0 <= j < k && ids@.subrange(0, k as int)[j] == y;
                    assert(ids@.contains(ids@[j]));
                };
                lemma_relocating_step(pre, source, target, loc, done, x);
                assert(ids@.subrange(0, k + 1).to_set() =~= done.insert(x)) by {
                    assert(ids@.subrange(0, k + 1) =~= ids@.subrange(0, k as int).push(x));
                };
            }
            let rec = self.remove_tensor(x);
            let z = (x.0, loc);
            proof {
                assert(z == spec_moved_id(x, loc));
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            if self.tensors.contains_key(&z) {
                proof {
                    // The copy already at `loc` lies in a storage the ledger holds.
                    assert(tensors_view(self.tensors).contains_key(z));
                    assert(storages_view(self.storages).contains_key(tensors_view(self.tensors)[z].storage));
                }
                let mut copy = self.remove_tensor(z);
                Self::merge_retainers(&mut copy, &rec);
                self.insert_tensor(z, copy);
            } else {
                let mut rec = rec;
                rec.storage = target;
                self.insert_tensor(z, rec);
            }
            proof {
                assert(self.spec_view().tensors =~= relocating(pre, source, target, loc, ids@.subrange(0, k + 1).to_set()));
            }
            k += 1;
        }
        proof {
            assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
        }
    }

    /// A move's copy ended (`Move::done`, `Move::failed`): its copies lie in its target from now
    /// on and its source is freed (`spec_relocate`), or its target is freed (`spec_unallocate`)
    /// when the copy failed or the copies may not move any more.
    pub(crate) fn do_moved(&mut self, m: Moved)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Moved(m)),
    {
        let ghost pre = old(self).spec_view();
        let source = m.source;
        let target = m.target;
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let (loc, d, tsize) = match self.storages.get(&target) {
            Some(rec) => match rec.state {
                StorageState::Allocating(StorageHolder::Move) => (rec.location, rec.owner, rec.size),
                _ => {
                    self.refuse(Refusal::Unanswered);
                    return;
                }
            },
            None => {
                self.refuse(Refusal::Unanswered);
                return;
            }
        };
        match m.bytes {
            None => self.unallocate_move(target, Refusal::CopyFailed),
            Some(observed) => match self.relocation(source, target, loc, d, tsize, observed) {
                Err(reason) => self.unallocate_move(target, reason),
                Ok((ids, moves)) => self.complete_move((source, target, loc), Ghost((d, tsize)), observed, &ids, moves, m.tag),
            },
        }
    }

    /// Frees the target of a move whose copy failed or may not end: its descriptor, if the copy
    /// made one, closes, and the refusal answers the copy's end.
    pub(crate) fn unallocate_move(&mut self, target: StorageId, reason: Refusal)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            old(self).spec_view().storages.contains_key(target),
            old(self).spec_view().storages[target].pending(),
            !spec_deriving(old(self).spec_view().storages[target].state),
        ensures
            final(self).wf_struct(),
            final(self).spec_view().spec_inv(),
            grew(old(self).queued(), final(self).queued()),
            spec_unallocate(old(self).spec_view(), final(self).spec_view(), target),
            spec_effects(old(self).spec_view(), final(self).spec_view(), appended(old(self).queued(), final(self).queued())),
    {
        let ghost pre = old(self).spec_view();
        proof {
            lemma_pending_empty(*self, target);
        }
        self.remove_storage(target);
        let mut freed: Vec<StorageId> = Vec::new();
        freed.push(target);
        let ghost rel = freed@;
        self.answer(Output::Refused { reason }, freed);
        proof {
            let post = self.spec_view();
            assert(post.storages =~= pre.storages.remove(target));
            assert(spec_unallocate(pre, post, target));
            lemma_step_unallocate_preserves(pre, post, target);
            assert(rel.len() == 1 && rel[0] == target);
            assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t)
                implies exists|a: int| 0 <= a < rel.len() && #[trigger] rel[a] == t by {
                assert(rel[0] == t);
            };
            assert(released_ok(pre, post, rel, 0));
            lemma_effects_released(pre, post, pre, rel, appended(old(self).queued(), self.queued()));
        }
    }

    /// Completes a move's copy of `source` into `target` (of `d` at `loc`, asked for `tsize`
    /// bytes), `observed` bytes long, whose end `relocation` admitted: the copies `ids` of
    /// `source` lie at `loc`, `target` is retained at its observed size (or freed when every key
    /// had a copy there), and `source` is freed.
    pub(crate) fn complete_move(
        &mut self,
        route: (StorageId, StorageId, LocationId),
        Ghost(meta): Ghost<(DeploymentId, u64)>,
        observed: u64,
        ids: &Vec<TensorId>,
        moves: bool,
        tag: u64,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            old(self).spec_view().storages.contains_key(route.1),
            old(self).spec_view().storages[route.1].state == StorageState::Allocating(StorageHolder::Move),
            old(self).spec_view().storages[route.1].location == route.2,
            old(self).spec_view().storages[route.1].owner == meta.0,
            old(self).spec_view().storages[route.1].size == meta.1 as nat,
            relocation_ok(
                old(self).spec_view(),
                route.0,
                route.1,
                route.2,
                meta.0,
                meta.1 as nat,
                observed as nat,
                ids@,
                moves,
            ),
        ensures
            final(self).wf_struct(),
            final(self).spec_view().spec_inv(),
            grew(old(self).queued(), final(self).queued()),
            spec_relocate(old(self).spec_view(), final(self).spec_view(), route.0, route.1, observed as nat),
            spec_effects(old(self).spec_view(), final(self).spec_view(), appended(old(self).queued(), final(self).queued())),
    {
        let (source, target, loc) = route;
        let ghost (d, tsize) = meta;
        let ghost pre = old(self).spec_view();
        self.ensure_location(loc);
        proof {
            assert forall|x: TensorId| #[trigger] ids@.contains(x) implies
                pre.tensors.contains_key(x) && pre.tensors[x].storage == source by {};
        }
        self.relocate_copies(ids, Ghost(source), target, loc, Ghost(pre));
        let ghost relocated = self.spec_view().tensors;
        proof {
            lemma_relocating_all(pre, source, target, loc, ids@.to_set());
            assert(relocated =~= spec_relocated(pre, source, target, loc));
            lemma_relocated_target(pre, source, target, loc, d, tsize as nat, observed as nat, ids@, moves);
            lemma_relocated_source(pre, source, target, loc);
        }
        let mut released: Vec<StorageId> = Vec::new();
        if moves {
            proof {
                lemma_storage_bytes_member(pre, target);
            }
            self.update_storage(target, observed, StorageState::Retained);
        } else {
            proof {
                // No copy lies in the target: every key had a copy at `loc` already.
                let mem = members_view(self.indexes.members);
                assert forall|x: TensorId| !mem[target].contains(x) by {
                    if mem[target].contains(x) {
                        assert(mem.contains_key(target));
                        assert(relocated.contains_key(x) && relocated[x].storage == target);
                    }
                };
                assert(mem[target] =~= Set::empty());
            }
            self.remove_storage(target);
            released.push(target);
        }
        proof {
            // No copy lies in the source any more.
            let mem = members_view(self.indexes.members);
            assert forall|x: TensorId| !mem[source].contains(x) by {
                if mem[source].contains(x) {
                    assert(mem.contains_key(source));
                    assert(relocated.contains_key(x) && relocated[x].storage == source);
                }
            };
            assert(mem[source] =~= Set::empty());
            assert(self.spec_view().storages.contains_key(source));
        }
        self.remove_storage(source);
        released.push(source);
        let ghost rel = released@;
        self.answer(Output::Done(Done::Moved { tag }), released);
        proof {
            let post = self.spec_view();
            let st = SpecStorage { size: observed as nat, state: StorageState::Retained, ..pre.storages[target] };
            let rest = pre.storages.remove(source);
            if moves {
                assert(post.storages =~= rest.insert(target, st));
            } else {
                assert(post.storages =~= rest.remove(target));
            }
            assert(post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }));
            lemma_move_completed(pre, post, source, target, loc, d, tsize as nat, observed as nat, ids@, moves);
            lemma_step_relocate_preserves(pre, post, source, target, observed as nat);
            assert(released_ok(pre, post, rel, 0)) by {
                if moves {
                    assert(rel.len() == 1 && rel[0] == source);
                    assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t)
                        implies exists|a: int| 0 <= a < rel.len() && #[trigger] rel[a] == t by {
                        assert(rel[0] == t);
                    };
                } else {
                    assert(rel.len() == 2 && rel[0] == target && rel[1] == source);
                    assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t)
                        implies exists|a: int| 0 <= a < rel.len() && #[trigger] rel[a] == t by {
                        if t == target {
                            assert(rel[0] == t);
                        } else {
                            assert(rel[1] == t);
                        }
                    };
                }
            };
            lemma_effects_released(pre, post, pre, rel, appended(old(self).queued(), self.queued()));
        }
    }
}

/// A move's copy whose end `relocation` admitted, with its copies relocated and its source and
/// (when no copy lies in it) its target freed, is the step `Relocate` of `DeviceStorage.tla`.
pub(crate) proof fn lemma_move_completed(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    d: DeploymentId,
    tsize: nat,
    observed: nat,
    ids: Seq<TensorId>,
    moves: bool,
)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(target),
        pre.storages[target].state == StorageState::Allocating(StorageHolder::Move),
        pre.storages[target].owner == d,
        pre.storages[target].location == loc,
        pre.storages[target].size == tsize,
        relocation_ok(pre, source, target, loc, d, tsize, observed, ids, moves),
        post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }),
        post.tensors == spec_relocated(pre, source, target, loc),
        moves ==> post.storages == pre.storages.remove(source).insert(
            target, SpecStorage { size: observed, state: StorageState::Retained, ..pre.storages[target] }),
        !moves ==> post.storages == pre.storages.remove(source).remove(target),
    ensures
        spec_relocate(pre, post, source, target, observed),
{
    lemma_relocated_target(pre, source, target, loc, d, tsize, observed, ids, moves);
    lemma_relocate_fits(pre, post, source, target, loc, d, tsize, observed, ids, moves);
    assert forall|id: TensorId| #[trigger] pre.tensors.contains_key(id) && pre.tensors[id].storage == source
        && pre.tensors.contains_key(spec_moved_id(id, loc)) implies (
            pre.tensors[spec_moved_id(id, loc)].publisher.0 == d
            && pre.tensors[spec_moved_id(id, loc)].access == TensorAccess::Shared
            && pre.seen_by(pre.tensors[id], pre.tensors[spec_moved_id(id, loc)])) by {
        assert(ids.contains(id));
    };
}

/// Once relocated, a copy lies in `target` exactly when a key had no copy at `loc`.
pub(crate) proof fn lemma_relocated_target(
    pre: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    d: DeploymentId,
    tsize: nat,
    observed: nat,
    ids: Seq<TensorId>,
    moves: bool,
)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(target),
        pre.storages[target].pending(),
        relocation_ok(pre, source, target, loc, d, tsize, observed, ids, moves),
    ensures
        moves <==> exists|id: TensorId| #[trigger] spec_relocated(pre, source, target, loc).contains_key(id)
            && spec_relocated(pre, source, target, loc)[id].storage == target,
{
    let rel = spec_relocated(pre, source, target, loc);
    let from_loc = pre.storages[source].location;
    let moved = |id: TensorId| pre.tensors.contains_key(id) && pre.tensors[id].storage == source;
    let mv = |id: TensorId| spec_moved_id(id, loc);
    let ms = pre.tensors.dom().filter(|i: TensorId| moved(i));
    if moves {
        let x = choose|x: TensorId| #[trigger] ids.contains(x) && !pre.tensors.contains_key(spec_moved_id(x, loc));
        let z = spec_moved_id(x, loc);
        lemma_copy_at_source(pre, source, x);
        assert(pre.tensors.dom().filter(|id: TensorId| moved(id)).contains(x));
        pre.tensors.dom().filter(|id: TensorId| moved(id)).lemma_map_contains(mv, z);
        assert(rel.contains_key(z));
        assert((z.0, from_loc) == x);
        assert(rel[z].storage == target);
    } else {
        assert forall|id: TensorId| #[trigger] rel.contains_key(id) implies rel[id].storage != target by {
            let f = (id.0, from_loc);
            if id.1 == loc && moved(f) {
                if pre.tensors.contains_key(id) {
                    // An existing copy keeps its storage, a retained one.
                    assert(pre.storages[pre.tensors[id].storage].state == StorageState::Retained);
                } else {
                    assert(ids.contains(f));
                    assert(f.1 == from_loc);
                    lemma_copy_at_source(pre, source, f);
                    assert(spec_moved_id(f, loc) == id);
                }
            } else {
                assert(pre.tensors.contains_key(id)) by {
                    if !pre.tensors.contains_key(id) {
                        ms.lemma_map_contains(mv, id);
                        let w = choose|w: TensorId| #[trigger] ms.contains(w) && id == mv(w);
                        lemma_copy_at_source(pre, source, w);
                        assert((id.0, from_loc) == w);
                    }
                };
                assert(pre.storages[pre.tensors[id].storage].state == StorageState::Retained);
            }
        };
    }
}

/// Once relocated, no copy lies in `source`.
pub(crate) proof fn lemma_relocated_source(pre: DeviceStorageSpec, source: StorageId, target: StorageId, loc: LocationId)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(source),
        pre.storages[source].location != loc,
        source != target,
    ensures
        forall|id: TensorId| #[trigger] spec_relocated(pre, source, target, loc).contains_key(id)
            ==> spec_relocated(pre, source, target, loc)[id].storage != source,
{
    let rel = spec_relocated(pre, source, target, loc);
    let from_loc = pre.storages[source].location;
    let moved = |id: TensorId| pre.tensors.contains_key(id) && pre.tensors[id].storage == source;
    let mv = |id: TensorId| spec_moved_id(id, loc);
    let ms = pre.tensors.dom().filter(|i: TensorId| moved(i));
    assert forall|id: TensorId| #[trigger] rel.contains_key(id) implies rel[id].storage != source by {
        let f = (id.0, from_loc);
        if id.1 == loc && moved(f) {
            if pre.tensors.contains_key(id) {
                // A copy at `loc` lies in a storage at `loc`, not in `source`.
                assert(pre.storages[pre.tensors[id].storage].location == loc);
            }
        } else {
            if pre.tensors.contains_key(id) && !moved(id) {
            } else {
                ms.lemma_map_contains(mv, id);
                if !pre.tensors.dom().filter(|i: TensorId| !moved(i)).contains(id) {
                    let w = choose|w: TensorId| #[trigger] ms.contains(w) && id == mv(w);
                    lemma_copy_at_source(pre, source, w);
                    assert(f == w);
                }
            }
        }
    };
}

/// Changing only the tensors and the storages changes a quota by its storage bytes alone.
pub(crate) proof fn lemma_usage_frame(pre: DeviceStorageSpec, post: DeviceStorageSpec, d: DeploymentId, g: LocationId)
    requires
        pre.spec_inv(),
        post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }),
    ensures
        post.usage(d, g) + pre.storage_bytes(d, g) == pre.usage(d, g) + post.storage_bytes(d, g),
        post.worker_bytes(d, g) == pre.worker_bytes(d, g),
        post.worker_all_bytes(d, g) == pre.worker_all_bytes(d, g),
        post.ts_bytes(g) == pre.ts_bytes(g),
{
    lemma_res_unchanged_by_sto(pre, post, d, g);
}

/// The quota of the target's deployment at its location holds once the copy ended: its usage
/// grew by the target's observed size over the size asked for when a copy lies in the target,
/// and shrank by the size asked for otherwise.
pub(crate) proof fn lemma_relocate_fits(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    source: StorageId,
    target: StorageId,
    loc: LocationId,
    d: DeploymentId,
    tsize: nat,
    observed: nat,
    ids: Seq<TensorId>,
    moves: bool,
)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(target),
        pre.storages[target].owner == d,
        pre.storages[target].location == loc,
        pre.storages[target].size == tsize,
        relocation_ok(pre, source, target, loc, d, tsize, observed, ids, moves),
        post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }),
        moves ==> post.storages == pre.storages.remove(source).insert(
            target, SpecStorage { size: observed, state: StorageState::Retained, ..pre.storages[target] }),
        !moves ==> post.storages == pre.storages.remove(source).remove(target),
    ensures
        spec_fits_at(post, d, loc),
        post.device_fits(loc),
{
    let rest = pre.storages.remove(source);
    lemma_owned_bytes_remove(pre.storages, source, d, loc);
    lemma_owned_bytes_remove(rest, target, d, loc);
    let st = SpecStorage { size: observed, state: StorageState::Retained, ..pre.storages[target] };
    lemma_owned_bytes_insert(rest.remove(target), target, st, d, loc);
    if moves {
        assert(post.storages =~= rest.remove(target).insert(target, st));
    }
    // The usage changes by its storage bytes alone: the reservations are those before.
    lemma_usage_frame(pre, post, d, loc);
    assert(pre.storages_of(d, loc) =~= owned(pre.storages, d, loc));
    assert(post.storages_of(d, loc) =~= owned(post.storages, d, loc));
    if pre.gpu_locations.contains(loc) {
        assert(pre.fits(d, loc));
    }
    assert forall|dd: DeploymentId| dd != d implies #[trigger] post.storage_bytes(dd, loc) == pre.storage_bytes(dd, loc) by {
        lemma_owned_bytes_remove(pre.storages, source, dd, loc);
        lemma_owned_bytes_remove(rest, target, dd, loc);
        if moves {
            lemma_owned_bytes_insert(rest.remove(target), target, st, dd, loc);
        }
        assert(pre.storages_of(dd, loc) =~= owned(pre.storages, dd, loc));
        assert(post.storages_of(dd, loc) =~= owned(post.storages, dd, loc));
    };
    if moves {
        lemma_device_usage_one_dep(pre, post, d, loc, tsize, observed);
    } else {
        lemma_device_usage_one_dep(pre, post, d, loc, tsize, 0);
        assert(pre.device_fits(loc));
    }
}

} // verus!
