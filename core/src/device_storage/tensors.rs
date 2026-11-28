//! The workers' steps on tensors: allocations, puts into them, mapping, retaining, promoting and
//! giving up write access. Each visits only the tensors and storages it names.

use vstd::prelude::*;

use crate::collections::DenseMap;

#[cfg(verus_keep_ghost)]
use super::actions::*;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::ops::*;
use super::retention::*;
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// A change of one tensor's holders that keeps its key, storage, range, access and publisher.
pub(crate) enum TensorUpdate {
    /// `Get(p, K, mode)`: retainer `ret` added; with `mode`, `p` becomes the writer or a standby.
    Grant { p: ProcId, ret: Retainer, mode: GetMode },
    /// `Promote(p, I)`: `p` becomes the writer.
    Promote { p: ProcId },
    /// `ReleaseWrite(p, C)`: `p` gives up write access.
    Release { p: ProcId },
    /// `Retain(p, K)`: retainer `ret` added.
    Retain { ret: Retainer },
}

impl TensorUpdate {
    /// The tensor once updated, as the spec states it.
    pub(crate) open spec fn apply(&self, t: SpecTensor) -> SpecTensor {
        match self {
            TensorUpdate::Grant { p, ret, mode } => SpecTensor {
                retainers: t.retainers.insert(*ret),
                writer: if *mode == GetMode::Write && t.access == TensorAccess::Private { Some(*p) } else { t.writer },
                standby: if t.access == TensorAccess::Private {
                    match *mode {
                        GetMode::Write => t.standby.remove(*p),
                        GetMode::Standby => if t.writer != Some(*p) { t.standby.insert(*p) } else { t.standby },
                        GetMode::Read => t.standby,
                    }
                } else {
                    t.standby
                },
                wrote: if *mode == GetMode::Write && t.access == TensorAccess::Private { t.wrote.insert(*p) } else { t.wrote },
                ..t
            },
            TensorUpdate::Promote { p } => SpecTensor {
                writer: Some(*p),
                standby: t.standby.remove(*p),
                wrote: t.wrote.insert(*p),
                ..t
            },
            TensorUpdate::Release { p } => if t.writer == Some(*p) {
                SpecTensor { writer: None, wrote: t.wrote.remove(*p), ..t }
            } else {
                t
            },
            TensorUpdate::Retain { ret } => SpecTensor { retainers: t.retainers.insert(*ret), ..t },
        }
    }

    /// Updates record `t` in place.
    pub(crate) fn apply_exec(&self, t: &mut TensorRecord)
        requires
            old(t).wf(),
        ensures
            final(t).wf(),
            final(t).spec_view() == self.apply(old(t).spec_view()),
    {
        match self {
            TensorUpdate::Grant { p, ret, mode } => {
                set_ret_insert(&mut t.retainers, *ret);
                if matches!(t.access, TensorAccess::Private) {
                    match mode {
                        GetMode::Write => {
                            t.writer = Some(*p);
                            set_u64_remove(&mut t.standby, *p);
                            set_u64_insert(&mut t.wrote, *p);
                        }
                        GetMode::Standby => {
                            if t.writer != Some(*p) {
                                set_u64_insert(&mut t.standby, *p);
                            }
                        }
                        GetMode::Read => {}
                    }
                }
            }
            TensorUpdate::Promote { p } => {
                t.writer = Some(*p);
                set_u64_remove(&mut t.standby, *p);
                set_u64_insert(&mut t.wrote, *p);
            }
            TensorUpdate::Release { p } => {
                if t.writer == Some(*p) {
                    t.writer = None;
                    set_u64_remove(&mut t.wrote, *p);
                }
            }
            TensorUpdate::Retain { ret } => {
                set_ret_insert(&mut t.retainers, *ret);
            }
        }
        proof {
            assert(t.spec_view() =~~= self.apply(old(t).spec_view()));
        }
    }
}

/// `tens` with `upd` applied to the tensors of `ids`.
pub(crate) open spec fn updated(tens: Map<TensorId, SpecTensor>, ids: Set<TensorId>, upd: TensorUpdate) -> Map<TensorId, SpecTensor> {
    Map::new(tens.dom(), |x: TensorId| if ids.contains(x) { upd.apply(tens[x]) } else { tens[x] })
}

impl DeviceStorage {
    /// Applies `upd` to each tensor of `ids`, which the ledger holds, once each.
    pub(crate) fn update_tensors(&mut self, ids: &Vec<TensorId>, upd: &TensorUpdate)
        requires
            old(self).wf_struct(),
            seq_unique(ids@),
            forall|x: TensorId| #[trigger] ids@.contains(x) ==> old(self).spec_view().tensors.contains_key(x),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: updated(old(self).spec_view().tensors, ids@.to_set(), *upd),
                ..old(self).spec_view()
            }),
            final(self).same_small(old(self)),
            final(self).next_storage == old(self).next_storage,
    {
        let ghost pre = old(self).spec_view();
        proof {
            assert(ids@.subrange(0, 0).to_set() =~= Set::<TensorId>::empty());
            assert(updated(pre.tensors, Set::<TensorId>::empty(), *upd) =~= pre.tensors);
        }
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                self.wf_struct(),
                0 <= i <= ids@.len(),
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> pre.tensors.contains_key(x),
                pre == old(self).spec_view(),
                self.spec_view() == (DeviceStorageSpec {
                    tensors: updated(pre.tensors, ids@.subrange(0, i as int).to_set(), *upd),
                    ..pre
                }),
                self.same_small(old(self)),
                self.next_storage == old(self).next_storage,
            decreases ids@.len() - i,
        {
            let x = ids[i];
            proof {
                assert(ids@.contains(x));
                assert(self.spec_view().tensors.contains_key(x));
                assert(!ids@.subrange(0, i as int).to_set().contains(x)) by {
                    if ids@.subrange(0, i as int).contains(x) {
                        let m = choose|m: int| 0 <= m < i && ids@[m] == x;
                        assert(ids@[m] == ids@[i as int]);
                    }
                };
            }
            let mut t = self.remove_tensor(x);
            upd.apply_exec(&mut t);
            proof {
                assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
                assert(t.spec_view() == upd.apply(pre.tensors[x]));
            }
            self.insert_tensor(x, t);
            proof {
                assert(ids@.subrange(0, i + 1).to_set() =~= ids@.subrange(0, i as int).to_set().insert(x)) by {
                    assert(ids@.subrange(0, i + 1) =~= ids@.subrange(0, i as int).push(x));
                };
                assert(self.spec_view().tensors =~= updated(pre.tensors, ids@.subrange(0, i + 1).to_set(), *upd));
            }
            i += 1;
        }
        proof {
            assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
        }
    }

    /// The copies of `keys` at `at` (every location when empty) that `p` sees, each once
    /// (`spec_get_found` of `named_ids`), and the keys with none.
    pub(crate) fn visible(&self, p: ProcId, keys: &Vec<TensorKey>, at: &Vec<LocationId>) -> (res: (Vec<TensorId>, Vec<TensorKey>))
        requires
            self.wf_struct(),
            self.spec_view().procs.contains_key(p),
        ensures
            seq_unique(res.0@),
            res.0@.to_set() =~= spec_get_found(self.spec_view(), p, named_ids(self.spec_view(), keys@, at@)),
    {
        let ghost s = self.spec_view();
        let locs = if at.len() == 0 { clone_vec_u32(&self.locations) } else { unique_u32(at) };
        proof {
            assert forall|x: TensorId| #[trigger] s.tensors.contains_key(x) && (at@.len() == 0 || at@.contains(x.1))
                implies locs@.contains(x.1) by {
                if at@.len() == 0 {
                    assert(self.locations@.contains(x.1));
                } else {
                    assert(at@.to_set().contains(x.1));
                    assert(locs@.to_set().contains(x.1));
                }
            };
            assert(seq_unique(locs@)) by {
                if at.len() == 0 {
                    assert(locs@ =~= self.locations@);
                }
            };
            assert forall|l: LocationId| #[trigger] locs@.contains(l) implies (at@.len() == 0 || at@.contains(l)) by {
                if at@.len() > 0 {
                    assert(locs@.to_set().contains(l));
                }
            };
        }
        let mut seen: DenseMap<TensorKey, ()> = DenseMap::new();
        let mut found: Vec<TensorId> = Vec::new();
        let mut missing: Vec<TensorKey> = Vec::new();
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.wf_struct(),
                s == self.spec_view(),
                s.procs.contains_key(p),
                0 <= i <= keys@.len(),
                seen.wf(),
                seen.dom_spec() =~= keys@.subrange(0, i as int).to_set(),
                seq_unique(locs@),
                forall|x: TensorId| #[trigger] s.tensors.contains_key(x) && (at@.len() == 0 || at@.contains(x.1))
                    ==> locs@.contains(x.1),
                forall|l: LocationId| #[trigger] locs@.contains(l) ==> (at@.len() == 0 || at@.contains(l)),
                seq_unique(found@),
                forall|x: TensorId| #[trigger] found@.contains(x) <==> (
                    keys@.subrange(0, i as int).contains(x.0)
                    && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(x)),
            decreases keys@.len() - i,
        {
            let k = keys[i];
            if !seen.contains_key(&k) {
                seen.insert(k, ());
                let mut any = false;
                let mut j: usize = 0;
                while j < locs.len()
                    invariant
                        self.wf_struct(),
                        s == self.spec_view(),
                        s.procs.contains_key(p),
                        0 <= i < keys@.len(),
                        k == keys@[i as int],
                        !keys@.subrange(0, i as int).contains(k),
                        0 <= j <= locs@.len(),
                        seq_unique(locs@),
                        forall|x: TensorId| #[trigger] s.tensors.contains_key(x) && (at@.len() == 0 || at@.contains(x.1))
                            ==> locs@.contains(x.1),
                        forall|l: LocationId| #[trigger] locs@.contains(l) ==> (at@.len() == 0 || at@.contains(l)),
                        seq_unique(found@),
                        forall|x: TensorId| #[trigger] found@.contains(x) <==> (
                            (keys@.subrange(0, i as int).contains(x.0)
                                || (x.0 == k && exists|m: int| 0 <= m < j && locs@[m] == x.1))
                            && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(x)),
                    decreases locs@.len() - j,
                {
                    let x = (k, locs[j]);
                    proof {
                        assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
                    }
                    match self.tensors.get(&x) {
                        Some(t) => {
                            proof {
                                assert(self.tensors.map_view()[x].wf());
                            }
                            if self.sees(p, t) {
                                proof {
                                    assert(keys@.contains(k)) by { assert(keys@[i as int] == k); };
                                    assert(locs@.contains(x.1)) by { assert(locs@[j as int] == x.1); };
                                    assert(spec_get_found(s, p, named_ids(s, keys@, at@)).contains(x));
                                    assert(!found@.contains(x)) by {
                                        if found@.contains(x) {
                                            if exists|m: int| 0 <= m < j && locs@[m] == x.1 {
                                                let m = choose|m: int| 0 <= m < j && locs@[m] == x.1;
                                                assert(locs@[m] == locs@[j as int]);
                                            }
                                        }
                                    };
                                }
                                found.push(x);
                                any = true;
                            }
                        }
                        None => {}
                    }
                    proof {
                        assert forall|y: TensorId| #[trigger] found@.contains(y) <==> (
                            (keys@.subrange(0, i as int).contains(y.0)
                                || (y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1))
                            && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(y)) by {
                            if y.0 == k && y.1 == locs@[j as int] && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(y) {
                                assert(y == x);
                            }
                            if y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1 {
                                let m = choose|m: int| 0 <= m < j + 1 && locs@[m] == y.1;
                                if m == j {
                                    assert(y == x);
                                }
                            }
                        };
                    }
                    j += 1;
                }
                if !any {
                    missing.push(k);
                }
                proof {
                    assert forall|y: TensorId| #[trigger] found@.contains(y) <==> (
                        keys@.subrange(0, i + 1).contains(y.0)
                        && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(y)) by {
                        assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                        if y.0 == k && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(y) {
                            assert(locs@.contains(y.1));
                            let m = choose|m: int| 0 <= m < locs@.len() && locs@[m] == y.1;
                        }
                    };
                }
            } else {
                proof {
                    assert(keys@.subrange(0, i as int).to_set().contains(k));
                    assert forall|y: TensorId| #[trigger] found@.contains(y) <==> (
                        keys@.subrange(0, i + 1).contains(y.0)
                        && spec_get_found(s, p, named_ids(s, keys@, at@)).contains(y)) by {
                        assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                    };
                }
            }
            proof {
                assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                assert(seen.dom_spec() =~= keys@.subrange(0, i + 1).to_set()) by {
                    assert(seen.map_view().dom() =~= seen.dom_spec());
                };
            }
            i += 1;
        }
        proof {
            assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
            assert forall|x: TensorId| #[trigger] found@.to_set().contains(x) <==> spec_get_found(s, p, named_ids(s, keys@, at@)).contains(x) by {};
        }
        (found, missing)
    }
}


/// Changing only the storages changes a quota by its storage bytes alone.
pub(crate) proof fn lemma_usage_storages(pre: DeviceStorageSpec, post: DeviceStorageSpec, d: DeploymentId, g: LocationId)
    requires
        pre.spec_inv(),
        post == (DeviceStorageSpec { storages: post.storages, ..pre }),
    ensures
        post.usage(d, g) + pre.storage_bytes(d, g) == pre.usage(d, g) + post.storage_bytes(d, g),
        post.worker_bytes(d, g) == pre.worker_bytes(d, g),
        post.ts_bytes(g) == pre.ts_bytes(g),
{
    // The reservations are those before: each reservation's candidates are the same.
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
    assert(post.ts_bytes(g) == pre.ts_bytes(g)) by {
        assert(post.ts_keys(g) =~= pre.ts_keys(g)) by {
            assert(post.ts_key_slots(g) =~= pre.ts_key_slots(g));
        };
        lemma_set_sum_eq(post.ts_keys(g), pre.ts_keys(g), |item: ItemId| post.ts.res[(g, item)], |item: ItemId| pre.ts.res[(g, item)]);
    };
    assert(post.worker_bytes(d, g) == pre.worker_bytes(d, g)) by {
        lemma_finite_product_union_worker_keys(pre, d, g);
        lemma_set_sum_eq(
            post.worker_keys(d, g),
            pre.worker_keys(d, g),
            |k: (ScopeId, EpochId, ItemId)| post.worker_res(d, g, k.0, k.1, k.2),
            |k: (ScopeId, EpochId, ItemId)| pre.worker_res(d, g, k.0, k.1, k.2),
        );
    };
}

/// Whether `id` is an exclusive tensor whose writer, another process than `p`, is not out yet:
/// its writer is a member of `WriteVictims(p, found)` once `found` holds `id`.
pub(crate) open spec fn blocks_write(s: DeviceStorageSpec, p: ProcId, id: TensorId) -> bool {
    &&& s.tensors.contains_key(id)
    &&& s.tensors[id].access == TensorAccess::Private
    &&& match s.tensors[id].writer {
        Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == ShootState::Done),
        None => false,
    }
}

/// The process `write_victims` names for tensor `t`.
pub(crate) open spec fn writer_id(t: SpecTensor) -> ProcId {
    match t.writer {
        Some(w) => w,
        None => 0u64,
    }
}

/// `WriteVictims(p, found)` holds exactly the writers of the tensors of `found` that block `p`.
pub(crate) proof fn lemma_write_victims_member(s: DeviceStorageSpec, p: ProcId, found: Set<TensorId>, q: ProcId)
    ensures
        s.write_victims(p, found).contains(q) <==> exists|id: TensorId|
            #[trigger] found.contains(id) && blocks_write(s, p, id) && writer_id(s.tensors[id]) == q,
{
    let blocked = found.filter(|id: (TensorKey, LocationId)|
        s.tensors.contains_key(id)
        && s.tensors[id].access == TensorAccess::Private
        && match s.tensors[id].writer {
            Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == ShootState::Done),
            None => false,
        });
    let writer = |id: (TensorKey, LocationId)| match s.tensors[id].writer {
        Some(w) => w,
        None => 0u64,
    };
    assert(s.write_victims(p, found) == blocked.map(writer));
    if exists|id: TensorId| #[trigger] found.contains(id) && blocks_write(s, p, id) && writer_id(s.tensors[id]) == q {
        let id = choose|id: TensorId| #[trigger] found.contains(id) && blocks_write(s, p, id) && writer_id(s.tensors[id]) == q;
        assert(blocked.contains(id));
        assert(q == writer(id));
    }
}

/// Whether the writer of `id`, another process than `p`, is not out yet: its writer is a member
/// of `PromoteVictims(p, ids)` once `ids` holds `id`.
pub(crate) open spec fn blocks_promote(s: DeviceStorageSpec, p: ProcId, id: TensorId) -> bool {
    match s.tensors[id].writer {
        Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == ShootState::Done),
        None => false,
    }
}

/// `PromoteVictims(p, ids)` holds exactly the writers of the tensors of `ids` that block `p`.
pub(crate) proof fn lemma_promote_victims_member(s: DeviceStorageSpec, p: ProcId, ids: Set<TensorId>, q: ProcId)
    ensures
        spec_promote_victims(s, p, ids).contains(q) <==> exists|id: TensorId|
            #[trigger] ids.contains(id) && blocks_promote(s, p, id) && writer_id(s.tensors[id]) == q,
{
    let blocked = ids.filter(|id: (TensorKey, LocationId)| match s.tensors[id].writer {
        Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == ShootState::Done),
        None => false,
    });
    let writer = |id: (TensorKey, LocationId)| match s.tensors[id].writer {
        Some(w) => w,
        None => 0u64,
    };
    assert(spec_promote_victims(s, p, ids) == blocked.map(writer));
    if exists|id: TensorId| #[trigger] ids.contains(id) && blocks_promote(s, p, id) && writer_id(s.tensors[id]) == q {
        let id = choose|id: TensorId| #[trigger] ids.contains(id) && blocks_promote(s, p, id) && writer_id(s.tensors[id]) == q;
        assert(blocked.contains(id));
        assert(q == writer(id));
    }
}

/// An index at which `s` holds `x`.
pub(crate) proof fn lemma_seq_index<A>(s: Seq<A>, x: A) -> (m: int)
    requires
        s.to_set().contains(x),
    ensures
        0 <= m < s.len(),
        s[m] == x,
{
    assert(s.contains(x));
    choose|m: int| 0 <= m < s.len() && s[m] == x
}

/// An allocation of storage `s` is the step an `Allocate` names.
pub(crate) proof fn lemma_take_allocate(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    s: StorageId,
    location: LocationId,
    bytes: u64,
    tag: u64,
)
    requires
        spec_allocate(pre, post, proc_id, s, location, bytes as nat),
    ensures
        spec_take(pre, post, Input::Allocate { proc_id, location, bytes, tag }),
{
    // `spec_take` reads the input's fields through its pattern: name them the same way so the
    // witness matches the existential's trigger.
    let input = Input::Allocate { proc_id, location, bytes, tag };
    match input {
        Input::Allocate { proc_id: p, location: l, bytes: b, .. } => {
            assert(spec_allocate(pre, post, p, s, l, b as nat));
        }
        _ => {}
    }
}

/// A promotion of the copies `ids` the input names, or its wait, is the step a `Promote` names.
pub(crate) proof fn lemma_take_promote(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    keys: Vec<TensorKey>,
    ids: Set<TensorId>,
)
    requires
        ids.subset_of(named_ids(pre, keys@, Seq::empty())),
        spec_promote(pre, post, proc_id, ids) || spec_promote_wait(pre, post, proc_id, ids),
    ensures
        spec_take(pre, post, Input::Promote { proc_id, keys }),
{
    // `spec_take` reads the input's fields through its pattern: name them the same way so the
    // witness matches the existential's trigger.
    let input = Input::Promote { proc_id, keys };
    match input {
        Input::Promote { proc_id: p, keys: k } => {
            assert(ids.subset_of(named_ids(pre, k@, Seq::empty()))
                && (spec_promote(pre, post, p, ids) || spec_promote_wait(pre, post, p, ids)));
        }
        _ => {}
    }
}

/// A storage's owner counts at least its size at its location.
pub(crate) proof fn lemma_storage_bytes_member(pre: DeviceStorageSpec, s: StorageId)
    requires
        pre.storages.contains_key(s),
    ensures
        pre.storage_bytes(pre.storages[s].owner, pre.storages[s].location) >= pre.storages[s].size,
{
    let d = pre.storages[s].owner;
    let g = pre.storages[s].location;
    assert(pre.storages_of(d, g).contains(s));
    lemma_set_sum_remove(pre.storages_of(d, g), s, |t: StorageId| pre.storages[t].size);
}

/// A pending allocation holds no tensor.
pub(crate) proof fn lemma_pending_empty(m: DeviceStorage, s: StorageId)
    requires
        m.wf_struct(),
        m.spec_view().tensor_inv(),
        m.spec_view().storages.contains_key(s),
        m.spec_view().storages[s].pending(),
    ensures
        members_view(m.storages)[s].is_empty(),
{
    let mem = members_view(m.storages);
    let sv = m.spec_view();
    assert forall|x: TensorId| !mem[s].contains(x) by {
        if mem[s].contains(x) {
            assert(mem.contains_key(s));
            assert(sv.tensors.contains_key(x) && sv.tensors[x].storage == s);
        }
    };
    assert(mem[s] =~= Set::empty());
}

/// Storage `s` (new, or of `old_size` bytes before) takes record `st`, every other part of the
/// state kept: its owner's storage bytes at its location change by the difference, and its quota
/// holds when the usage it admitted holds every limit.
pub(crate) proof fn lemma_storage_fits(pre: DeviceStorageSpec, post: DeviceStorageSpec, s: StorageId, st: SpecStorage, old_size: nat)
    requires
        pre.spec_inv(),
        post == (DeviceStorageSpec { storages: post.storages, ..pre }),
        post.storages == pre.storages.insert(s, st),
        pre.storages.contains_key(s) ==> (
            pre.storages[s].size == old_size
            && pre.storages[s].owner == st.owner
            && pre.storages[s].location == st.location),
        !pre.storages.contains_key(s) ==> old_size == 0,
        pre.gpu_locations.contains(st.location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((st.owner, st.location, e)) && pre.limits[(st.owner, st.location, e)] > 0
                ==> pre.usage(st.owner, st.location) - old_size + st.size <= pre.limits[(st.owner, st.location, e)],
    ensures
        spec_fits_at(post, st.owner, st.location),
        post.storage_bytes(st.owner, st.location) + old_size == pre.storage_bytes(st.owner, st.location) + st.size,
{
    let d = st.owner;
    let g = st.location;
    if pre.storages.contains_key(s) {
        let rest = pre.storages.remove(s);
        lemma_owned_bytes_remove(pre.storages, s, d, g);
        assert(post.storages =~= rest.insert(s, st));
        lemma_owned_bytes_insert(rest, s, st, d, g);
    } else {
        lemma_owned_bytes_insert(pre.storages, s, st, d, g);
    }
    assert(pre.storages_of(d, g) =~= owned(pre.storages, d, g));
    assert(post.storages_of(d, g) =~= owned(post.storages, d, g));
    lemma_usage_storages(pre, post, d, g);
}

/// A step that creates storage `a.storage` for a worker, frees none and starts no fence,
/// answered by its allocation alone, makes the effects it states.
pub(crate) proof fn lemma_effects_allocate(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>, a: Allocate)
    requires
        !pre.storages.contains_key(a.storage),
        post.storages.contains_key(a.storage),
        post.storages[a.storage].location == a.location,
        post.storages[a.storage].size == a.bytes as nat,
        match post.storages[a.storage].state {
            StorageState::Allocating(StorageHolder::Proc(_)) => true,
            _ => false,
        },
        forall|t: StorageId| #[trigger] pre.storages.contains_key(t) ==> post.storages.contains_key(t),
        forall|t: StorageId| #[trigger] post.storages.contains_key(t) && t != a.storage ==> pre.storages.contains_key(t),
        post.procs == pre.procs,
        out == seq![Output::Allocate(a)],
    ensures
        spec_effects(pre, post, out),
{
    assert(out[0] == Output::Allocate(a));
    assert forall|t: StorageId| created_for(pre, post, t, false) implies exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Allocate(x) => x.storage == t,
        _ => false,
    } by {
        assert(t == a.storage);
    };
    assert forall|t: StorageId| !created_for(pre, post, t, true) && !freed(pre, post, t) by {};
    assert forall|p: ProcId| !newly_killing(pre, post, p) by {};
}

/// A step that completes the allocation `g.storage` for its worker, frees and creates none and
/// starts no fence, answered by its grant alone, makes the effects it states.
pub(crate) proof fn lemma_effects_granting(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>, g: Granting)
    requires
        pre.storages.contains_key(g.storage),
        post.storages.contains_key(g.storage),
        post.storages[g.storage].location == g.location,
        post.storages[g.storage].size == g.bytes as nat,
        match (pre.storages[g.storage].state, post.storages[g.storage].state) {
            (StorageState::Allocating(StorageHolder::Proc(p)), StorageState::Allocated(StorageHolder::Proc(q))) => p == q,
            _ => false,
        },
        post.storages.dom() == pre.storages.dom(),
        post.procs == pre.procs,
        out == seq![Output::Granting(g)],
    ensures
        spec_effects(pre, post, out),
{
    assert(out[0] == Output::Granting(g));
    assert forall|t: StorageId| !created_for(pre, post, t, true) && !created_for(pre, post, t, false) && !freed(pre, post, t) by {
        assert(post.storages.contains_key(t) <==> pre.storages.contains_key(t));
    };
    assert forall|p: ProcId| !newly_killing(pre, post, p) by {};
}

/// A step that changes tensors alone, answered by a mapping of tensors and storages it holds,
/// makes the effects it states.
pub(crate) proof fn lemma_effects_grant(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>, g: Grant)
    requires
        forall|a: int| 0 <= a < g.tensors@.len() ==> {
            let t = #[trigger] g.tensors@[a];
            &&& post.tensors.contains_key((t.key, t.location))
            &&& post.tensors[(t.key, t.location)].storage == t.storage
            &&& post.tensors[(t.key, t.location)].offset == t.offset as nat
            &&& post.tensors[(t.key, t.location)].len == t.len as nat
            &&& post.tensors[(t.key, t.location)].access == t.access
        },
        forall|a: int| 0 <= a < g.storages@.len() ==> {
            let s = #[trigger] g.storages@[a];
            &&& post.storages.contains_key(s.0)
            &&& post.storages[s.0].location == s.1
            &&& post.storages[s.0].size == s.2 as nat
        },
        post.storages == pre.storages,
        post.procs == pre.procs,
        out == seq![Output::Grant(g)],
    ensures
        spec_effects(pre, post, out),
{
    assert(out[0] == Output::Grant(g));
    assert forall|t: StorageId| !created_for(pre, post, t, true) && !created_for(pre, post, t, false) && !freed(pre, post, t) by {};
    assert forall|p: ProcId| !newly_killing(pre, post, p) by {};
}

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
/// read-only copy of `d` put read-only, an exclusive tensor is alone in its allocation, and
/// `named` lists each storage the puts name once.
pub(crate) open spec fn puts_checked(
    sv: DeviceStorageSpec,
    p: ProcId,
    d: DeploymentId,
    given: Seq<Put>,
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
        && sv.tensors[ids[j]].publisher.0 == d)
    &&& forall|j: int, m: int|
        #![trigger given[j], given[m]]
        0 <= j < given.len() && 0 <= m < given.len() && j != m && given[j].storage == given[m].storage
            ==> given[j].access == TensorAccess::Shared && given[m].access == TensorAccess::Shared
    &&& forall|s: StorageId| #[trigger] named.contains(s) <==> exists|j: int| 0 <= j < given.len() && given[j].storage == s
}

/// The puts of `given` as the spec reads them (`puts_view`): one per id, each the put of its
/// index, meeting `spec_put`'s guards.
pub(crate) proof fn lemma_puts_view(
    pre: DeviceStorageSpec,
    p: ProcId,
    d: DeploymentId,
    given: Seq<Put>,
    ids: Seq<TensorId>,
    named: Seq<StorageId>,
)
    requires
        puts_checked(pre, p, d, given, ids, named),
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
            && pre.tensors[id].publisher.0 == pre.procs[p].identity.deployment),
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
        && pre.tensors[id].publisher.0 == pre.procs[p].identity.deployment) by {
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
/// `spec_put_storages`, the named storages are allocations becoming retained, and the
/// storages replaced copies left are retained storages none of the puts names.
pub(crate) open spec fn put_storages_facts(
    pre: DeviceStorageSpec,
    puts: Map<TensorId, SpecPut>,
    target: Map<StorageId, SpecStorage>,
    named: Seq<StorageId>,
    vacated: Seq<StorageId>,
) -> bool {
    &&& target == spec_put_storages(pre.storages, puts)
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
    ids: Seq<TensorId>,
    named: Seq<StorageId>,
    vacated: Seq<StorageId>,
)
    requires
        pre.spec_inv(),
        puts_checked(pre, p, d, given, ids, named),
        puts_view(pre, given).dom() == ids.to_set(),
        forall|j: int| 0 <= j < ids.len() ==> #[trigger] puts_view(pre, given)[ids[j]] == put_spec(given[j]),
        forall|s: StorageId| #[trigger] vacated.contains(s) ==> exists|y: TensorId|
            #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s,
    ensures
        put_storages_facts(pre, puts_view(pre, given), spec_put_storages(pre.storages, puts_view(pre, given)), named, vacated),
{
    let puts = puts_view(pre, given);
    let target = spec_put_storages(pre.storages, puts);
    // A storage is named exactly when a put of `puts` lies in it.
    assert forall|s: StorageId| named.contains(s) <==> exists|id: TensorId| #[trigger] puts.contains_key(id) && puts[id].storage == s by {
        if named.contains(s) {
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
        let j = choose|j: int| 0 <= j < given.len() && given[j].storage == s;
        assert(spec_put_fits(pre, p, ids[j], put_spec(given[j])));
        assert(puts.contains_key(ids[j]) && puts[ids[j]].storage == s);
    };
    assert forall|s: StorageId| #[trigger] vacated.contains(s) implies (
        pre.storages.contains_key(s)
        && pre.storages[s].state == StorageState::Retained
        && !named.contains(s)) by {
        let y = choose|y: TensorId| #[trigger] pre.tensors.contains_key(y) && pre.tensors[y].storage == s;
        if named.contains(s) {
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
    assert(count_of(m.bytes.map_view(), (d, g)) == owned_bytes(storages_view(m.storages), d, g));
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
    /// Whether `d`'s quota on `g` holds its usage once a storage of `old` bytes there takes `new`
    /// (every quota holds when `g` is no GPU or `d` states no limit there).
    pub(crate) fn admits(&self, d: DeploymentId, g: LocationId, old: u64, new: u64) -> (res: bool)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            old as nat <= self.spec_view().storage_bytes(d, g),
        ensures
            res ==> self.spec_view().storage_bytes(d, g) - old + new <= u64::MAX,
            res && self.spec_view().gpu_locations.contains(g) ==> forall|e: EpochId|
                #[trigger] self.spec_view().limits.contains_key((d, g, e)) && self.spec_view().limits[(d, g, e)] > 0
                    ==> self.spec_view().usage(d, g) - old + new <= self.spec_view().limits[(d, g, e)],
    {
        let sb = self.storage_bytes_of(d, g);
        if sb - old > u64::MAX - new {
            return false;
        }
        if !set_u32_contains(&self.gpu_locations, g) {
            return true;
        }
        let lim = match self.limit(d, g) {
            Some(l) => l,
            None => return true,
        };
        let usage = self.usage(d, g);
        if usage == u64::MAX {
            return false;
        }
        proof {
            assert(self.spec_view().usage(d, g) == usage as nat);
            assert(self.spec_view().usage(d, g) >= self.spec_view().storage_bytes(d, g));
        }
        usage - old <= lim && new <= lim - (usage - old)
    }

    pub(crate) fn do_allocate(&mut self, proc_id: ProcId, location: LocationId, bytes: u64, tag: u64)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Allocate { proc_id, location, bytes, tag }),
    {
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
        if !self.admits(d, location, 0, bytes) {
            self.refuse(Refusal::QuotaExceeded);
            return;
        }
        let s = match self.fresh_storage() {
            Some(s) => s,
            None => {
                self.refuse(Refusal::Overflow);
                return;
            }
        };
        let ghost pre = old(self).spec_view();
        let ghost q0 = self.queued();
        proof {
            assert(self.spec_view() == pre);
            assert(q0 == old(self).queued());
            assert(pre.procs[proc_id].identity.deployment == d);
        }
        // The copies of a key are looked for at every location a storage was asked for at.
        self.ensure_location(location);
        self.add_storage(s, location, bytes, d, StorageState::Allocating(StorageHolder::Proc(proc_id)), None, None);
        let ghost out0 = Output::Allocate(Allocate { storage: s, location, bytes, tag });
        self.outputs.push_back(Output::Allocate(Allocate { storage: s, location, bytes, tag }));
        proof {
            let post = self.spec_view();
            let st = SpecStorage {
                location,
                size: bytes as nat,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                origin: None,
                derive: None,
            };
            assert(post.storages =~= pre.storages.insert(s, st));
            assert(post == (DeviceStorageSpec { storages: post.storages, ..pre }));
            lemma_storage_fits(pre, post, s, st, 0);
            assert(spec_allocate(pre, post, proc_id, s, location, bytes as nat));
            lemma_step_allocate_preserves(pre, post, proc_id, s, location, bytes as nat);
            lemma_grew_refl(q0);
            lemma_grew_push(q0, q0, out0);
            let out = appended(q0, self.queued());
            assert(out =~= seq![out0]);
            lemma_effects_allocate(pre, post, out, Allocate { storage: s, location, bytes, tag });
            lemma_take_allocate(pre, post, proc_id, s, location, bytes, tag);
        }
    }

    pub(crate) fn do_allocated(&mut self, a: Allocated)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Allocated(a)),
    {
        let s = a.storage;
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let (location, owner, size, holder) = match self.storages.get(&s) {
            Some(rec) => match rec.state {
                StorageState::Allocating(StorageHolder::Proc(p)) => (rec.location, rec.owner, rec.size, p),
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
        let ghost pre = old(self).spec_view();
        proof {
            assert(pre.storages.contains_key(s));
            assert(pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder)));
            lemma_storage_bytes_member(pre, s);
        }
        let refusal = self.allocation_refusal(holder, owner, location, size, a.bytes);
        match refusal {
            Some(reason) => {
                // The allocation goes: its descriptor, if the allocator made one, closes.
                proof {
                    lemma_pending_empty(*self, s);
                }
                self.remove_storage(s);
                let mut freed: Vec<StorageId> = Vec::new();
                freed.push(s);
                let ghost rel = freed@;
                self.answer(Output::Refused { reason }, freed);
                proof {
                    let post = self.spec_view();
                    assert(post.storages =~= pre.storages.remove(s));
                    assert(post == (DeviceStorageSpec { storages: post.storages, ..pre }));
                    assert(spec_unallocate(pre, post, s));
                    lemma_step_unallocate_preserves(pre, post, s);
                    assert(released_ok(pre, post, rel, 0)) by {
                        assert(rel[0] == s);
                        assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t) implies
                            exists|i: int| 0 <= i < rel.len() && #[trigger] rel[i] == t by {
                            assert(rel[0] == t);
                        };
                    };
                    lemma_effects_released(pre, post, pre, rel, appended(old(self).queued(), self.queued()));
                }
            }
            None => {
                let observed = match a.bytes {
                    Some(b) => b,
                    None => {
                        proof { assert(false); }
                        0
                    }
                };
                self.update_storage(s, observed, StorageState::Allocated(StorageHolder::Proc(holder)));
                let ghost out0 = Output::Granting(Granting { storage: s, location, bytes: observed });
                self.outputs.push_back(Output::Granting(Granting { storage: s, location, bytes: observed }));
                proof {
                    let post = self.spec_view();
                    let st = SpecStorage { size: observed as nat, state: StorageState::Allocated(StorageHolder::Proc(holder)), ..pre.storages[s] };
                    assert(post.storages =~= pre.storages.insert(s, st));
                    assert(post == (DeviceStorageSpec { storages: post.storages, ..pre }));
                    lemma_storage_fits(pre, post, s, st, size as nat);
                    assert(spec_allocated(pre, post, s, observed as nat));
                    lemma_step_allocated_preserves(pre, post, s, observed as nat);
                    lemma_grew_refl(old(self).queued());
                    lemma_grew_push(old(self).queued(), old(self).queued(), out0);
                    let out = appended(old(self).queued(), self.queued());
                    assert(out =~= seq![out0]);
                    lemma_effects_granting(pre, post, out, Granting { storage: s, location, bytes: observed });
                }
            }
        }
    }

    /// Why allocation `size` bytes long as asked, of `holder` and `owner` at `location`, cannot
    /// take `bytes`, the size its allocator observed (`None`: it made none), if it cannot: an
    /// allocation smaller than asked is no allocation, and the quota counts the observed size.
    pub(crate) fn allocation_refusal(
        &self,
        holder: ProcId,
        owner: DeploymentId,
        location: LocationId,
        size: u64,
        bytes: Option<u64>,
    ) -> (res: Option<Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            size as nat <= self.spec_view().storage_bytes(owner, location),
        ensures
            res is None ==> match bytes {
                Some(observed) => {
                    &&& self.spec_view().is_connected(holder)
                    &&& size <= observed
                    &&& self.spec_view().storage_bytes(owner, location) - size + observed <= u64::MAX
                    &&& self.spec_view().gpu_locations.contains(location) ==> forall|e: EpochId|
                        #[trigger] self.spec_view().limits.contains_key((owner, location, e))
                        && self.spec_view().limits[(owner, location, e)] > 0
                            ==> self.spec_view().usage(owner, location) - size + observed <= self.spec_view().limits[(owner, location, e)]
                }
                None => false,
            },
    {
        match bytes {
            None => Some(Refusal::NotAllocated),
            Some(observed) => {
                if !self.is_connected(holder) {
                    Some(Refusal::UnknownProcess)
                } else if observed < size {
                    Some(Refusal::NotAllocated)
                } else if !self.admits(owner, location, size, observed) {
                    Some(Refusal::QuotaExceeded)
                } else {
                    None
                }
            }
        }
    }

    /// Answers the input being taken with `first`, a response, followed by the release of
    /// `released` when there is any: their descriptors close.
    pub(crate) fn answer(&mut self, first: Output, released: Vec<StorageId>)
        requires
            old(self).wf_struct(),
            first is Done || first is Refused,
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == old(self).spec_view(),
            grew(old(self).queued(), final(self).queued()),
            appended(old(self).queued(), final(self).queued()) == (if released@.len() == 0 {
                seq![first]
            } else {
                seq![first, Output::Release(Release { storages: released })]
            }),
    {
        let ghost f0 = first;
        let ghost rel = Release { storages: released };
        let ghost q0 = self.queued();
        self.outputs.push_back(first);
        let ghost q1 = self.queued();
        self.release(released);
        proof {
            lemma_grew_refl(q0);
            lemma_grew_push(q0, q0, f0);
            assert(q1 == q0.push(f0));
            lemma_grew_trans(q0, q1, self.queued());
            assert(appended(q0, q1) =~= seq![f0]);
            if released@.len() == 0 {
                assert(appended(q0, self.queued()) =~= seq![f0]);
            } else {
                assert(appended(q0, self.queued()) =~= seq![f0, Output::Release(rel)]);
            }
        }
    }

    /// The writers of the exclusive tensors of `ids` that must be out before `p` writes them:
    /// each once.
    pub(crate) fn write_victims(&self, p: ProcId, ids: &Vec<TensorId>) -> (res: Vec<ProcId>)
        requires
            self.wf_struct(),
            forall|x: TensorId| #[trigger] ids@.contains(x) ==> self.spec_view().tensors.contains_key(x),
        ensures
            seq_unique(res@),
            res@.to_set() =~= self.spec_view().write_victims(p, ids@.to_set()),
    {
        let ghost s = self.spec_view();
        let mut out: Vec<ProcId> = Vec::new();
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                self.wf_struct(),
                s == self.spec_view(),
                0 <= i <= ids@.len(),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> s.tensors.contains_key(x),
                seq_unique(out@),
                out@.to_set() =~= s.write_victims(p, ids@.subrange(0, i as int).to_set()),
            decreases ids@.len() - i,
        {
            let x = ids[i];
            proof {
                assert(ids@.contains(x));
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            let w = match self.tensors.get(&x) {
                Some(t) => if matches!(t.access, TensorAccess::Private) { t.writer } else { None },
                None => None,
            };
            let victim = match w {
                Some(w) if w != p => {
                    let done = match self.find_proc(w) {
                        Some(idx) => matches!(self.procs[idx].1.shoot, ShootState::Done),
                        None => false,
                    };
                    if done { None } else { Some(w) }
                }
                _ => None,
            };
            let ghost out0 = out@;
            match victim {
                Some(v) => set_u64_insert(&mut out, v),
                None => {}
            }
            proof {
                let before = ids@.subrange(0, i as int).to_set();
                let after = ids@.subrange(0, i + 1).to_set();
                assert(ids@.subrange(0, i + 1) =~= ids@.subrange(0, i as int).push(x));
                assert(after =~= before.insert(x));
                assert(victim == (if blocks_write(s, p, x) { Some(writer_id(s.tensors[x])) } else { None }));
                assert(out@.to_set() =~= (match victim { Some(v) => out0.to_set().insert(v), None => out0.to_set() }));
                assert(out@.to_set() =~= s.write_victims(p, after)) by {
                    assert forall|q: ProcId| out@.to_set().contains(q) <==> s.write_victims(p, after).contains(q) by {
                        assert(after.contains(x));
                        lemma_write_victims_member(s, p, after, q);
                        lemma_write_victims_member(s, p, before, q);
                        if exists|y: TensorId| #[trigger] after.contains(y) && blocks_write(s, p, y) && writer_id(s.tensors[y]) == q {
                            let y = choose|y: TensorId| #[trigger] after.contains(y) && blocks_write(s, p, y) && writer_id(s.tensors[y]) == q;
                            if y != x {
                                assert(before.contains(y));
                            }
                        }
                        if exists|y: TensorId| #[trigger] before.contains(y) && blocks_write(s, p, y) && writer_id(s.tensors[y]) == q {
                            let y = choose|y: TensorId| #[trigger] before.contains(y) && blocks_write(s, p, y) && writer_id(s.tensors[y]) == q;
                            assert(after.contains(y));
                        }
                    };
                };
            }
            i += 1;
        }
        proof {
            assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
        }
        out
    }

    /// Whether every one of `victims` is superseded for `p`: of a previous claim, closed, or an
    /// earlier generation of `p`'s scope.
    pub(crate) fn all_superseded(&self, victims: &Vec<ProcId>, p: ProcId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res <==> forall|i: int| 0 <= i < victims@.len() ==> self.spec_view().superseded(#[trigger] victims@[i], p),
    {
        let mut i: usize = 0;
        while i < victims.len()
            invariant
                self.wf_struct(),
                0 <= i <= victims@.len(),
                forall|j: int| 0 <= j < i ==> self.spec_view().superseded(#[trigger] victims@[j], p),
            decreases victims@.len() - i,
        {
            if !self.superseded(victims[i], p) {
                return false;
            }
            i += 1;
        }
        true
    }

    pub(crate) fn do_get(&mut self, proc_id: ProcId, keys: &Vec<TensorKey>, at: &Vec<LocationId>, mode: GetMode)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Get { proc_id, keys: *keys, at: *at, mode }),
    {
        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        if !self.is_held(proc_id) {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }
        let ghost pre = old(self).spec_view();
        let ghost named = named_ids(pre, keys@, at@);
        let (found, missing) = self.visible(proc_id, keys, at);
        proof {
            assert forall|x: TensorId| #[trigger] found@.contains(x) implies pre.tensors.contains_key(x) by {
                assert(found@.to_set().contains(x));
            };
            assert(spec_get_found(pre, proc_id, named) == found@.to_set());
        }
        // A read maps read-only tensors alone.
        if matches!(mode, GetMode::Read) {
            let mut i: usize = 0;
            while i < found.len()
                invariant
                    self == old(self),
                    self.wf_struct(),
                    pre == self.spec_view(),
                    pre.spec_inv(),
                    0 <= i <= found@.len(),
                    forall|x: TensorId| #[trigger] found@.contains(x) ==> pre.tensors.contains_key(x),
                    forall|j: int| 0 <= j < i ==> pre.tensors[#[trigger] found@[j]].access == TensorAccess::Shared,
                decreases found@.len() - i,
            {
                proof {
                    assert(found@.contains(found@[i as int]));
                    assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
                }
                let shared = match self.tensors.get(&found[i]) {
                    Some(t) => matches!(t.access, TensorAccess::Shared),
                    None => false,
                };
                if !shared {
                    self.refuse(Refusal::ExclusiveReadForbidden);
                    return;
                }
                i += 1;
            }
            proof {
                assert forall|x: TensorId| #[trigger] found@.to_set().contains(x) implies pre.tensors[x].access == TensorAccess::Shared by {
                    let j = lemma_seq_index(found@, x);
                };
            }
        }
        if matches!(mode, GetMode::Write) {
            let victims = self.write_victims(proc_id, &found);
            if victims.len() > 0 {
                if !self.all_superseded(&victims, proc_id) {
                    self.refuse(Refusal::BlockedByWriter);
                    return;
                }
                if self.any_failed(&victims) {
                    self.refuse(Refusal::ShootDownFailed);
                    return;
                }
                self.fence(&victims);
                proof {
                    let post = self.spec_view();
                    let vs = pre.write_victims(proc_id, found@.to_set());
                    assert(victims@.to_set().contains(victims@[0]));
                    assert(!vs.is_empty());
                    assert forall|w: ProcId| vs.contains(w) implies pre.superseded(w, proc_id) by {
                        let j = lemma_seq_index(victims@, w);
                    };
                    assert(post.procs =~= Map::new(
                        pre.procs.dom(),
                        |q: ProcId| if vs.contains(q) && pre.procs[q].shoot == ShootState::None {
                            SpecProc { shoot: ShootState::Killing, ..pre.procs[q] }
                        } else {
                            pre.procs[q]
                        }));
                    assert(spec_get_wait(pre, post, proc_id, named));
                    lemma_step_misc_preserves(pre, post);
                }
                return;
            }
            proof {
                assert(pre.write_victims(proc_id, found@.to_set()) =~= Set::<ProcId>::empty()) by {
                    assert(victims@ =~= Seq::<ProcId>::empty());
                };
            }
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                self.refuse(Refusal::UnknownProcess);
                return;
            }
        };
        let st = &self.procs[p_idx].1;
        let ret: Retainer = (st.identity.deployment, st.identity.scope, st.epoch);
        proof {
            assert(pre.retainer_of(proc_id) == ret);
        }
        let upd = TensorUpdate::Grant { p: proc_id, ret, mode };
        self.update_tensors(&found, &upd);
        let grant = self.grant_of(&found, missing);
        let ghost g0 = grant;
        let ghost q0 = self.queued();
        self.outputs.push_back(Output::Grant(grant));
        proof {
            let post = self.spec_view();
            assert(q0 == old(self).queued());
            let found_set = spec_get_found(pre, proc_id, named);
            assert(post.tensors =~= Map::new(
                pre.tensors.dom(),
                |id: (TensorKey, LocationId)| {
                    let t = pre.tensors[id];
                    if !found_set.contains(id) {
                        t
                    } else {
                        SpecTensor {
                            retainers: t.retainers.insert(ret),
                            writer: if mode == GetMode::Write && t.access == TensorAccess::Private { Some(proc_id) } else { t.writer },
                            standby: if t.access == TensorAccess::Private {
                                match mode {
                                    GetMode::Write => t.standby.remove(proc_id),
                                    GetMode::Standby => if t.writer != Some(proc_id) { t.standby.insert(proc_id) } else { t.standby },
                                    GetMode::Read => t.standby,
                                }
                            } else {
                                t.standby
                            },
                            wrote: if mode == GetMode::Write && t.access == TensorAccess::Private { t.wrote.insert(proc_id) } else { t.wrote },
                            ..t
                        }
                    }
                }));
            assert(spec_get(pre, post, proc_id, named, mode));
            lemma_step_get_or_promote_preserves(pre, post);
            lemma_grew_refl(q0);
            lemma_grew_push(q0, q0, Output::Grant(g0));
            let out = appended(q0, self.queued());
            assert(out =~= seq![Output::Grant(g0)]);
            lemma_effects_grant(pre, post, out, g0);
        }
    }

    /// The mapping of the tensors `ids`, with their storages, each once.
    pub(crate) fn grant_of(&self, ids: &Vec<TensorId>, missing: Vec<TensorKey>) -> (res: Grant)
        requires
            self.wf_struct(),
            forall|x: TensorId| #[trigger] ids@.contains(x) ==> self.spec_view().tensors.contains_key(x),
        ensures
            forall|a: int| 0 <= a < res.tensors@.len() ==> {
                let t = #[trigger] res.tensors@[a];
                &&& self.spec_view().tensors.contains_key((t.key, t.location))
                &&& self.spec_view().tensors[(t.key, t.location)].storage == t.storage
                &&& self.spec_view().tensors[(t.key, t.location)].offset == t.offset as nat
                &&& self.spec_view().tensors[(t.key, t.location)].len == t.len as nat
                &&& self.spec_view().tensors[(t.key, t.location)].access == t.access
            },
            forall|a: int| 0 <= a < res.storages@.len() ==> {
                let s = #[trigger] res.storages@[a];
                &&& self.spec_view().storages.contains_key(s.0)
                &&& self.spec_view().storages[s.0].location == s.1
                &&& self.spec_view().storages[s.0].size == s.2 as nat
            },
    {
        let ghost sv = self.spec_view();
        let mut tensors: Vec<Granted> = Vec::new();
        let mut storages: Vec<(StorageId, LocationId, u64)> = Vec::new();
        let mut listed: DenseMap<StorageId, ()> = DenseMap::new();
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= i <= ids@.len(),
                listed.wf(),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> sv.tensors.contains_key(x),
                forall|a: int| 0 <= a < tensors@.len() ==> {
                    let t = #[trigger] tensors@[a];
                    &&& sv.tensors.contains_key((t.key, t.location))
                    &&& sv.tensors[(t.key, t.location)].storage == t.storage
                    &&& sv.tensors[(t.key, t.location)].offset == t.offset as nat
                    &&& sv.tensors[(t.key, t.location)].len == t.len as nat
                    &&& sv.tensors[(t.key, t.location)].access == t.access
                },
                forall|a: int| 0 <= a < storages@.len() ==> {
                    let s = #[trigger] storages@[a];
                    &&& sv.storages.contains_key(s.0)
                    &&& sv.storages[s.0].location == s.1
                    &&& sv.storages[s.0].size == s.2 as nat
                },
            decreases ids@.len() - i,
        {
            let x = ids[i];
            proof {
                assert(ids@.contains(x));
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
                assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            }
            match self.tensors.get(&x) {
                Some(t) => {
                    let sid = t.storage;
                    tensors.push(Granted {
                        key: x.0,
                        location: x.1,
                        storage: sid,
                        offset: t.offset,
                        len: t.len,
                        access: t.access,
                        meta: clone_bytes(&t.meta),
                    });
                    if !listed.contains_key(&sid) {
                        listed.insert(sid, ());
                        match self.storages.get(&sid) {
                            Some(rec) => storages.push((sid, rec.location, rec.size)),
                            None => {}
                        }
                    }
                }
                None => {}
            }
            i += 1;
        }
        Grant { tensors, storages, missing }
    }

    pub(crate) fn do_retain(&mut self, proc_id: ProcId, keys: &Vec<TensorKey>, at: &Vec<LocationId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Retain { proc_id, keys: *keys, at: *at }),
    {
        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        if !self.is_held(proc_id) {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }
        let ghost pre = old(self).spec_view();
        let ghost named = named_ids(pre, keys@, at@);
        let (found, _) = self.visible(proc_id, keys, at);
        proof {
            assert forall|x: TensorId| #[trigger] found@.contains(x) implies pre.tensors.contains_key(x) by {
                assert(found@.to_set().contains(x));
            };
            assert(spec_get_found(pre, proc_id, named) == found@.to_set());
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                self.refuse(Refusal::UnknownProcess);
                return;
            }
        };
        let st = &self.procs[p_idx].1;
        let ret: Retainer = (st.identity.deployment, st.identity.scope, st.epoch);
        proof {
            assert(pre.retainer_of(proc_id) == ret);
        }
        self.update_tensors(&found, &TensorUpdate::Retain { ret });
        let ghost mid = self.spec_view();
        let mut listed: DenseMap<TensorId, ()> = DenseMap::new();
        let mut i: usize = 0;
        proof {
            assert(listed.dom_spec() =~= found@.subrange(0, 0).to_set());
        }
        while i < found.len()
            invariant
                0 <= i <= found@.len(),
                listed.wf(),
                listed.dom_spec() =~= found@.subrange(0, i as int).to_set(),
            decreases found@.len() - i,
        {
            listed.insert(found[i], ());
            proof {
                assert(listed.map_view().dom() =~= listed.dom_spec());
                assert(found@.subrange(0, i + 1) =~= found@.subrange(0, i as int).push(found@[i as int]));
            }
            i += 1;
        }
        proof {
            assert(found@.subrange(0, found@.len() as int) =~= found@);
            assert(listed.dom_spec() == found@.to_set());
            assert(mid.tensors =~= spec_retain_listed(pre.tensors, ret, found@.to_set()));
            assert(found@.to_set().subset_of(spec_get_found(pre, proc_id, found@.to_set())));
            lemma_retain_listed_tensor_inv(pre, proc_id, found@.to_set());
            assert(mid == (DeviceStorageSpec { tensors: spec_retain_listed(pre.tensors, ret, found@.to_set()), ..pre }));
        }
        let sel = Selector::Retain { ret, listed };
        let mut released: Vec<StorageId> = Vec::new();
        proof {
            assert(released_ok(mid, mid, released@, 0));
            assert(sel.gone() == gone_retain(ret, found@.to_set()));
        }
        let count = self.drop_selected(&sel, &mut released);
        let ghost rel = released@;
        self.answer(Output::Done(Done::Retained { released: count }), released);
        proof {
            let post = self.spec_view();
            assert(spec_retain(pre, post, proc_id, named));
            lemma_step_retain_preserves(pre, post, proc_id, named);
            lemma_effects_released(pre, post, mid, rel, appended(old(self).queued(), self.queued()));
        }
    }

    pub(crate) fn do_promote(&mut self, proc_id: ProcId, keys: &Vec<TensorKey>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Promote { proc_id, keys: *keys }),
    {
        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        if !self.is_held(proc_id) {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }
        let ghost pre = old(self).spec_view();
        let ghost named = named_ids(pre, keys@, Seq::empty());
        let (copies, _) = self.visible(proc_id, keys, &Vec::new());
        proof {
            assert(spec_get_found(pre, proc_id, named) == copies@.to_set());
            assert forall|x: TensorId| #[trigger] copies@.contains(x) implies
                pre.tensors.contains_key(x) && pre.sees(proc_id, pre.tensors[x]) && named.contains(x) by {
                assert(copies@.to_set().contains(x));
            };
        }
        // The copies `p` stands by for: every key needs one.
        let mut ids: Vec<TensorId> = Vec::new();
        let mut covered: DenseMap<TensorKey, ()> = DenseMap::new();
        let mut i: usize = 0;
        while i < copies.len()
            invariant
                self == old(self),
                self.wf_struct(),
                self.spec_view() == pre,
                0 <= i <= copies@.len(),
                seq_unique(copies@),
                covered.wf(),
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] copies@.contains(x) ==>
                    pre.tensors.contains_key(x) && pre.sees(proc_id, pre.tensors[x]) && named.contains(x),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> copies@.contains(x)
                    && pre.tensors[x].standby.contains(proc_id)
                    && (exists|j: int| 0 <= j < i && copies@[j] == x),
            decreases copies@.len() - i,
        {
            let x = copies[i];
            proof {
                assert(copies@.contains(x));
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            let standby = match self.tensors.get(&x) {
                Some(t) => set_u64_contains(&t.standby, proc_id),
                None => false,
            };
            if standby {
                proof {
                    assert(!ids@.contains(x)) by {
                        if ids@.contains(x) {
                            let j = choose|j: int| 0 <= j < i && copies@[j] == x;
                            assert(copies@[j] == copies@[i as int]);
                        }
                    };
                }
                ids.push(x);
                covered.insert(x.0, ());
            }
            proof {
                assert forall|y: TensorId| #[trigger] ids@.contains(y) implies copies@.contains(y)
                    && pre.tensors[y].standby.contains(proc_id)
                    && (exists|j: int| 0 <= j < i + 1 && copies@[j] == y) by {
                    if y == x {
                        assert(copies@[i as int] == y);
                    } else {
                        let j = choose|j: int| 0 <= j < i && copies@[j] == y;
                    }
                };
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < keys.len()
            invariant
                self == old(self),
                self.wf_struct(),
                self.spec_view() == pre,
                pre == old(self).spec_view(),
                pre.spec_inv(),
                0 <= k <= keys@.len(),
                covered.wf(),
            decreases keys@.len() - k,
        {
            if !covered.contains_key(&keys[k]) {
                self.refuse(Refusal::NotStandby);
                return;
            }
            k += 1;
        }
        proof {
            assert forall|x: TensorId| #[trigger] ids@.contains(x) implies pre.tensors.contains_key(x) by {};
            assert(spec_promotable(pre, proc_id, ids@.to_set())) by {
                assert forall|x: TensorId| #[trigger] ids@.to_set().contains(x) implies (
                    pre.tensors.contains_key(x) && pre.tensors[x].standby.contains(proc_id) && pre.sees(proc_id, pre.tensors[x])) by {
                    assert(ids@.contains(x));
                };
            };
            assert(ids@.to_set().subset_of(named)) by {
                assert forall|x: TensorId| ids@.to_set().contains(x) implies named.contains(x) by {
                    assert(ids@.contains(x));
                };
            };
        }
        let victims = self.promote_victims(proc_id, &ids);
        if victims.len() > 0 {
            if self.any_blocking(&victims, proc_id) {
                self.refuse(Refusal::BlockedByWriter);
                return;
            }
            if self.any_failed(&victims) {
                self.refuse(Refusal::ShootDownFailed);
                return;
            }
            self.fence(&victims);
            proof {
                let post = self.spec_view();
                let vs = spec_promote_victims(pre, proc_id, ids@.to_set());
                assert(victims@.to_set().contains(victims@[0]));
                assert(!vs.is_empty());
                assert forall|w: ProcId| vs.contains(w) implies
                    !(pre.is_held(w) && pre.is_connected(w)
                        && pre.procs[w].identity.scope != pre.procs[proc_id].identity.scope) by {
                    let j = lemma_seq_index(victims@, w);
                };
                assert(post.procs =~= Map::new(
                    pre.procs.dom(),
                    |q: ProcId| if vs.contains(q) && pre.procs[q].shoot == ShootState::None {
                        SpecProc { shoot: ShootState::Killing, ..pre.procs[q] }
                    } else {
                        pre.procs[q]
                    }));
                assert(spec_promote_wait(pre, post, proc_id, ids@.to_set()));
                lemma_take_promote(pre, post, proc_id, *keys, ids@.to_set());
                lemma_step_misc_preserves(pre, post);
            }
            return;
        }
        self.update_tensors(&ids, &TensorUpdate::Promote { p: proc_id });
        self.respond(Done::Promoted);
        proof {
            let post = self.spec_view();
            assert(spec_promote_victims(pre, proc_id, ids@.to_set()) =~= Set::<ProcId>::empty()) by {
                assert(victims@ =~= Seq::<ProcId>::empty());
            };
            assert(post.tensors =~= Map::new(
                pre.tensors.dom(),
                |id: (TensorKey, LocationId)| if ids@.to_set().contains(id) {
                    SpecTensor {
                        writer: Some(proc_id),
                        standby: pre.tensors[id].standby.remove(proc_id),
                        wrote: pre.tensors[id].wrote.insert(proc_id),
                        ..pre.tensors[id]
                    }
                } else {
                    pre.tensors[id]
                }));
            assert(spec_promote(pre, post, proc_id, ids@.to_set()));
            lemma_take_promote(pre, post, proc_id, *keys, ids@.to_set());
            lemma_step_get_or_promote_preserves(pre, post);
            let out = appended(old(self).queued(), self.queued());
            assert(out =~= seq![Output::Done(Done::Promoted)]);
            lemma_effects_quiet(pre, post, out);
        }
    }

    /// The writers of the copies `ids` that must be out before `p` is promoted, each once.
    pub(crate) fn promote_victims(&self, p: ProcId, ids: &Vec<TensorId>) -> (res: Vec<ProcId>)
        requires
            self.wf_struct(),
            forall|x: TensorId| #[trigger] ids@.contains(x) ==> self.spec_view().tensors.contains_key(x),
        ensures
            seq_unique(res@),
            res@.to_set() =~= spec_promote_victims(self.spec_view(), p, ids@.to_set()),
    {
        let ghost s = self.spec_view();
        let mut out: Vec<ProcId> = Vec::new();
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                self.wf_struct(),
                s == self.spec_view(),
                0 <= i <= ids@.len(),
                forall|x: TensorId| #[trigger] ids@.contains(x) ==> s.tensors.contains_key(x),
                seq_unique(out@),
                out@.to_set() =~= spec_promote_victims(s, p, ids@.subrange(0, i as int).to_set()),
            decreases ids@.len() - i,
        {
            let x = ids[i];
            proof {
                assert(ids@.contains(x));
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            let w = match self.tensors.get(&x) {
                Some(t) => t.writer,
                None => None,
            };
            let victim = match w {
                Some(w) if w != p => {
                    let done = match self.find_proc(w) {
                        Some(idx) => matches!(self.procs[idx].1.shoot, ShootState::Done),
                        None => false,
                    };
                    if done { None } else { Some(w) }
                }
                _ => None,
            };
            let ghost out0 = out@;
            match victim {
                Some(v) => set_u64_insert(&mut out, v),
                None => {}
            }
            proof {
                let before = ids@.subrange(0, i as int).to_set();
                let after = ids@.subrange(0, i + 1).to_set();
                assert(ids@.subrange(0, i + 1) =~= ids@.subrange(0, i as int).push(x));
                assert(after =~= before.insert(x));
                assert(victim == (if blocks_promote(s, p, x) { Some(writer_id(s.tensors[x])) } else { None }));
                assert(out@.to_set() =~= (match victim { Some(v) => out0.to_set().insert(v), None => out0.to_set() }));
                assert forall|q: ProcId| out@.to_set().contains(q) <==> spec_promote_victims(s, p, after).contains(q) by {
                    assert(after.contains(x));
                    lemma_promote_victims_member(s, p, after, q);
                    lemma_promote_victims_member(s, p, before, q);
                    if exists|y: TensorId| #[trigger] after.contains(y) && blocks_promote(s, p, y) && writer_id(s.tensors[y]) == q {
                        let y = choose|y: TensorId| #[trigger] after.contains(y) && blocks_promote(s, p, y) && writer_id(s.tensors[y]) == q;
                        if y != x {
                            assert(before.contains(y));
                        }
                    }
                    if exists|y: TensorId| #[trigger] before.contains(y) && blocks_promote(s, p, y) && writer_id(s.tensors[y]) == q {
                        let y = choose|y: TensorId| #[trigger] before.contains(y) && blocks_promote(s, p, y) && writer_id(s.tensors[y]) == q;
                        assert(after.contains(y));
                    }
                };
                assert(out@.to_set() =~= spec_promote_victims(s, p, after));
            }
            i += 1;
        }
        proof {
            assert(ids@.subrange(0, ids@.len() as int) =~= ids@);
        }
        out
    }

    /// Whether a victim of a promotion keeps its tensor: a held, connected writer of another
    /// scope.
    pub(crate) fn any_blocking(&self, victims: &Vec<ProcId>, p: ProcId) -> (res: bool)
        requires
            self.wf_struct(),
            self.spec_view().procs.contains_key(p),
        ensures
            !res ==> forall|i: int| 0 <= i < victims@.len() ==> !(
                self.spec_view().is_held(#[trigger] victims@[i]) && self.spec_view().is_connected(victims@[i])
                && self.spec_view().procs[victims@[i]].identity.scope != self.spec_view().procs[p].identity.scope),
    {
        let p_scope = match self.find_proc(p) {
            Some(idx) => self.procs[idx].1.identity.scope,
            None => return true,
        };
        let mut i: usize = 0;
        while i < victims.len()
            invariant
                self.wf_struct(),
                self.spec_view().procs.contains_key(p),
                p_scope == self.spec_view().procs[p].identity.scope,
                0 <= i <= victims@.len(),
                forall|j: int| 0 <= j < i ==> !(
                    self.spec_view().is_held(#[trigger] victims@[j]) && self.spec_view().is_connected(victims@[j])
                    && self.spec_view().procs[victims@[j]].identity.scope != p_scope),
            decreases victims@.len() - i,
        {
            let w = victims[i];
            if self.is_held(w) && self.is_connected(w) {
                match self.find_proc(w) {
                    Some(idx) => {
                        if self.procs[idx].1.identity.scope != p_scope {
                            return true;
                        }
                    }
                    None => {}
                }
            }
            i += 1;
        }
        false
    }

    pub(crate) fn do_release_write(&mut self, proc_id: ProcId, keys: &Vec<TensorKey>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::ReleaseWrite { proc_id, keys: *keys }),
    {
        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        let ghost pre = old(self).spec_view();
        // Every copy of the keys, at every location.
        let mut ids: Vec<TensorId> = Vec::new();
        let mut seen: DenseMap<TensorId, ()> = DenseMap::new();
        let locs = clone_vec_u32(&self.locations);
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.wf_struct(),
                self.spec_view() == pre,
                0 <= i <= keys@.len(),
                locs@ == self.locations@,
                seen.wf(),
                seen.dom_spec() =~= ids@.to_set(),
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                    pre.tensors.contains_key(x) && keys@.subrange(0, i as int).contains(x.0)),
            decreases keys@.len() - i,
        {
            let k = keys[i];
            let mut j: usize = 0;
            while j < locs.len()
                invariant
                    self.wf_struct(),
                    self.spec_view() == pre,
                    0 <= i < keys@.len(),
                    k == keys@[i as int],
                    0 <= j <= locs@.len(),
                    locs@ == self.locations@,
                    seen.wf(),
                    seen.dom_spec() =~= ids@.to_set(),
                    seq_unique(ids@),
                    forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                        pre.tensors.contains_key(x) && (keys@.subrange(0, i as int).contains(x.0)
                            || (x.0 == k && exists|m: int| 0 <= m < j && locs@[m] == x.1))),
                decreases locs@.len() - j,
            {
                let x = (k, locs[j]);
                proof {
                    assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
                    assert(seen.map_view().dom() =~= seen.dom_spec());
                }
                if self.tensors.contains_key(&x) && !seen.contains_key(&x) {
                    ids.push(x);
                    seen.insert(x, ());
                    proof {
                        assert(seen.map_view().dom() =~= seen.dom_spec());
                    }
                }
                proof {
                    assert forall|y: TensorId| #[trigger] ids@.contains(y) <==> (
                        pre.tensors.contains_key(y) && (keys@.subrange(0, i as int).contains(y.0)
                            || (y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1))) by {
                        if y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1 {
                            let m = choose|m: int| 0 <= m < j + 1 && locs@[m] == y.1;
                            if m == j {
                                assert(y == x);
                            }
                        }
                        if y == x && pre.tensors.contains_key(y) {
                            assert(locs@[j as int] == y.1);
                        }
                    };
                }
                j += 1;
            }
            proof {
                assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                assert forall|y: TensorId| #[trigger] ids@.contains(y) <==> (
                    pre.tensors.contains_key(y) && keys@.subrange(0, i + 1).contains(y.0)) by {
                    if pre.tensors.contains_key(y) && y.0 == k {
                        assert(self.locations@.contains(y.1));
                        let m = choose|m: int| 0 <= m < locs@.len() && locs@[m] == y.1;
                    }
                };
            }
            i += 1;
        }
        self.update_tensors(&ids, &TensorUpdate::Release { p: proc_id });
        self.respond(Done::Released);
        proof {
            let post = self.spec_view();
            assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
            assert(post.tensors =~= Map::new(
                pre.tensors.dom(),
                |id: (TensorKey, LocationId)| {
                    let t = pre.tensors[id];
                    if keys@.to_set().contains(id.0) && t.writer == Some(proc_id) {
                        SpecTensor { writer: None, wrote: t.wrote.remove(proc_id), ..t }
                    } else {
                        t
                    }
                })) by {
                assert forall|id: TensorId| #[trigger] pre.tensors.contains_key(id) implies
                    ids@.to_set().contains(id) == keys@.to_set().contains(id.0) by {
                    if keys@.to_set().contains(id.0) {
                        assert(keys@.contains(id.0));
                    }
                };
            };
            assert(spec_release_write(pre, post, proc_id, keys@.to_set()));
            lemma_step_get_or_promote_preserves(pre, post);
            lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
        }
    }
}

impl DeviceStorage {
    /// Adds location `l` to the locations the copies of a key are looked for at.
    pub(crate) fn ensure_location(&mut self, l: LocationId)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == old(self).spec_view(),
            final(self).locations@.contains(l),
            final(self).queued() == old(self).queued(),
            forall|m: LocationId| #[trigger] old(self).locations@.contains(m) ==> final(self).locations@.contains(m),
            final(self).tensors == old(self).tensors,
            final(self).storages == old(self).storages,
            final(self).retained == old(self).retained,
            final(self).refs == old(self).refs,
            final(self).bytes == old(self).bytes,
            final(self).pending == old(self).pending,
            final(self).next_storage == old(self).next_storage,
            final(self).procs@ == old(self).procs@,
            final(self).deployments@ == old(self).deployments@,
    {
        if !set_u32_contains(&self.locations, l) {
            set_u32_insert(&mut self.locations, l);
            proof {
                assert forall|m: LocationId| #[trigger] old(self).locations@.contains(m) implies self.locations@.contains(m) by {
                    assert(old(self).locations@.to_set().contains(m));
                    assert(self.locations@.to_set().contains(m));
                };
                assert(self.ledger_view_ok()) by {
                    assert forall|x: TensorId| #[trigger] tensors_view(self.tensors).contains_key(x) implies
                        self.locations@.contains(x.1) by {
                        assert(old(self).locations@.contains(x.1));
                    };
                };
                assert forall|g: LocationId| #[trigger] self.gpu_locations@.contains(g) implies self.locations@.contains(g) by {
                    assert(old(self).locations@.contains(g));
                };
                assert(self.locations@.to_set().contains(l));
            }
        }
    }

    /// Checks the puts `tensors` of `p`, of deployment `d`: each lies in an allocation `p` holds
    /// and has not put yet, at its location and within its observed size; no id repeats; an id
    /// that exists is a read-only copy of `d` put read-only again; an exclusive tensor is alone
    /// in its allocation. Returns the ids in order and the storages the puts name, each once.
    pub(crate) fn check_puts(&self, p: ProcId, d: DeploymentId, tensors: &Vec<Put>) -> (res: Result<(Vec<TensorId>, Vec<StorageId>), Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().procs.contains_key(p),
            d == self.spec_view().procs[p].identity.deployment,
        ensures
            match res {
                Ok((ids, named)) => puts_checked(self.spec_view(), p, d, tensors@, ids@, named@),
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
                    && sv.tensors[ids@[j]].publisher.0 == d),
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
        Ok((ids, named))
    }

    /// Puts tensor `x` of put `t` for `p` (retainer `ret`, publisher `(d, ep)`) in a ledger whose
    /// tensor `x` is as in `pre`: a new key lies in `t`'s storage; a read-only copy `p` does not
    /// see takes `t`'s storage, range and record, and the storage it left is returned; a copy `p`
    /// sees gains `ret` alone.
    pub(crate) fn put_tensor(
        &mut self,
        x: TensorId,
        t: &Put,
        p: ProcId,
        ret: Retainer,
        d: DeploymentId,
        ep: EpochId,
        Ghost(pre): Ghost<DeviceStorageSpec>,
    ) -> (vacated: Option<StorageId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().procs == pre.procs,
            old(self).spec_view().deployments == pre.deployments,
            old(self).spec_view().storages == pre.storages,
            pre.procs.contains_key(p),
            ret == pre.retainer_of(p),
            d == pre.procs[p].identity.deployment,
            ep == pre.procs[p].epoch,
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
                meta: clone_bytes(&t.meta),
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
            let ghost mid = *self;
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
            set_ret_insert(&mut rec.retainers, ret);
            let mut vacated: Option<StorageId> = None;
            if !seen_by {
                vacated = Some(rec.storage);
                rec.publisher = (d, ep);
                rec.storage = t.storage;
                rec.offset = t.offset;
                rec.len = t.len;
                rec.meta = clone_bytes(&t.meta);
            }
            proof {
                assert(rec.spec_view() =~~= put_tensor_value(pre, p, x, put_spec(*t)));
                assert(self.ledger_view_ok());
                assert(self.locations@.contains(x.1));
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
                    &&& (empty <==> members_view(self.storages)[s].is_empty())
                    &&& (empty <==> !holds_tensor(self.spec_view().tensors, s))
                }
                None => !self.spec_view().storages.contains_key(s),
            },
    {
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        match self.storages.get(&s) {
            Some(rec) => {
                let empty = rec.members.is_empty();
                proof {
                    let mem = members_view(self.storages);
                    let sv = self.spec_view();
                    assert(mem[s] == rec.members.dom_spec());
                    rec.members.lemma_wf_facts();
                    if empty {
                        assert(rec.members.dom_spec() =~= Set::<TensorId>::empty());
                        assert forall|x: TensorId| !(#[trigger] sv.tensors.contains_key(x) && sv.tensors[x].storage == s) by {
                            if sv.tensors.contains_key(x) && sv.tensors[x].storage == s {
                                assert(mem[sv.tensors[x].storage].contains(x));
                            }
                        };
                    } else {
                        let x = rec.members.keys_spec()[0];
                        assert(rec.members.dom_spec().contains(x));
                        assert(mem.contains_key(s) && mem[s].contains(x));
                        assert(sv.tensors.contains_key(x) && sv.tensors[x].storage == s);
                    }
                }
                Some((empty, rec.size))
            }
            None => None,
        }
    }

    pub(crate) fn do_put(&mut self, proc_id: ProcId, tensors: Vec<Put>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Put { proc_id, tensors }),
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
        let (ids, named) = match self.check_puts(proc_id, d, &tensors) {
            Ok(checked) => checked,
            Err(reason) => {
                self.refuse(reason);
                return;
            }
        };
        let ghost target = spec_put_storages(pre.storages, puts);
        proof {
            lemma_puts_view(pre, proc_id, d, given, ids@, named@);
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
                puts_checked(pre, proc_id, d, given, ids@, named@),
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
            let left = self.put_tensor(x, &tensors[k], proc_id, ret, d, ep, Ghost(pre));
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
            lemma_put_storages(pre, proc_id, d, given, ids@, named@, vacated@);
            assert(named@.subrange(0, 0).to_set() =~= Set::<StorageId>::empty());
        }
        // The allocations the puts name are retained from now on; one no tensor lies in goes.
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
                put_storages_facts(pre, puts, target, named@, vacated@),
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
                put_storages_facts(pre, puts, target, named@, vacated@),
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
            assert(spec_put(pre, post, proc_id, puts));
            lemma_step_put_preserves(pre, post, proc_id, puts);
            lemma_effects_released(pre, post, pre, rel, appended(old(self).queued(), self.queued()));
        }
    }
}

} // verus!
