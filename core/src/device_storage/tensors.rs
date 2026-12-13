//! The workers' steps on tensors: allocations, puts into them, mapping, retaining, promoting and
//! giving up write access. Each visits only the tensors and storages it names.

use vstd::prelude::*;

use crate::collections::DenseMap;

#[cfg(verus_keep_ghost)]
use super::actions::*;
use super::ledger::*;
use super::ops::*;
use super::retention::*;
use super::spec::*;
use super::types::*;

mod batch;
mod puts;

// The part's free items are proofs and specifications, which are erased outside Verus.
#[cfg(verus_keep_ghost)]
pub(crate) use batch::*;
#[cfg(verus_keep_ghost)]
pub(crate) use puts::*;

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
                vec_set_insert(&mut t.retainers, *ret);
                if matches!(t.access, TensorAccess::Private) {
                    match mode {
                        GetMode::Write => {
                            t.writer = Some(*p);
                            vec_set_remove(&mut t.standby, *p);
                            vec_set_insert(&mut t.wrote, *p);
                        }
                        GetMode::Standby => {
                            if t.writer != Some(*p) {
                                vec_set_insert(&mut t.standby, *p);
                            }
                        }
                        GetMode::Read => {}
                    }
                }
            }
            TensorUpdate::Promote { p } => {
                t.writer = Some(*p);
                vec_set_remove(&mut t.standby, *p);
                vec_set_insert(&mut t.wrote, *p);
            }
            TensorUpdate::Release { p } => {
                if t.writer == Some(*p) {
                    t.writer = None;
                    vec_set_remove(&mut t.wrote, *p);
                }
            }
            TensorUpdate::Retain { ret } => {
                vec_set_insert(&mut t.retainers, *ret);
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
    /// Applies `upd` to tensor `x` in place via `DenseMap::swap_val`, updating only the affected
    /// entries in `retained` / `refs` and emitting a single `changed` notification.
    fn update_tensor_in_place(&mut self, x: TensorId, upd: &TensorUpdate)
        requires
            old(self).wf_ledger(),
            tensors_view(old(self).tensors).contains_key(x),
        ensures
            final(self).wf_ledger(),
            tensors_view(final(self).tensors) =~= tensors_view(old(self).tensors).insert(
                x,
                upd.apply(tensors_view(old(self).tensors)[x]),
            ),
            storages_view(final(self).storages) =~= storages_view(old(self).storages),
            members_view(final(self).indexes.members) =~= members_view(old(self).indexes.members),
            final(self).indexes.pending == old(self).indexes.pending,
            final(self).next_storage == old(self).next_storage,
            final(self).same_small(old(self)),
    {
        let ghost pre = *old(self);
        proof {
            assert(pre.tensors.map_view().dom() =~= pre.tensors.dom_spec());
        }
        let idx = match self.tensors.find(&x) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let mut t = placeholder_tensor();
        self.tensors.swap_val(idx, &mut t);
        let ghost t0 = t;
        let old_writer = t.writer;
        let bit = access_bit_of(t.access);
        let s = t.storage;
        upd.apply_exec(&mut t);
        match upd {
            TensorUpdate::Retain { ret } => {
                retained_add(&mut self.indexes.retained, (*ret, bit), x);
            }
            TensorUpdate::Grant { p, ret, mode } => {
                retained_add(&mut self.indexes.retained, (*ret, bit), x);
                if matches!(t.access, TensorAccess::Private) {
                    match mode {
                        GetMode::Write => {
                            index_add(&mut self.indexes.refs, *p, x);
                            if let Some(ow) = old_writer {
                                if ow != *p
                                    && !vec_set_contains(&t.standby, ow)
                                    && !vec_set_contains(&t.wrote, ow)
                                {
                                    index_del(&mut self.indexes.refs, ow, x);
                                }
                            }
                        }
                        GetMode::Standby => {
                            if old_writer != Some(*p) {
                                index_add(&mut self.indexes.refs, *p, x);
                            }
                        }
                        GetMode::Read => {}
                    }
                }
            }
            TensorUpdate::Promote { p } => {
                index_add(&mut self.indexes.refs, *p, x);
                if let Some(ow) = old_writer {
                    if ow != *p
                        && !vec_set_contains(&t.standby, ow)
                        && !vec_set_contains(&t.wrote, ow)
                    {
                        index_del(&mut self.indexes.refs, ow, x);
                    }
                }
            }
            TensorUpdate::Release { p } => {
                if old_writer == Some(*p) && !vec_set_contains(&t.standby, *p) {
                    index_del(&mut self.indexes.refs, *p, x);
                }
            }
        }
        let ghost t1 = t;
        self.tensors.swap_val(idx, &mut t);
        proof {
            let tens0 = tensors_view(pre.tensors);
            let tens1 = tensors_view(self.tensors);
            assert(t0 == pre.tensors.map_view()[x]);
            assert(t0.spec_view() == tens0[x]);
            assert(t1.wf());
            assert(t1.spec_view() == upd.apply(tens0[x]));
            assert(self.tensors.map_view() =~= pre.tensors.map_view().insert(x, t1));
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            assert(tens1 =~= tens0.insert(x, t1.spec_view()));
            assert forall|y: TensorId| #[trigger] self.tensors.dom_spec().contains(y) implies self.tensors.map_view()[y].wf() by {};
            let stos = storages_view(self.storages);
            let mem = members_view(self.indexes.members);
            assert forall|y: TensorId| #[trigger] tens1.contains_key(y) implies {
                &&& stos.contains_key(tens1[y].storage)
                &&& mem[tens1[y].storage].contains(y)
                &&& self.devices.locations@.contains(y.1)
            } by {
                assert(tens0.contains_key(y));
            };
            assert forall|s2: StorageId, y: TensorId| #[trigger] mem[s2].contains(y) && mem.contains_key(s2) implies
                tens1.contains_key(y) && tens1[y].storage == s2 by {
                assert(tens0.contains_key(y));
            };
            assert forall|y: TensorId, r: Retainer| tens1.contains_key(y) && #[trigger] tens1[y].retainers.contains(r) implies
                index_has(retained_view(self.indexes.retained), (r, access_bit(tens1[y].access)), y) by {
                if y != x {
                    assert(tens0[y].retainers.contains(r));
                } else if !tens0[x].retainers.contains(r) {
                    assert(index_has(retained_view(self.indexes.retained), (r, bit), x));
                }
            };
            assert forall|k: (Retainer, u8), y: TensorId| #[trigger] index_has(retained_view(self.indexes.retained), k, y) implies
                tens1.contains_key(y) && tens1[y].retainers.contains(k.0) && access_bit(tens1[y].access) == k.1 by {
                if y != x {
                    assert(index_has(retained_view(pre.indexes.retained), k, y));
                } else if index_has(retained_view(pre.indexes.retained), k, x) {
                    assert(tens0[x].retainers.contains(k.0));
                    assert(tens1[x].retainers.contains(k.0));
                }
            };
            assert forall|y: TensorId, q: ProcId| tens1.contains_key(y) && #[trigger] tensor_refers(tens1[y], q) implies
                index_has(index_view(self.indexes.refs), q, y) by {
                if y != x {
                    assert(tensor_refers(tens0[y], q));
                } else if !tensor_refers(tens0[x], q) {
                    assert(index_has(index_view(self.indexes.refs), q, x));
                } else {
                    assert(index_has(index_view(pre.indexes.refs), q, x));
                }
            };
            assert forall|q: ProcId, y: TensorId| #[trigger] index_has(index_view(self.indexes.refs), q, y) implies
                tens1.contains_key(y) && tensor_refers(tens1[y], q) by {
                if y != x {
                    assert(index_has(index_view(pre.indexes.refs), q, y));
                } else if index_has(index_view(pre.indexes.refs), q, x) {
                    assert(tensor_refers(tens0[x], q));
                }
            };
        }
        self.changes.record(s);
    }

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
            self.update_tensor_in_place(x, upd);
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
        let locs = if at.len() == 0 { copy_vec(&self.devices.locations) } else { unique_vec(at) };
        proof {
            assert forall|x: TensorId| #[trigger] s.tensors.contains_key(x) && (at@.len() == 0 || at@.contains(x.1))
                implies locs@.contains(x.1) by {
                if at@.len() == 0 {
                    assert(self.devices.locations@.contains(x.1));
                } else {
                    assert(at@.to_set().contains(x.1));
                    assert(locs@.to_set().contains(x.1));
                }
            };
            assert(seq_unique(locs@)) by {
                if at.len() == 0 {
                    assert(locs@ =~= self.devices.locations@);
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
        post.worker_outside_bytes(d, g) == pre.worker_outside_bytes(d, g),
        post.worker_all_bytes(d, g) == pre.worker_all_bytes(d, g),
        post.ts_bytes(g) == pre.ts_bytes(g),
{
    lemma_res_unchanged_by_sto(pre, post, d, g);
}

/// Whether `id` is an exclusive tensor whose writer, another process than `p`, is not out yet:
/// its writer is a member of `WriteVictims(p, found)` once `found` holds `id`.
pub(crate) open spec fn blocks_write(s: DeviceStorageSpec, p: ProcId, id: TensorId) -> bool {
    &&& s.tensors.contains_key(id)
    &&& s.tensors[id].access == TensorAccess::Private
    &&& match s.tensors[id].writer {
        Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == RevocationState::Done),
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
            Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == RevocationState::Done),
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
        Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == RevocationState::Done),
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
        Some(w) => w != p && !(s.procs.contains_key(w) && s.procs[w].shoot == RevocationState::Done),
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
        members_view(m.indexes.members)[s].is_empty(),
{
    let mem = members_view(m.indexes.members);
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
/// state kept: its owner's storage bytes and the GPU's device usage at its location change by
/// the difference, and both its quota and the GPU's room hold when admitted.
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
        pre.device_room.contains_key(st.location) ==>
            pre.device_usage(st.location) - old_size + st.size <= pre.device_room[st.location],
    ensures
        spec_fits_at(post, st.owner, st.location),
        post.device_fits(st.location),
        post.storage_bytes(st.owner, st.location) + old_size == pre.storage_bytes(st.owner, st.location) + st.size,
        post.device_usage(st.location) + old_size == pre.device_usage(st.location) + st.size,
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
    assert forall|dd: DeploymentId| dd != d implies #[trigger] post.storage_bytes(dd, g) == pre.storage_bytes(dd, g) by {
        assert(post.storages_of(dd, g) =~= pre.storages_of(dd, g));
        lemma_set_sum_eq(
            post.storages_of(dd, g),
            pre.storages_of(dd, g),
            |t: StorageId| post.storages[t].size,
            |t: StorageId| pre.storages[t].size,
        );
    };
    lemma_device_usage_one_dep(pre, post, d, g, old_size, st.size);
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
        Output::AllocateBatch(ab) => batch_contains_storage(ab.storages@, t),
        _ => false,
    } by {
        assert(t == a.storage);
        assert(out[0] == Output::Allocate(a));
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

/// Proves an allocation step's invariant, effects, and `spec_take` from pure spec states.
proof fn lemma_do_allocate_step(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    d: DeploymentId,
    s: StorageId,
    location: LocationId,
    bytes: u64,
    tag: u64,
    q0: Seq<Output>,
    q1: Seq<Output>,
)
    requires
        pre.spec_inv(),
        pre.is_connected(proc_id),
        pre.is_held(proc_id),
        pre.procs[proc_id].identity.deployment == d,
        !pre.storages.contains_key(s),
        pre.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((d, location, e)) && pre.limits[(d, location, e)] > 0
                ==> pre.usage(d, location) + bytes <= pre.limits[(d, location, e)],
        pre.device_room.contains_key(location) ==>
            pre.device_usage(location) + bytes <= pre.device_room[location],
        post == (DeviceStorageSpec {
            storages: pre.storages.insert(s, SpecStorage {
                location,
                size: bytes as nat,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
                origin: None,
                derive: None,
            }),
            ..pre
        }),
        q1 == q0.push(Output::Allocate(Allocate { storage: s, location, bytes, tag })),
    ensures
        post.spec_inv(),
        grew(q0, q1),
        spec_effects(pre, post, appended(q0, q1)),
        spec_take(pre, post, Input::Allocate { proc_id, location, bytes, tag }),
{
    let st = SpecStorage {
        location,
        size: bytes as nat,
        owner: d,
        state: StorageState::Allocating(StorageHolder::Proc(proc_id)),
        origin: None,
        derive: None,
    };
    let out0 = Output::Allocate(Allocate { storage: s, location, bytes, tag });
    lemma_storage_fits(pre, post, s, st, 0);
    assert(spec_allocate(pre, post, proc_id, s, location, bytes as nat));
    lemma_step_allocate_preserves(pre, post, proc_id, s, location, bytes as nat);
    lemma_grew_refl(q0);
    lemma_grew_push(q0, q0, out0);
    let out = appended(q0, q1);
    assert(out =~= seq![out0]);
    lemma_effects_allocate(pre, post, out, Allocate { storage: s, location, bytes, tag });
    lemma_take_allocate(pre, post, proc_id, s, location, bytes, tag);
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
        if !vec_set_contains(&self.devices.gpu_locations, g) {
            return true;
        }
        let lim = match self.limit(d, g) {
            Some(l) => l,
            None => return true,
        };
        let usage = match self.usage_checked(d, g) {
            Some(u) => u,
            None => return false,
        };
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
        if !self.device_admits(location, 0, bytes) {
            self.refuse(Refusal::DeviceExceeded);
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
        self.add_storage(s, (location, bytes, d), StorageState::Allocating(StorageHolder::Proc(proc_id)), None, None);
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
            lemma_do_allocate_step(pre, post, proc_id, d, s, location, bytes, tag, q0, self.queued());
        }
    }

    /// Proves the refusal (unallocate) branch of `do_allocated` from pure spec states.
    proof fn lemma_do_allocated_refuse(
        pre: DeviceStorageSpec,
        post: DeviceStorageSpec,
        s: StorageId,
        holder: ProcId,
        rel: Seq<StorageId>,
        out: Seq<Output>,
    )
        requires
            pre.spec_inv(),
            pre.storages.contains_key(s),
            pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder)),
            forall|id: (TensorKey, LocationId)|
                #[trigger] pre.tensors.contains_key(id) ==> pre.tensors[id].storage != s,
            post.storages == pre.storages.remove(s),
            post == (DeviceStorageSpec { storages: post.storages, ..pre }),
            rel == seq![s],
            out.len() == 2,
            out[0] is Refused,
            match out[1] {
                Output::Release(r) => r.storages@ == rel,
                _ => false,
            },
        ensures
            post.spec_inv(),
            spec_unallocate(pre, post, s),
            spec_effects(pre, post, out),
    {
        assert(spec_unallocate(pre, post, s));
        lemma_step_unallocate_preserves(pre, post, s);
        assert(released_ok(pre, post, rel, 0)) by {
            assert(rel[0] == s);
            assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t) implies
                exists|i: int| 0 <= i < rel.len() && #[trigger] rel[i] == t by {
                assert(rel[0] == t);
            };
        };
        lemma_effects_released(pre, post, pre, rel, out);
    }

    /// Proves the grant branch of `do_allocated` from pure spec states.
    proof fn lemma_do_allocated_grant(
        pre: DeviceStorageSpec,
        post: DeviceStorageSpec,
        s: StorageId,
        holder: ProcId,
        owner: DeploymentId,
        location: LocationId,
        size: u64,
        observed: u64,
        q0: Seq<Output>,
        q1: Seq<Output>,
    )
        requires
            pre.spec_inv(),
            pre.storages.contains_key(s),
            pre.storages[s].location == location,
            pre.storages[s].owner == owner,
            pre.storages[s].size == size as nat,
            pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder)),
            pre.is_connected(holder),
            size <= observed,
            pre.gpu_locations.contains(location) ==> forall|e: EpochId|
                #[trigger] pre.limits.contains_key((owner, location, e))
                && pre.limits[(owner, location, e)] > 0
                    ==> pre.usage(owner, location) - size + observed <= pre.limits[(owner, location, e)],
            pre.device_room.contains_key(location) ==>
                pre.device_usage(location) - size + observed <= pre.device_room[location],
            post.storages == pre.storages.insert(
                s,
                SpecStorage {
                    size: observed as nat,
                    state: StorageState::Allocated(StorageHolder::Proc(holder)),
                    ..pre.storages[s]
                },
            ),
            post == (DeviceStorageSpec { storages: post.storages, ..pre }),
            q1 == q0.push(Output::Granting(Granting { storage: s, location, bytes: observed })),
        ensures
            post.spec_inv(),
            spec_allocated(pre, post, s, observed as nat),
            grew(q0, q1),
            spec_effects(pre, post, appended(q0, q1)),
    {
        let st = SpecStorage {
            size: observed as nat,
            state: StorageState::Allocated(StorageHolder::Proc(holder)),
            ..pre.storages[s]
        };
        lemma_storage_fits(pre, post, s, st, size as nat);
        assert(spec_allocated(pre, post, s, observed as nat));
        lemma_step_allocated_preserves(pre, post, s, observed as nat);
        let out0 = Output::Granting(Granting { storage: s, location, bytes: observed });
        lemma_grew_refl(q0);
        lemma_grew_push(q0, q0, out0);
        let out = appended(q0, q1);
        assert(out =~= seq![out0]);
        assert(post.storages.dom() =~= pre.storages.dom());
        lemma_effects_granting(pre, post, out, Granting { storage: s, location, bytes: observed });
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
        let ghost q0 = self.queued();
        proof {
            assert(pre.storages.contains_key(s));
            assert(pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(holder)));
            lemma_storage_bytes_member(pre, s);
            lemma_storage_device_member(pre, s);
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
                    assert(rel =~= seq![s]);
                    Self::lemma_do_allocated_refuse(pre, post, s, holder, rel, appended(q0, self.queued()));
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
                self.outputs.push_back(Output::Granting(Granting { storage: s, location, bytes: observed }));
                proof {
                    let post = self.spec_view();
                    let st = SpecStorage { size: observed as nat, state: StorageState::Allocated(StorageHolder::Proc(holder)), ..pre.storages[s] };
                    assert(post.storages =~= pre.storages.insert(s, st));
                    assert(post == (DeviceStorageSpec { storages: post.storages, ..pre }));
                    Self::lemma_do_allocated_grant(pre, post, s, holder, owner, location, size, observed, q0, self.queued());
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
            size as nat <= self.spec_view().device_usage(location),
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
                    &&& self.spec_view().device_room.contains_key(location) ==>
                        self.spec_view().device_usage(location) - size + observed <= self.spec_view().device_room[location]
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
                } else if !self.device_admits(location, size, observed) {
                    Some(Refusal::DeviceExceeded)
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
                        Some(idx) => matches!(self.procs[idx].1.shoot, RevocationState::Done),
                        None => false,
                    };
                    if done { None } else { Some(w) }
                }
                _ => None,
            };
            let ghost out0 = out@;
            match victim {
                Some(v) => vec_set_insert(&mut out, v),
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
                        |q: ProcId| if vs.contains(q) && pre.procs[q].shoot == RevocationState::None {
                            SpecProc { shoot: RevocationState::Killing, ..pre.procs[q] }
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
                        meta: copy_vec(&t.meta),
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

    /// The copies of `keys` at `at` (every location when empty) currently retained by `ret`,
    /// each once (`O(|keys| * |locs|)`).
    pub(crate) fn retained_named(
        &self,
        ret: Retainer,
        keys: &Vec<TensorKey>,
        at: &Vec<LocationId>,
    ) -> (res: Vec<TensorId>)
        requires
            self.wf_struct(),
        ensures
            seq_unique(res@),
            forall|x: TensorId| #[trigger] res@.contains(x) <==> (
                named_ids(self.spec_view(), keys@, at@).contains(x)
                && self.spec_view().tensors[x].retainers.contains(ret)),
    {
        let ghost s = self.spec_view();
        let locs = if at.len() == 0 { copy_vec(&self.devices.locations) } else { unique_vec(at) };
        proof {
            assert forall|x: TensorId| #[trigger] s.tensors.contains_key(x) && (at@.len() == 0 || at@.contains(x.1))
                implies locs@.contains(x.1) by {
                if at@.len() == 0 {
                    assert(self.devices.locations@.contains(x.1));
                } else {
                    assert(at@.to_set().contains(x.1));
                    assert(locs@.to_set().contains(x.1));
                }
            };
            assert(seq_unique(locs@)) by {
                if at.len() == 0 {
                    assert(locs@ =~= self.devices.locations@);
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
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.wf_struct(),
                s == self.spec_view(),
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
                    && named_ids(s, keys@, at@).contains(x)
                    && s.tensors[x].retainers.contains(ret)),
            decreases keys@.len() - i,
        {
            let k = keys[i];
            if !seen.contains_key(&k) {
                seen.insert(k, ());
                let mut j: usize = 0;
                while j < locs.len()
                    invariant
                        self.wf_struct(),
                        s == self.spec_view(),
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
                            && named_ids(s, keys@, at@).contains(x)
                            && s.tensors[x].retainers.contains(ret)),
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
                            if vec_set_contains(&t.retainers, ret) {
                                proof {
                                    assert(keys@.contains(k)) by { assert(keys@[i as int] == k); };
                                    assert(locs@.contains(x.1)) by { assert(locs@[j as int] == x.1); };
                                    assert(named_ids(s, keys@, at@).contains(x));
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
                            }
                        }
                        None => {}
                    }
                    proof {
                        assert forall|y: TensorId| #[trigger] found@.contains(y) <==> (
                            (keys@.subrange(0, i as int).contains(y.0)
                                || (y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1))
                            && named_ids(s, keys@, at@).contains(y)
                            && s.tensors[y].retainers.contains(ret)) by {
                            if y.0 == k && y.1 == locs@[j as int] && named_ids(s, keys@, at@).contains(y)
                                && s.tensors[y].retainers.contains(ret)
                            {
                                assert(y == x);
                            }
                        };
                    }
                    j += 1;
                }
                proof {
                    assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                    assert(seen.dom_spec() =~= keys@.subrange(0, i + 1).to_set());
                    assert forall|y: TensorId| #[trigger] found@.contains(y) <==> (
                        keys@.subrange(0, i + 1).contains(y.0)
                        && named_ids(s, keys@, at@).contains(y)
                        && s.tensors[y].retainers.contains(ret)) by {
                        if y.0 == k && named_ids(s, keys@, at@).contains(y) && s.tensors[y].retainers.contains(ret) {
                            assert(locs@.contains(y.1));
                            let m = choose|m: int| 0 <= m < locs@.len() && locs@[m] == y.1;
                            assert(0 <= m < j && locs@[m] == y.1);
                        }
                    };
                }
            } else {
                proof {
                    assert(keys@.subrange(0, i as int).contains(k)) by {
                        assert(keys@.subrange(0, i as int).to_set().contains(k));
                    };
                    assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                    assert(seen.dom_spec() =~= keys@.subrange(0, i + 1).to_set());
                }
            }
            i += 1;
        }
        proof {
            assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
        }
        found
    }

    pub(crate) fn do_unretain(&mut self, proc_id: ProcId, keys: &Vec<TensorKey>, at: &Vec<LocationId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Unretain { proc_id, keys: *keys, at: *at }),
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
        let targets = self.retained_named(ret, keys, at);
        let mut released: Vec<StorageId> = Vec::new();
        proof {
            assert(released_ok(pre, pre, released@, 0));
        }
        let count = self.drop_pairs(ret, &targets, &mut released);
        let ghost rel = released@;
        self.answer(Output::Done(Done::Retained { released: count }), released);
        proof {
            let post = self.spec_view();
            assert(spec_dropped(pre.tensors, post.tensors, gone_unretain(ret, named))) by {
                let p_sub = gone_unretain(ret, targets@.to_set());
                let p_full = gone_unretain(ret, named);
                assert forall|id: TensorId, r: Retainer|
                    pre.tensors.contains_key(id) && pre.tensors[id].retainers.contains(r)
                implies p_sub(id, pre.tensors[id], r) == p_full(id, pre.tensors[id], r) by {
                    if r == ret {
                        assert(targets@.contains(id) <==> (named.contains(id) && pre.tensors[id].retainers.contains(ret)));
                        assert(targets@.to_set().contains(id) <==> targets@.contains(id));
                    }
                };
                assert forall|id: TensorId| #[trigger] post.tensors.contains_key(id) implies {
                    &&& pre.tensors.contains_key(id)
                    &&& post.tensors[id] == SpecTensor { retainers: post.tensors[id].retainers, ..pre.tensors[id] }
                    &&& post.tensors[id].retainers =~= pre.tensors[id].retainers.filter(|r: Retainer| !p_full(id, pre.tensors[id], r))
                } by {
                    assert(post.tensors[id].retainers =~= pre.tensors[id].retainers.filter(|r: Retainer| !p_sub(id, pre.tensors[id], r)));
                };
                assert forall|id: TensorId| #[trigger] pre.tensors.contains_key(id) implies {
                    post.tensors.contains_key(id) <==>
                        !pre.tensors[id].retainers.filter(|r: Retainer| !p_full(id, pre.tensors[id], r)).is_empty()
                } by {
                    assert(pre.tensors[id].retainers.filter(|r: Retainer| !p_sub(id, pre.tensors[id], r))
                        =~= pre.tensors[id].retainers.filter(|r: Retainer| !p_full(id, pre.tensors[id], r)));
                };
            };
            assert(spec_unretain(pre, post, proc_id, named));
            lemma_step_unretain_preserves(pre, post, proc_id, named);
            lemma_effects_released(pre, post, pre, rel, appended(old(self).queued(), self.queued()));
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
                Some(t) => vec_set_contains(&t.standby, proc_id),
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
                    |q: ProcId| if vs.contains(q) && pre.procs[q].shoot == RevocationState::None {
                        SpecProc { shoot: RevocationState::Killing, ..pre.procs[q] }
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
                        Some(idx) => matches!(self.procs[idx].1.shoot, RevocationState::Done),
                        None => false,
                    };
                    if done { None } else { Some(w) }
                }
                _ => None,
            };
            let ghost out0 = out@;
            match victim {
                Some(v) => vec_set_insert(&mut out, v),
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
        // Every copy of the keys that `proc_id` currently writes, at every location.
        let mut ids: Vec<TensorId> = Vec::new();
        let mut seen: DenseMap<TensorId, ()> = DenseMap::new();
        let locs = copy_vec(&self.devices.locations);
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.wf_struct(),
                self.spec_view() == pre,
                0 <= i <= keys@.len(),
                locs@ == self.devices.locations@,
                seen.wf(),
                seen.dom_spec() =~= ids@.to_set(),
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                    pre.tensors.contains_key(x)
                    && pre.tensors[x].writer == Some(proc_id)
                    && keys@.subrange(0, i as int).contains(x.0)),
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
                    locs@ == self.devices.locations@,
                    seen.wf(),
                    seen.dom_spec() =~= ids@.to_set(),
                    seq_unique(ids@),
                    forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                        pre.tensors.contains_key(x)
                        && pre.tensors[x].writer == Some(proc_id)
                        && (keys@.subrange(0, i as int).contains(x.0)
                            || (x.0 == k && exists|m: int| 0 <= m < j && locs@[m] == x.1))),
                decreases locs@.len() - j,
            {
                let x = (k, locs[j]);
                proof {
                    assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
                    assert(seen.map_view().dom() =~= seen.dom_spec());
                }
                if let Some(t) = self.tensors.get(&x) {
                    if t.writer == Some(proc_id) && !seen.contains_key(&x) {
                        ids.push(x);
                        seen.insert(x, ());
                        proof {
                            assert(seen.map_view().dom() =~= seen.dom_spec());
                        }
                    }
                }
                proof {
                    assert forall|y: TensorId| #[trigger] ids@.contains(y) <==> (
                        pre.tensors.contains_key(y)
                        && pre.tensors[y].writer == Some(proc_id)
                        && (keys@.subrange(0, i as int).contains(y.0)
                            || (y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1))) by {
                        if y.0 == k && exists|m: int| 0 <= m < j + 1 && locs@[m] == y.1 {
                            let m = choose|m: int| 0 <= m < j + 1 && locs@[m] == y.1;
                            if m == j {
                                assert(y == x);
                            }
                        }
                        if y == x && pre.tensors.contains_key(y) && pre.tensors[y].writer == Some(proc_id) {
                            assert(locs@[j as int] == y.1);
                        }
                    };
                }
                j += 1;
            }
            proof {
                assert(keys@.subrange(0, i + 1) =~= keys@.subrange(0, i as int).push(k));
                assert forall|y: TensorId| #[trigger] ids@.contains(y) <==> (
                    pre.tensors.contains_key(y)
                    && pre.tensors[y].writer == Some(proc_id)
                    && keys@.subrange(0, i + 1).contains(y.0)) by {
                    if pre.tensors.contains_key(y) && pre.tensors[y].writer == Some(proc_id) && y.0 == k {
                        assert(self.devices.locations@.contains(y.1));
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
                    ids@.to_set().contains(id) == (keys@.to_set().contains(id.0) && pre.tensors[id].writer == Some(proc_id)) by {
                    if keys@.to_set().contains(id.0) && pre.tensors[id].writer == Some(proc_id) {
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

} // verus!
