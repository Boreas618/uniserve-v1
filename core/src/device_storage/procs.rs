//! The processes' steps: launching, connecting, closing, dying, being fenced, reserving, the
//! Transfer Server's reservations, and forgetting what nothing refers to.

use vstd::prelude::*;

use crate::collections::{DenseMap, vec_replace};
#[cfg(verus_keep_ghost)]
use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::actions::*;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::ops::*;
use super::queries::Quota;
use super::retention::*;
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// Tensor `t` once process `p` is out: it is no longer its writer, a standby or a past writer.
pub(crate) open spec fn unfence(t: SpecTensor, p: ProcId) -> SpecTensor {
    SpecTensor {
        writer: if t.writer == Some(p) { None } else { t.writer },
        standby: t.standby.remove(p),
        wrote: t.wrote.remove(p),
        ..t
    }
}

impl DeviceStorage {
    pub(crate) fn merge_disconnected_lost(
        procs: &Vec<(ProcId, ProcState)>,
        proc_id: ProcId,
        retainer: Retainer,
        old_res: &Vec<((LocationId, ItemId), u64)>,
        init_lost: Vec<((LocationId, ItemId), u64)>,
        _pre_procs: Ghost<Map<ProcId, SpecProc>>,
    ) -> (res: Vec<((LocationId, ItemId), u64)>)
        requires
            kv_unique(procs@),
            forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
            slot_map_wf(old_res@),
            slot_map_wf(init_lost@),
            _pre_procs@.dom() =~= kv_dom(procs@),
            forall|q: ProcId| _pre_procs@.contains_key(q) && q != proc_id ==>
                _pre_procs@[q] == kv_map(procs@)[q].spec_view(),
        ensures
            slot_map_wf(res@),
            forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(res@), slot) == {
                let another = exists|q: ProcId|
                    #[trigger] _pre_procs@.contains_key(q)
                    && q != proc_id
                    && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                    && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                    && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                let cur = map_slot_bytes(slot_map_view(init_lost@), slot);
                let old_b = map_slot_bytes(slot_map_view(old_res@), slot);
                if !item_outside(slot.1) && !another && old_b > cur { old_b } else { cur }
            },
    {
        let ghost pre_lost_view = slot_map_view(init_lost@);
        let mut new_lost_map = init_lost;
        let mut ri: usize = 0;
        while ri < old_res.len()
            invariant
                0 <= ri <= old_res@.len(),
                kv_unique(procs@),
                forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                slot_map_wf(old_res@),
                slot_map_wf(new_lost_map@),
                _pre_procs@.dom() =~= kv_dom(procs@),
                forall|q: ProcId| _pre_procs@.contains_key(q) && q != proc_id ==>
                    _pre_procs@[q] == kv_map(procs@)[q].spec_view(),
                forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(new_lost_map@), slot) == {
                    let another = exists|q: ProcId|
                        #[trigger] _pre_procs@.contains_key(q)
                        && q != proc_id
                        && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                        && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                        && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                    let cur = map_slot_bytes(pre_lost_view, slot);
                    if exists|m: int| 0 <= m < ri && (#[trigger] old_res@[m]).0 == slot {
                        let old_b = map_slot_bytes(slot_map_view(old_res@), slot);
                        if !item_outside(slot.1) && !another && old_b > cur { old_b } else { cur }
                    } else {
                        cur
                    }
                },
            decreases old_res@.len() - ri,
        {
            let (slot, bytes) = old_res[ri];
            let mut another_holds = false;
            let mut qi: usize = 0;
            while qi < procs.len()
                invariant
                    0 <= qi <= procs@.len(),
                    kv_unique(procs@),
                    forall|i: int| 0 <= i < procs@.len() ==> procs@[i].1.wf(),
                    another_holds <==> exists|j: int| 0 <= j < qi
                        && procs@[j].0 != proc_id
                        && procs@[j].1.lifecycle == ProcLifecycle::Connected
                        && (procs@[j].1.identity.deployment, procs@[j].1.identity.scope, procs@[j].1.epoch) == retainer
                        && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), slot) > 0,
                decreases procs@.len() - qi,
            {
                let qid = procs[qi].0;
                let qst = &procs[qi].1;
                if qid != proc_id
                    && matches!(qst.lifecycle, ProcLifecycle::Connected)
                    && qst.identity.deployment == retainer.0
                    && qst.identity.scope == retainer.1
                    && qst.epoch == retainer.2
                    && slot_map_get(&qst.reservations, slot) > 0
                {
                    another_holds = true;
                }
                qi += 1;
            }
            proof {
                lemma_kv_dom_finite(procs@);
                lemma_kv_dom_finite(old_res@);
                assert(another_holds <==> exists|q: ProcId|
                    #[trigger] _pre_procs@.contains_key(q)
                    && q != proc_id
                    && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                    && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                    && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0) by {
                    if another_holds {
                        let j = choose|j: int| 0 <= j < procs@.len()
                            && procs@[j].0 != proc_id
                            && procs@[j].1.lifecycle == ProcLifecycle::Connected
                            && (procs@[j].1.identity.deployment, procs@[j].1.identity.scope, procs@[j].1.epoch) == retainer
                            && map_slot_bytes(slot_map_view(procs@[j].1.reservations@), slot) > 0;
                        let q = procs@[j].0;
                        assert(_pre_procs@.contains_key(q));
                    }
                    if exists|q: ProcId|
                        #[trigger] _pre_procs@.contains_key(q)
                        && q != proc_id
                        && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                        && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                        && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0
                    {
                        let q = choose|q: ProcId|
                            #[trigger] _pre_procs@.contains_key(q)
                            && q != proc_id
                            && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                            && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                            && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                        let j = choose|j: int| 0 <= j < procs@.len() && procs@[j].0 == q;
                        assert(procs@[j].0 == q);
                    }
                };
                assert(forall|m: int| 0 <= m < ri ==> old_res@[m].0 != slot);
                assert(map_slot_bytes(slot_map_view(new_lost_map@), slot) == map_slot_bytes(pre_lost_view, slot));
                assert(map_slot_bytes(slot_map_view(old_res@), slot) == bytes as nat);
            }
            let ghost pre_map_view = slot_map_view(new_lost_map@);
            if !item_outside_exec(slot.1) && !another_holds {
                let cur = slot_map_get(&new_lost_map, slot);
                if bytes > cur {
                    slot_map_set(&mut new_lost_map, slot, bytes);
                }
            }
            proof {
                assert forall|sl: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(new_lost_map@), sl) == {
                    let another = exists|q: ProcId|
                        #[trigger] _pre_procs@.contains_key(q)
                        && q != proc_id
                        && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                        && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                        && map_slot_bytes(_pre_procs@[q].reservations, sl) > 0;
                    let cur = map_slot_bytes(pre_lost_view, sl);
                    if exists|m: int| 0 <= m < ri + 1 && (#[trigger] old_res@[m]).0 == sl {
                        let old_b = map_slot_bytes(slot_map_view(old_res@), sl);
                        if !item_outside(sl.1) && !another && old_b > cur { old_b } else { cur }
                    } else {
                        cur
                    }
                } by {
                    if sl == slot {
                        assert(old_res@[ri as int].0 == sl);
                    } else {
                        assert(map_slot_bytes(slot_map_view(new_lost_map@), sl) == map_slot_bytes(pre_map_view, sl));
                    }
                };
            }
            ri += 1;
        }
        proof {
            lemma_kv_dom_finite(old_res@);
            assert forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(new_lost_map@), slot) == {
                let another = exists|q: ProcId|
                    #[trigger] _pre_procs@.contains_key(q)
                    && q != proc_id
                    && _pre_procs@[q].lifecycle == ProcLifecycle::Connected
                    && (_pre_procs@[q].identity.deployment, _pre_procs@[q].identity.scope, _pre_procs@[q].epoch) == retainer
                    && map_slot_bytes(_pre_procs@[q].reservations, slot) > 0;
                let cur = map_slot_bytes(pre_lost_view, slot);
                let old_b = map_slot_bytes(slot_map_view(old_res@), slot);
                if !item_outside(slot.1) && !another && old_b > cur { old_b } else { cur }
            } by {
                if !(exists|m: int| 0 <= m < old_res@.len() && (#[trigger] old_res@[m]).0 == slot) {
                    assert(!slot_map_view(old_res@).contains_key(slot));
                    assert(map_slot_bytes(slot_map_view(old_res@), slot) == 0);
                }
            };
        }
        new_lost_map
    }


    /// Closes `proc_id`'s connection (`spec_close_proc`): what it reserved ends, kept for its
    /// relaunch where its epoch serves.
    // Proved in a solver process of its own: within the module's shared solver context its
    // query exceeds the default resource limit, while on its own it is proved well within it.
    #[verifier::spinoff_prover]
    pub(crate) fn close_proc(&mut self, proc_id: ProcId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            old(self).spec_view().is_connected(proc_id),
        ensures
            final(self).wf_struct(),
            final(self).spec_view().spec_inv(),
            spec_close_proc(old(self).spec_view(), final(self).spec_view(), proc_id),
            final(self).queued() == old(self).queued(),
    {
        // Every table this function edits keeps its keys unique and its map view through the
        // `lemma_kv_*` contracts, so `kv_unique` and `kv_map` pass through as facts per table.
        // Unfolded, the quadratic quantifier of `kv_unique` and the `choose` of each `kv_map`
        // instantiate against every table term of the query.
        hide(kv_unique);
        hide(kv_map);
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let st_id = self.procs[p_idx].1.identity;
        let st_ep = self.procs[p_idx].1.epoch;
        let retainer: Retainer = (st_id.deployment, st_id.scope, st_ep);
        let old_res = copy_vec(&self.procs[p_idx].1.reservations);
        self.procs[p_idx].1.lifecycle = ProcLifecycle::Closed;
        self.procs[p_idx].1.reservations = Vec::new();
        proof {
            assert(kv_unique(self.procs@[p_idx as int].1.reservations@)) by {
                reveal(kv_unique);
            };
            lemma_kv_field_update(old(self).procs@, self.procs@, p_idx as int);
        }

        let dep_holds_ep = match self.find_dep(retainer.0) {
            Some(d_idx) => vec_set_contains(&self.deployments[d_idx].1.epochs, retainer.2),
            None => false,
        };
        let keep = dep_holds_ep && !vec_set_contains(&self.weights_only, (retainer.0, retainer.2));
        let ghost mut final_lost_seq: Seq<((LocationId, ItemId), u64)> = Seq::empty();
        if keep {
            let init_lost: Vec<((LocationId, ItemId), u64)> = match self.find_lost(retainer) {
                Some(l_idx) => copy_vec(&self.lost[l_idx].1),
                None => Vec::new(),
            };
            proof {
                lemma_kv_dom_finite(old(self).procs@);
                lemma_kv_dom_finite(self.procs@);
            }
            let new_lost_map = Self::merge_disconnected_lost(
                &self.procs,
                proc_id,
                retainer,
                &old_res,
                init_lost,
                Ghost(old(self).spec_view().procs),
            );
            proof { final_lost_seq = new_lost_map@; }
            if !new_lost_map.is_empty() {
                match self.find_lost(retainer) {
                    Some(l_idx) => {
                        let ghost pre_l = self.lost@;
                        self.lost.set(l_idx, (retainer, new_lost_map));
                        proof { lemma_kv_update_at(pre_l, l_idx as int, new_lost_map); }
                    }
                    None => {
                        let ghost pre_l = self.lost@;
                        self.lost.push((retainer, new_lost_map));
                        proof {
                            lemma_kv_dom_finite(pre_l);
                            lemma_kv_push_fresh(pre_l, retainer, new_lost_map);
                        }
                    }
                }
            } else if let Some(l_idx) = self.find_lost(retainer) {
                let ghost pre_l = self.lost@;
                self.lost.remove(l_idx);
                proof { lemma_kv_remove_at(pre_l, l_idx as int); }
            }
        }
        proof {
            lemma_kv_dom_finite(old(self).procs@);
            lemma_kv_dom_finite(self.procs@);
            lemma_kv_dom_finite(old(self).lost@);
            lemma_kv_dom_finite(self.lost@);
            lemma_kv_dom_finite(old_res@);
            assert(slot_map_view(self.procs@[p_idx as int].1.reservations@) =~= Map::empty()) by {
                lemma_kv_dom_finite(self.procs@[p_idx as int].1.reservations@);
            };
            assert(self.spec_view().procs =~= old(self).spec_view().procs.insert(
                proc_id,
                SpecProc { lifecycle: ProcLifecycle::Closed, reservations: Map::empty(), ..old(self).spec_view().procs[proc_id] },
            ));
            assert(spec_close_proc(old(self).spec_view(), self.spec_view(), proc_id)) by {
                let pre_s = old(self).spec_view();
                let post_s = self.spec_view();
                lemma_kv_dom_finite(old(self).deployments@);
                assert(keep == (pre_s.dep_of(retainer.0).epochs.contains(retainer.2)
                    && !pre_s.weights_only.contains((retainer.0, retainer.2))));
                assert(post_s.tasks =~= Map::new(
                    pre_s.tasks.dom(),
                    |t: u64| if pre_s.tasks[t].owner_proc == Some(proc_id)
                        && (pre_s.tasks[t].st == SpecTaskState::Run || pre_s.tasks[t].st == SpecTaskState::Lost)
                    {
                        SpecTask { cancel: true, ..pre_s.tasks[t] }
                    } else {
                        pre_s.tasks[t]
                    }));
                let st = pre_s.procs[proc_id];
                let old_lost = if pre_s.lost.contains_key(retainer) { pre_s.lost[retainer] } else { Map::empty() };
                let expected = spec_disconnect_lost_entry(pre_s, proc_id);
                if keep {
                    assert(slot_map_view(final_lost_seq) =~= expected) by {
                        assert forall|sl: (LocationId, ItemId)|
                            slot_map_view(final_lost_seq).contains_key(sl) <==> expected.contains_key(sl)
                        by {
                            let v = map_slot_bytes(slot_map_view(final_lost_seq), sl);
                            assert(v == spec_disconnect_lost_slot(pre_s, proc_id, sl));
                            if slot_map_view(final_lost_seq).contains_key(sl) {
                                assert(v > 0) by {
                                    lemma_kv_dom_finite(final_lost_seq);
                                    let _ = super::image::lemma_kv_index(final_lost_seq, sl);
                                };
                                assert(old_lost.dom().contains(sl) || st.reservations.dom().contains(sl));
                            }
                            if expected.contains_key(sl) {
                                assert(v > 0);
                            }
                        };
                        assert forall|sl: (LocationId, ItemId)| expected.contains_key(sl) implies
                            slot_map_view(final_lost_seq)[sl] == expected[sl]
                        by {
                            assert(map_slot_bytes(slot_map_view(final_lost_seq), sl) == spec_disconnect_lost_slot(pre_s, proc_id, sl));
                        };
                    };
                    if expected.dom().is_empty() {
                        assert(final_lost_seq.len() == 0) by {
                            if final_lost_seq.len() > 0 {
                                lemma_kv_dom_finite(final_lost_seq);
                                assert(slot_map_view(final_lost_seq).contains_key(final_lost_seq[0].0));
                            }
                        };
                        assert(!post_s.lost.contains_key(retainer));
                        assert(post_s.lost =~= pre_s.lost.remove(retainer));
                    } else {
                        assert(final_lost_seq.len() > 0) by {
                            let sl = expected.dom().choose();
                            assert(slot_map_view(final_lost_seq).contains_key(sl));
                        };
                        assert(post_s.lost.contains_key(retainer));
                        assert(post_s.lost[retainer] =~= expected);
                        assert(post_s.lost =~= pre_s.lost.insert(retainer, expected));
                    }
                } else {
                    assert(post_s.lost == pre_s.lost);
                }
            };
            lemma_step_close_preserves(old(self).spec_view(), self.spec_view(), proc_id);
        }
    }


    pub(crate) fn apply_slot_vec(
        base: &Vec<((LocationId, ItemId), u64)>,
        gpu: LocationId,
        items: &Vec<(ItemId, u64)>,
    ) -> (res: Vec<((LocationId, ItemId), u64)>)
        requires
            slot_map_wf(base@),
            kv_unique(items@),
        ensures
            slot_map_wf(res@),
            slot_map_view(res@) =~= apply_slot_updates(slot_map_view(base@), gpu, item_map_nat_view(items@)),
    {
        let mut out = copy_vec(base);
        let mut i: usize = 0;
        while i < items.len()
            invariant
                0 <= i <= items@.len(),
                slot_map_wf(base@),
                kv_unique(items@),
                slot_map_wf(out@),
                forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(out@), slot) == (
                    if slot.0 == gpu && exists|j: int| 0 <= j < i && (#[trigger] items@[j]).0 == slot.1 {
                        let j = choose|j: int| 0 <= j < i && items@[j].0 == slot.1;
                        items@[j].1 as nat
                    } else {
                        map_slot_bytes(slot_map_view(base@), slot)
                    }
                ),
            decreases items@.len() - i,
        {
            let (it, b) = items[i];
            let ghost pre_out_view = slot_map_view(out@);
            slot_map_set(&mut out, (gpu, it), b);
            proof {
                assert forall|slot: (LocationId, ItemId)| #[trigger] map_slot_bytes(slot_map_view(out@), slot) == (
                    if slot.0 == gpu && exists|j: int| 0 <= j < i + 1 && (#[trigger] items@[j]).0 == slot.1 {
                        let j = choose|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1;
                        items@[j].1 as nat
                    } else {
                        map_slot_bytes(slot_map_view(base@), slot)
                    }
                ) by {
                    if slot == (gpu, it) {
                        assert(items@[i as int].0 == slot.1);
                        let j = choose|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1;
                        assert(j == i as int);
                    } else {
                        assert(map_slot_bytes(slot_map_view(out@), slot) == map_slot_bytes(pre_out_view, slot));
                        if slot.0 == gpu && exists|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1 {
                            let j1 = choose|j: int| 0 <= j < i + 1 && items@[j].0 == slot.1;
                            assert(j1 < i as int);
                            let j2 = choose|j: int| 0 <= j < i && items@[j].0 == slot.1;
                            assert(j1 == j2);
                        }
                    }
                };
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(base@);
            lemma_kv_dom_finite(items@);
            lemma_kv_dom_finite(out@);
            let target = apply_slot_updates(slot_map_view(base@), gpu, item_map_nat_view(items@));
            assert(slot_map_view(out@).dom() =~= target.dom()) by {
                assert forall|slot: (LocationId, ItemId)|
                    slot_map_view(out@).contains_key(slot) <==> target.contains_key(slot)
                by {
                    if slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1) {
                        let j = choose|j: int| 0 <= j < items@.len() && items@[j].0 == slot.1;
                        assert(map_slot_bytes(slot_map_view(out@), slot) == items@[j].1 as nat);
                        assert(item_map_nat_view(items@).dom().map(|x: ItemId| (gpu, x)).contains(slot));
                    }
                };
            };
            assert forall|slot: (LocationId, ItemId)| target.contains_key(slot) implies
                slot_map_view(out@)[slot] == target[slot]
            by {
                if slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1) {
                    let j = choose|j: int| 0 <= j < items@.len() && items@[j].0 == slot.1;
                    assert(map_slot_bytes(slot_map_view(out@), slot) == items@[j].1 as nat);
                } else {
                    assert(!(slot.0 == gpu && exists|j: int| 0 <= j < items@.len() && items@[j].0 == slot.1));
                    assert(map_slot_bytes(slot_map_view(out@), slot) == map_slot_bytes(slot_map_view(base@), slot));
                }
            };
        }
        out
    }

    /// Filters `src` to keep only slots not updated on `gpu` by `items`.
    fn filter_lost_slots(
        src: &Vec<((LocationId, ItemId), u64)>,
        gpu: LocationId,
        items: &Vec<(ItemId, u64)>,
    ) -> (res: Vec<((LocationId, ItemId), u64)>)
        requires
            slot_map_wf(src@),
            kv_unique(items@),
        ensures
            slot_map_wf(res@),
            slot_map_view(res@) =~= spec_reserve_lost_kept(slot_map_view(src@), gpu, item_map_nat_view(items@)),
    {
        let mut kept: Vec<((LocationId, ItemId), u64)> = Vec::new();
        let mut si: usize = 0;
        while si < src.len()
            invariant
                0 <= si <= src@.len(),
                slot_map_wf(src@),
                kv_unique(items@),
                slot_map_wf(kept@),
                forall|slot: (LocationId, ItemId)| kv_dom(kept@).contains(slot) <==> (
                    exists|m: int| 0 <= m < si && src@[m].0 == slot
                        && !(slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1))
                ),
                forall|slot: (LocationId, ItemId)| kv_dom(kept@).contains(slot) ==>
                    kv_map(kept@)[slot] == kv_map(src@)[slot],
            decreases src@.len() - si,
        {
            let (slot, b) = src[si];
            let mut in_items = false;
            let mut ii: usize = 0;
            while ii < items.len() && !in_items
                invariant
                    0 <= ii <= items@.len(),
                    !in_items ==> forall|m: int| 0 <= m < ii ==> items@[m].0 != slot.1,
                    in_items ==> exists|m: int| 0 <= m < items@.len() && items@[m].0 == slot.1,
                decreases items@.len() - ii,
            {
                if items[ii].0 == slot.1 {
                    in_items = true;
                }
                ii += 1;
            }
            proof {
                lemma_kv_dom_finite(items@);
                if in_items {
                    let m = choose|m: int| 0 <= m < items@.len() && items@[m].0 == slot.1;
                    assert(kv_dom(items@).contains(slot.1));
                }
                if item_map_nat_view(items@).contains_key(slot.1) {
                    let m = choose|m: int| 0 <= m < items@.len() && items@[m].0 == slot.1;
                    assert(in_items);
                }
                assert(in_items <==> item_map_nat_view(items@).contains_key(slot.1));
            }
            if !(slot.0 == gpu && in_items) {
                proof {
                    lemma_kv_dom_finite(kept@);
                    lemma_kv_dom_finite(src@);
                    assert(!kv_dom(kept@).contains(slot));
                }
                let ghost pre_ks = kept@;
                kept.push((slot, b));
                proof { lemma_kv_push_fresh(pre_ks, slot, b); }
            }
            si += 1;
        }
        proof {
            lemma_kv_dom_finite(src@);
            lemma_kv_dom_finite(kept@);
            let target = spec_reserve_lost_kept(slot_map_view(src@), gpu, item_map_nat_view(items@));
            assert(slot_map_view(kept@) =~= target) by {
                assert forall|slot: (LocationId, ItemId)|
                    slot_map_view(kept@).contains_key(slot) <==> target.contains_key(slot)
                by {
                    if slot_map_view(kept@).contains_key(slot) {
                        assert(kv_dom(kept@).contains(slot));
                        let m = choose|m: int| 0 <= m < src@.len() && src@[m].0 == slot
                            && !(slot.0 == gpu && item_map_nat_view(items@).contains_key(slot.1));
                        assert(kv_dom(src@).contains(slot));
                    }
                    if target.contains_key(slot) {
                        assert(kv_dom(src@).contains(slot));
                        let m = choose|m: int| 0 <= m < src@.len() && src@[m].0 == slot;
                        assert(kv_dom(kept@).contains(slot));
                    }
                };
            };
        }
        kept
    }

    /// Sets or updates `(d, gpu, ep) -> nv` in `self.limits` in place without cloning the vector.
    fn set_limit_in_place(&mut self, d: DeploymentId, gpu: LocationId, ep: EpochId, nv: u64)
        requires
            old(self).wf_struct(),
            nv > 0,
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                limits: old(self).spec_view().limits.insert((d, gpu, ep), nv as nat),
                ..old(self).spec_view()
            }),
            final(self).queued() == old(self).queued(),
            final(self).procs@ == old(self).procs@,
            final(self).lost@ == old(self).lost@,
            final(self).weights_only@ == old(self).weights_only@,
    {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.limits.len() && found.is_none()
            invariant
                0 <= i <= self.limits@.len(),
                found is None ==> forall|j: int| 0 <= j < i ==> self.limits@[j].0 != (d, gpu, ep),
                found is Some ==> {
                    let idx = found.unwrap() as int;
                    0 <= idx < self.limits@.len() && self.limits@[idx].0 == (d, gpu, ep)
                },
            decreases self.limits@.len() - i,
        {
            let k = self.limits[i].0;
            if k.0 == d && k.1 == gpu && k.2 == ep {
                found = Some(i);
            }
            i += 1;
        }
        let ghost pre_l = self.limits@;
        match found {
            Some(idx) => {
                let _ = vec_replace(&mut self.limits, idx, ((d, gpu, ep), nv));
                proof {
                    lemma_kv_update_at(pre_l, idx as int, nv);
                    lemma_kv_dom_finite(pre_l);
                    lemma_kv_dom_finite(self.limits@);
                    assert forall|j: int| 0 <= j < self.limits@.len() implies self.limits@[j].1 > 0 by {
                        if j != idx as int {
                            assert(self.limits@[j] == old(self).limits@[j]);
                            assert(old(self).limits@[j].1 > 0);
                        } else {
                            assert(self.limits@[j] == ((d, gpu, ep), nv));
                            assert(nv > 0);
                        }
                    };
                    assert(self.spec_view().limits =~= old(self).spec_view().limits.insert((d, gpu, ep), nv as nat));
                }
            }
            None => {
                proof { lemma_kv_dom_finite(pre_l); }
                self.limits.push(((d, gpu, ep), nv));
                proof {
                    lemma_kv_push_fresh(pre_l, (d, gpu, ep), nv);
                    lemma_kv_dom_finite(self.limits@);
                    assert(self.spec_view().limits =~= old(self).spec_view().limits.insert((d, gpu, ep), nv as nat));
                }
            }
        }
    }

    pub(crate) fn has_positive_item(items: &Vec<(ItemId, u64)>) -> (res: bool)
        requires
            kv_unique(items@),
        ensures
            res <==> exists|it: ItemId|
                #[trigger] item_map_nat_view(items@).contains_key(it)
                && item_map_nat_view(items@)[it] > 0,
    {
        let mut any_pos = false;
        let mut ii: usize = 0;
        while ii < items.len()
            invariant
                0 <= ii <= items@.len(),
                any_pos <==> exists|m: int| 0 <= m < ii && items@[m].1 > 0,
            decreases items@.len() - ii,
        {
            if items[ii].1 > 0 {
                any_pos = true;
            }
            ii += 1;
        }
        proof {
            lemma_kv_dom_finite(items@);
            let g_items = item_map_nat_view(items@);
            if any_pos {
                let m = choose|m: int| 0 <= m < items@.len() && items@[m].1 > 0;
                assert(g_items.contains_key(items@[m].0) && g_items[items@[m].0] == items@[m].1 as nat);
            }
            if exists|it: ItemId| #[trigger] g_items.contains_key(it) && g_items[it] > 0 {
                let it = choose|it: ItemId| #[trigger] g_items.contains_key(it) && g_items[it] > 0;
                let m = choose|m: int| 0 <= m < items@.len() && items@[m].0 == it;
                assert(items@[m].1 > 0);
            }
        }
        any_pos
    }


    /// Proves a `Reserve` step's invariant and effects from pure spec states.
    proof fn lemma_do_reserve_step(
        pre_s: DeviceStorageSpec,
        cand_spec: DeviceStorageSpec,
        post_s: DeviceStorageSpec,
        proc_id: ProcId,
        d: DeploymentId,
        gpu: LocationId,
        g_lim: Option<nat>,
        g_items: Map<ItemId, nat>,
        out: Seq<Output>,
    )
        requires
            pre_s.spec_inv(),
            pre_s.is_connected(proc_id),
            pre_s.is_current(proc_id),
            pre_s.procs[proc_id].identity.deployment == d,
            cand_spec.proc_inv(),
            cand_spec.dep_and_quota_inv(),
            cand_spec.storages == pre_s.storages,
            cand_spec.ts == pre_s.ts,
            cand_spec.device_room == pre_s.device_room,
            cand_spec.outside_limits == pre_s.outside_limits,
            cand_spec.fits(d, gpu),
            cand_spec.outside_fits(d, gpu),
            cand_spec.device_fits(gpu),
            post_s == (DeviceStorageSpec {
                limits: cand_spec.limits,
                procs: cand_spec.procs,
                lost: cand_spec.lost,
                weights_only: if exists|it: ItemId| #[trigger] g_items.contains_key(it) && g_items[it] > 0 {
                    pre_s.weights_only.remove((d, pre_s.procs[proc_id].epoch))
                } else {
                    pre_s.weights_only
                },
                ..pre_s
            }),
            cand_spec.limits == match g_lim {
                Some(lim) if lim > 0 => pre_s.limits.insert((d, gpu, pre_s.procs[proc_id].epoch), lim),
                _ => pre_s.limits,
            },
            cand_spec.procs == pre_s.procs.insert(
                proc_id,
                SpecProc {
                    reservations: apply_slot_updates(pre_s.procs[proc_id].reservations, gpu, g_items),
                    ..pre_s.procs[proc_id]
                },
            ),
            cand_spec.lost == {
                let ret = pre_s.retainer_of(proc_id);
                if pre_s.lost.contains_key(ret) {
                    let kept = spec_reserve_lost_kept(pre_s.lost[ret], gpu, g_items);
                    if kept.dom().is_empty() { pre_s.lost.remove(ret) } else { pre_s.lost.insert(ret, kept) }
                } else {
                    pre_s.lost
                }
            },
            responses_only(out),
        ensures
            post_s.spec_inv(),
            spec_reserve(pre_s, post_s, proc_id, gpu, g_lim, g_items),
            spec_effects(pre_s, post_s, out),
    {
        assert(post_s.proc_inv());
        assert(post_s.dep_and_quota_inv());
        assert(post_s.usage(d, gpu) == cand_spec.usage(d, gpu)
            && post_s.worker_outside_bytes(d, gpu) <= cand_spec.worker_outside_bytes(d, gpu)) by {
            assert(post_s.storages_of(d, gpu) =~= cand_spec.storages_of(d, gpu));
            assert forall|sc: ScopeId, e0: EpochId, it: ItemId|
                post_s.worker_res_values(d, gpu, sc, e0, it) =~= cand_spec.worker_res_values(d, gpu, sc, e0, it)
            by {};
            lemma_same_usage_if_same_res_and_sto(cand_spec, post_s, d, gpu);
        };
        assert(post_s.fits(d, gpu));
        assert(post_s.outside_limits == cand_spec.outside_limits);
        assert(post_s.outside_fits(d, gpu));
        lemma_same_device_usage(cand_spec, post_s, gpu);
        assert(post_s.device_fits(gpu));
        assert(spec_reserve(pre_s, post_s, proc_id, gpu, g_lim, g_items));
        lemma_step_reserve_preserves(pre_s, post_s, proc_id, gpu, g_lim, g_items);
        lemma_effects_quiet(pre_s, post_s, out);
    }

    /// Checks the deployment quota and calibrated GPU room for a candidate worker reservation
    /// using read-only overrides without cloning `limits`, `procs`, or `lost`.
    fn reserve_admits(
        &self,
        d: DeploymentId,
        gpu: LocationId,
        lim_ov: Option<(EpochId, u64)>,
        proc_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        lost_ov: Option<&(usize, Vec<((LocationId, ItemId), u64)>)>,
        cand_spec: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            match lim_ov {
                Some((_, nv)) => nv > 0,
                None => true,
            },
            Self::proc_ov_wf(self.procs@, Self::ov_view(proc_ov)),
            Self::lost_ov_wf(self.lost@, Self::ov_view(lost_ov)),
            cand_spec@ == (DeviceStorageSpec {
                limits: match lim_ov {
                    Some((ep, nv)) => self.spec_view().limits.insert((d, gpu, ep), nv as nat),
                    None => self.spec_view().limits,
                },
                procs: Self::spec_procs_with_ov(self.procs@, Self::ov_view(proc_ov)),
                lost: Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ov)),
                ..self.spec_view()
            }),
            cand_spec@.proc_inv(),
            cand_spec@.dep_and_quota_inv(),
        ensures
            res is None ==> cand_spec@.fits(d, gpu) && cand_spec@.outside_fits(d, gpu) && cand_spec@.device_fits(gpu),
    {
        if let Some(lim) = Self::limit_with_override(&self.limits, d, gpu, lim_ov) {
            match self.usage_checked_with(d, gpu, proc_ov, lost_ov, &self.ts_reservations, cand_spec) {
                Some(u1) if u1 <= lim => {}
                _ => return Some(Refusal::QuotaExceeded),
            }
        }
        if let Some(out_lim) = self.outside_limit_of(d, gpu) {
            match self.worker_outside_bytes_checked(proc_ov, lost_ov, cand_spec, d, gpu) {
                Some(out1) if out1 <= out_lim => {}
                _ => return Some(Refusal::OutsideExceeded),
            }
        }
        if let Some(room) = self.room_of(gpu) {
            match self.device_usage_checked_with(gpu, proc_ov, lost_ov, &self.ts_reservations, cand_spec) {
                Some(du1) if du1 <= room => {}
                _ => return Some(Refusal::DeviceExceeded),
            }
        }
        proof {
            lemma_kv_dom_finite(self.limits@);
            let lm = Self::spec_limits_with_ov(self.limits@, d, gpu, lim_ov);
            assert(cand_spec@.fits(d, gpu)) by {
                assert forall|e: EpochId|
                    #[trigger] cand_spec@.limits.contains_key((d, gpu, e))
                    && cand_spec@.limits[(d, gpu, e)] > 0
                implies cand_spec@.usage(d, gpu) <= cand_spec@.limits[(d, gpu, e)] by {
                    assert(lm.contains_key((d, gpu, e)));
                    assert(lm[(d, gpu, e)] as nat == cand_spec@.limits[(d, gpu, e)]);
                };
            };
        }
        None
    }

    /// Commits an already-admitted worker reservation to `limits`, `procs`, `lost`, and
    /// `weights_only` in place without cloning the tables.
    fn commit_reserve_in_place(
        &mut self,
        p_idx: usize,
        d: DeploymentId,
        gpu: LocationId,
        ep: EpochId,
        retainer: Retainer,
        lim_ov: Option<(EpochId, u64)>,
        new_res: Vec<((LocationId, ItemId), u64)>,
        lost_ov: Option<(usize, Vec<((LocationId, ItemId), u64)>)>,
        any_pos: bool,
    )
        requires
            old(self).wf_struct(),
            (p_idx as int) < old(self).procs@.len(),
            slot_map_wf(new_res@),
            match lim_ov {
                Some((_, nv)) => nv > 0,
                None => true,
            },
            match lost_ov {
                Some((li, slots)) => (li as int) < old(self).lost@.len()
                    && old(self).lost@[li as int].0 == retainer
                    && slot_map_wf(slots@),
                None => true,
            },
        ensures
            final(self).wf_struct(),
            final(self).queued() == old(self).queued(),
            final(self).spec_view() == (DeviceStorageSpec {
                limits: match lim_ov {
                    Some((ov_ep, nv)) => old(self).spec_view().limits.insert((d, gpu, ov_ep), nv as nat),
                    None => old(self).spec_view().limits,
                },
                procs: Self::spec_procs_with_ov(old(self).procs@, Some((p_idx, new_res@))),
                lost: Self::spec_lost_with_ov(
                    old(self).lost@,
                    match lost_ov {
                        Some((li, slots)) => Some((li, slots@)),
                        None => None,
                    },
                ),
                weights_only: if any_pos {
                    old(self).spec_view().weights_only.remove((d, ep))
                } else {
                    old(self).spec_view().weights_only
                },
                ..old(self).spec_view()
            }),
    {
        if let Some((ov_ep, nv)) = lim_ov {
            self.set_limit_in_place(d, gpu, ov_ep, nv);
        }
        let ghost pre_procs = self.procs@;
        self.procs[p_idx].1.reservations = new_res;
        proof {
            lemma_kv_field_update(pre_procs, self.procs@, p_idx as int);
            lemma_kv_dom_finite(pre_procs);
            lemma_kv_dom_finite(self.procs@);
            assert(self.spec_view().procs =~= Self::spec_procs_with_ov(old(self).procs@, Some((p_idx, new_res@))));
        }
        if let Some((li, kept_slots)) = lost_ov {
            let ghost pre_l = self.lost@;
            if kept_slots.is_empty() {
                self.lost.remove(li);
                proof {
                    lemma_kv_remove_at(pre_l, li as int);
                    lemma_kv_dom_finite(pre_l);
                    lemma_kv_dom_finite(self.lost@);
                    assert(self.spec_view().lost =~= Self::spec_lost_with_ov(old(self).lost@, Some((li, kept_slots@))));
                }
            } else {
                let _ = vec_replace(&mut self.lost, li, (retainer, kept_slots));
                proof {
                    lemma_kv_update_at(pre_l, li as int, kept_slots);
                    lemma_kv_dom_finite(pre_l);
                    lemma_kv_dom_finite(self.lost@);
                    assert forall|j: int| 0 <= j < self.lost@.len() implies
                        slot_map_wf(self.lost@[j].1@) && self.lost@[j].1@.len() > 0
                    by {
                        if j != li as int {
                            assert(self.lost@[j] == pre_l[j]);
                        }
                    };
                    assert(self.spec_view().lost =~= Self::spec_lost_with_ov(old(self).lost@, Some((li, kept_slots@))));
                }
            }
        }
        if any_pos {
            vec_set_remove(&mut self.weights_only, (d, ep));
        }
        proof {
            assert(self.spec_view() =~~= DeviceStorageSpec {
                limits: self.spec_view().limits,
                procs: self.spec_view().procs,
                lost: self.spec_view().lost,
                weights_only: self.spec_view().weights_only,
                ..old(self).spec_view()
            });
        }
    }

    pub(crate) fn do_reserve(
        &mut self,
        proc_id: ProcId,
        gpu: LocationId,
        limit: Option<u64>,
        items_in: &Vec<(ItemId, u64)>,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Reserve { proc_id, gpu, limit, items: *items_in }),
    {
        if !keys_unique(items_in) {
            self.refuse(Refusal::Repeated);
            return;
        }
        let ghost g_items = item_map_nat_view(items_in@);
        let ghost g_lim = match limit { Some(v) => Some(v as nat), None => None };

        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        if !self.is_current(proc_id) {
            self.refuse(Refusal::StaleClaim);
            return;
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let scope = self.procs[p_idx].1.identity.scope;
        let ep = self.procs[p_idx].1.epoch;
        let retainer: Retainer = (d, scope, ep);

        let lim_ov: Option<(EpochId, u64)> = match limit {
            Some(nv) if nv > 0 => Some((ep, nv)),
            _ => None,
        };
        let proc_ov = (p_idx, Self::apply_slot_vec(&self.procs[p_idx].1.reservations, gpu, items_in));
        let l_idx = self.find_lost(retainer);
        let lost_ov: Option<(usize, Vec<((LocationId, ItemId), u64)>)> = match l_idx {
            Some(li) => Some((li, Self::filter_lost_slots(&self.lost[li].1, gpu, items_in))),
            None => None,
        };
        let lost_ref = match &lost_ov {
            Some(p) => Some(p),
            None => None,
        };

        let ghost cand_spec = DeviceStorageSpec {
            limits: match lim_ov {
                Some((ov_ep, nv)) => self.spec_view().limits.insert((d, gpu, ov_ep), nv as nat),
                None => self.spec_view().limits,
            },
            procs: Self::spec_procs_with_ov(self.procs@, Self::ov_view(Some(&proc_ov))),
            lost: Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ref)),
            ..self.spec_view()
        };
        proof {
            let pre_s = self.spec_view();
            lemma_kv_dom_finite(self.procs@);
            lemma_kv_dom_finite(self.lost@);
            assert(cand_spec.procs =~= pre_s.procs.insert(
                proc_id,
                SpecProc {
                    reservations: apply_slot_updates(pre_s.procs[proc_id].reservations, gpu, g_items),
                    ..pre_s.procs[proc_id]
                },
            ));
            let exp_lost = if pre_s.lost.contains_key(retainer) {
                let kept = spec_reserve_lost_kept(pre_s.lost[retainer], gpu, g_items);
                if kept.dom().is_empty() { pre_s.lost.remove(retainer) } else { pre_s.lost.insert(retainer, kept) }
            } else {
                pre_s.lost
            };
            assert(cand_spec.lost =~= exp_lost) by {
                match &lost_ov {
                    Some(p) => {
                        lemma_kv_dom_finite(p.1@);
                        assert(p.1@.len() == 0 <==> slot_map_view(p.1@).dom().is_empty()) by {
                            if p.1@.len() > 0 {
                                assert(slot_map_view(p.1@).contains_key(p.1@[0].0));
                            }
                        };
                    }
                    None => {}
                }
            };
            assert(pre_s.deployments.contains_key(d)) by {
                if !pre_s.deployments.contains_key(d) {
                    assert(pre_s.dep_of(d).claim == 0);
                }
            };
            assert(cand_spec.proc_inv());
            assert(cand_spec.dep_and_quota_inv());
        }

        if let Some(reason) = self.reserve_admits(d, gpu, lim_ov, Some(&proc_ov), lost_ref, Ghost(cand_spec)) {
            self.refuse(reason);
            return;
        }

        let any_pos = Self::has_positive_item(items_in);
        let (_, new_res) = proc_ov;
        self.commit_reserve_in_place(p_idx, d, gpu, ep, retainer, lim_ov, new_res, lost_ov, any_pos);
        self.respond(Done::Reserved { gpu, deployment: Some(d) });
        proof {
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            Self::lemma_do_reserve_step(
                pre_s,
                cand_spec,
                post_s,
                proc_id,
                d,
                gpu,
                g_lim,
                g_items,
                appended(old(self).queued(), self.queued()),
            );
        }
    }

    /// The deployment of `proc_id` and its quota on `gpu` as `Input::Reserve { proc_id, gpu,
    /// limit, items }` would leave it, computed as [`Self::do_reserve`] weighs it against the
    /// limit: the limit the reservation states with the others, and the usage once the
    /// process's items are set and what a lost process of its scope and epoch left for them is
    /// taken over. A backend weighs it against room the ledger does not count before it asks
    /// for the reservation. `None` when the machine refuses the reservation before it weighs the
    /// quota: repeated items, or a process that is unknown or no longer current. Changes
    /// nothing.
    pub fn reserve_quota(
        &self,
        proc_id: ProcId,
        gpu: LocationId,
        limit: Option<u64>,
        items_in: &Vec<(ItemId, u64)>,
    ) -> (res: Option<(DeploymentId, Quota)>)
        requires
            self.inv(),
    {
        proof {
            self.lemma_inv();
        }
        if !keys_unique(items_in) {
            return None;
        }
        if !self.is_connected(proc_id) || !self.is_current(proc_id) {
            return None;
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => return None,
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let scope = self.procs[p_idx].1.identity.scope;
        let ep = self.procs[p_idx].1.epoch;
        let retainer: Retainer = (d, scope, ep);

        let lim_ov: Option<(EpochId, u64)> = match limit {
            Some(nv) if nv > 0 => Some((ep, nv)),
            _ => None,
        };
        let proc_ov = (p_idx, Self::apply_slot_vec(&self.procs[p_idx].1.reservations, gpu, items_in));
        let lost_ov: Option<(usize, Vec<((LocationId, ItemId), u64)>)> = match self.find_lost(retainer) {
            Some(li) => Some((li, Self::filter_lost_slots(&self.lost[li].1, gpu, items_in))),
            None => None,
        };
        let lost_ref = match &lost_ov {
            Some(p) => Some(p),
            None => None,
        };

        let ghost cand_spec = DeviceStorageSpec {
            limits: match lim_ov {
                Some((ov_ep, nv)) => self.spec_view().limits.insert((d, gpu, ov_ep), nv as nat),
                None => self.spec_view().limits,
            },
            procs: Self::spec_procs_with_ov(self.procs@, Self::ov_view(Some(&proc_ov))),
            lost: Self::spec_lost_with_ov(self.lost@, Self::ov_view(lost_ref)),
            ..self.spec_view()
        };
        proof {
            let pre_s = self.spec_view();
            lemma_kv_dom_finite(self.procs@);
            lemma_kv_dom_finite(self.lost@);
            assert(pre_s.deployments.contains_key(d)) by {
                if !pre_s.deployments.contains_key(d) {
                    assert(pre_s.dep_of(d).claim == 0);
                }
            };
            assert(cand_spec.proc_inv());
            assert(cand_spec.dep_and_quota_inv());
        }

        Some((d, Quota {
            limit: Self::limit_with_override(&self.limits, d, gpu, lim_ov),
            storages: self.storage_bytes_of(d, gpu),
            reservations: self.worker_bytes_checked(Some(&proc_ov), lost_ref, Ghost(cand_spec), d, gpu, false),
            transfer: Self::ts_bytes_checked(&self.ts_reservations, Ghost(self.spec_view()), gpu),
        }))
    }

    /// Proves a `TransferServerReserve` step's invariant and effects from pure spec states.
    proof fn lemma_do_ts_reserve_step(
        pre_s: DeviceStorageSpec,
        post_s: DeviceStorageSpec,
        gpu: LocationId,
        g_items: Map<ItemId, nat>,
        out: Seq<Output>,
    )
        requires
            pre_s.spec_inv(),
            pre_s.tasks == Map::<u64, SpecTask>::empty(),
            post_s.ts.res == apply_slot_updates(pre_s.ts.res, gpu, g_items),
            !post_s.ts.res.dom().is_empty() ==> post_s.ts.conn,
            post_s.ts.alive ==> post_s.ts.up,
            post_s == (DeviceStorageSpec { ts: post_s.ts, ..pre_s }),
            forall|d: DeploymentId| post_s.fits(d, gpu),
            post_s.device_fits(gpu),
            responses_only(out),
        ensures
            post_s.spec_inv(),
            spec_ts_reserve(pre_s, post_s, gpu, g_items),
            spec_effects(pre_s, post_s, out),
    {
        assert(spec_ts_reserve(pre_s, post_s, gpu, g_items));
        lemma_step_ts_reserve_or_reset_preserves(pre_s, post_s);
        lemma_effects_quiet(pre_s, post_s, out);
    }

    #[verifier::opaque]
    spec fn dep_inside_keys_of(
        s: Set<(DeploymentId, (ScopeId, EpochId, ItemId))>,
        d: DeploymentId,
    ) -> Set<(ScopeId, EpochId, ItemId)> {
        s.map(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.1)
            .filter(|k: (ScopeId, EpochId, ItemId)| s.contains((d, k)) && !item_outside(k.2))
    }

    proof fn lemma_dep_inside_keys_mem(
        s: Set<(DeploymentId, (ScopeId, EpochId, ItemId))>,
        d: DeploymentId,
        k: (ScopeId, EpochId, ItemId),
    )
        ensures
            Self::dep_inside_keys_of(s, d).contains(k) <==> (s.contains((d, k)) && !item_outside(k.2)),
    {
        reveal(DeviceStorage::dep_inside_keys_of);
        if s.contains((d, k)) && !item_outside(k.2) {
            let p = (d, k);
            assert(s.contains(p) && p.1 == k);
            assert(s.map(|p: (DeploymentId, (ScopeId, EpochId, ItemId))| p.1).contains(k));
        }
    }

    proof fn lemma_dep_inside_keys_insert(
        s: Set<(DeploymentId, (ScopeId, EpochId, ItemId))>,
        d0: DeploymentId,
        k0: (ScopeId, EpochId, ItemId),
        d: DeploymentId,
    )
        requires
            !s.contains((d0, k0)),
        ensures
            d == d0 && !item_outside(k0.2) ==>
                !Self::dep_inside_keys_of(s, d).contains(k0)
                && Self::dep_inside_keys_of(s.insert((d0, k0)), d) =~= Self::dep_inside_keys_of(s, d).insert(k0),
            !(d == d0 && !item_outside(k0.2)) ==>
                Self::dep_inside_keys_of(s.insert((d0, k0)), d) =~= Self::dep_inside_keys_of(s, d),
    {
        let next = s.insert((d0, k0));
        Self::lemma_dep_inside_keys_mem(s, d, k0);
        if d == d0 && !item_outside(k0.2) {
            assert forall|k: (ScopeId, EpochId, ItemId)|
                Self::dep_inside_keys_of(next, d).contains(k)
                    <==> Self::dep_inside_keys_of(s, d).insert(k0).contains(k)
            by {
                Self::lemma_dep_inside_keys_mem(next, d, k);
                Self::lemma_dep_inside_keys_mem(s, d, k);
            };
        } else {
            assert forall|k: (ScopeId, EpochId, ItemId)|
                Self::dep_inside_keys_of(next, d).contains(k)
                    <==> Self::dep_inside_keys_of(s, d).contains(k)
            by {
                Self::lemma_dep_inside_keys_mem(next, d, k);
                Self::lemma_dep_inside_keys_mem(s, d, k);
            };
        }
    }

    /// Aggregates per-deployment inside-quota worker bytes and whole-device all-item worker bytes
    /// in a single pass over `dev_map`.
    fn aggregate_gpu_workers(
        dev_map: &DenseMap<(DeploymentId, (ScopeId, EpochId, ItemId)), u64>,
        _cand_spec: Ghost<DeviceStorageSpec>,
        _gpu: LocationId,
    ) -> (res: (DenseMap<DeploymentId, Option<u64>>, Option<u64>))
        requires
            dev_map.wf(),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] dev_map.dom_spec().contains(p) <==> _cand_spec@.worker_keys(p.0, _gpu).contains(p.1),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] dev_map.dom_spec().contains(p) ==>
                    dev_map.map_view()[p] as nat == _cand_spec@.worker_res(p.0, _gpu, p.1.0, p.1.1, p.1.2),
            forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                #[trigger] dev_map.dom_spec().contains(p) ==> _cand_spec@.holders().contains(p.0),
        ensures
            res.0.wf(),
            match res.1 {
                Some(v) => v as nat == set_sum(_cand_spec@.holders(), |d: DeploymentId| _cand_spec@.worker_all_bytes(d, _gpu)),
                None => set_sum(_cand_spec@.holders(), |d: DeploymentId| _cand_spec@.worker_all_bytes(d, _gpu)) > u64::MAX as nat,
            },
            forall|d: DeploymentId|
                if #[trigger] res.0.dom_spec().contains(d) {
                    match res.0.map_view()[d] {
                        Some(v) => v as nat == _cand_spec@.worker_bytes(d, _gpu),
                        None => _cand_spec@.worker_bytes(d, _gpu) > u64::MAX as nat,
                    }
                } else {
                    _cand_spec@.inside_keys(d, _gpu).is_empty()
                },
    {
        let ghost f_all = |p: (DeploymentId, (ScopeId, EpochId, ItemId))|
            _cand_spec@.worker_res(p.0, _gpu, p.1.0, p.1.1, p.1.2);
        let mut dep_inside: DenseMap<DeploymentId, Option<u64>> = DenseMap::new();
        let mut all_worker: Option<u64> = Some(0u64);
        let mut idx: usize = 0;
        proof {
            dev_map.lemma_wf_facts();
            Self::lemma_device_worker_map_sum(*dev_map, _cand_spec@, _gpu);
            assert(dev_map.keys_spec().take(0).to_set() =~= Set::<(DeploymentId, (ScopeId, EpochId, ItemId))>::empty());
            lemma_set_sum_empty(f_all);
            assert forall|d: DeploymentId|
                Self::dep_inside_keys_of(dev_map.keys_spec().take(0).to_set(), d).is_empty()
            by {
                assert forall|k: (ScopeId, EpochId, ItemId)|
                    !Self::dep_inside_keys_of(dev_map.keys_spec().take(0).to_set(), d).contains(k)
                by {
                    Self::lemma_dep_inside_keys_mem(dev_map.keys_spec().take(0).to_set(), d, k);
                };
                assert(Self::dep_inside_keys_of(dev_map.keys_spec().take(0).to_set(), d)
                    =~= Set::<(ScopeId, EpochId, ItemId)>::empty());
            };
        }
        while idx < dev_map.len()
            invariant
                0 <= idx <= dev_map.keys_spec().len(),
                dev_map.wf(),
                dep_inside.wf(),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                    #[trigger] f_all(p) == _cand_spec@.worker_res(p.0, _gpu, p.1.0, p.1.1, p.1.2),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                    #[trigger] dev_map.dom_spec().contains(p) <==> _cand_spec@.worker_keys(p.0, _gpu).contains(p.1),
                forall|p: (DeploymentId, (ScopeId, EpochId, ItemId))|
                    #[trigger] dev_map.dom_spec().contains(p) ==> dev_map.map_view()[p] as nat == f_all(p),
                set_sum(dev_map.dom_spec(), f_all)
                    == set_sum(_cand_spec@.holders(), |d: DeploymentId| _cand_spec@.worker_all_bytes(d, _gpu)),
                match all_worker {
                    Some(v) => v as nat == set_sum(dev_map.keys_spec().take(idx as int).to_set(), f_all),
                    None => set_sum(dev_map.keys_spec().take(idx as int).to_set(), f_all) > u64::MAX as nat,
                },
                forall|d: DeploymentId| {
                    let s_d = Self::dep_inside_keys_of(dev_map.keys_spec().take(idx as int).to_set(), d);
                    let f_d = |k: (ScopeId, EpochId, ItemId)| _cand_spec@.worker_res(d, _gpu, k.0, k.1, k.2);
                    if #[trigger] dep_inside.dom_spec().contains(d) {
                        match dep_inside.map_view()[d] {
                            Some(v) => v as nat == set_sum(s_d, f_d),
                            None => set_sum(s_d, f_d) > u64::MAX as nat,
                        }
                    } else {
                        s_d.is_empty()
                    }
                },
            decreases dev_map.keys_spec().len() - idx,
        {
            let (d0, k0) = *dev_map.key_at(idx);
            let b0 = *dev_map.val_at(idx);
            let ghost prev_dom = dev_map.keys_spec().take(idx as int).to_set();
            let ghost next_dom = dev_map.keys_spec().take(idx as int + 1).to_set();
            proof {
                dev_map.lemma_wf_facts();
                dev_map.lemma_map_view_at(idx as int);
                assert(!prev_dom.contains((d0, k0))) by {
                    if prev_dom.contains((d0, k0)) {
                        let m = choose|m: int| 0 <= m < idx && dev_map.keys_spec()[m] == (d0, k0);
                        assert(dev_map.keys_spec()[m] == dev_map.keys_spec()[idx as int]);
                    }
                };
                assert(dev_map.keys_spec().take(idx as int + 1)
                    =~= dev_map.keys_spec().take(idx as int).push((d0, k0)));
                assert(next_dom =~= prev_dom.insert((d0, k0)));
                assert(b0 as nat == f_all((d0, k0)));
                lemma_set_sum_insert(prev_dom, (d0, k0), f_all);
            }
            all_worker = match all_worker {
                Some(cur) => cur.checked_add(b0),
                None => None,
            };
            let ghost pre_inside_dom = dep_inside.dom_spec();
            let ghost pre_inside_map = dep_inside.map_view();
            if !item_outside_exec(k0.2) {
                match dep_inside.find(&d0) {
                    Some(pos) => {
                        let cur = *dep_inside.val_at(pos);
                        proof {
                            dep_inside.lemma_wf_facts();
                            dep_inside.lemma_map_view_at(pos as int);
                        }
                        let next_v = match cur {
                            Some(v) => v.checked_add(b0),
                            None => None,
                        };
                        dep_inside.set_val(pos, next_v);
                    }
                    None => {
                        let _ = dep_inside.insert(d0, Some(b0));
                    }
                }
            }
            proof {
                dep_inside.lemma_wf_facts();
                assert forall|d: DeploymentId| {
                    let s_d = Self::dep_inside_keys_of(next_dom, d);
                    let f_d = |k: (ScopeId, EpochId, ItemId)| _cand_spec@.worker_res(d, _gpu, k.0, k.1, k.2);
                    if #[trigger] dep_inside.dom_spec().contains(d) {
                        match dep_inside.map_view()[d] {
                            Some(v) => v as nat == set_sum(s_d, f_d),
                            None => set_sum(s_d, f_d) > u64::MAX as nat,
                        }
                    } else {
                        s_d.is_empty()
                    }
                } by {
                    Self::lemma_dep_inside_keys_insert(prev_dom, d0, k0, d);
                    let prev_sd = Self::dep_inside_keys_of(prev_dom, d);
                    let f_d = |k: (ScopeId, EpochId, ItemId)| _cand_spec@.worker_res(d, _gpu, k.0, k.1, k.2);
                    if d == d0 && !item_outside(k0.2) {
                        lemma_set_sum_insert(prev_sd, k0, f_d);
                        if !pre_inside_dom.contains(d0) {
                            assert(prev_sd =~= Set::<(ScopeId, EpochId, ItemId)>::empty());
                            lemma_set_sum_empty(f_d);
                        }
                    } else {
                        assert(dep_inside.dom_spec().contains(d) <==> pre_inside_dom.contains(d));
                        if pre_inside_dom.contains(d) {
                            assert(dep_inside.map_view()[d] == pre_inside_map[d]);
                        }
                    }
                };
            }
            idx += 1;
        }
        proof {
            dev_map.lemma_wf_facts();
            dep_inside.lemma_wf_facts();
            assert(dev_map.keys_spec().take(dev_map.keys_spec().len() as int) =~= dev_map.keys_spec());
            assert(dev_map.keys_spec().to_set() =~= dev_map.dom_spec());
            assert forall|d: DeploymentId|
                if #[trigger] dep_inside.dom_spec().contains(d) {
                    match dep_inside.map_view()[d] {
                        Some(v) => v as nat == _cand_spec@.worker_bytes(d, _gpu),
                        None => _cand_spec@.worker_bytes(d, _gpu) > u64::MAX as nat,
                    }
                } else {
                    _cand_spec@.inside_keys(d, _gpu).is_empty()
                }
            by {
                let s_d = Self::dep_inside_keys_of(dev_map.dom_spec(), d);
                assert(s_d =~= _cand_spec@.inside_keys(d, _gpu)) by {
                    assert forall|k: (ScopeId, EpochId, ItemId)|
                        s_d.contains(k) <==> _cand_spec@.inside_keys(d, _gpu).contains(k)
                    by {
                        Self::lemma_dep_inside_keys_mem(dev_map.dom_spec(), d, k);
                        assert(dev_map.dom_spec().contains((d, k)) <==> _cand_spec@.worker_keys(d, _gpu).contains(k));
                    };
                };
                lemma_set_sum_eq(
                    s_d,
                    _cand_spec@.inside_keys(d, _gpu),
                    |k: (ScopeId, EpochId, ItemId)| _cand_spec@.worker_res(d, _gpu, k.0, k.1, k.2),
                    |k: (ScopeId, EpochId, ItemId)| _cand_spec@.worker_res(d, _gpu, k.0, k.1, k.2),
                );
            };
        }
        (dep_inside, all_worker)
    }

    proof fn lemma_ts_dep_fits_from_parts(
        pre_s: DeviceStorageSpec,
        cand_spec: DeviceStorageSpec,
        d: DeploymentId,
        gpu: LocationId,
        sb: u64,
        wb: u64,
        tb: u64,
        u1: u64,
        lim: u64,
    )
        requires
            cand_spec.storages == pre_s.storages,
            cand_spec.limits == pre_s.limits,
            sb as nat == pre_s.storage_bytes(d, gpu),
            wb as nat == cand_spec.worker_bytes(d, gpu),
            tb as nat == cand_spec.ts_bytes(gpu),
            u1 as nat == sb as nat + wb as nat + tb as nat,
            u1 <= lim,
            forall|e: EpochId|
                #[trigger] pre_s.limits.contains_key((d, gpu, e)) && pre_s.limits[(d, gpu, e)] > 0
                    ==> lim as nat <= pre_s.limits[(d, gpu, e)],
        ensures
            cand_spec.fits(d, gpu),
    {
        assert(cand_spec.storages_of(d, gpu) =~= pre_s.storages_of(d, gpu));
        lemma_set_sum_eq(
            cand_spec.storages_of(d, gpu),
            pre_s.storages_of(d, gpu),
            |s: StorageId| cand_spec.storages[s].size,
            |s: StorageId| pre_s.storages[s].size,
        );
        assert(cand_spec.storage_bytes(d, gpu) == sb as nat);
        assert(cand_spec.usage(d, gpu) == u1 as nat);
        assert forall|e: EpochId|
            #[trigger] cand_spec.limits.contains_key((d, gpu, e)) && cand_spec.limits[(d, gpu, e)] > 0
        implies cand_spec.usage(d, gpu) <= cand_spec.limits[(d, gpu, e)] by {
            assert(pre_s.limits.contains_key((d, gpu, e)));
        };
    }

    proof fn lemma_ts_all_deps_fit(
        deps: Seq<(DeploymentId, DeploymentState)>,
        pre_s: DeviceStorageSpec,
        cand_spec: DeviceStorageSpec,
        gpu: LocationId,
    )
        requires
            kv_unique(deps),
            pre_s.deployments.dom() == kv_map(deps).dom(),
            cand_spec.limits == pre_s.limits,
            cand_spec.deployments == pre_s.deployments,
            cand_spec.dep_and_quota_inv(),
            forall|j: int| 0 <= j < deps.len() ==> cand_spec.fits(deps[j].0, gpu),
        ensures
            forall|d: DeploymentId| cand_spec.fits(d, gpu),
    {
        assert forall|d: DeploymentId| cand_spec.fits(d, gpu) by {
            assert forall|e: EpochId|
                #[trigger] cand_spec.limits.contains_key((d, gpu, e))
                && cand_spec.limits[(d, gpu, e)] > 0
            implies cand_spec.usage(d, gpu) <= cand_spec.limits[(d, gpu, e)] by {
                assert(cand_spec.deployments.contains_key(d));
                assert(kv_map(deps).dom().contains(d));
                let j = choose|j: int| 0 <= j < deps.len() && deps[j].0 == d;
                assert(cand_spec.fits(deps[j].0, gpu));
            };
        };
    }

    /// Checks every deployment's quota and the calibrated GPU room for a candidate Transfer Server
    /// reservation in a single worker-reservation pass.
    fn ts_reserve_admits(
        &self,
        gpu: LocationId,
        ts1: &Vec<((LocationId, ItemId), u64)>,
        cand_spec: Ghost<DeviceStorageSpec>,
    ) -> (res: Option<Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            slot_map_wf(ts1@),
            cand_spec@ == (DeviceStorageSpec {
                ts: SpecTs {
                    up: ts1@.len() > 0,
                    conn: ts1@.len() > 0,
                    alive: ts1@.len() > 0,
                    res: slot_map_view(ts1@),
                },
                ..self.spec_view()
            }),
            cand_spec@.proc_inv(),
            cand_spec@.dep_and_quota_inv(),
        ensures
            res is None ==> (forall|d: DeploymentId| cand_spec@.fits(d, gpu)) && cand_spec@.device_fits(gpu),
    {
        let tb = Self::ts_bytes_checked(ts1, cand_spec, gpu);
        let dev_map = self.collect_worker_max_entries(None, None, cand_spec, None, gpu);
        let (dep_inside, all_worker) = Self::aggregate_gpu_workers(&dev_map, cand_spec, gpu);

        let mut di: usize = 0;
        while di < self.deployments.len()
            invariant
                0 <= di <= self.deployments@.len(),
                self.wf_struct(),
                cand_spec@.storages == self.spec_view().storages,
                cand_spec@.limits == self.spec_view().limits,
                cand_spec@.deployments == self.spec_view().deployments,
                cand_spec@.dep_and_quota_inv(),
                dep_inside.wf(),
                match tb {
                    Some(b) => b as nat == cand_spec@.ts_bytes(gpu),
                    None => cand_spec@.ts_bytes(gpu) > u64::MAX as nat,
                },
                forall|d: DeploymentId|
                    if #[trigger] dep_inside.dom_spec().contains(d) {
                        match dep_inside.map_view()[d] {
                            Some(v) => v as nat == cand_spec@.worker_bytes(d, gpu),
                            None => cand_spec@.worker_bytes(d, gpu) > u64::MAX as nat,
                        }
                    } else {
                        cand_spec@.inside_keys(d, gpu).is_empty()
                    },
                forall|j: int| 0 <= j < di ==> cand_spec@.fits(self.deployments@[j].0, gpu),
            decreases self.deployments@.len() - di,
        {
            let d = self.deployments[di].0;
            if let Some(lim) = self.limit(d, gpu) {
                let sb = self.storage_bytes_of(d, gpu);
                let wb: Option<u64> = match dep_inside.get(&d) {
                    Some(v) => *v,
                    None => Some(0u64),
                };
                let usage = match (wb, tb) {
                    (Some(w), Some(t)) => match sb.checked_add(w) {
                        Some(sw) => sw.checked_add(t),
                        None => None,
                    },
                    _ => None,
                };
                match usage {
                    Some(u1) if u1 <= lim => {}
                    _ => return Some(Refusal::QuotaExceeded),
                }
                proof {
                    dep_inside.lemma_wf_facts();
                    if !dep_inside.dom_spec().contains(d) {
                        assert(cand_spec@.inside_keys(d, gpu) =~= Set::<(ScopeId, EpochId, ItemId)>::empty());
                        lemma_set_sum_empty(|k: (ScopeId, EpochId, ItemId)| cand_spec@.worker_res(d, gpu, k.0, k.1, k.2));
                    }
                    Self::lemma_ts_dep_fits_from_parts(
                        self.spec_view(),
                        cand_spec@,
                        d,
                        gpu,
                        sb,
                        wb.unwrap(),
                        tb.unwrap(),
                        usage.unwrap(),
                        lim,
                    );
                }
            }
            di += 1;
        }
        if let Some(room) = self.room_of(gpu) {
            let dsb = self.device_storage_bytes_checked(gpu, cand_spec);
            let du = match (dsb, all_worker, tb) {
                (Some(s), Some(w), Some(t)) => match s.checked_add(w) {
                    Some(sw) => sw.checked_add(t),
                    None => None,
                },
                _ => None,
            };
            proof {
                Self::lemma_device_usage_split(cand_spec@, gpu);
            }
            match du {
                Some(du1) if du1 <= room => {}
                _ => return Some(Refusal::DeviceExceeded),
            }
        }
        proof {
            Self::lemma_ts_all_deps_fit(self.deployments@, self.spec_view(), cand_spec@, gpu);
        }
        None
    }

    pub(crate) fn do_ts_reserve(&mut self, gpu: LocationId, items_in: &Vec<(ItemId, u64)>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::TransferServerReserve { gpu, items: *items_in }),
    {
        if !keys_unique(items_in) {
            self.refuse(Refusal::Repeated);
            return;
        }
        let items = copy_vec(items_in);
        let ghost g_items = item_map_nat_view(items@);
        let ts1 = Self::apply_slot_vec(&self.ts_reservations, gpu, &items);

        let ghost res1_map = slot_map_view(ts1@);
        let ghost cand_spec = DeviceStorageSpec {
            ts: SpecTs {
                up: ts1@.len() > 0,
                conn: ts1@.len() > 0,
                alive: ts1@.len() > 0,
                res: res1_map,
            },
            ..self.spec_view()
        };
        proof {
            lemma_kv_dom_finite(ts1@);
            assert(cand_spec.proc_inv());
            assert(cand_spec.dep_and_quota_inv());
        }

        if let Some(reason) = self.ts_reserve_admits(gpu, &ts1, Ghost(cand_spec)) {
            self.refuse(reason);
            return;
        }
        self.ts_reservations = ts1;
        self.respond(Done::Reserved { gpu, deployment: None });
        proof {
            lemma_kv_dom_finite(self.ts_reservations@);
            lemma_kv_dom_finite(items@);
            assert(self.spec_view() == cand_spec);
            assert(res1_map.dom().is_empty() <==> self.ts_reservations@.len() == 0) by {
                if self.ts_reservations@.len() > 0 {
                    assert(res1_map.dom().contains(self.ts_reservations@[0].0));
                }
            };
            Self::lemma_do_ts_reserve_step(
                old(self).spec_view(),
                self.spec_view(),
                gpu,
                g_items,
                appended(old(self).queued(), self.queued()),
            );
        }
    }

    pub(crate) fn do_ts_reset(&mut self)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::TransferServerReset),
    {
        self.ts_reservations.clear();
        proof {
            lemma_kv_dom_finite(self.ts_reservations@);
            assert(slot_map_view(self.ts_reservations@) =~= Map::empty());
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(post_s.tasks =~= Map::new(
                pre_s.tasks.dom(),
                |t: u64| SpecTask {
                    inflight: false,
                    st: if pre_s.tasks[t].st == SpecTaskState::Run || pre_s.tasks[t].st == SpecTaskState::Lost {
                        SpecTaskState::Done
                    } else {
                        pre_s.tasks[t].st
                    },
                    ..pre_s.tasks[t]
                },
            ));
            assert(spec_ts_reset(pre_s, post_s));
            lemma_step_ts_reserve_or_reset_preserves(pre_s, post_s);
            lemma_effects_quiet(pre_s, post_s, appended(old(self).queued(), self.queued()));
        }
    }

    pub(crate) fn do_calibrate(&mut self, gpu: LocationId, bytes: u64)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Calibrate { gpu, bytes }),
    {
        if !vec_set_contains(&self.gpu_locations, gpu) {
            self.refuse(Refusal::NotAllocated);
            return;
        }
        if self.room_of(gpu).is_some() {
            self.refuse(Refusal::Repeated);
            return;
        }
        match self.device_usage_checked_with(
            gpu,
            None,
            None,
            &self.ts_reservations,
            Ghost(self.spec_view()),
        ) {
            Some(u) if u <= bytes => {}
            _ => {
                self.refuse(Refusal::DeviceExceeded);
                return;
            }
        }
        let ghost pre_rooms = self.device_room@;
        let ghost pre_s = self.spec_view();
        self.device_room.push((gpu, bytes));
        proof {
            lemma_kv_dom_finite(pre_rooms);
            lemma_kv_push_fresh(pre_rooms, gpu, bytes);
            lemma_kv_dom_finite(self.device_room@);
            assert(room_view(self.device_room@) =~= pre_s.device_room.insert(gpu, bytes as nat));
            let post_s = self.spec_view();
            assert(post_s =~~= DeviceStorageSpec { device_room: pre_s.device_room.insert(gpu, bytes as nat), ..pre_s });
            assert(spec_calibrate(pre_s, post_s, gpu, bytes as nat));
            lemma_step_calibrate_preserves(pre_s, post_s, gpu, bytes as nat);
        }
        self.respond(Done::Calibrated);
        proof {
            let post_s = self.spec_view();
            lemma_effects_quiet(pre_s, post_s, appended(old(self).queued(), self.queued()));
        }
    }

    pub(crate) fn do_set_outside_limit(&mut self, deployment: DeploymentId, gpu: LocationId, bytes: u64)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::SetOutsideLimit { deployment, gpu, bytes }),
    {
        if !vec_set_contains(&self.gpu_locations, gpu) {
            self.refuse(Refusal::NotAllocated);
            return;
        }
        let ghost pre_s = self.spec_view();
        if bytes > 0 {
            match self.worker_outside_bytes_checked(None, None, Ghost(pre_s), deployment, gpu) {
                Some(u) if u <= bytes => {}
                _ => {
                    self.refuse(Refusal::OutsideExceeded);
                    return;
                }
            }
            let ghost pre_ol = self.outside_limits;
            proof {
                reveal(outside_limits_wf);
            }
            self.outside_limits.insert((deployment, gpu), bytes);
            proof {
                pre_ol.lemma_wf_facts();
                self.outside_limits.lemma_wf_facts();
                assert(outside_limits_view(self.outside_limits)
                    =~= pre_s.outside_limits.insert((deployment, gpu), bytes as nat));
            }
        } else {
            let ghost pre_ol = self.outside_limits;
            proof {
                reveal(outside_limits_wf);
            }
            let _ = self.outside_limits.remove(&(deployment, gpu));
            proof {
                pre_ol.lemma_wf_facts();
                self.outside_limits.lemma_wf_facts();
                assert(outside_limits_view(self.outside_limits)
                    =~= pre_s.outside_limits.remove((deployment, gpu)));
            }
        }
        proof {
            let post_s = self.spec_view();
            assert(post_s =~~= DeviceStorageSpec {
                outside_limits: if bytes == 0 {
                    pre_s.outside_limits.remove((deployment, gpu))
                } else {
                    pre_s.outside_limits.insert((deployment, gpu), bytes as nat)
                },
                ..pre_s
            });
            assert(spec_set_outside_limit(pre_s, post_s, deployment, gpu, bytes as nat));
            lemma_step_set_outside_limit_preserves(pre_s, post_s, deployment, gpu, bytes as nat);
        }
        self.respond(Done::OutsideLimitSet);
        proof {
            let post_s = self.spec_view();
            lemma_effects_quiet(pre_s, post_s, appended(old(self).queued(), self.queued()));
        }
    }

    /// The claim a process states, resolved: the deployment's current claim when `token` is its
    /// token, 0 (no claim) otherwise.
    pub(crate) fn resolve_claim(&self, d: DeploymentId, token: Option<u128>) -> (res: u64)
        requires
            self.wf_struct(),
        ensures
            res as nat <= self.spec_view().dep_of(d).claim,
            res == 0 || res as nat == self.spec_view().dep_of(d).claim,
    {
        match self.find_dep(d) {
            Some(idx) => {
                let dep = &self.deployments[idx].1;
                match token {
                    Some(t) if dep.claim > 0 && t == dep.secret => dep.claim,
                    _ => 0,
                }
            }
            None => 0,
        }
    }

    pub(crate) fn do_launch_proc(&mut self, proc_id: ProcId, identity: ProcIdentity, epoch: EpochId, token: Option<u128>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::LaunchProc { proc_id, identity, epoch, token }),
    {
        if self.find_proc(proc_id).is_some() {
            proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
            return;
        }
        let claim = self.resolve_claim(identity.deployment, token);
        let _ = self.ensure_deployment(identity.deployment);
        let pst = ProcState {
            identity,
            lifecycle: ProcLifecycle::Launched,
            epoch,
            claim,
            alive: true,
            shoot: ShootState::None,
            reservations: Vec::new(),
        };
        let ghost pre_procs = self.procs@;
        self.procs.push((proc_id, pst));
        proof {
            lemma_kv_dom_finite(pre_procs);
            lemma_kv_push_fresh(pre_procs, proc_id, pst);
            lemma_kv_dom_finite(pst.reservations@);
            assert(slot_map_view(pst.reservations@) =~= Map::empty());
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.procs =~= pre.procs.insert(
                proc_id,
                SpecProc {
                    identity,
                    lifecycle: ProcLifecycle::Launched,
                    epoch,
                    claim: claim as nat,
                    alive: true,
                    shoot: ShootState::None,
                    reservations: Map::empty(),
                },
            ));
            assert(spec_launch_proc(pre, post, proc_id, identity, epoch, claim as nat));
            lemma_step_misc_preserves(pre, post);
            lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
            // The step `spec_take` names quantifies over the claim with the input's fields as
            // arguments: state the witness through those fields.
            let input = Input::LaunchProc { proc_id, identity, epoch, token };
            match input {
                Input::LaunchProc { proc_id: p, identity: id, epoch: e, .. } => {
                    assert(spec_launch_proc(pre, post, p, id, e, claim as nat));
                }
                _ => {}
            }
            assert(spec_take(pre, post, input));
        }
    }

    pub(crate) fn do_connect_proc(&mut self, proc_id: ProcId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::ConnectProc { proc_id }),
    {
        let idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
                return;
            }
        };
        if matches!(self.procs[idx].1.lifecycle, ProcLifecycle::Launched) && self.procs[idx].1.alive {
            self.procs[idx].1.lifecycle = ProcLifecycle::Connected;
            proof {
                lemma_kv_field_update(old(self).procs@, self.procs@, idx as int);
                let pre = old(self).spec_view();
                let post = self.spec_view();
                assert(post.procs =~= pre.procs.insert(
                    proc_id,
                    SpecProc { lifecycle: ProcLifecycle::Connected, ..pre.procs[proc_id] },
                ));
                assert(spec_connect_proc(pre, post, proc_id));
                lemma_step_misc_preserves(pre, post);
            }
        }
        proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), appended(old(self).queued(), self.queued())); }
    }

    pub(crate) fn do_proc_died(&mut self, proc_id: ProcId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::ProcDied { proc_id }),
    {
        let idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
                return;
            }
        };
        self.procs[idx].1.alive = false;
        proof {
            lemma_kv_field_update(old(self).procs@, self.procs@, idx as int);
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.procs =~= pre.procs.insert(proc_id, SpecProc { alive: false, ..pre.procs[proc_id] }));
            assert(spec_proc_died(pre, post, proc_id));
            lemma_step_misc_preserves(pre, post);
            lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
        }
    }

    /// Frees every allocation `p` was granted and did not put (`spec_drop_allocated`); returns
    /// them.
    pub(crate) fn drop_allocated(&mut self, p: ProcId) -> (released: Vec<StorageId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                storages: spec_drop_allocated(old(self).spec_view().storages, p),
                ..old(self).spec_view()
            }),
            released_ok(old(self).spec_view(), final(self).spec_view(), released@, 0),
            final(self).same_small(old(self)),
    {
        let ghost pre = old(self).spec_view();
        // The pending allocations, as a list: freeing one changes the index.
        let mut pend: Vec<StorageId> = Vec::new();
        let mut i: usize = 0;
        proof { self.pending.lemma_wf_facts(); }
        while i < self.pending.len()
            invariant
                self.wf_struct(),
                self == old(self),
                0 <= i <= self.pending.keys_spec().len(),
                pend@ =~= self.pending.keys_spec().subrange(0, i as int),
            decreases self.pending.keys_spec().len() - i,
        {
            pend.push(*self.pending.key_at(i));
            i += 1;
        }
        proof {
            self.pending.lemma_wf_facts();
            assert(pend@ =~= self.pending.keys_spec());
        }
        let ghost target = spec_drop_allocated(pre.storages, p);
        let mut released: Vec<StorageId> = Vec::new();
        let mut j: usize = 0;
        while j < pend.len()
            invariant
                self.wf_struct(),
                0 <= j <= pend@.len(),
                pend@ == old(self).pending.keys_spec(),
                seq_unique(pend@),
                pre == old(self).spec_view(),
                pre.spec_inv(),
                self.spec_view() == (DeviceStorageSpec { storages: self.spec_view().storages, ..pre }),
                forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s) <==> (
                    pre.storages.contains_key(s) && !(
                        pre.storages[s].state == StorageState::Allocated(StorageHolder::Proc(p))
                        && exists|m: int| 0 <= m < j && pend@[m] == s)),
                forall|s: StorageId| #[trigger] self.spec_view().storages.contains_key(s) ==>
                    self.spec_view().storages[s] == pre.storages[s],
                released_ok(pre, self.spec_view(), released@, 0),
                self.same_small(old(self)),
            decreases pend@.len() - j,
        {
            let s = pend[j];
            let doomed = match self.storages.get(&s) {
                Some(rec) => match rec.state {
                    StorageState::Allocated(StorageHolder::Proc(q)) => q == p,
                    _ => false,
                },
                None => false,
            };
            let ghost before = self.spec_view();
            let ghost rel_before = released@;
            proof {
                assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
            }
            if doomed {
                proof {
                    // No tensor lies in a pending allocation: every tensor's storage is retained.
                    let mem = members_view(self.storages);
                    assert forall|x: TensorId| !mem[s].contains(x) by {
                        if mem[s].contains(x) {
                            assert(mem.contains_key(s));
                            assert(pre.tensors.contains_key(x) && pre.tensors[x].storage == s);
                        }
                    };
                    assert(mem[s] =~= Set::empty());
                }
                self.remove_storage(s);
                released.push(s);
                proof {
                    lemma_released_step(pre, before, self.spec_view(), rel_before, released@, 0, Some(s));
                }
            }
            proof {
                let cur = self.spec_view();
                assert forall|t: StorageId| #[trigger] cur.storages.contains_key(t) <==> (
                    pre.storages.contains_key(t) && !(
                        pre.storages[t].state == StorageState::Allocated(StorageHolder::Proc(p))
                        && exists|m: int| 0 <= m < j + 1 && pend@[m] == t)) by {
                    if t == s {
                        if pre.storages.contains_key(t) && pre.storages[t].state == StorageState::Allocated(StorageHolder::Proc(p)) {
                            assert(pend@[j as int] == t);
                        }
                    } else if exists|m: int| 0 <= m < j + 1 && pend@[m] == t {
                        let m = choose|m: int| 0 <= m < j + 1 && pend@[m] == t;
                        assert(m < j);
                    }
                };
            }
            j += 1;
        }
        proof {
            let cur = self.spec_view();
            assert(cur.storages =~= target) by {
                assert forall|s: StorageId| #[trigger] cur.storages.contains_key(s) <==> target.contains_key(s) by {
                    if pre.storages.contains_key(s) && pre.storages[s].state == StorageState::Allocated(StorageHolder::Proc(p)) {
                        assert(old(self).pending.dom_spec().contains(s));
                        assert(old(self).pending.keys_spec().contains(s));
                        let m = choose|m: int| 0 <= m < pend@.len() && pend@[m] == s;
                    }
                };
            };
        }
        released
    }

    pub(crate) fn do_disconnect_proc(&mut self, proc_id: ProcId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::DisconnectProc { proc_id }),
    {
        if !self.is_connected(proc_id) {
            proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
            return;
        }
        let released = self.drop_allocated(proc_id);
        let ghost mid = self.spec_view();
        proof {
            lemma_drop_allocated_preserves(old(self).spec_view(), proc_id);
        }
        self.close_proc(proc_id);
        let ghost rel = released@;
        let ghost q0 = self.queued();
        self.respond(Done::Released);
        let ghost q1 = self.queued();
        self.release(released);
        proof {
            assert(q0 == old(self).queued());
            lemma_grew_trans(q0, q1, self.queued());
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(spec_close_proc(mid, post, proc_id));
            assert(mid == (DeviceStorageSpec { storages: spec_drop_allocated(pre.storages, proc_id), ..pre }));
            assert(spec_disconnect_proc(pre, post, proc_id));
            lemma_step_disconnect_preserves(pre, post, proc_id);
            assert(post.storages == mid.storages);
            assert(released_ok(pre, post, rel, 0));
            assert forall|s: StorageId| #[trigger] post.storages.contains_key(s) implies pre.storages.contains_key(s) by {
                assert(mid.storages.contains_key(s));
            };
            assert forall|p: ProcId| !newly_killing(pre, post, p) by {
                if post.procs.contains_key(p) && p != proc_id {
                    assert(post.procs[p] == pre.procs[p]);
                }
            };
            let out = appended(old(self).queued(), self.queued());
            assert(out =~= appended(q0, q1) + appended(q1, self.queued()));
            assert(appended(q0, q1) == seq![Output::Done(Done::Released)]);
            assert(out[0] == Output::Done(Done::Released));
            if rel.len() == 0 {
                assert(out.len() == 1);
            } else {
                assert(out.len() == 2);
                assert(match out[1] {
                    Output::Release(r) => r.storages@ == rel,
                    _ => false,
                });
            }
            lemma_effects_released(pre, post, pre, rel, out);
        }
    }

    /// The fence of `f.proc_id` ended: the process is out (its access ends with it) or kept its
    /// GPU (every request that waits for it is refused from now on).
    pub(crate) fn do_fenced(&mut self, f: Fenced)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Fenced(f)),
    {
        let p = f.proc_id;
        let idx = match self.find_proc(p) {
            Some(i) => i,
            None => {
                self.refuse(Refusal::Unanswered);
                return;
            }
        };
        if !matches!(self.procs[idx].1.shoot, ShootState::Killing) {
            self.refuse(Refusal::Unanswered);
            return;
        }
        if !f.exited {
            self.procs[idx].1.shoot = ShootState::Failed;
            proof {
                lemma_kv_field_update(old(self).procs@, self.procs@, idx as int);
                let pre = old(self).spec_view();
                let post = self.spec_view();
                assert(post.procs =~= pre.procs.insert(p, SpecProc { shoot: ShootState::Failed, ..pre.procs[p] }));
                assert(spec_shoot_failed(pre, post, p));
                lemma_step_shoot_failed_preserves(pre, post, p);
                lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
            }
            return;
        }
        self.procs[idx].1.alive = false;
        self.procs[idx].1.shoot = ShootState::Done;
        let ghost mid = DeviceStorageSpec {
            procs: old(self).spec_view().procs.insert(p, SpecProc { alive: false, ..old(self).spec_view().procs[p] }),
            ..old(self).spec_view()
        };
        proof {
            lemma_kv_field_update(old(self).procs@, self.procs@, idx as int);
            assert(spec_proc_died(old(self).spec_view(), mid, p));
            assert(self.spec_view().procs =~= mid.procs.insert(p, SpecProc { shoot: ShootState::Done, ..mid.procs[p] }));
        }
        let ghost after_procs = self.spec_view();
        // Every tensor that names the process stops naming it.
        let ids = index_snapshot(&self.refs, p);
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                self.wf_struct(),
                0 <= i <= ids@.len(),
                seq_unique(ids@),
                forall|x: TensorId| #[trigger] ids@.contains(x) <==> (
                    after_procs.tensors.contains_key(x) && tensor_refers(after_procs.tensors[x], p)),
                self.spec_view() == (DeviceStorageSpec { tensors: self.spec_view().tensors, ..after_procs }),
                self.spec_view().tensors.dom() == after_procs.tensors.dom(),
                forall|x: TensorId| #[trigger] self.spec_view().tensors.contains_key(x) ==>
                    self.spec_view().tensors[x] == (if exists|m: int| 0 <= m < i && ids@[m] == x {
                        unfence(after_procs.tensors[x], p)
                    } else {
                        after_procs.tensors[x]
                    }),
                self.same_small_but_procs(old(self)),
                self.queued() == old(self).queued(),
            decreases ids@.len() - i,
        {
            let x = ids[i];
            proof {
                assert(ids@.contains(x));
                assert(!(exists|m: int| 0 <= m < i && ids@[m] == x)) by {
                    if exists|m: int| 0 <= m < i && ids@[m] == x {
                        let m = choose|m: int| 0 <= m < i && ids@[m] == x;
                        assert(ids@[m] == ids@[i as int]);
                    }
                };
                assert(self.spec_view().tensors.contains_key(x));
            }
            let mut t = self.remove_tensor(x);
            if t.writer == Some(p) {
                t.writer = None;
            }
            vec_set_remove(&mut t.standby, p);
            vec_set_remove(&mut t.wrote, p);
            proof {
                assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
                assert(t.spec_view() == unfence(after_procs.tensors[x], p));
            }
            self.insert_tensor(x, t);
            proof {
                let cur = self.spec_view();
                assert forall|y: TensorId| #[trigger] cur.tensors.contains_key(y) implies
                    cur.tensors[y] == (if exists|m: int| 0 <= m < i + 1 && ids@[m] == y {
                        unfence(after_procs.tensors[y], p)
                    } else {
                        after_procs.tensors[y]
                    }) by {
                    if y == x {
                        assert(ids@[i as int] == y);
                    } else if exists|m: int| 0 <= m < i + 1 && ids@[m] == y {
                        let m = choose|m: int| 0 <= m < i + 1 && ids@[m] == y;
                        assert(m < i);
                    }
                };
                assert(cur.tensors.dom() =~= after_procs.tensors.dom());
            }
            i += 1;
        }
        proof {
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.tensors =~= Map::new(
                mid.tensors.dom(),
                |id: (TensorKey, LocationId)| SpecTensor {
                    writer: if mid.tensors[id].writer == Some(p) { None } else { mid.tensors[id].writer },
                    standby: mid.tensors[id].standby.remove(p),
                    wrote: mid.tensors[id].wrote.remove(p),
                    ..mid.tensors[id]
                },
            )) by {
                assert forall|y: TensorId| #[trigger] post.tensors.contains_key(y) implies post.tensors[y] == (SpecTensor {
                    writer: if mid.tensors[y].writer == Some(p) { None } else { mid.tensors[y].writer },
                    standby: mid.tensors[y].standby.remove(p),
                    wrote: mid.tensors[y].wrote.remove(p),
                    ..mid.tensors[y]
                }) by {
                    if ids@.contains(y) {
                        let m = choose|m: int| 0 <= m < ids@.len() && ids@[m] == y;
                    } else {
                        assert(!tensor_refers(mid.tensors[y], p));
                        assert(mid.tensors[y].standby.remove(p) =~= mid.tensors[y].standby);
                        assert(mid.tensors[y].wrote.remove(p) =~= mid.tensors[y].wrote);
                    }
                };
            };
            assert(spec_shoot_done(mid, post, p));
            assert(spec_fenced(pre, post, p));
            lemma_step_fenced_preserves(pre, post, p);
            lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
        }
    }

    /// Forgets every process and head nothing refers to any more.
    pub(crate) fn do_prune(&mut self)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Prune),
    {
        let ghost pre = old(self).spec_view();
        let mut kept: Vec<(ProcId, ProcState)> = Vec::new();
        let ghost mut forgotten: Set<ProcId> = Set::empty();
        let mut i: usize = 0;
        proof {
            lemma_kv_dom_finite(self.procs@);
        }
        while i < self.procs.len()
            invariant
                self.wf_struct(),
                self == old(self),
                pre == old(self).spec_view(),
                pre.spec_inv(),
                0 <= i <= self.procs@.len(),
                kv_unique(kept@),
                forall|k: int| 0 <= k < kept@.len() ==> kept@[k].1.wf(),
                forall|q: ProcId| #[trigger] kv_map(kept@).contains_key(q) <==> (
                    (exists|j: int| 0 <= j < i && self.procs@[j].0 == q) && !forgotten.contains(q)),
                forall|q: ProcId| #[trigger] kv_map(kept@).contains_key(q) ==>
                    pre.procs.contains_key(q) && kv_map(kept@)[q].spec_view() == pre.procs[q],
                forall|q: ProcId| #[trigger] forgotten.contains(q) ==> spec_forgettable_proc(pre, q)
                    && (exists|j: int| 0 <= j < i && self.procs@[j].0 == q),
            decreases self.procs@.len() - i,
        {
            let p = self.procs[i].0;
            proof {
                lemma_kv_dom_finite(self.procs@);
                assert(pre.procs.contains_key(p) && pre.procs[p] == self.procs@[i as int].1.spec_view());
            }
            let closed = matches!(self.procs[i].1.lifecycle, ProcLifecycle::Closed);
            let killing = matches!(self.procs[i].1.shoot, ShootState::Killing);
            if closed && !killing && !self.refers_any(p) {
                proof {
                    forgotten = forgotten.insert(p);
                    assert(spec_forgettable_proc(pre, p));
                    assert(0 <= i < i + 1 && self.procs@[i as int].0 == p);
                    assert forall|q: ProcId| #[trigger] kv_map(kept@).contains_key(q) <==> (
                        (exists|j: int| 0 <= j < i + 1 && self.procs@[j].0 == q) && !forgotten.contains(q)) by {
                        if exists|j: int| 0 <= j < i + 1 && self.procs@[j].0 == q {
                            let j = choose|j: int| 0 <= j < i + 1 && self.procs@[j].0 == q;
                            if j == i {
                                assert(forgotten.contains(q));
                            }
                        }
                    };
                }
            } else {
                let src = &self.procs[i].1;
                let st = ProcState {
                    identity: src.identity,
                    lifecycle: src.lifecycle,
                    epoch: src.epoch,
                    claim: src.claim,
                    alive: src.alive,
                    shoot: src.shoot,
                    reservations: copy_vec(&src.reservations),
                };
                proof {
                    lemma_kv_dom_finite(kept@);
                    assert(!kv_dom(kept@).contains(p)) by {
                        if kv_map(kept@).contains_key(p) {
                            let j = choose|j: int| 0 <= j < i && self.procs@[j].0 == p;
                            assert(self.procs@[j].0 == self.procs@[i as int].0);
                        }
                    };
                    assert(st.spec_view() == pre.procs[p]);
                    assert(!forgotten.contains(p)) by {
                        if forgotten.contains(p) {
                            let j = choose|j: int| 0 <= j < i && self.procs@[j].0 == p;
                            assert(self.procs@[j].0 == self.procs@[i as int].0);
                        }
                    };
                }
                let ghost before = kept@;
                kept.push((p, st));
                proof {
                    lemma_kv_push_fresh(before, p, st);
                    assert forall|q: ProcId| #[trigger] kv_map(kept@).contains_key(q) <==> (
                        (exists|j: int| 0 <= j < i + 1 && self.procs@[j].0 == q) && !forgotten.contains(q)) by {
                        if q == p {
                            assert(0 <= i < i + 1 && self.procs@[i as int].0 == q);
                        } else {
                            assert(kv_map(kept@).contains_key(q) <==> kv_map(before).contains_key(q));
                            if exists|j: int| 0 <= j < i + 1 && self.procs@[j].0 == q {
                                let j = choose|j: int| 0 <= j < i + 1 && self.procs@[j].0 == q;
                                assert(j != i);
                            }
                        }
                    };
                    assert forall|k: int| 0 <= k < kept@.len() implies kept@[k].1.wf() by {
                        if k < before.len() {
                            assert(kept@[k] == before[k]);
                        }
                    };
                }
            }
            i += 1;
        }
        proof {
            // Every process is kept or forgotten.
            assert forall|q: ProcId| #[trigger] kv_map(kept@).contains_key(q) <==> (
                pre.procs.contains_key(q) && !forgotten.contains(q)) by {
                if pre.procs.contains_key(q) {
                    let ks = self.procs@.map_values(|e: (ProcId, ProcState)| e.0);
                    assert(kv_dom(self.procs@).contains(q));
                    assert(ks.contains(q));
                    let j = choose|j: int| 0 <= j < ks.len() && #[trigger] ks[j] == q;
                    assert(self.procs@[j].0 == q);
                }
                if exists|j: int| 0 <= j < i && self.procs@[j].0 == q {
                    let j = choose|j: int| 0 <= j < i && self.procs@[j].0 == q;
                    assert(kv_dom(self.procs@).contains(self.procs@[j].0));
                }
            };
        }
        self.procs = kept;
        proof {
            let mid = self.spec_view();
            lemma_kv_dom_finite(self.procs@);
            assert(mid.procs =~= pre.procs.remove_keys(forgotten));
        }
        let ghost mid_procs = self.spec_view().procs;
        let mut kept_heads: Vec<(HeadId, (DeploymentId, bool))> = Vec::new();
        let ghost mut gone_heads: Set<HeadId> = Set::empty();
        let mut h: usize = 0;
        while h < self.heads.len()
            invariant
                self.wf_struct(),
                pre == old(self).spec_view(),
                0 <= h <= self.heads@.len(),
                self.heads@ == old(self).heads@,
                pre.heads == kv_map(self.heads@),
                kv_unique(self.heads@),
                kv_unique(kept_heads@),
                forall|q: HeadId| #[trigger] kv_map(kept_heads@).contains_key(q) <==> (
                    (exists|j: int| 0 <= j < h && self.heads@[j].0 == q) && !gone_heads.contains(q)),
                forall|q: HeadId| #[trigger] kv_map(kept_heads@).contains_key(q) ==> kv_map(kept_heads@)[q] == kv_map(self.heads@)[q],
                forall|q: HeadId| #[trigger] gone_heads.contains(q) ==> spec_forgettable_head(pre, q)
                    && (exists|j: int| 0 <= j < h && self.heads@[j].0 == q),
                self.spec_view().deployments == pre.deployments,
                self.spec_view().sessions == pre.sessions,
                self.spec_view().procs == mid_procs,
                self.queued() == old(self).queued(),
                self.deployments@ == old(self).deployments@,
                self.sessions@ == old(self).sessions@,
                self.limits@ == old(self).limits@,
                self.lost@ == old(self).lost@,
                self.weights_only@ == old(self).weights_only@,
                self.ts_reservations@ == old(self).ts_reservations@,
                self.gpu_locations@ == old(self).gpu_locations@,
                self.device_room@ == old(self).device_room@,
                self.tensors == old(self).tensors,
                self.storages == old(self).storages,
            decreases self.heads@.len() - h,
        {
            let (hid, (hd, connected)) = self.heads[h];
            let forgettable = !connected && !self.heads_any(hid) && !self.opened_any(hid);
            proof {
                lemma_kv_dom_finite(self.heads@);
                assert(pre.heads.contains_key(hid) && pre.heads[hid] == (hd, connected));
            }
            if forgettable {
                proof {
                    gone_heads = gone_heads.insert(hid);
                    assert(spec_forgettable_head(pre, hid));
                    assert(0 <= h < h + 1 && self.heads@[h as int].0 == hid);
                    assert forall|q: HeadId| #[trigger] kv_map(kept_heads@).contains_key(q) <==> (
                        (exists|j: int| 0 <= j < h + 1 && self.heads@[j].0 == q) && !gone_heads.contains(q)) by {
                        if exists|j: int| 0 <= j < h + 1 && self.heads@[j].0 == q {
                            let j = choose|j: int| 0 <= j < h + 1 && self.heads@[j].0 == q;
                            if j == h {
                                assert(gone_heads.contains(q));
                            }
                        }
                    };
                }
            } else {
                proof {
                    lemma_kv_dom_finite(kept_heads@);
                    assert(!kv_dom(kept_heads@).contains(hid)) by {
                        if kv_map(kept_heads@).contains_key(hid) {
                            let j = choose|j: int| 0 <= j < h && self.heads@[j].0 == hid;
                            assert(self.heads@[j].0 == self.heads@[h as int].0);
                        }
                    };
                    assert(!gone_heads.contains(hid)) by {
                        if gone_heads.contains(hid) {
                            let j = choose|j: int| 0 <= j < h && self.heads@[j].0 == hid;
                            assert(self.heads@[j].0 == self.heads@[h as int].0);
                        }
                    };
                }
                let ghost before = kept_heads@;
                kept_heads.push((hid, (hd, connected)));
                proof {
                    lemma_kv_push_fresh(before, hid, (hd, connected));
                    assert forall|q: HeadId| #[trigger] kv_map(kept_heads@).contains_key(q) <==> (
                        (exists|j: int| 0 <= j < h + 1 && self.heads@[j].0 == q) && !gone_heads.contains(q)) by {
                        if q == hid {
                            assert(0 <= h < h + 1 && self.heads@[h as int].0 == q);
                        } else {
                            assert(kv_map(kept_heads@).contains_key(q) <==> kv_map(before).contains_key(q));
                            if exists|j: int| 0 <= j < h + 1 && self.heads@[j].0 == q {
                                let j = choose|j: int| 0 <= j < h + 1 && self.heads@[j].0 == q;
                                assert(j != h);
                            }
                        }
                    };
                }
            }
            h += 1;
        }
        proof {
            lemma_kv_dom_finite(self.heads@);
            assert forall|q: HeadId| #[trigger] kv_map(kept_heads@).contains_key(q) <==> (
                pre.heads.contains_key(q) && !gone_heads.contains(q)) by {
                if pre.heads.contains_key(q) {
                    let ks = self.heads@.map_values(|e: (HeadId, (DeploymentId, bool))| e.0);
                    assert(kv_dom(self.heads@).contains(q));
                    assert(ks.contains(q));
                    let j = choose|j: int| 0 <= j < ks.len() && #[trigger] ks[j] == q;
                    assert(self.heads@[j].0 == q);
                }
                if exists|j: int| 0 <= j < h && self.heads@[j].0 == q {
                    let j = choose|j: int| 0 <= j < h && self.heads@[j].0 == q;
                    assert(kv_dom(self.heads@).contains(self.heads@[j].0));
                }
            };
        }
        self.heads = kept_heads;
        proof {
            let post = self.spec_view();
            lemma_kv_dom_finite(self.heads@);
            assert(post.procs =~= pre.procs.remove_keys(forgotten));
            assert(post.heads =~= pre.heads.remove_keys(gone_heads));
            assert(post == (DeviceStorageSpec { procs: post.procs, heads: post.heads, ..pre }));
            assert(spec_prune(pre, post, forgotten, gone_heads));
            lemma_step_prune_preserves(pre, post, forgotten, gone_heads);
            assert(appended(old(self).queued(), self.queued()) =~= Seq::<Output>::empty());
            assert forall|p: ProcId| !newly_killing(pre, post, p) by {
                if post.procs.contains_key(p) {
                    assert(post.procs[p] == pre.procs[p]);
                }
            };
            lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
        }
    }

    /// Whether `h` is the head of a deployment.
    pub(crate) fn heads_any(&self, h: HeadId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            !res ==> forall|d: DeploymentId| #[trigger] self.spec_view().deployments.contains_key(d) ==>
                self.spec_view().deployments[d].head != Some(h),
    {
        let mut i: usize = 0;
        while i < self.deployments.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.deployments@.len(),
                forall|j: int| 0 <= j < i ==> self.deployments@[j].1.head != Some(h),
            decreases self.deployments@.len() - i,
        {
            if self.deployments[i].1.head == Some(h) {
                return true;
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.deployments@);
            assert forall|d: DeploymentId| #[trigger] self.spec_view().deployments.contains_key(d) implies
                self.spec_view().deployments[d].head != Some(h) by {
                let j = choose|j: int| 0 <= j < self.deployments@.len() && self.deployments@[j].0 == d;
            };
        }
        false
    }

    /// Whether `h` opened a session that has not closed.
    pub(crate) fn opened_any(&self, h: HeadId) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            !res ==> forall|k: SessionId| #[trigger] self.spec_view().sessions.contains_key(k) ==>
                self.spec_view().sessions[k].0 != h,
    {
        let mut i: usize = 0;
        while i < self.sessions.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.sessions@.len(),
                forall|j: int| 0 <= j < i ==> self.sessions@[j].1.0 != h,
            decreases self.sessions@.len() - i,
        {
            if self.sessions[i].1.0 == h {
                return true;
            }
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(self.sessions@);
            assert forall|k: SessionId| #[trigger] self.spec_view().sessions.contains_key(k) implies
                self.spec_view().sessions[k].0 != h by {
                let j = choose|j: int| 0 <= j < self.sessions@.len() && self.sessions@[j].0 == k;
            };
        }
        false
    }

}

} // verus!
