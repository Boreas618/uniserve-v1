//! The heads' steps: connecting, claiming a deployment and its epochs, ending an epoch's
//! retention of scopes, publishing epochs, and keeping an epoch's weights alone; and the fences a
//! claim starts.

use vstd::prelude::*;

use crate::collections::DenseMap;

#[cfg(verus_keep_ghost)]
use super::actions::*;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
use super::ops::*;
use super::retention::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

impl DeviceStorage {
    pub(crate) fn build_claim_dep(
        dep: &DeploymentState,
        head: HeadId,
        claimant: ClaimantId,
        scopes: Vec<ScopeId>,
        epoch: EpochId,
        retire: &Vec<EpochId>,
        held: bool,
    ) -> (res: (Vec<EpochId>, DeploymentState))
        requires
            dep.wf(),
            seq_unique(scopes@),
            seq_unique(retire@),
            !retire@.to_set().contains(epoch),
            held || dep.claim < u64::MAX,
        ensures
            seq_unique(res.0@),
            res.1.wf(),
            ({
                let dep0 = dep.spec_view();
                let g_trial = dep0.epochs.difference(dep0.published);
                let g_retired = if held { retire@.to_set() } else { retire@.to_set().union(g_trial.remove(epoch)) };
                let g_epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(g_retired);
                let g_pub1 = (if held { dep0.published } else { Set::empty() }).intersect(g_epochs1);
                let g_disc1 = if held { dep0.discarded.union(g_trial.intersect(g_retired)) } else { Set::empty() };
                let g_claim1: nat = if held { dep0.claim } else { dep0.claim + 1 };
                let named0 = if held { dep0.named } else { Map::empty() };
                let ep_named0 = if named0.contains_key(epoch) { named0[epoch] } else { Map::empty() };
                let g_named1 = Map::new(
                    g_epochs1.filter(|e: EpochId| e == epoch || named0.contains_key(e)),
                    |e: EpochId| if e == epoch { ep_named0.insert(claimant, scopes@.to_set()) } else { named0[e] },
                );
                &&& res.0@.to_set() =~= g_retired
                &&& res.1.spec_view() == (SpecDep {
                    claim: g_claim1,
                    head: Some(head),
                    epochs: g_epochs1,
                    published: g_pub1,
                    discarded: g_disc1,
                    named: g_named1,
                })
            }),
    {
        let mut trial: Vec<EpochId> = Vec::new();
        let mut i: usize = 0;
        while i < dep.epochs.len()
            invariant
                0 <= i <= dep.epochs@.len(),
                dep.wf(),
                seq_unique(trial@),
                forall|e: EpochId| trial@.to_set().contains(e) <==>
                    exists|j: int| 0 <= j < i && dep.epochs@[j] == e && !dep.published@.to_set().contains(e),
            decreases dep.epochs@.len() - i,
        {
            let e = dep.epochs[i];
            if !vec_set_contains(&dep.published, e) {
                vec_set_insert(&mut trial, e);
            }
            i += 1;
        }
        let mut retired = copy_vec(retire);
        if !held {
            let mut ti: usize = 0;
            while ti < trial.len()
                invariant
                    0 <= ti <= trial@.len(),
                    seq_unique(retired@),
                    forall|e: EpochId| retired@.to_set().contains(e) <==> (
                        retire@.to_set().contains(e)
                        || exists|j: int| 0 <= j < ti && trial@[j] == e && e != epoch
                    ),
                decreases trial@.len() - ti,
            {
                let t = trial[ti];
                let ghost pre_ret = retired@.to_set();
                if t != epoch {
                    vec_set_insert(&mut retired, t);
                }
                proof {
                    assert forall|e: EpochId| retired@.to_set().contains(e) <==> (
                        retire@.to_set().contains(e)
                        || exists|j: int| 0 <= j < ti + 1 && trial@[j] == e && e != epoch
                    ) by {
                        if retired@.to_set().contains(e) {
                            if !pre_ret.contains(e) {
                                assert(e == t && t != epoch);
                                assert(trial@[ti as int] == e && e != epoch);
                            }
                        }
                        if exists|j: int| 0 <= j < ti + 1 && trial@[j] == e && e != epoch {
                            let j = choose|j: int| 0 <= j < ti + 1 && trial@[j] == e && e != epoch;
                            if j == ti as int {
                                assert(e == t && t != epoch);
                            }
                        }
                    };
                }
                ti += 1;
            }
        }
        let mut epochs1: Vec<EpochId> = Vec::new();
        if held {
            let mut ei: usize = 0;
            while ei < dep.epochs.len()
                invariant
                    0 <= ei <= dep.epochs@.len(),
                    seq_unique(epochs1@),
                    forall|e: EpochId| epochs1@.to_set().contains(e) <==>
                        exists|j: int| 0 <= j < ei && dep.epochs@[j] == e && !retired@.to_set().contains(e),
                decreases dep.epochs@.len() - ei,
            {
                let e = dep.epochs[ei];
                if !vec_set_contains(&retired, e) {
                    vec_set_insert(&mut epochs1, e);
                }
                ei += 1;
            }
        }
        vec_set_insert(&mut epochs1, epoch);

        let mut pub1: Vec<EpochId> = Vec::new();
        let mut disc1: Vec<EpochId> = Vec::new();
        let mut named1: NamedScopes = Vec::new();
        let claim_now: u64;
        if held {
            claim_now = dep.claim;
            let mut pi: usize = 0;
            while pi < dep.published.len()
                invariant
                    0 <= pi <= dep.published@.len(),
                    seq_unique(pub1@),
                    forall|e: EpochId| pub1@.to_set().contains(e) <==>
                        exists|j: int| 0 <= j < pi && dep.published@[j] == e && epochs1@.to_set().contains(e),
                decreases dep.published@.len() - pi,
            {
                let e = dep.published[pi];
                if vec_set_contains(&epochs1, e) {
                    vec_set_insert(&mut pub1, e);
                }
                pi += 1;
            }
            disc1 = copy_vec(&dep.discarded);
            let mut ti: usize = 0;
            while ti < trial.len()
                invariant
                    0 <= ti <= trial@.len(),
                    seq_unique(disc1@),
                    forall|e: EpochId| disc1@.to_set().contains(e) <==> (
                        dep.discarded@.to_set().contains(e)
                        || exists|j: int| 0 <= j < ti && trial@[j] == e && retired@.to_set().contains(e)
                    ),
                decreases trial@.len() - ti,
            {
                let t = trial[ti];
                if vec_set_contains(&retired, t) {
                    vec_set_insert(&mut disc1, t);
                }
                ti += 1;
            }
            let mut ni: usize = 0;
            while ni < dep.named.len()
                invariant
                    0 <= ni <= dep.named@.len(),
                    dep.wf(),
                    kv_unique(named1@),
                    forall|k: int| 0 <= k < named1@.len() ==> {
                        &&& kv_unique(named1@[k].1@)
                        &&& forall|m: int| 0 <= m < named1@[k].1@.len() ==> seq_unique(named1@[k].1@[m].1@)
                    },
                    forall|e: EpochId| kv_dom(named1@).contains(e) <==> (
                        exists|j: int| 0 <= j < ni && dep.named@[j].0 == e && epochs1@.to_set().contains(e)
                    ),
                    forall|e: EpochId| kv_dom(named1@).contains(e) ==>
                        kv_dom(kv_map(named1@)[e]@) =~= kv_dom(kv_map(dep.named@)[e]@)
                        && forall|cl: ClaimantId| kv_dom(kv_map(dep.named@)[e]@).contains(cl) ==>
                            kv_map(kv_map(named1@)[e]@)[cl]@ =~= kv_map(kv_map(dep.named@)[e]@)[cl]@,
                decreases dep.named@.len() - ni,
            {
                let ep = dep.named[ni].0;
                if vec_set_contains(&epochs1, ep) {
                    let by_cl_copy = Self::clone_by_claimant(&dep.named[ni].1);
                    proof {
                        lemma_kv_dom_finite(named1@);
                        lemma_kv_dom_finite(dep.named@);
                        assert(!kv_dom(named1@).contains(ep));
                    }
                    let ghost pre_n = named1@;
                    named1.push((ep, by_cl_copy));
                    proof { lemma_kv_push_fresh(pre_n, ep, by_cl_copy); }
                }
                ni += 1;
            }
        } else {
            claim_now = dep.claim + 1;
        }
        Self::set_named_scopes(&mut named1, epoch, claimant, scopes);
        let new_dep = DeploymentState {
            claim: claim_now,
            secret: dep.secret,
            head: Some(head),
            epochs: epochs1,
            published: pub1,
            discarded: disc1,
            named: named1,
        };
        proof {
            let dep0 = dep.spec_view();
            let g_trial = dep0.epochs.difference(dep0.published);
            assert(trial@.to_set() =~= g_trial);
            let g_retired = if held { retire@.to_set() } else { retire@.to_set().union(g_trial.remove(epoch)) };
            assert(retired@.to_set() =~= g_retired);
            let g_epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(g_retired);
            assert(new_dep.epochs@.to_set() =~= g_epochs1);
            let g_pub1 = (if held { dep0.published } else { Set::empty() }).intersect(g_epochs1);
            assert(new_dep.published@.to_set() =~= g_pub1);
            let g_disc1 = if held { dep0.discarded.union(g_trial.intersect(g_retired)) } else { Set::empty() };
            assert(new_dep.discarded@.to_set() =~= g_disc1);
            let named0 = if held { dep0.named } else { Map::empty() };
            let ep_named0 = if named0.contains_key(epoch) { named0[epoch] } else { Map::empty() };
            let g_named1 = Map::new(
                g_epochs1.filter(|e: EpochId| e == epoch || named0.contains_key(e)),
                |e: EpochId| if e == epoch { ep_named0.insert(claimant, scopes@.to_set()) } else { named0[e] },
            );
            assert(new_dep.spec_view().named =~= g_named1) by {
                lemma_kv_dom_finite(dep.named@);
                lemma_kv_dom_finite(new_dep.named@);
                let actual = new_dep.spec_view().named;
                assert(actual.dom() =~= g_named1.dom());
                assert forall|e: EpochId| actual.contains_key(e) implies actual[e] =~= g_named1[e] by {};
            };
        }
        (retired, new_dep)
    }

    pub(crate) fn clone_by_claimant(src: &Vec<(ClaimantId, Vec<ScopeId>)>) -> (res: Vec<(ClaimantId, Vec<ScopeId>)>)
        requires
            kv_unique(src@),
            forall|i: int| 0 <= i < src@.len() ==> seq_unique(src@[i].1@),
        ensures
            res@.len() == src@.len(),
            kv_unique(res@),
            forall|i: int| 0 <= i < res@.len() ==> res@[i].0 == src@[i].0 && res@[i].1@ =~= src@[i].1@,
            forall|i: int| 0 <= i < res@.len() ==> seq_unique(res@[i].1@),
            kv_dom(res@) =~= kv_dom(src@),
            forall|cl: ClaimantId| kv_dom(src@).contains(cl) ==>
                kv_map(res@)[cl]@ =~= kv_map(src@)[cl]@,
    {
        let mut out: Vec<(ClaimantId, Vec<ScopeId>)> = Vec::new();
        let mut i: usize = 0;
        while i < src.len()
            invariant
                0 <= i <= src@.len(),
                out@.len() == i,
                forall|j: int| 0 <= j < i ==> out@[j].0 == src@[j].0 && out@[j].1@ =~= src@[j].1@,
            decreases src@.len() - i,
        {
            let cl = src[i].0;
            let scs = copy_vec(&src[i].1);
            out.push((cl, scs));
            i += 1;
        }
        proof {
            lemma_kv_dom_finite(src@);
            lemma_kv_dom_finite(out@);
            assert(out@.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0) =~= src@.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0));
        }
        out
    }

    pub(crate) fn set_named_scopes(
        named: &mut NamedScopes,
        epoch: EpochId,
        claimant: ClaimantId,
        scopes: Vec<ScopeId>,
    )
        requires
            kv_unique(old(named)@),
            forall|i: int| 0 <= i < old(named)@.len() ==> {
                &&& kv_unique((#[trigger] old(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < old(named)@[i].1@.len() ==> seq_unique((#[trigger] old(named)@[i].1@[j]).1@)
            },
            seq_unique(scopes@),
        ensures
            kv_unique(final(named)@),
            forall|i: int| 0 <= i < final(named)@.len() ==> {
                &&& kv_unique((#[trigger] final(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < final(named)@[i].1@.len() ==> seq_unique((#[trigger] final(named)@[i].1@[j]).1@)
            },
            kv_dom(final(named)@) =~= kv_dom(old(named)@).insert(epoch),
            forall|e: EpochId| kv_dom(final(named)@).contains(e) && e != epoch ==>
                kv_map(final(named)@)[e] == kv_map(old(named)@)[e],
            kv_dom(kv_map(final(named)@)[epoch]@) =~= (
                if kv_dom(old(named)@).contains(epoch) {
                    kv_dom(kv_map(old(named)@)[epoch]@)
                } else {
                    Set::empty()
                }
            ).insert(claimant),
            kv_map(kv_map(final(named)@)[epoch]@)[claimant]@ =~= scopes@,
            forall|cl: ClaimantId| kv_dom(kv_map(final(named)@)[epoch]@).contains(cl) && cl != claimant ==>
                kv_dom(old(named)@).contains(epoch)
                && kv_dom(kv_map(old(named)@)[epoch]@).contains(cl)
                && kv_map(kv_map(final(named)@)[epoch]@)[cl]@ =~= kv_map(kv_map(old(named)@)[epoch]@)[cl]@,
    {
        let mut i: usize = 0;
        while i < named.len()
            invariant
                0 <= i <= named@.len(),
                named@ == old(named)@,
                seq_unique(scopes@),
                kv_unique(named@),
                forall|a: int| 0 <= a < named@.len() ==> {
                    &&& kv_unique((#[trigger] named@[a]).1@)
                    &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                },
                forall|j: int| 0 <= j < i ==> named@[j].0 != epoch,
            decreases named@.len() - i,
        {
            if named[i].0 == epoch {
                let ghost pre_by = named@[i as int].1@;
                let ghost scopes_v = scopes@;
                let mut found_j: Option<usize> = None;
                let mut j: usize = 0;
                while j < named[i].1.len() && found_j.is_none()
                    invariant
                        0 <= i < named@.len(),
                        0 <= j <= named@[i as int].1@.len(),
                        named@ == old(named)@,
                        named@[i as int].1@ == pre_by,
                        seq_unique(scopes@),
                        scopes_v == scopes@,
                        kv_unique(pre_by),
                        forall|b: int| 0 <= b < pre_by.len() ==> seq_unique((#[trigger] pre_by[b]).1@),
                        match found_j {
                            Some(jj) => 0 <= jj < pre_by.len() && pre_by[jj as int].0 == claimant,
                            None => forall|k: int| 0 <= k < j ==> pre_by[k].0 != claimant,
                        },
                    decreases named@[i as int].1@.len() - j,
                {
                    if named[i].1[j].0 == claimant {
                        found_j = Some(j);
                    }
                    j += 1;
                }
                match found_j {
                    Some(jj) => {
                        named[i].1[jj].1 = scopes;
                        proof {
                            lemma_kv_field_update(pre_by, named@[i as int].1@, jj as int);
                            lemma_kv_field_update(old(named)@, named@, i as int);
                            assert forall|a: int| 0 <= a < named@.len() implies {
                                &&& kv_unique((#[trigger] named@[a]).1@)
                                &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                            } by {
                                if a == i as int {
                                    assert forall|b: int| 0 <= b < named@[a].1@.len() implies seq_unique((#[trigger] named@[a].1@[b]).1@) by {
                                        if b != jj as int {
                                            assert(named@[a].1@[b] == pre_by[b]);
                                        } else {
                                            assert(named@[a].1@[b].1@ == scopes_v);
                                        }
                                    };
                                }
                            };
                        }
                    }
                    None => {
                        proof {
                            lemma_kv_dom_finite(pre_by);
                            assert(!kv_dom(pre_by).contains(claimant)) by {
                                if kv_dom(pre_by).contains(claimant) {
                                    let k = choose|k: int| 0 <= k < pre_by.len() && pre_by[k].0 == claimant;
                                    assert(pre_by[k].0 != claimant);
                                }
                            };
                        }
                        named[i].1.push((claimant, scopes));
                        proof {
                            lemma_kv_push_fresh(pre_by, claimant, scopes);
                            lemma_kv_field_update(old(named)@, named@, i as int);
                            assert forall|a: int| 0 <= a < named@.len() implies {
                                &&& kv_unique((#[trigger] named@[a]).1@)
                                &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                            } by {
                                if a == i as int {
                                    assert forall|b: int| 0 <= b < named@[a].1@.len() implies seq_unique((#[trigger] named@[a].1@[b]).1@) by {
                                        if b < pre_by.len() {
                                            assert(named@[a].1@[b] == pre_by[b]);
                                        } else {
                                            assert(b == pre_by.len());
                                            assert(named@[a].1@[b].1@ == scopes_v);
                                        }
                                    };
                                }
                            };
                        }
                    }
                }
                return;
            }
            i += 1;
        }
        let mut by_cl: Vec<(ClaimantId, Vec<ScopeId>)> = Vec::new();
        by_cl.push((claimant, scopes));
        proof {
            lemma_kv_dom_finite(old(named)@);
            lemma_kv_push_fresh(Seq::empty(), claimant, scopes);
        }
        named.push((epoch, by_cl));
        proof {
            lemma_kv_push_fresh(old(named)@, epoch, by_cl);
            lemma_kv_dom_finite(final(named)@);
        }
    }

    pub(crate) fn prune_limits_claim(&mut self, d: DeploymentId, retired: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).outputs == old(self).outputs,
            final(self).same_small_but_lists(old(self)),
            final(self).spec_view() == (SpecDeviceStorage {
                limits: old(self).spec_view().limits.remove_keys(
                    old(self).spec_view().limits.dom().filter(|k: (DeploymentId, LocationId, EpochId)|
                        k.0 == d && retired@.to_set().contains(k.2))),
                ..old(self).spec_view()
            }),
    {
        let mut kept: Vec<((DeploymentId, LocationId, EpochId), u64)> = Vec::new();
        let mut i: usize = 0;
        while i < self.limits.len()
            invariant
                0 <= i <= self.limits@.len(),
                self.wf_struct(),
                kv_unique(kept@),
                forall|j: int| 0 <= j < kept@.len() ==> kept@[j].1 > 0,
                forall|k: (DeploymentId, LocationId, EpochId)| kv_dom(kept@).contains(k) <==>
                    exists|j: int| 0 <= j < i && self.limits@[j].0 == k
                        && !(k.0 == d && retired@.to_set().contains(k.2)),
                forall|k: (DeploymentId, LocationId, EpochId)| kv_dom(kept@).contains(k) ==>
                    kv_map(kept@)[k] == kv_map(self.limits@)[k],
            decreases self.limits@.len() - i,
        {
            let (k, v) = self.limits[i];
            if !(k.0 == d && vec_set_contains(retired, k.2)) {
                proof {
                    lemma_kv_dom_finite(kept@);
                    lemma_kv_dom_finite(self.limits@);
                    assert(!kv_dom(kept@).contains(k));
                }
                let ghost pre_k = kept@;
                kept.push((k, v));
                proof { lemma_kv_push_fresh(pre_k, k, v); }
            }
            i += 1;
        }
        self.limits = kept;
        proof {
            lemma_kv_dom_finite(old(self).limits@);
            lemma_kv_dom_finite(self.limits@);
            assert(self.spec_view().limits =~= old(self).spec_view().limits.remove_keys(
                old(self).spec_view().limits.dom().filter(|k: (DeploymentId, LocationId, EpochId)|
                    k.0 == d && retired@.to_set().contains(k.2))));
        }
    }

    pub(crate) fn prune_lost_claim(&mut self, d: DeploymentId, held: bool, retired: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).outputs == old(self).outputs,
            final(self).same_small_but_lists(old(self)),
            final(self).spec_view() == (SpecDeviceStorage {
                lost: old(self).spec_view().lost.remove_keys(
                    old(self).spec_view().lost.dom().filter(|r: Retainer|
                        r.0 == d && (!held || retired@.to_set().contains(r.2)))),
                ..old(self).spec_view()
            }),
    {
        let mut kept: Vec<(Retainer, SlotMap)> = Vec::new();
        let mut i: usize = 0;
        while i < self.lost.len()
            invariant
                0 <= i <= self.lost@.len(),
                self.wf_struct(),
                kv_unique(kept@),
                forall|j: int| 0 <= j < kept@.len() ==> slot_map_wf(kept@[j].1@) && kept@[j].1@.len() > 0,
                forall|r: Retainer| kv_dom(kept@).contains(r) <==>
                    exists|j: int| 0 <= j < i && self.lost@[j].0 == r
                        && !(r.0 == d && (!held || retired@.to_set().contains(r.2))),
                forall|r: Retainer| kv_dom(kept@).contains(r) ==>
                    kv_map(kept@)[r]@ =~= kv_map(self.lost@)[r]@,
            decreases self.lost@.len() - i,
        {
            let r = self.lost[i].0;
            let drop_it = r.0 == d && (!held || vec_set_contains(retired, r.2));
            if !drop_it {
                let copy = copy_vec(&self.lost[i].1);
                proof {
                    lemma_kv_dom_finite(kept@);
                    lemma_kv_dom_finite(self.lost@);
                    assert(!kv_dom(kept@).contains(r));
                }
                let ghost pre_k = kept@;
                kept.push((r, copy));
                proof { lemma_kv_push_fresh(pre_k, r, copy); }
            }
            i += 1;
        }
        self.lost = kept;
        proof {
            lemma_kv_dom_finite(old(self).lost@);
            lemma_kv_dom_finite(self.lost@);
            assert(self.spec_view().lost =~= old(self).spec_view().lost.remove_keys(
                old(self).spec_view().lost.dom().filter(|r: Retainer|
                    r.0 == d && (!held || retired@.to_set().contains(r.2)))));
        }
    }

    pub(crate) fn prune_weights_only_claim(&mut self, d: DeploymentId, held: bool, retired: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
        ensures
            final(self).wf_struct(),
            final(self).outputs == old(self).outputs,
            final(self).same_small_but_lists(old(self)),
            final(self).spec_view() == (SpecDeviceStorage {
                weights_only: old(self).spec_view().weights_only.filter(
                    |x: (DeploymentId, EpochId)| x.0 != d || (held && !retired@.to_set().contains(x.1))),
                ..old(self).spec_view()
            }),
    {
        let mut kept: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.weights_only.len()
            invariant
                0 <= i <= self.weights_only@.len(),
                self.wf_struct(),
                seq_unique(kept@),
                forall|x: (DeploymentId, EpochId)| kept@.to_set().contains(x) <==>
                    exists|j: int| 0 <= j < i && self.weights_only@[j] == x
                        && (x.0 != d || (held && !retired@.to_set().contains(x.1))),
            decreases self.weights_only@.len() - i,
        {
            let x = self.weights_only[i];
            if x.0 != d || (held && !vec_set_contains(retired, x.1)) {
                vec_set_insert(&mut kept, x);
            }
            i += 1;
        }
        self.weights_only = kept;
        proof {
            assert(self.spec_view().weights_only =~= old(self).spec_view().weights_only.filter(
                |x: (DeploymentId, EpochId)| x.0 != d || (held && !retired@.to_set().contains(x.1))));
        }
    }

    pub(crate) fn unclaim_named_epoch(
        named: &mut NamedScopes,
        epoch: EpochId,
        scopes: &Vec<ScopeId>,
    )
        requires
            kv_unique(old(named)@),
            forall|i: int| 0 <= i < old(named)@.len() ==> {
                &&& kv_unique((#[trigger] old(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < old(named)@[i].1@.len() ==> seq_unique((#[trigger] old(named)@[i].1@[j]).1@)
            },
        ensures
            kv_unique(final(named)@),
            forall|i: int| 0 <= i < final(named)@.len() ==> {
                &&& kv_unique((#[trigger] final(named)@[i]).1@)
                &&& forall|j: int| 0 <= j < final(named)@[i].1@.len() ==> seq_unique((#[trigger] final(named)@[i].1@[j]).1@)
            },
            kv_dom(final(named)@) =~= kv_dom(old(named)@),
            forall|e: EpochId| kv_dom(old(named)@).contains(e) && e != epoch ==>
                kv_map(final(named)@)[e] == kv_map(old(named)@)[e],
            kv_dom(old(named)@).contains(epoch) ==> (
                kv_dom(kv_map(final(named)@)[epoch]@) =~= kv_dom(kv_map(old(named)@)[epoch]@)
                && forall|cl: ClaimantId| kv_dom(kv_map(old(named)@)[epoch]@).contains(cl) ==>
                    kv_map(kv_map(final(named)@)[epoch]@)[cl]@.to_set()
                        =~= kv_map(kv_map(old(named)@)[epoch]@)[cl]@.to_set().difference(scopes@.to_set())
            ),
    {
        let mut ni: usize = 0;
        while ni < named.len()
            invariant
                0 <= ni <= named@.len(),
                named@ == old(named)@,
                kv_unique(named@),
                forall|a: int| 0 <= a < named@.len() ==> {
                    &&& kv_unique((#[trigger] named@[a]).1@)
                    &&& forall|b: int| 0 <= b < named@[a].1@.len() ==> seq_unique((#[trigger] named@[a].1@[b]).1@)
                },
                forall|j: int| 0 <= j < ni ==> named@[j].0 != epoch,
            decreases named@.len() - ni,
        {
            if named[ni].0 == epoch {
                let ghost pre_by = named@[ni as int].1@;
                let mut new_by: Vec<(ClaimantId, Vec<ScopeId>)> = Vec::new();
                let mut ci: usize = 0;
                while ci < named[ni].1.len()
                    invariant
                        0 <= ni < named@.len(),
                        0 <= ci <= pre_by.len(),
                        named@ == old(named)@,
                        named@[ni as int].1@ == pre_by,
                        kv_unique(pre_by),
                        forall|b: int| 0 <= b < pre_by.len() ==> seq_unique((#[trigger] pre_by[b]).1@),
                        new_by@.len() == ci,
                        kv_unique(new_by@),
                        forall|j: int| 0 <= j < ci ==> {
                            &&& new_by@[j].0 == pre_by[j].0
                            &&& seq_unique(new_by@[j].1@)
                            &&& new_by@[j].1@.to_set() =~= pre_by[j].1@.to_set().difference(scopes@.to_set())
                        },
                    decreases pre_by.len() - ci,
                {
                    let cl = named[ni].1[ci].0;
                    let mut cur_sc = copy_vec(&named[ni].1[ci].1);
                    let mut si: usize = 0;
                    while si < scopes.len()
                        invariant
                            0 <= ci < pre_by.len(),
                            0 <= si <= scopes@.len(),
                            cl == pre_by[ci as int].0,
                            seq_unique(cur_sc@),
                            forall|sc: ScopeId| cur_sc@.to_set().contains(sc) <==> (
                                pre_by[ci as int].1@.to_set().contains(sc)
                                && forall|m: int| 0 <= m < si ==> scopes@[m] != sc
                            ),
                        decreases scopes@.len() - si,
                    {
                        let rem_sc = scopes[si];
                        vec_set_remove(&mut cur_sc, rem_sc);
                        proof { assert(scopes@[si as int] == rem_sc); }
                        si += 1;
                    }
                    proof {
                        assert(cur_sc@.to_set() =~= pre_by[ci as int].1@.to_set().difference(scopes@.to_set())) by {
                            assert forall|sc: ScopeId| cur_sc@.to_set().contains(sc) <==>
                                pre_by[ci as int].1@.to_set().difference(scopes@.to_set()).contains(sc)
                            by {
                                if scopes@.to_set().contains(sc) {
                                    let m = choose|m: int| 0 <= m < scopes@.len() && scopes@[m] == sc;
                                    assert(scopes@[m] == sc);
                                }
                            };
                        };
                    }
                    proof {
                        assert forall|j: int| 0 <= j < ci implies new_by@[j].0 != cl by {
                            assert(new_by@[j].0 == pre_by[j].0);
                            assert(pre_by[j].0 != pre_by[ci as int].0);
                        };
                        assert(kv_unique(new_by@.push((cl, cur_sc)))) by {
                            let nxt = new_by@.push((cl, cur_sc));
                            assert forall|a: int, b: int| 0 <= a < nxt.len() && 0 <= b < nxt.len() && a != b
                            implies nxt[a].0 != nxt[b].0 by {
                                if a == ci as int {
                                    assert(nxt[b].0 == new_by@[b].0);
                                } else if b == ci as int {
                                    assert(nxt[a].0 == new_by@[a].0);
                                }
                            };
                        };
                    }
                    new_by.push((cl, cur_sc));
                    ci += 1;
                }
                named[ni].1 = new_by;
                proof {
                    lemma_kv_field_update(old(named)@, named@, ni as int);
                    lemma_kv_dom_finite(pre_by);
                    lemma_kv_dom_finite(named@[ni as int].1@);
                    assert(named@[ni as int].1@.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0)
                        =~= pre_by.map_values(|p: (ClaimantId, Vec<ScopeId>)| p.0));
                    assert(kv_dom(named@[ni as int].1@) =~= kv_dom(pre_by));
                    assert forall|cl: ClaimantId| kv_dom(pre_by).contains(cl) implies
                        kv_map(named@[ni as int].1@)[cl]@.to_set()
                            =~= kv_map(pre_by)[cl]@.to_set().difference(scopes@.to_set())
                    by {
                        let j = choose|j: int| 0 <= j < pre_by.len() && pre_by[j].0 == cl;
                        assert(named@[ni as int].1@[j].0 == cl);
                    };
                }
                return;
            }
            ni += 1;
        }
        proof {
            lemma_kv_dom_finite(old(named)@);
            assert(!kv_dom(old(named)@).contains(epoch)) by {
                if kv_dom(old(named)@).contains(epoch) {
                    let j = choose|j: int| 0 <= j < old(named)@.len() && old(named)@[j].0 == epoch;
                    assert(old(named)@[j].0 != epoch);
                }
            };
        }
    }


    /// Whether any tensor names `p` (as writer, standby or past writer), in O(1).
    pub(crate) fn refers_any(&self, p: ProcId) -> (res: bool)
        requires
            self.wf_ledger(),
        ensures
            res <==> exists|x: TensorId| #[trigger] self.spec_view().tensors.contains_key(x)
                && tensor_refers(self.spec_view().tensors[x], p),
    {
        proof {
            assert(self.indexes.refs.map_view().dom() =~= self.indexes.refs.dom_spec());
        }
        match self.indexes.refs.get(&p) {
            Some(set) => {
                let res = !set.is_empty();
                proof {
                    assert(set.wf());
                    assert(set.map_view().dom() =~= set.dom_spec());
                    if res {
                        set.lemma_wf_facts();
                        let x = set.keys_spec()[0];
                        assert(set.keys_spec().contains(x));
                        assert(set.dom_spec().contains(x));
                        assert(self.indexes.refs.dom_spec().contains(p));
                        assert(index_view(self.indexes.refs)[p] == set.dom_spec());
                        assert(index_has(index_view(self.indexes.refs), p, x));
                        assert(tensors_view(self.tensors).contains_key(x) && tensor_refers(tensors_view(self.tensors)[x], p));
                        assert(self.spec_view().tensors.contains_key(x) && tensor_refers(self.spec_view().tensors[x], p));
                    } else {
                        assert(set.dom_spec() =~= Set::empty());
                        assert forall|x: TensorId| #[trigger] self.spec_view().tensors.contains_key(x)
                            implies !tensor_refers(self.spec_view().tensors[x], p) by {
                            if tensor_refers(self.spec_view().tensors[x], p) {
                                assert(index_has(index_view(self.indexes.refs), p, x));
                            }
                        };
                    }
                }
                res
            }
            None => {
                proof {
                    assert forall|x: TensorId| #[trigger] self.spec_view().tensors.contains_key(x)
                        implies !tensor_refers(self.spec_view().tensors[x], p) by {
                        if tensor_refers(self.spec_view().tensors[x], p) {
                            assert(index_has(index_view(self.indexes.refs), p, x));
                        }
                    };
                }
                false
            }
        }
    }

    /// The processes a new claim of `d` must shoot down first (`claim_victims`).
    pub(crate) fn claim_victims(&self, d: DeploymentId) -> (res: Vec<ProcId>)
        requires
            self.wf_struct(),
        ensures
            seq_unique(res@),
            res@.to_set() =~= self.spec_view().claim_victims(d),
    {
        let claim = match self.find_dep(d) {
            Some(idx) => self.deployments[idx].1.claim,
            None => 0,
        };
        let ghost s = self.spec_view();
        proof {
            assert(claim as nat == s.dep_of(d).claim);
        }
        let mut out: Vec<ProcId> = Vec::new();
        let mut i: usize = 0;
        while i < self.procs.len()
            invariant
                self.wf_struct(),
                s == self.spec_view(),
                claim as nat == s.dep_of(d).claim,
                0 <= i <= self.procs@.len(),
                seq_unique(out@),
                forall|p: ProcId| #[trigger] out@.contains(p) <==> (
                    (exists|j: int| 0 <= j < i && self.procs@[j].0 == p) && s.claim_victims(d).contains(p)),
            decreases self.procs@.len() - i,
        {
            let p = self.procs[i].0;
            let shoot = self.procs[i].1.shoot;
            let dep = self.procs[i].1.identity.deployment;
            let connected = matches!(self.procs[i].1.lifecycle, ProcLifecycle::Connected);
            let pclaim = self.procs[i].1.claim;
            proof {
                lemma_kv_dom_finite(self.procs@);
                assert(s.procs.contains_key(p));
                assert(s.procs[p] == self.procs@[i as int].1.spec_view());
            }
            let victim = !matches!(shoot, RevocationState::Done) && dep == d && (connected || (
                (pclaim != claim || claim == 0) && self.refers_any(p)));
            proof {
                assert(victim == s.claim_victims(d).contains(p));
            }
            if victim {
                proof {
                    assert(!out@.contains(p)) by {
                        if out@.contains(p) {
                            let j = choose|j: int| 0 <= j < i && self.procs@[j].0 == p;
                            assert(self.procs@[j].0 == self.procs@[i as int].0);
                        }
                    };
                }
                out.push(p);
            }
            i += 1;
        }
        proof {
            assert forall|p: ProcId| #[trigger] out@.to_set().contains(p) <==> s.claim_victims(d).contains(p) by {
                if s.claim_victims(d).contains(p) {
                    lemma_kv_dom_finite(self.procs@);
                    let j = choose|j: int| 0 <= j < self.procs@.len() && self.procs@[j].0 == p;
                }
            };
        }
        out
    }

    /// Whether a fence of one of `victims` failed: a request that waits for it is refused.
    pub(crate) fn any_failed(&self, victims: &Vec<ProcId>) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res <==> exists|i: int| 0 <= i < victims@.len()
                && #[trigger] self.spec_view().procs.contains_key(victims@[i])
                && self.spec_view().procs[victims@[i]].shoot == RevocationState::Failed,
    {
        let mut i: usize = 0;
        while i < victims.len()
            invariant
                self.wf_struct(),
                0 <= i <= victims@.len(),
                forall|j: int| 0 <= j < i ==> !(#[trigger] self.spec_view().procs.contains_key(victims@[j])
                    && self.spec_view().procs[victims@[j]].shoot == RevocationState::Failed),
            decreases victims@.len() - i,
        {
            match self.find_proc(victims[i]) {
                Some(idx) => {
                    if matches!(self.procs[idx].1.shoot, RevocationState::Failed) {
                        return true;
                    }
                }
                None => {}
            }
            i += 1;
        }
        false
    }

    /// Starts the fence of every one of `victims` that none runs for yet ([`Kill`], one each)
    /// and has the request wait ([`Output::Wait`]).
    pub(crate) fn fence(&mut self, victims: &Vec<ProcId>)
        requires
            old(self).wf_struct(),
            seq_unique(victims@),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (SpecDeviceStorage {
                procs: Map::new(
                    old(self).spec_view().procs.dom(),
                    |q: ProcId| if victims@.to_set().contains(q) && old(self).spec_view().procs[q].shoot == RevocationState::None {
                        SpecProc { shoot: RevocationState::Killing, ..old(self).spec_view().procs[q] }
                    } else {
                        old(self).spec_view().procs[q]
                    },
                ),
                ..old(self).spec_view()
            }),
            grew(old(self).queued(), final(self).queued()),
            spec_effects(old(self).spec_view(), final(self).spec_view(), appended(old(self).queued(), final(self).queued())),
    {
        let ghost pre = old(self).spec_view();
        let ghost q0 = old(self).queued();
        let ghost target = Map::new(
            pre.procs.dom(),
            |q: ProcId| if victims@.to_set().contains(q) && pre.procs[q].shoot == RevocationState::None {
                SpecProc { shoot: RevocationState::Killing, ..pre.procs[q] }
            } else {
                pre.procs[q]
            },
        );
        let mut i: usize = 0;
        while i < victims.len()
            invariant
                self.wf_struct(),
                0 <= i <= victims@.len(),
                seq_unique(victims@),
                pre == old(self).spec_view(),
                self.spec_view() == (SpecDeviceStorage { procs: self.spec_view().procs, ..pre }),
                self.spec_view().procs.dom() == pre.procs.dom(),
                forall|q: ProcId| #[trigger] self.spec_view().procs.contains_key(q) ==>
                    self.spec_view().procs[q] == (if (exists|j: int| 0 <= j < i && victims@[j] == q) && pre.procs[q].shoot == RevocationState::None {
                        SpecProc { shoot: RevocationState::Killing, ..pre.procs[q] }
                    } else {
                        pre.procs[q]
                    }),
                grew(q0, self.queued()),
                forall|a: int| 0 <= a < appended(q0, self.queued()).len() ==> {
                    let o = #[trigger] appended(q0, self.queued())[a];
                    exists|j: int| 0 <= j < i && o == Output::Kill(Kill { proc_id: victims@[j] })
                        && pre.procs.contains_key(victims@[j]) && pre.procs[victims@[j]].shoot == RevocationState::None
                },
                forall|a: int, b: int| 0 <= a < b < appended(q0, self.queued()).len() ==>
                    #[trigger] appended(q0, self.queued())[a] != #[trigger] appended(q0, self.queued())[b],
                forall|j: int| 0 <= j < i && pre.procs.contains_key(victims@[j]) && pre.procs[#[trigger] victims@[j]].shoot == RevocationState::None
                    ==> appended(q0, self.queued()).contains(Output::Kill(Kill { proc_id: victims@[j] })),
            decreases victims@.len() - i,
        {
            let v = victims[i];
            let ghost before = self.queued();
            let ghost procs_before = self.procs@;
            match self.find_proc(v) {
                Some(idx) => {
                    if matches!(self.procs[idx].1.shoot, RevocationState::None) {
                        self.procs[idx].1.shoot = RevocationState::Killing;
                        self.outputs.push_back(Output::Kill(Kill { proc_id: v }));
                        proof {
                            lemma_kv_field_update(procs_before, self.procs@, idx as int);
                            lemma_grew_push(q0, before, Output::Kill(Kill { proc_id: v }));
                        }
                    }
                }
                None => {}
            }
            proof {
                lemma_kv_dom_finite(self.procs@);
                let out = appended(q0, self.queued());
                assert forall|q: ProcId| #[trigger] self.spec_view().procs.contains_key(q) implies
                    self.spec_view().procs[q] == (if (exists|j: int| 0 <= j < i + 1 && victims@[j] == q) && pre.procs[q].shoot == RevocationState::None {
                        SpecProc { shoot: RevocationState::Killing, ..pre.procs[q] }
                    } else {
                        pre.procs[q]
                    }) by {
                    if q == v {
                        assert(victims@[i as int] == q);
                    } else if exists|j: int| 0 <= j < i + 1 && victims@[j] == q {
                        let j = choose|j: int| 0 <= j < i + 1 && victims@[j] == q;
                        assert(j < i);
                    }
                };
                assert(appended(q0, before).len() <= out.len());
                assert forall|a: int| 0 <= a < out.len() implies {
                    let o = #[trigger] out[a];
                    exists|j: int| 0 <= j < i + 1 && o == Output::Kill(Kill { proc_id: victims@[j] })
                        && pre.procs.contains_key(victims@[j]) && pre.procs[victims@[j]].shoot == RevocationState::None
                } by {
                    if a < appended(q0, before).len() {
                        assert(out[a] == appended(q0, before)[a]);
                    } else {
                        assert(out[a] == Output::Kill(Kill { proc_id: v }));
                        assert(victims@[i as int] == v);
                        assert(pre.procs[v].shoot == RevocationState::None) by {
                            if !(exists|j: int| 0 <= j < i && victims@[j] == v) {
                            } else {
                                let j = choose|j: int| 0 <= j < i && victims@[j] == v;
                                assert(victims@[j] == victims@[i as int]);
                            }
                        };
                    }
                };
                assert forall|a: int, b: int| 0 <= a < b < out.len() implies #[trigger] out[a] != #[trigger] out[b] by {
                    if b >= appended(q0, before).len() {
                        if a < appended(q0, before).len() {
                            let j = choose|j: int| 0 <= j < i && appended(q0, before)[a] == Output::Kill(Kill { proc_id: victims@[j] })
                                && pre.procs.contains_key(victims@[j]) && pre.procs[victims@[j]].shoot == RevocationState::None;
                            assert(out[a] == appended(q0, before)[a]);
                            assert(victims@[j] != victims@[i as int]);
                        }
                    } else {
                        assert(out[a] == appended(q0, before)[a]);
                        assert(out[b] == appended(q0, before)[b]);
                    }
                };
                assert forall|j: int| 0 <= j < i + 1 && pre.procs.contains_key(victims@[j]) && pre.procs[#[trigger] victims@[j]].shoot == RevocationState::None
                    implies out.contains(Output::Kill(Kill { proc_id: victims@[j] })) by {
                    if j < i {
                        let a = choose|a: int| 0 <= a < appended(q0, before).len() && appended(q0, before)[a] == Output::Kill(Kill { proc_id: victims@[j] });
                        assert(out[a] == appended(q0, before)[a]);
                    } else {
                        assert(out[out.len() - 1] == Output::Kill(Kill { proc_id: v }));
                    }
                };
            }
            i += 1;
        }
        let ghost before_wait = self.queued();
        self.outputs.push_back(Output::Wait);
        proof {
            lemma_grew_push(q0, before_wait, Output::Wait);
            let post = self.spec_view();
            assert(post.procs =~= target);
            let out = appended(q0, self.queued());
            let prev = appended(q0, before_wait);
            assert forall|p: ProcId| newly_killing(pre, post, p) implies
                exists|a: int| 0 <= a < out.len() && #[trigger] out[a] == Output::Kill(Kill { proc_id: p }) by {
                assert(victims@.to_set().contains(p));
                let j = choose|j: int| 0 <= j < victims@.len() && victims@[j] == p;
                assert(pre.procs.contains_key(victims@[j]) && pre.procs[victims@[j]].shoot == RevocationState::None);
                assert(prev.contains(Output::Kill(Kill { proc_id: victims@[j] })));
                let a = choose|a: int| 0 <= a < prev.len() && prev[a] == Output::Kill(Kill { proc_id: victims@[j] });
                assert(out[a] == prev[a]);
            };
            assert forall|a: int| 0 <= a < out.len() implies match #[trigger] out[a] {
                Output::Kill(k) => newly_killing(pre, post, k.proc_id) && pre.procs[k.proc_id].shoot == RevocationState::None,
                Output::Wait => true,
                _ => false,
            } by {
                if a < out.len() - 1 {
                    let prev = appended(q0, self.queued()).subrange(0, out.len() - 1);
                }
            };
        }
    }

    /// Appends the release of `released` (when there is any): their descriptors close.
    pub(crate) fn release(&mut self, released: Vec<StorageId>)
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
            released@.len() == 0 ==> final(self).queued() == old(self).queued(),
            released@.len() > 0 ==> final(self).queued() == old(self).queued().push(Output::Release(Release { storages: released })),
            grew(old(self).queued(), final(self).queued()),
            released@.len() == 0 ==> appended(old(self).queued(), final(self).queued()) == Seq::<Output>::empty(),
            released@.len() > 0 ==> appended(old(self).queued(), final(self).queued()) == seq![Output::Release(Release { storages: released })],
    {
        proof {
            lemma_grew_refl(old(self).queued());
        }
        if released.len() > 0 {
            let ghost out = Output::Release(Release { storages: released });
            self.outputs.push_back(Output::Release(Release { storages: released }));
            proof {
                lemma_grew_push(old(self).queued(), old(self).queued(), out);
                assert(appended(old(self).queued(), self.queued()) =~= seq![out]);
            }
        }
    }

    pub(crate) fn do_head_connect(&mut self, head: HeadId, deployment: DeploymentId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::HeadConnect { head, deployment }),
    {
        match self.find_head(head) {
            Some(idx) => {
                let (existing_d, connected) = self.heads[idx].1;
                if existing_d != deployment || connected {
                    proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
                    return;
                }
                self.heads.set(idx, (head, (deployment, true)));
                proof { lemma_kv_update_at(old(self).heads@, idx as int, (deployment, true)); }
            }
            None => {
                self.heads.push((head, (deployment, true)));
                proof {
                    lemma_kv_dom_finite(old(self).heads@);
                    lemma_kv_push_fresh(old(self).heads@, head, (deployment, true));
                }
            }
        }
        let _ = self.ensure_deployment(deployment);
        proof {
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(spec_head_connect(pre, post, head, deployment));
            lemma_step_misc_preserves(pre, post);
            assert(appended(old(self).queued(), self.queued()) =~= Seq::empty());
            lemma_effects_quiet(pre, post, Seq::empty());
        }
    }

    /// `HeadMove`: the connected head `to` takes the claim of its deployment over from the
    /// connected head `from` that holds it; any other input of the kind changes nothing.
    pub(crate) fn do_head_move(&mut self, from: HeadId, to: HeadId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::HeadMove { from, to }),
    {
        proof { lemma_grew_refl(old(self).queued()); }
        let (f_idx, t_idx) = match (self.find_head(from), self.find_head(to)) {
            (Some(f), Some(t)) => (f, t),
            _ => {
                proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
                return;
            }
        };
        let (dep_id, from_connected) = self.heads[f_idx].1;
        let (to_dep, to_connected) = self.heads[t_idx].1;
        if from == to || !from_connected || !to_connected || to_dep != dep_id {
            proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
            return;
        }
        let d_idx = match self.find_dep(dep_id) {
            Some(idx) => idx,
            None => {
                proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
                return;
            }
        };
        if self.deployments[d_idx].1.head != Some(from) || self.deployments[d_idx].1.claim == 0 {
            proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
            return;
        }
        let ghost pre_deps = self.deployments@;
        self.deployments[d_idx].1.head = Some(to);
        proof {
            lemma_kv_field_update(pre_deps, self.deployments@, d_idx as int);
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(post.deployments =~= pre.deployments.insert(
                dep_id,
                SpecDep { head: Some(to), ..pre.deployments[dep_id] },
            ));
            assert(spec_head_move(pre, post, from, to));
            lemma_step_misc_preserves(pre, post);
            assert(appended(old(self).queued(), self.queued()) =~= Seq::<Output>::empty());
            lemma_effects_quiet(pre, post, Seq::empty());
        }
    }

    pub(crate) fn do_head_disconnect(&mut self, head: HeadId)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::HeadDisconnect { head }),
    {
        let h_idx = match self.find_head(head) {
            Some(idx) => idx,
            None => {
                proof { lemma_effects_quiet(old(self).spec_view(), self.spec_view(), Seq::empty()); }
                return;
            }
        };
        let dep_id = self.heads[h_idx].1.0;
        self.heads.set(h_idx, (head, (dep_id, false)));
        proof { lemma_kv_update_at(old(self).heads@, h_idx as int, (dep_id, false)); }
        if let Some(d_idx) = self.find_dep(dep_id) {
            if self.deployments[d_idx].1.head == Some(head) {
                let ghost pre_deps = self.deployments@;
                self.deployments[d_idx].1.head = None;
                proof {
                    lemma_kv_field_update(pre_deps, self.deployments@, d_idx as int);
                    assert(self.spec_view().deployments =~= old(self).spec_view().deployments.insert(
                        dep_id,
                        SpecDep { head: None, ..old(self).spec_view().deployments[dep_id] },
                    ));
                }
            }
        }
        // The sessions the head opened close once their engine's processes are out.
        let ghost mid = self.spec_view();
        let ghost q0 = self.queued();
        let mut i: usize = 0;
        while i < self.sessions.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.sessions@.len(),
                self.sessions@.len() == old(self).sessions@.len(),
                forall|j: int| 0 <= j < self.sessions@.len() ==> self.sessions@[j].0 == old(self).sessions@[j].0,
                forall|j: int| 0 <= j < i ==> self.sessions@[j].1 == (
                    if old(self).sessions@[j].1.0 == head { (head, true) } else { old(self).sessions@[j].1 }),
                forall|j: int| i <= j < self.sessions@.len() ==> self.sessions@[j] == old(self).sessions@[j],
                self.spec_view() == (SpecDeviceStorage { sessions: self.spec_view().sessions, ..mid }),
                q0 == old(self).queued(),
                grew(q0, self.queued()),
                forall|a: int| 0 <= a < appended(q0, self.queued()).len() ==> match #[trigger] appended(q0, self.queued())[a] {
                    Output::Close(c) => exists|j: int| 0 <= j < i && c.session == old(self).sessions@[j].0
                        && old(self).sessions@[j].1 == (head, false) && c.head == head,
                    _ => false,
                },
            decreases self.sessions@.len() - i,
        {
            let (key, (opener, closing)) = self.sessions[i];
            let ghost prev_out = appended(q0, self.queued());
            let ghost prev_q = self.queued();
            if opener == head {
                self.sessions.set(i, (key, (head, true)));
                if !closing {
                    let procs = self.engine_procs(key);
                    let locations = copy_vec(&self.devices.gpu_locations);
                    let ghost before = self.queued();
                    let close = Close { head, session: key, follow: true, procs, locations };
                    let ghost closed = Output::Close(close);
                    self.outputs.push_back(Output::Close(close));
                    proof {
                        lemma_grew_push(q0, before, closed);
                    }
                }
            }
            proof {
                if !(opener == head && !closing) {
                    assert(self.queued() == prev_q);
                }
            }
            proof {
                let out = appended(q0, self.queued());
                assert forall|a: int| 0 <= a < out.len() implies match #[trigger] out[a] {
                    Output::Close(c) => exists|j: int| 0 <= j < i + 1 && c.session == old(self).sessions@[j].0
                        && old(self).sessions@[j].1 == (head, false) && c.head == head,
                    _ => false,
                } by {
                    if a < prev_out.len() {
                        assert(out[a] == prev_out[a]);
                    } else {
                        assert(opener == head && !closing);
                        assert(old(self).sessions@[i as int] == (key, (opener, closing)));
                    }
                };
            }
            i += 1;
        }
        proof {
            let pre = old(self).spec_view();
            let post = self.spec_view();
            lemma_kv_dom_finite(old(self).sessions@);
            lemma_kv_dom_finite(self.sessions@);
            assert(post.sessions =~= spec_sessions_follow(pre.sessions, head)) by {
                assert forall|k: SessionId| post.sessions.contains_key(k) implies
                    post.sessions[k] == spec_sessions_follow(pre.sessions, head)[k] by {
                    let j = choose|j: int| 0 <= j < self.sessions@.len() && self.sessions@[j].0 == k;
                    assert(old(self).sessions@[j].0 == k);
                };
                assert(kv_dom(self.sessions@) =~= kv_dom(old(self).sessions@)) by {
                    assert(self.sessions@.map_values(|p: (SessionId, (HeadId, bool))| p.0)
                        =~= old(self).sessions@.map_values(|p: (SessionId, (HeadId, bool))| p.0));
                };
            };
            assert(spec_head_disconnect(pre, post, head));
            lemma_step_misc_preserves(pre, post);
            let out = appended(old(self).queued(), self.queued());
            assert forall|a: int| 0 <= a < out.len() implies match #[trigger] out[a] {
                Output::Close(c) => {
                    &&& pre.sessions.contains_key(c.session)
                    &&& pre.sessions[c.session] == (c.head, false)
                    &&& post.sessions.contains_key(c.session)
                    &&& post.sessions[c.session] == (c.head, true)
                }
                _ => false,
            } by {
                match out[a] {
                    Output::Close(c) => {
                        let j = choose|j: int| 0 <= j < self.sessions@.len() && c.session == old(self).sessions@[j].0
                            && old(self).sessions@[j].1 == (head, false) && c.head == head;
                        assert(pre.sessions[c.session] == old(self).sessions@[j].1);
                    }
                    _ => {}
                }
            };
        }
    }

    /// The worker processes of the engine of `session`: those of its deployment, epoch and launch
    /// generation.
    pub(crate) fn engine_procs(&self, session: SessionId) -> (res: Vec<ProcId>)
        requires
            self.wf_struct(),
    {
        let (d, epoch, generation) = session;
        let mut out: Vec<ProcId> = Vec::new();
        let mut i: usize = 0;
        while i < self.procs.len()
            invariant
                0 <= i <= self.procs@.len(),
            decreases self.procs@.len() - i,
        {
            let st = &self.procs[i].1;
            if st.identity.deployment == d && st.epoch == epoch && st.identity.generation == generation {
                out.push(self.procs[i].0);
            }
            i += 1;
        }
        out
    }

    /// Collects the trial epochs rolled back by a claim so their buffer-pool sessions discard them.
    fn collect_rolled_back(
        dep: &DeploymentState,
        retire: &Vec<EpochId>,
        held: bool,
        epoch: EpochId,
    ) -> Vec<EpochId> {
        let mut rolled_back: Vec<EpochId> = Vec::new();
        let mut i: usize = 0;
        while i < dep.epochs.len()
            invariant
                0 <= i <= dep.epochs@.len(),
            decreases dep.epochs@.len() - i,
        {
            let e = dep.epochs[i];
            if !vec_set_contains(&dep.published, e)
                && (vec_set_contains(retire, e) || (!held && e != epoch))
            {
                rolled_back.push(e);
            }
            i += 1;
        }
        rolled_back
    }

    /// Fences the live writers blocking a head takeover (`spec_claim_wait`).
    fn do_claim_fence_wait(
        &mut self,
        d: DeploymentId,
        victims: &Vec<ProcId>,
        Ghost(head): Ghost<HeadId>,
        Ghost(input): Ghost<Input>,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            old(self).spec_view().heads.contains_key(head),
            old(self).spec_view().heads[head].1,
            old(self).spec_view().heads[head].0 == d,
            old(self).spec_view().claimable(head),
            old(self).spec_view().dep_of(d).head != Some(head),
            match input {
                Input::Claim { head: h, epoch, retire, .. } =>
                    h == head && !retire@.to_set().contains(epoch),
                _ => false,
            },
            seq_unique(victims@),
            victims@.len() > 0,
            victims@.to_set() =~= old(self).spec_view().claim_victims(d),
            forall|p: ProcId| #[trigger] victims@.to_set().contains(p) ==>
                old(self).spec_view().procs.contains_key(p)
                && old(self).spec_view().procs[p].shoot != RevocationState::Failed,
        ensures
            stepped(*old(self), *final(self), input),
    {
        let _ = self.ensure_deployment(d);
        let ghost after_ensure = self.spec_view();
        self.fence(victims);
        proof {
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(victims@.to_set().contains(victims@[0]));
            assert(spec_claim_wait(pre, post, head));
            lemma_step_misc_preserves(pre, post);
            lemma_effects_frame(after_ensure, pre, post, appended(old(self).queued(), self.queued()));
        }
    }

    /// Pure spec proof closing a non-fencing `Claim` step (`spec_claim` + effects).
    proof fn lemma_do_claim_step(
        pre_s: SpecDeviceStorage,
        after_dep: SpecDeviceStorage,
        post_s: SpecDeviceStorage,
        head: HeadId,
        d: DeploymentId,
        claimant: ClaimantId,
        g_scopes: Set<ScopeId>,
        epoch: EpochId,
        g_retire: Set<EpochId>,
        g_retired: Set<EpochId>,
        held: bool,
        dep1_view: SpecDep,
        rel: Seq<StorageId>,
        out: Seq<Output>,
    )
        requires
            pre_s.spec_inv(),
            pre_s.heads.contains_key(head),
            pre_s.heads[head].1,
            pre_s.heads[head].0 == d,
            pre_s.claimable(head),
            !g_retire.contains(epoch),
            held == (pre_s.dep_of(d).head == Some(head)),
            held ==> !pre_s.dep_of(d).discarded.contains(epoch),
            !held ==> pre_s.claim_victims(d).is_empty(),
            g_retired =~= (if held {
                g_retire
            } else {
                g_retire.union(pre_s.dep_of(d).epochs.difference(pre_s.dep_of(d).published).remove(epoch))
            }),
            dep1_view.claim == (if held { pre_s.dep_of(d).claim } else { pre_s.dep_of(d).claim + 1 }),
            dep1_view.head == Some(head),
            dep1_view.epochs =~= (if held { pre_s.dep_of(d).epochs } else { Set::empty() }).insert(epoch).difference(g_retired),
            dep1_view.published =~= (if held { pre_s.dep_of(d).published } else { Set::empty() }).intersect(dep1_view.epochs),
            dep1_view.discarded =~= (if held {
                pre_s.dep_of(d).discarded.union(
                    pre_s.dep_of(d).epochs.difference(pre_s.dep_of(d).published).intersect(g_retired),
                )
            } else {
                Set::empty()
            }),
            dep1_view.named.dom() =~= spec_claim_named(
                dep1_view.epochs,
                if held { pre_s.dep_of(d).named } else { Map::empty() },
                epoch,
                claimant,
                g_scopes,
            ).dom(),
            forall|e: EpochId| #[trigger] dep1_view.named.contains_key(e) ==>
                dep1_view.named[e] =~= spec_claim_named(
                    dep1_view.epochs,
                    if held { pre_s.dep_of(d).named } else { Map::empty() },
                    epoch,
                    claimant,
                    g_scopes,
                )[e],
            after_dep == (SpecDeviceStorage {
                deployments: pre_s.deployments.insert(d, dep1_view),
                ..pre_s
            }),
            post_s.heads == pre_s.heads,
            post_s.deployments == pre_s.deployments.insert(d, dep1_view),
            post_s.procs == pre_s.procs,
            post_s.ts_res == pre_s.ts_res,
            post_s.gpu_locations == pre_s.gpu_locations,
            post_s.device_room == pre_s.device_room,
            post_s.outside_limits == pre_s.outside_limits,
            post_s.sessions == pre_s.sessions,
            spec_dropped(pre_s.tensors, post_s.tensors, gone_claim(d, g_retired, epoch, dep1_view.named_scopes(epoch))),
            spec_settled(pre_s.storages, post_s.tensors, post_s.storages),
            post_s.limits =~= pre_s.limits.remove_keys(
                pre_s.limits.dom().filter(|k: (DeploymentId, LocationId, EpochId)|
                    k.0 == d && g_retired.contains(k.2))),
            post_s.lost =~= pre_s.lost.remove_keys(
                pre_s.lost.dom().filter(|r: Retainer| r.0 == d && (!held || g_retired.contains(r.2)))),
            post_s.weights_only =~= pre_s.weights_only.filter(|x: (DeploymentId, EpochId)|
                x.0 != d || (held && !g_retired.contains(x.1))),
            released_ok(after_dep, post_s, rel, 0),
            (out.len() == 1 && out[0] is Done && rel.len() == 0)
            || (out.len() == 2 && rel.len() > 0 && out[0] is Done && match out[1] {
                Output::Release(r) => r.storages@ == rel,
                _ => false,
            }),
        ensures
            post_s.spec_inv(),
            spec_claim(pre_s, post_s, head, claimant, g_scopes, epoch, g_retire),
            spec_effects(pre_s, post_s, out),
    {
        let dep0 = pre_s.dep_of(d);
        let g_trial = dep0.epochs.difference(dep0.published);
        let g_epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(g_retired);
        let g_pub1 = (if held { dep0.published } else { Set::empty() }).intersect(g_epochs1);
        let g_disc1 = if held { dep0.discarded.union(g_trial.intersect(g_retired)) } else { Set::empty() };
        let g_claim1: nat = if held { dep0.claim } else { dep0.claim + 1 };
        let named0 = if held { dep0.named } else { Map::empty() };
        let g_named1 = spec_claim_named(g_epochs1, named0, epoch, claimant, g_scopes);
        let expected_dep = SpecDep {
            claim: g_claim1,
            head: Some(head),
            epochs: g_epochs1,
            published: g_pub1,
            discarded: g_disc1,
            named: g_named1,
        };
        assert(dep1_view.named =~= g_named1) by {
            assert(dep1_view.named.dom() =~= g_named1.dom());
            assert forall|e: EpochId| g_named1.contains_key(e) implies dep1_view.named[e] =~= g_named1[e] by {};
        };
        assert(dep1_view == expected_dep);
        assert(post_s.deployments =~= pre_s.deployments.insert(d, expected_dep));
        assert(spec_claim(pre_s, post_s, head, claimant, g_scopes, epoch, g_retire));
        lemma_step_claim_preserves(pre_s, post_s, head, claimant, g_scopes, epoch, g_retire);
        lemma_effects_released(pre_s, post_s, after_dep, rel, out);
    }

    pub(crate) fn do_claim(
        &mut self,
        head: HeadId,
        claimant: ClaimantId,
        scopes_set: &Vec<ScopeId>,
        epoch: EpochId,
        retire_set: &Vec<EpochId>,
        secret: u128,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Claim {
                head,
                claimant,
                scopes: *scopes_set,
                epoch,
                retire: *retire_set,
                secret,
            }),
    {
        let scopes = unique_vec(scopes_set);
        let retire = unique_vec(retire_set);
        let ghost g_scopes = scopes@.to_set();
        let ghost g_retire = retire@.to_set();
        proof {
            assert(g_scopes =~= scopes_set@.to_set());
            assert(g_retire =~= retire_set@.to_set());
        }

        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        if vec_set_contains(&retire, epoch) {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }

        let cur_head = match self.find_dep(d) {
            Some(idx) => self.deployments[idx].1.head,
            None => None,
        };
        let claimable = match cur_head {
            None => true,
            Some(cur) if cur == head => true,
            Some(cur) => match self.find_head(cur) {
                Some(c_idx) => !self.heads[c_idx].1.1,
                None => true,
            },
        };
        if !claimable {
            self.refuse(Refusal::NotHead);
            return;
        }
        proof {
            assert(old(self).spec_view().claimable(head)) by {
                lemma_kv_dom_finite(old(self).heads@);
                lemma_kv_dom_finite(old(self).deployments@);
            };
        }
        let held = cur_head == Some(head);
        if held {
            if let Some(d_idx) = self.find_dep(d) {
                if vec_set_contains(&self.deployments[d_idx].1.discarded, epoch) {
                    self.refuse(Refusal::DiscardedEpoch);
                    return;
                }
            }
        }
        if !held {
            let cur_claim = match self.find_dep(d) {
                Some(idx) => self.deployments[idx].1.claim,
                None => 0,
            };
            if cur_claim == u64::MAX {
                self.refuse(Refusal::Overflow);
                return;
            }
            let victims = self.claim_victims(d);
            if !victims.is_empty() {
                if self.any_failed(&victims) {
                    self.refuse(Refusal::ShootDownFailed);
                    return;
                }
                self.do_claim_fence_wait(
                    d,
                    &victims,
                    Ghost(head),
                    Ghost(Input::Claim {
                        head,
                        claimant,
                        scopes: *scopes_set,
                        epoch,
                        retire: *retire_set,
                        secret,
                    }),
                );
                return;
            }
        }

        let d_idx = self.ensure_deployment(d);
        let ghost after_ensure = self.spec_view();
        proof {
            lemma_kv_dom_finite(self.deployments@);
            assert(self.spec_view().deployments[d] == self.deployments@[d_idx as int].1.spec_view());
            if !held {
                if old(self).spec_view().deployments.contains_key(d) {
                    assert(self.deployments@[d_idx as int].1.claim < u64::MAX);
                } else {
                    assert(self.deployments@[d_idx as int].1.claim == 0);
                }
            }
        }
        let rolled_back = Self::collect_rolled_back(&self.deployments[d_idx].1, &retire, held, epoch);
        let prev_secret = self.deployments[d_idx].1.secret;
        let (retired, new_dep) = Self::build_claim_dep(
            &self.deployments[d_idx].1,
            head,
            claimant,
            scopes,
            epoch,
            &retire,
            held,
        );
        let mut new_dep = new_dep;
        new_dep.secret = if held { prev_secret } else { secret };
        let claim_now = new_dep.claim;
        let secret_now = new_dep.secret;
        let named_now = new_dep.named_scopes(epoch);
        let ghost dep1_view = new_dep.spec_view();
        let ghost pre_deps = self.deployments@;
        self.deployments.set(d_idx, (d, new_dep));
        proof {
            lemma_kv_update_at(pre_deps, d_idx as int, new_dep);
            lemma_kv_dom_finite(pre_deps);
            lemma_kv_dom_finite(self.deployments@);
            assert(self.spec_view().deployments =~= after_ensure.deployments.insert(d, dep1_view));
            assert(self.spec_view().deployments =~= old(self).spec_view().deployments.insert(d, dep1_view));
        }
        let ghost after_dep = self.spec_view();
        let mut released: Vec<StorageId> = Vec::new();
        let sel = Selector::Claim { d, retired: copy_vec(&retired), epoch, named: named_now };
        proof {
            assert(released_ok(after_dep, after_dep, released@, 0));
        }
        let _ = self.drop_selected(&sel, &mut released);
        self.prune_limits_claim(d, &retired);
        self.prune_lost_claim(d, held, &retired);
        self.prune_weights_only_claim(d, held, &retired);
        let ghost before_out = self.queued();
        self.respond(Done::Claimed { deployment: d, claim: claim_now, secret: secret_now, rolled_back });
        let ghost q1 = self.queued();
        let ghost rel = released@;
        self.release(released);
        proof {
            assert(before_out == old(self).queued());
            lemma_grew_trans(before_out, q1, self.queued());
            let out = appended(old(self).queued(), self.queued());
            assert(out =~= appended(before_out, q1) + appended(q1, self.queued()));
            assert(out[0] is Done);
            if rel.len() == 0 {
                assert(out.len() == 1);
            } else {
                assert(out.len() == 2);
                assert(match out[1] {
                    Output::Release(r) => r.storages@ == rel,
                    _ => false,
                });
            }
            assert(sel.gone() == gone_claim(d, retired@.to_set(), epoch, dep1_view.named_scopes(epoch)));
            Self::lemma_do_claim_step(
                old(self).spec_view(),
                after_dep,
                self.spec_view(),
                head,
                d,
                claimant,
                g_scopes,
                epoch,
                g_retire,
                retired@.to_set(),
                held,
                dep1_view,
                rel,
                appended(old(self).queued(), self.queued()),
            );
        }
    }

    pub(crate) fn do_unclaim(&mut self, head: HeadId, epoch: EpochId, scopes_set: &Vec<ScopeId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Unclaim { head, epoch, scopes: *scopes_set }),
    {
        let scopes = unique_vec(scopes_set);
        let ghost g_scopes = scopes@.to_set();
        proof {
            assert(g_scopes =~= scopes_set@.to_set());
        }
        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let d_idx = match self.find_dep(d) {
            Some(idx) if self.deployments[idx].1.head == Some(head) => idx,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        if vec_set_contains(&self.deployments[d_idx].1.epochs, epoch) {
            let ghost pre_deps = self.deployments@;
            Self::unclaim_named_epoch(&mut self.deployments[d_idx].1.named, epoch, &scopes);
            proof {
                lemma_kv_field_update(pre_deps, self.deployments@, d_idx as int);
            }
        }
        let ghost after_dep = self.spec_view();
        let mut released: Vec<StorageId> = Vec::new();
        let sel = Selector::Unclaim { d, epoch, scopes: copy_vec(&scopes) };
        proof {
            assert(released_ok(after_dep, after_dep, released@, 0));
        }
        let count = self.drop_selected(&sel, &mut released);
        let ghost rel = released@;
        let ghost q0 = self.queued();
        self.respond(Done::Retained { released: count });
        let ghost q1 = self.queued();
        self.release(released);
        proof {
            assert(q0 == old(self).queued());
            lemma_grew_trans(q0, q1, self.queued());
        }
        proof {
            lemma_kv_dom_finite(old(self).deployments@);
            lemma_kv_dom_finite(self.deployments@);
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(spec_unclaim(pre_s, post_s, head, epoch, g_scopes)) by {
                let dep0 = pre_s.dep_of(d);
                let named1 = if dep0.epochs.contains(epoch) && dep0.named.contains_key(epoch) {
                    let by_cl = dep0.named[epoch];
                    dep0.named.insert(epoch, Map::new(by_cl.dom(), |cl: ClaimantId| by_cl[cl].difference(g_scopes)))
                } else {
                    dep0.named
                };
                assert(post_s.deployments[d].named =~= named1) by {
                    lemma_kv_dom_finite(old(self).deployments@[d_idx as int].1.named@);
                    lemma_kv_dom_finite(self.deployments@[d_idx as int].1.named@);
                    assert(post_s.deployments[d].named.dom() =~= named1.dom());
                    assert forall|e: EpochId| named1.contains_key(e) implies
                        post_s.deployments[d].named[e] =~= named1[e]
                    by {
                        if e == epoch && dep0.epochs.contains(epoch) {
                            assert(post_s.deployments[d].named[e].dom() =~= named1[e].dom());
                            assert forall|cl: ClaimantId| named1[e].contains_key(cl) implies
                                post_s.deployments[d].named[e][cl] =~= named1[e][cl]
                            by {};
                        }
                    };
                };
                assert(post_s.deployments =~= pre_s.deployments.insert(d, SpecDep { named: named1, ..dep0 }));
            };
            lemma_step_unclaim_or_keep_weights_preserves(pre_s, post_s);
            lemma_effects_released(pre_s, post_s, after_dep, rel, appended(old(self).queued(), self.queued()));
        }
    }

    pub(crate) fn do_publish(&mut self, head: HeadId, epochs_set: &Vec<EpochId>)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Publish { head, epochs: *epochs_set }),
    {
        let epochs = unique_vec(epochs_set);
        let ghost g_epochs = epochs@.to_set();
        proof {
            assert(g_epochs =~= epochs_set@.to_set());
        }
        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        let d_idx = match self.find_dep(d) {
            Some(idx) if self.deployments[idx].1.head == Some(head) => idx,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let mut i: usize = 0;
        while i < epochs.len()
            invariant
                0 <= i <= epochs@.len(),
                self.wf_struct(),
                self == old(self),
                old(self).spec_view().spec_inv(),
                (d_idx as int) < self.deployments@.len(),
                self.deployments@[d_idx as int].0 == d,
                forall|j: int| 0 <= j < i ==> self.deployments@[d_idx as int].1.epochs@.to_set().contains(epochs@[j]),
            decreases epochs@.len() - i,
        {
            if !vec_set_contains(&self.deployments[d_idx].1.epochs, epochs[i]) {
                self.refuse(Refusal::UnheldEpoch);
                return;
            }
            i += 1;
        }
        let mut dep_pair = (d, DeploymentState {
            claim: 0,
            secret: 0,
            head: None,
            epochs: Vec::new(),
            published: Vec::new(),
            discarded: Vec::new(),
            named: Vec::new(),
        });
        self.deployments.set_and_swap(d_idx, &mut dep_pair);
        let ghost dep0 = dep_pair.1;
        let mut newly: Vec<EpochId> = Vec::new();
        let mut k: usize = 0;
        proof {
            assert(epochs@.subrange(0, 0) =~= Seq::<EpochId>::empty());
            assert(epochs@.subrange(0, 0).to_set() =~= Set::<EpochId>::empty());
        }
        while k < epochs.len()
            invariant
                0 <= k <= epochs@.len(),
                dep_pair.1.wf(),
                dep_pair.0 == d,
                dep_pair.1.published@.to_set() =~= dep0.published@.to_set().union(epochs@.subrange(0, k as int).to_set()),
                dep_pair.1.discarded@.to_set() =~= dep0.discarded@.to_set().difference(epochs@.subrange(0, k as int).to_set()),
                dep_pair.1.claim == dep0.claim,
                dep_pair.1.secret == dep0.secret,
                dep_pair.1.head == dep0.head,
                dep_pair.1.epochs@ == dep0.epochs@,
                dep_pair.1.named@ == dep0.named@,
            decreases epochs@.len() - k,
        {
            if !vec_set_contains(&dep_pair.1.published, epochs[k]) {
                newly.push(epochs[k]);
            }
            vec_set_insert(&mut dep_pair.1.published, epochs[k]);
            vec_set_remove(&mut dep_pair.1.discarded, epochs[k]);
            proof {
                let done = epochs@.subrange(0, k as int);
                assert(epochs@.subrange(0, k + 1) =~= done.push(epochs@[k as int]));
                done.lemma_push_to_set_commute(epochs@[k as int]);
                assert(dep_pair.1.published@.to_set() =~= dep0.published@.to_set().union(epochs@.subrange(0, k + 1).to_set()));
                assert(dep_pair.1.discarded@.to_set() =~= dep0.discarded@.to_set().difference(epochs@.subrange(0, k + 1).to_set()));
            }
            k += 1;
        }
        let ghost dep1 = dep_pair.1;
        self.deployments.set(d_idx, dep_pair);
        proof {
            assert(self.deployments@ =~= old(self).deployments@.update(d_idx as int, (old(self).deployments@[d_idx as int].0, dep1)));
            lemma_kv_update_at(old(self).deployments@, d_idx as int, dep1);
        }
        self.respond(Done::Published { newly });
        proof {
            lemma_kv_dom_finite(old(self).deployments@);
            assert(old(self).deployments@[d_idx as int].1 == dep0);
            assert(dep1.published@.to_set() =~= dep0.published@.to_set().union(g_epochs)) by {
                assert(epochs@.subrange(0, epochs@.len() as int) =~= epochs@);
            };
            assert(dep1.discarded@.to_set() =~= dep0.discarded@.to_set().difference(g_epochs)) by {
                assert(epochs@.subrange(0, epochs@.len() as int) =~= epochs@);
            };
            let pre = old(self).spec_view();
            let post = self.spec_view();
            assert(pre.deployments.contains_key(d) && pre.deployments[d] == dep0.spec_view());
            assert(pre.dep_of(d) == dep0.spec_view());
            assert(dep1.spec_view() == SpecDep {
                published: pre.dep_of(d).published.union(g_epochs),
                discarded: pre.dep_of(d).discarded.difference(g_epochs),
                ..pre.dep_of(d)
            }) by {
                assert(dep1.spec_view().published =~= dep0.spec_view().published.union(g_epochs));
                assert(dep1.spec_view().epochs =~= dep0.spec_view().epochs);
                assert(dep1.spec_view().discarded =~= dep0.spec_view().discarded.difference(g_epochs));
                assert(dep1.spec_view().named =~= dep0.spec_view().named);
            };
            assert(post.deployments =~= pre.deployments.insert(
                d,
                SpecDep {
                    published: pre.dep_of(d).published.union(g_epochs),
                    discarded: pre.dep_of(d).discarded.difference(g_epochs),
                    ..pre.dep_of(d)
                },
            ));
            assert(spec_publish(pre, post, head, g_epochs));
            lemma_step_misc_preserves(pre, post);
            lemma_effects_quiet(pre, post, appended(old(self).queued(), self.queued()));
        }
    }

    pub(crate) fn do_keep_weights(
        &mut self,
        head: HeadId,
        epochs_set: &Vec<EpochId>,
        keep_exclusive: &Vec<TensorKey>,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::KeepWeights { head, epochs: *epochs_set, keep_exclusive: *keep_exclusive }),
    {
        let epochs = unique_vec(epochs_set);
        let ghost g_epochs = epochs@.to_set();
        let ghost g_keep = keep_exclusive@.to_set();
        proof {
            assert(g_epochs =~= epochs_set@.to_set());
        }
        let h_idx = match self.find_head(head) {
            Some(idx) if self.heads[idx].1.1 => idx,
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        };
        let d = self.heads[h_idx].1.0;
        match self.find_dep(d) {
            Some(idx) if self.deployments[idx].1.head == Some(head) => {}
            _ => {
                self.refuse(Refusal::NotHead);
                return;
            }
        }
        let mut keep: DenseMap<TensorKey, ()> = DenseMap::new();
        let mut i: usize = 0;
        while i < keep_exclusive.len()
            invariant
                0 <= i <= keep_exclusive@.len(),
                keep.wf(),
                keep.dom_spec() =~= keep_exclusive@.subrange(0, i as int).to_set(),
            decreases keep_exclusive@.len() - i,
        {
            keep.insert(keep_exclusive[i], ());
            proof {
                assert(keep.map_view().dom() =~= keep.dom_spec());
                assert(keep_exclusive@.subrange(0, i + 1) =~= keep_exclusive@.subrange(0, i as int).push(keep_exclusive@[i as int]));
            }
            i += 1;
        }
        proof {
            assert(keep_exclusive@.subrange(0, keep_exclusive@.len() as int) =~= keep_exclusive@);
        }
        let ghost pre0 = self.spec_view();
        let mut released: Vec<StorageId> = Vec::new();
        let sel = Selector::KeepWeights { d, epochs: copy_vec(&epochs), keep };
        proof {
            assert(released_ok(pre0, pre0, released@, 0));
            assert(sel.gone() == gone_keep_weights(d, g_epochs, g_keep));
        }
        let count = self.drop_selected(&sel, &mut released);
        self.prune_lost_claim(d, true, &epochs);
        let ghost pruned = self.spec_view();
        let ghost wo0 = self.weights_only@.to_set();
        let mut ei: usize = 0;
        proof {
            assert(epochs@.subrange(0, 0) =~= Seq::<EpochId>::empty());
            assert(epochs@.subrange(0, 0).to_set() =~= Set::<EpochId>::empty());
        }
        while ei < epochs.len()
            invariant
                0 <= ei <= epochs@.len(),
                self.wf_struct(),
                forall|x: (DeploymentId, EpochId)| #[trigger] self.weights_only@.to_set().contains(x) <==> (
                    wo0.contains(x) || (x.0 == d && epochs@.subrange(0, ei as int).to_set().contains(x.1))
                ),
                self.spec_view() == (SpecDeviceStorage { weights_only: self.spec_view().weights_only, ..pruned }),
                self.queued() == old(self).queued(),
            decreases epochs@.len() - ei,
        {
            let ghost before = self.weights_only@.to_set();
            vec_set_insert(&mut self.weights_only, (d, epochs[ei]));
            proof {
                let done = epochs@.subrange(0, ei as int);
                assert(epochs@.subrange(0, ei + 1) =~= done.push(epochs@[ei as int]));
                done.lemma_push_to_set_commute(epochs@[ei as int]);
                assert forall|x: (DeploymentId, EpochId)| #[trigger] self.weights_only@.to_set().contains(x) <==> (
                    wo0.contains(x) || (x.0 == d && epochs@.subrange(0, ei + 1).to_set().contains(x.1))) by {
                    assert(self.weights_only@.to_set().contains(x) <==> (before.contains(x) || x == (d, epochs@[ei as int])));
                    assert(before.contains(x) <==> (wo0.contains(x) || (x.0 == d && done.to_set().contains(x.1))));
                };
            }
            ei += 1;
        }
        let ghost rel = released@;
        let ghost q0 = self.queued();
        self.respond(Done::Retained { released: count });
        let ghost q1 = self.queued();
        self.release(released);
        proof {
            assert(q0 == old(self).queued());
            lemma_grew_trans(q0, q1, self.queued());
        }
        proof {
            let pre_s = old(self).spec_view();
            let post_s = self.spec_view();
            assert(wo0 == pruned.weights_only);
            assert(pruned.weights_only == pre_s.weights_only);
            assert(post_s.weights_only == self.weights_only@.to_set());
            assert(post_s.weights_only =~= pre_s.weights_only.union(g_epochs.map(|ep: EpochId| (d, ep)))) by {
                assert forall|x: (DeploymentId, EpochId)|
                    post_s.weights_only.contains(x)
                    <==> pre_s.weights_only.union(g_epochs.map(|ep: EpochId| (d, ep))).contains(x)
                by {
                    assert(epochs@.subrange(0, epochs@.len() as int) =~= epochs@);
                    assert(post_s.weights_only.contains(x) <==> (wo0.contains(x) || (x.0 == d && g_epochs.contains(x.1))));
                    if x.0 == d && g_epochs.contains(x.1) {
                        let f = |ep: EpochId| (d, ep);
                        assert(f(x.1) == x);
                        assert(g_epochs.map(f).contains(f(x.1)));
                    }
                    if g_epochs.map(|ep: EpochId| (d, ep)).contains(x) {
                        let ep = choose|ep: EpochId| g_epochs.contains(ep) && x == (d, ep);
                        assert(x.0 == d && g_epochs.contains(x.1));
                    }
                };
            };
            assert(post_s.lost =~= pre_s.lost.remove_keys(
                pre_s.lost.dom().filter(|r: Retainer| r.0 == d && g_epochs.contains(r.2)))) by {
                assert(pre_s.lost.dom().filter(|r: Retainer| r.0 == d && (!true || epochs@.to_set().contains(r.2)))
                    =~= pre_s.lost.dom().filter(|r: Retainer| r.0 == d && g_epochs.contains(r.2)));
            };
            assert(spec_keep_weights(pre_s, post_s, head, g_epochs, g_keep));
            lemma_step_unclaim_or_keep_weights_preserves(pre_s, post_s);
            lemma_effects_released(pre_s, post_s, pre0, rel, appended(old(self).queued(), self.queued()));
        }
    }

}

} // verus!
