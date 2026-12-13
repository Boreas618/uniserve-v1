//! Cross-arena publish relocation and external-source move management for [`Arenas`].

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::storage::{Location, Page};

use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::migrate::*;
use super::types::*;
use super::{Arenas, BlockId};
#[cfg(verus_keep_ghost)]
use super::{extents, unheld_monotone};

verus! {

/// Ghost context carried into [`Arenas::finish_answered_publish`].
type PublishContext = (Answered, Seq<(BlockId, Demand)>, ArenasView);

/// The moves of an answered `publish` question are a step of the ledger, and keep its invariant.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_answered_publish_done(
    pre: ArenasView,
    c: ArenasView,
    s1: ArenasView,
    post: ArenasView,
    ans: Answered,
    demands: Seq<(BlockId, Demand)>,
    refused: u64,
)
    requires
        spec_inv(pre),
        match pre.question {
            Question::Publish { id, demands: ds } => id == ans.spec_id() && ds@ == demands,
            _ => false,
        },
        migrating(pre, c),
        s1 == (ArenasView { refusals: s1.refusals, outputs: s1.outputs, ..c }),
        c.refusals <= s1.refusals,
        (exists|i: int| 0 <= i < demands.len() && i < ans.spec_offsets().len()
            && breaks(pre, #[trigger] demands[i], ans.spec_offsets()[i]))
            ==> refused > 0,
        refused > 0 ==> (s1.refusals > pre.refusals || pre.refusals == u64::MAX),
        super::seq_extends(c.outputs, s1.outputs),
        forall|k: int| c.outputs.len() <= k < s1.outputs.len() ==> match #[trigger] s1.outputs[k] {
            Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
            Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
            Output::Unpublished(_) => true,
            Output::Refused(r) => r.spec_count() > 0,
            _ => false,
        },
        // The question, closed.
        post.arenas == s1.arenas,
        post.retirements == s1.retirements,
        post.flights == s1.flights,
        post.completed == s1.completed,
        post.writers == s1.writers,
        post.owner == s1.owner,
        post.tag == s1.tag,
        post.lessee == s1.lessee,
        post.names == s1.names,
        post.page_pins == s1.page_pins,
        post.lessee_open == s1.lessee_open,
        s1.refusals <= post.refusals,
        s1.next_id <= post.next_id,
        super::seq_extends(s1.outputs, post.outputs),
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
        forall|k: int| s1.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, Input::Answered(ans), #[trigger] post.outputs[k]),
        spec_publish_backpressure(pre, post, Input::Answered(ans)),
    ensures
        spec_inv(post),
        spec_take(pre, post, Input::Answered(ans)),
{
    let input = Input::Answered(ans);
    assert(post.arenas == c.arenas && post.flights == c.flights && post.retirements == pre.retirements);
    assert(spec_ledger_wf(c));
    assert forall|i: int| 0 <= i < pre.outputs.len() implies #[trigger] post.outputs[i] == pre.outputs[i] by {
        assert(post.outputs[i] == s1.outputs[i]);
        assert(s1.outputs[i] == c.outputs[i]);
    };
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(c.retirements[i].id < c.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(c.flights[j].id < c.next_id);
    };
    lemma_records_same(pre, post, input);
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(pre.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() && !starts_in(pre.arenas[a].held, post.arenas[a].held[k].offset)
        implies fresh_one(pre, post, input, a, post.arenas[a].held[k]) by {
        assert(c.arenas[a].held[k] == post.arenas[a].held[k]);
    };
    assert forall|i: int| 0 <= i < pre.flights.len() implies post.flights.contains(#[trigger] pre.flights[i]) by {
        assert(post.flights[i] == pre.flights[i]);
    };
    assert forall|k: int| 0 <= k < post.flights.len() implies pre.flights.contains(#[trigger] post.flights[k]) || (
    post.flights[k].id >= pre.next_id && post.flights[k].released.is_none() && !fixed(pre, post.flights[k].block)
        && !page_pinned(pre, post.flights[k].from)
        && post.flights[k].owner == pre.lessee) by {
        if k < pre.flights.len() {
            assert(post.flights[k] == pre.flights[k]);
        }
    };
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
        if k < c.outputs.len() {
            assert(post.outputs[k] == c.outputs[k]);
            match c.outputs[k] {
                Output::Move(m) => {
                    assert(move_out(pre, c, m));
                },
                _ => {},
            }
        } else if k < s1.outputs.len() {
            assert(post.outputs[k] == s1.outputs[k]);
            match s1.outputs[k] {
                Output::Fixed(f) => {
                    assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                        post,
                        #[trigger] f.spec_pages()[j],
                        f.spec_fixed(),
                    ) by {
                        lemma_stated_same(c, post, f.spec_pages()[j], f.spec_fixed());
                    };
                },
                Output::Deallocate(d) => {
                    assert forall|j: int| 0 <= j < d.spec_pages().len() implies free_page(post, #[trigger] d.spec_pages()[j]) by {
                        let p = d.spec_pages()[j];
                        assert(free_page(c, p));
                        assert forall|a: int| #[trigger] at_arena(post, a, p.arena) implies free_in(
                            post.arenas[a].held,
                            p.offset as int,
                            p.bytes as int,
                        ) by {
                            assert(at_arena(c, a, p.arena));
                        };
                    };
                },
                _ => {},
            }
        }
    };
}


impl Arenas {
    /// Checks whether `o` satisfies I1 for `d` against the arenas currently held.
    pub(super) fn check_demand_offset(&self, d: (BlockId, Demand), o: u64) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            ok ==> !breaks(self.view(), d, Some(o)),
    {
        let ghost v = self.view();
        let p = match position(&self.arenas, d.1.arena) {
            Some(p) => p,
            None => return false,
        };
        proof {
            assert(self.arenas@[p as int].view() == v.arenas[p as int]);
            assert(arena_wf(v.arenas[p as int].held, v.arenas[p as int].bytes));
        }
        let bytes = self.arenas[p].bytes;
        if d.1.bytes == 0 || d.1.align == 0 || d.1.bytes > bytes || o > bytes - d.1.bytes || o % d.1.align != 0 {
            return false;
        }
        if !self.arenas[p].held.fits(o, d.1.bytes) {
            return false;
        }
        proof {
            let e = Held { offset: o, bytes: d.1.bytes, align: d.1.align, hold: Hold::Live(d.0) };
            assert(at_arena(v, p as int, d.1.arena));
            assert(within(e, v.arenas[p as int].bytes));
            assert(free_in(v.arenas[p as int].held, o as int, d.1.bytes as int));
        }
        true
    }

    /// Whether page `p` does not intersect any range currently held in its arena.
    pub(super) fn page_is_free(&self, p: Page) -> (yes: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            yes ==> free_page(self.view(), p),
    {
        let ghost v = self.view();
        let a = match position(&self.arenas, p.arena) {
            Some(a) => a,
            None => {
                proof {
                    assert forall|c: int| #[trigger] at_arena(v, c, p.arena) implies free_in(
                        v.arenas[c].held,
                        p.offset as int,
                        p.bytes as int,
                    ) by {
                        assert(self.arenas@[c].view() == v.arenas[c]);
                    };
                }
                return true;
            },
        };
        proof {
            assert(self.arenas@[a as int].view() == v.arenas[a as int]);
            assert(arena_wf(v.arenas[a as int].held, v.arenas[a as int].bytes));
        }
        if p.bytes == 0 {
            return false;
        }
        let ok = self.arenas[a].held.fits(p.offset, p.bytes);
        if ok {
            proof {
                assert forall|c: int| #[trigger] at_arena(v, c, p.arena) implies free_in(
                    v.arenas[c].held,
                    p.offset as int,
                    p.bytes as int,
                ) by {
                    assert(at_arena(v, a as int, p.arena));
                    lemma_arena_unique(v, c, a as int, p.arena);
                };
            }
        }
        ok
    }

    /// Adds `demands`'s `copy_of = Page(src)` entries into `self.publish_demand_counts` in
    /// O(demands.len()) without mutating `self.view()`.
    pub(super) fn index_publish_demands(&mut self, demands: &Vec<(BlockId, Demand)>, Ghost(base_q): Ghost<Question>, Ghost(base_pp): Ghost<Seq<Vec<(BlockId, Demand)>>>)
        requires
            old(self).publish_demand_counts.wf(),
            spec_publish_index_wf(base_q, base_pp, old(self).publish_demand_counts.map_view()),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).view() == old(self).view(),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts.wf(),
            forall|k: (u32, u64, u64)| {
                let c = spec_question_page_count(base_q, k) + spec_batches_page_count(base_pp, k)
                    + spec_demands_page_count(demands@, k);
                &&& (c > 0 ==> #[trigger] final(self).publish_demand_counts.map_view().dom().contains(k))
                &&& (final(self).publish_demand_counts.map_view().dom().contains(k) ==> final(self).publish_demand_counts.map_view()[k] > 0)
                &&& (final(self).publish_demand_counts.map_view().dom().contains(k) && final(self).publish_demand_counts.map_view()[k] < u64::MAX ==> final(self).publish_demand_counts.map_view()[k] as nat == c)
                &&& (!final(self).publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
            },
    {
        proof {
            reveal(spec_publish_index_wf);
            assert(demands@.subrange(0, 0) =~= Seq::<(BlockId, Demand)>::empty());
        }
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                0 <= i <= demands@.len(),
                self.arenas@ == old(self).arenas@,
                self.view() == old(self).view(),
                self.outputs == old(self).outputs,
                self.pending == old(self).pending,
                self.pending_publishes == old(self).pending_publishes,
                self.names == old(self).names,
                self.page_pins == old(self).page_pins,
                self.late == old(self).late,
                self.late_retired == old(self).late_retired,
                self.flights == old(self).flights,
                self.all_flight_pages == old(self).all_flight_pages,
                self.external_flight_pages == old(self).external_flight_pages,
                self.publish_demand_counts.wf(),
                forall|k: (u32, u64, u64)| {
                    let c = spec_question_page_count(base_q, k) + spec_batches_page_count(base_pp, k)
                        + spec_demands_page_count(demands@.subrange(0, i as int), k);
                    &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                    &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                },
            decreases demands@.len() - i,
        {
            let ghost prev_map = self.publish_demand_counts.map_view();
            let ghost prefix = demands@.subrange(0, i as int);
            let ghost next_prefix = demands@.subrange(0, i as int + 1);
            if let Some(Location::Page(src)) = demands[i].1.copy_of {
                let k = page_key(src);
                match self.publish_demand_counts.find(&k) {
                    Some(idx) => {
                        let cur = *self.publish_demand_counts.val_at(idx);
                        proof {
                            self.publish_demand_counts.lemma_map_view_at(idx as int);
                        }
                        if cur < u64::MAX {
                            self.publish_demand_counts.set_val(idx, cur + 1);
                        }
                    }
                    None => {
                        let _ = self.publish_demand_counts.insert(k, 1u64);
                    }
                }
            }
            proof {
                assert(next_prefix.drop_last() =~= prefix);
                assert(next_prefix.last() == demands@[i as int]);
                assert forall|k: (u32, u64, u64)| {
                    let c = spec_question_page_count(base_q, k) + spec_batches_page_count(base_pp, k)
                        + spec_demands_page_count(next_prefix, k);
                    &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                    &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                } by {
                    let hit: nat = match demands@[i as int].1.copy_of {
                        Some(Location::Page(p)) if spec_page_key(p) == k => 1,
                        _ => 0,
                    };
                    assert(spec_demands_page_count(next_prefix, k) == spec_demands_page_count(prefix, k) + hit);
                    if hit == 0 {
                        assert(self.publish_demand_counts.map_view().dom().contains(k) == prev_map.dom().contains(k));
                        if prev_map.dom().contains(k) {
                            assert(self.publish_demand_counts.map_view()[k] == prev_map[k]);
                        }
                    }
                };
            }
            i = i + 1;
        }
        proof {
            assert(demands@.subrange(0, demands@.len() as int) =~= demands@);
        }
    }

    /// Removes `demands`'s `copy_of = Page(src)` entries from `self.publish_demand_counts` in
    /// O(demands.len()) when closing `Question::Publish { demands, .. }`.
    pub(super) fn unindex_publish_demands(&mut self, demands: &Vec<(BlockId, Demand)>, Ghost(rem_pp): Ghost<Seq<Vec<(BlockId, Demand)>>>)
        requires
            old(self).publish_demand_counts.wf(),
            forall|k: (u32, u64, u64)| {
                let c = spec_demands_page_count(demands@, k) + spec_batches_page_count(rem_pp, k);
                &&& (c > 0 ==> #[trigger] old(self).publish_demand_counts.map_view().dom().contains(k))
                &&& (old(self).publish_demand_counts.map_view().dom().contains(k) ==> old(self).publish_demand_counts.map_view()[k] > 0)
                &&& (old(self).publish_demand_counts.map_view().dom().contains(k) && old(self).publish_demand_counts.map_view()[k] < u64::MAX ==> old(self).publish_demand_counts.map_view()[k] as nat == c)
                &&& (!old(self).publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
            },
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).view() == old(self).view(),
            final(self).outputs == old(self).outputs,
            final(self).pending == old(self).pending,
            final(self).pending_publishes == old(self).pending_publishes,
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts.wf(),
            spec_publish_index_wf(
                Question::Idle,
                rem_pp,
                final(self).publish_demand_counts.map_view(),
            ),
    {
        let mut i: usize = demands.len();
        proof {
            assert(demands@.subrange(0, demands@.len() as int) =~= demands@);
        }
        while i > 0
            invariant
                0 <= i <= demands@.len(),
                self.arenas@ == old(self).arenas@,
                self.view() == old(self).view(),
                self.outputs == old(self).outputs,
                self.pending == old(self).pending,
                self.pending_publishes == old(self).pending_publishes,
                self.names == old(self).names,
                self.page_pins == old(self).page_pins,
                self.late == old(self).late,
                self.late_retired == old(self).late_retired,
                self.flights == old(self).flights,
                self.all_flight_pages == old(self).all_flight_pages,
                self.external_flight_pages == old(self).external_flight_pages,
                self.publish_demand_counts.wf(),
                forall|k: (u32, u64, u64)| {
                    let c = spec_demands_page_count(demands@.subrange(0, i as int), k)
                        + spec_batches_page_count(rem_pp, k);
                    &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                    &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                },
            decreases i,
        {
            i = i - 1;
            let ghost prev_map = self.publish_demand_counts.map_view();
            let ghost full = demands@.subrange(0, i as int + 1);
            let ghost prefix = demands@.subrange(0, i as int);
            if let Some(Location::Page(src)) = demands[i].1.copy_of {
                let k = page_key(src);
                if let Some(idx) = self.publish_demand_counts.find(&k) {
                    let cur = *self.publish_demand_counts.val_at(idx);
                    proof {
                        self.publish_demand_counts.lemma_map_view_at(idx as int);
                    }
                    if cur == 1 {
                        let _ = self.publish_demand_counts.remove(&k);
                    } else if cur < u64::MAX {
                        self.publish_demand_counts.set_val(idx, cur - 1);
                    }
                }
            }
            proof {
                assert(full.drop_last() =~= prefix);
                assert(full.last() == demands@[i as int]);
                assert forall|k: (u32, u64, u64)| {
                    let c = spec_demands_page_count(prefix, k) + spec_batches_page_count(rem_pp, k);
                    &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                    &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                    &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                } by {
                    let hit: nat = match demands@[i as int].1.copy_of {
                        Some(Location::Page(p)) if spec_page_key(p) == k => 1,
                        _ => 0,
                    };
                    assert(spec_demands_page_count(full, k) == spec_demands_page_count(prefix, k) + hit);
                    if hit == 0 {
                        assert(self.publish_demand_counts.map_view().dom().contains(k) == prev_map.dom().contains(k));
                        if prev_map.dom().contains(k) {
                            assert(self.publish_demand_counts.map_view()[k] == prev_map[k]);
                        }
                    }
                };
            }
        }
        proof {
            assert(demands@.subrange(0, 0) =~= Seq::<(BlockId, Demand)>::empty());
            reveal(spec_publish_index_wf);
            assert forall|k: (u32, u64, u64)| {
                let c = spec_question_page_count(Question::Idle, k) + spec_batches_page_count(rem_pp, k);
                &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
            } by {
                assert(spec_question_page_count(Question::Idle, k) == 0);
                assert(spec_demands_page_count(demands@.subrange(0, 0), k) == 0);
            };
        }
    }

    /// Queues publish relocation demands: asked immediately if idle, otherwise behind active step
    /// demands.
    #[verifier::spinoff_prover]
    pub(super) fn publish(&mut self, demands: Vec<(BlockId, Demand)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Publish { demands }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre = self.view();
        let ghost input = Input::Publish { demands };
        if demands.len() > 0 {
            let idle = match self.question {
                Question::Idle => true,
                _ => false,
            };
            self.index_publish_demands(&demands, Ghost(self.question), Ghost(self.pending_publishes.view()));
            if idle {
                proof {
                    reveal(spec_publish_index_wf);
                    assert(pre.question == Question::Idle);
                    assert(pre.pending_publishes.len() == 0);
                    let q_next = Question::Publish { id: self.next_id, demands };
                    assert forall|k: (u32, u64, u64)| {
                        let c = spec_question_page_count(q_next, k)
                            + spec_batches_page_count(self.pending_publishes.view(), k);
                        &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                        &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                        &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                        &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                    } by {
                        assert(spec_question_page_count(pre.question, k) == 0);
                        assert(spec_question_page_count(q_next, k) == spec_demands_page_count(demands@, k));
                    };
                }
                self.ask_publish(demands);
            } else {
                let ghost pre_pp = self.pending_publishes.view();
                self.pending_publishes.push_back(demands);
                proof {
                    reveal(spec_publish_index_wf);
                    assert forall|k: (u32, u64, u64)| {
                        let c = spec_question_page_count(self.question, k)
                            + spec_batches_page_count(self.pending_publishes.view(), k);
                        &&& (c > 0 ==> #[trigger] self.publish_demand_counts.map_view().dom().contains(k))
                        &&& (self.publish_demand_counts.map_view().dom().contains(k) ==> self.publish_demand_counts.map_view()[k] > 0)
                        &&& (self.publish_demand_counts.map_view().dom().contains(k) && self.publish_demand_counts.map_view()[k] < u64::MAX ==> self.publish_demand_counts.map_view()[k] as nat == c)
                        &&& (!self.publish_demand_counts.map_view().dom().contains(k) ==> c == 0)
                    } by {
                        lemma_batches_page_count_push(pre_pp, demands, k);
                    };
                }
            }
        }
        proof {
            let post = self.view();
            assert(post.arenas == pre.arenas);
            lemma_held_unchanged(pre, post, input);
            lemma_records_same(pre, post, input);
            lemma_inv_kept(pre, post);
            assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
                pre,
                post,
                input,
                #[trigger] post.outputs[k],
            ) by {
                if pre.next_id == u64::MAX {
                    assert(post.next_id == u64::MAX);
                } else {
                    assert(k == pre.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
        }
    }

    /// Checks a cross-ledger publish move: `src` lies outside this ledger's arenas and is not
    /// already moving in it, while `dst` at `(d.arena, o, d.bytes)` lies inside an arena of this
    /// ledger at alignment `d.align` and is free.
    pub(super) fn check_external_publish(&self, src: Page, d: Demand, o: u64) -> (res: Option<usize>)
        requires
            spec_arenas_wf(self.view()),
            self.flights.wf(),
            spec_flights_map_wf(self.flights.keys_spec(), self.flights.vals_spec()),
            self.all_flight_pages.wf(),
            spec_flight_index_wf(
                self.flights.vals_spec(),
                self.all_flight_pages.map_view(),
                self.external_flight_pages.map_view(),
            ),
        ensures
            match res {
                Some(qa) => {
                    &&& external_arena(self.view(), src.arena)
                    &&& !moving_from(self.view(), src)
                    &&& d.align > 0
                    &&& src.bytes == d.bytes
                    &&& d.bytes > 0
                    &&& at_arena(self.view(), qa as int, d.arena)
                    &&& within(
                        Held {
                            offset: o,
                            bytes: d.bytes,
                            align: d.align,
                            hold: Hold::Moving { move_id: self.view().next_id },
                        },
                        self.view().arenas[qa as int].bytes,
                    )
                    &&& free_in(self.view().arenas[qa as int].held, o as int, d.bytes as int)
                },
                None => true,
            },
    {
        let ghost v = self.view();
        if position(&self.arenas, src.arena).is_some() {
            return None;
        }
        if self.flight_from(src).is_some() {
            return None;
        }
        if d.align == 0 || d.bytes == 0 || src.bytes != d.bytes {
            return None;
        }
        let qa = match position(&self.arenas, d.arena) {
            Some(qa) => qa,
            None => return None,
        };
        proof {
            assert(self.arenas@[qa as int].view() == v.arenas[qa as int]);
            assert(arena_wf(v.arenas[qa as int].held, v.arenas[qa as int].bytes));
            assert forall|a: int| 0 <= a < v.arenas.len() implies (#[trigger] v.arenas[a]).index != src.arena by {
                assert(self.arenas@[a].view() == v.arenas[a]);
            };
        }
        let bytes = self.arenas[qa].bytes;
        if d.bytes > bytes || o > bytes - d.bytes || o % d.align != 0 {
            return None;
        }
        if !self.arenas[qa].held.fits(o, d.bytes) {
            return None;
        }
        Some(qa)
    }

    /// Starts a verified local or cross-ledger publish move flight from `src` to `dst` in arena
    /// slot `qa`, appending the fixed pages to `move_fixed`.
    pub(super) fn start_publish_move(
        &mut self,
        (src, dst): (Page, Page),
        (block, align): (BlockId, u64),
        qa: usize,
        external: bool,
        move_fixed: &mut Vec<Page>,
        Ghost(pre): Ghost<ArenasView>,
    )
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            old(self).page_pins.wf(),
            page_pins_wf(old(self).page_pins.map_view()),
            old(self).late.wf(),
            old(self).late_retired.wf(),
            old(self).flights.wf(),
            spec_flights_map_wf(old(self).flights.keys_spec(), old(self).flights.vals_spec()),
            old(self).all_flight_pages.wf(),
            old(self).external_flight_pages.wf(),
            old(self).publish_demand_counts.wf(),
            spec_flight_index_wf(
                old(self).flights.vals_spec(),
                old(self).all_flight_pages.map_view(),
                old(self).external_flight_pages.map_view(),
            ),
            spec_publish_index_wf(
                old(self).question,
                old(self).pending_publishes.view(),
                old(self).publish_demand_counts.map_view(),
            ),
            migrating(pre, old(self).view()),
            old(self).next_id < u64::MAX,
            !fixed(old(self).view(), block),
            !page_pinned(old(self).view(), src),
            !moving_from(old(self).view(), src),
            !external ==> holds(old(self).view(), src, Hold::Live(block)),
            external ==> external_arena(old(self).view(), src.arena),
            align > 0,
            src.bytes == dst.bytes,
            dst.bytes > 0,
            at_arena(old(self).view(), qa as int, dst.arena),
            within(
                Held {
                    offset: dst.offset,
                    bytes: dst.bytes,
                    align,
                    hold: Hold::Moving { move_id: old(self).view().next_id },
                },
                old(self).view().arenas[qa as int].bytes,
            ),
            free_in(old(self).view().arenas[qa as int].held, dst.offset as int, dst.bytes as int),
            forall|j: int| 0 <= j < old(move_fixed)@.len() ==> stated_fixity(old(self).view(), #[trigger] old(move_fixed)@[j], true),
        ensures
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).names.wf(),
            final(self).page_pins.wf(),
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights.wf(),
            spec_flights_map_wf(final(self).flights.keys_spec(), final(self).flights.vals_spec()),
            final(self).all_flight_pages.wf(),
            final(self).external_flight_pages.wf(),
            final(self).publish_demand_counts.wf(),
            spec_flight_index_wf(
                final(self).flights.vals_spec(),
                final(self).all_flight_pages.map_view(),
                final(self).external_flight_pages.map_view(),
            ),
            spec_publish_index_wf(
                final(self).question,
                final(self).pending_publishes.view(),
                final(self).publish_demand_counts.map_view(),
            ),
            migrating(pre, final(self).view()),
            unheld_monotone(*old(self), *final(self)),
            forall|j: int| 0 <= j < final(move_fixed)@.len() ==> stated_fixity(final(self).view(), #[trigger] final(move_fixed)@[j], true),
    {
        let ghost c0 = self.view();
        let to = Location::Page(dst);
        let fid = self.next_id;
        self.arenas[qa].held.insert(
            Held { offset: dst.offset, bytes: dst.bytes, align, hold: Hold::Moving { move_id: fid } },
        );
        self.next_id = fid + 1;
        let owner = self.lessee;
        let ghost pre_all = self.all_flight_pages.map_view();
        let ghost pre_ext = self.external_flight_pages.map_view();
        let ghost pre_keys = self.flights.keys_spec();
        let ghost pre_vals = self.flights.vals_spec();
        proof {
            reveal(spec_flights_map_wf);
            if self.flights.dom_spec().contains(fid) {
                let idx = choose|idx: int| 0 <= idx < pre_keys.len() && pre_keys[idx] == fid;
                assert(pre_vals[idx].id == fid);
                assert(c0.flights[idx].id < c0.next_id);
            }
            assert(!self.flights.dom_spec().contains(fid));
        }
        let fl = Flight { id: fid, block, from: src, to, align, released: None, owner, external, repoint: false };
        let _prev = self.flights.insert(fid, fl);
        let src_key = page_key(src);
        let _ = self.all_flight_pages.insert(src_key, fid);
        if external {
            let _ = self.external_flight_pages.insert(src_key, 1u8);
        }
        let after = copy_stamps(&self.writers);
        self.outputs.push_back(Output::Move(Move {
            id: fid,
            owner,
            ledger: (self.owner, self.tag),
            block,
            page: src,
            to,
            after,
            repoint: false,
        }));
        let ghost c1 = self.view();
        let ghost mf0 = move_fixed@;
        if !external {
            move_fixed.push(src);
        }
        move_fixed.push(dst);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            reveal(spec_flights_map_wf);
            assert(_prev.is_none());
            assert(self.flights.keys_spec() =~= pre_keys.push(fid));
            assert(self.flights.vals_spec() =~= pre_vals.push(fl));
            assert forall|j: int| 0 <= j < self.flights.keys_spec().len() implies
                #[trigger] self.flights.keys_spec()[j] == self.flights.vals_spec()[j].id
            by {
                if j < pre_keys.len() {
                    assert(self.flights.keys_spec()[j] == pre_keys[j]);
                    assert(self.flights.vals_spec()[j] == pre_vals[j]);
                }
            };
            lemma_flight_index_push(
                c0.flights,
                self.flights.vals_spec(),
                pre_all,
                self.all_flight_pages.map_view(),
                pre_ext,
                self.external_flight_pages.map_view(),
                fl,
            );
            lemma_move_started(pre, c0, c1, src, to, block, align, qa as int, fid, external);
            if !external {
                assert(c1.flights.last().from == src);
                assert(moving_from(c1, src));
                assert(holds(c1, src, Hold::Live(block)));
                assert(stated_fixity(c1, src, true));
            }
            assert(holds(c1, dst, Hold::Moving { move_id: fid }));
            assert(stated_fixity(c1, dst, true));
            assert forall|k: int| 0 <= k < move_fixed@.len() implies stated_fixity(c1, #[trigger] move_fixed@[k], true) by {
                if k < mf0.len() {
                    assert(move_fixed@[k] == mf0[k]);
                    assert(stated_fixity(c0, mf0[k], true));
                    assert forall|a: int, x: Held| 0 <= a < c0.arenas.len() && c0.arenas[a].held.contains(x) implies #[trigger] c1.arenas[a].held.contains(x) by {};
                    assert forall|f: int| 0 <= f < c0.flights.len() implies c1.flights.contains(#[trigger] c0.flights[f]) by {
                        assert(c1.flights[f] == c0.flights[f]);
                    };
                    lemma_stated_fixed_preserved_by_move(c0, c1, mf0[k]);
                }
            };
        }
    }

    /// Shows that a demand offset accepted on `c0` also does not break `pre` while `migrating(pre, c0)`.
    pub(super) proof fn lemma_demand_offset_no_break(pre: ArenasView, c0: ArenasView, d: (BlockId, Demand), o: u64)
        requires
            migrating(pre, c0),
            !breaks(c0, d, Some(o)),
        ensures
            !breaks(pre, d, Some(o)),
    {
        let a = choose|a: int| {
            &&& #[trigger] at_arena(c0, a, d.1.arena)
            &&& d.1.bytes > 0
            &&& within(
                Held { offset: o, bytes: d.1.bytes, align: d.1.align, hold: Hold::Live(d.0) },
                c0.arenas[a].bytes,
            )
            &&& free_in(c0.arenas[a].held, o as int, d.1.bytes as int)
        };
        assert(at_arena(pre, a, d.1.arena));
        assert(pre.arenas[a].bytes == c0.arenas[a].bytes);
        assert forall|m: int| 0 <= m < pre.arenas[a].held.len() implies apart(
            #[trigger] pre.arenas[a].held[m],
            o as int,
            d.1.bytes as int,
        ) by {
            assert(pre.arenas[a].held.contains(pre.arenas[a].held[m]));
            assert(c0.arenas[a].held.contains(pre.arenas[a].held[m]));
            let r = choose|r: int|
                0 <= r < c0.arenas[a].held.len() && c0.arenas[a].held[r] == pre.arenas[a].held[m];
            assert(apart(c0.arenas[a].held[r], o as int, d.1.bytes as int));
        };
    }

    /// Appends the post-migration fixity, unstarted deallocation, unpublished, and refusal outputs
    /// for `finish_answered_publish` without mutating any arena or flight state.
    pub(super) fn emit_publish_outputs(
        &mut self,
        move_fixed: Vec<Page>,
        dealloc_pages: Vec<Page>,
        unplaced: Vec<(BlockId, Demand)>,
        refused: u64,
    )
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            spec_arenas_wf(old(self).view()),
            forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(old(self).view(), #[trigger] move_fixed@[j], true),
            forall|j: int| 0 <= j < dealloc_pages@.len() ==> free_page(old(self).view(), #[trigger] dealloc_pages@[j]),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).names.wf(),
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts == old(self).publish_demand_counts,
            final(self).view() == (ArenasView {
                outputs: final(self).view().outputs,
                refusals: final(self).view().refusals,
                ..old(self).view()
            }),
            old(self).view().refusals <= final(self).view().refusals,
            refused > 0 ==> (final(self).view().refusals > old(self).view().refusals || old(self).view().refusals == u64::MAX),
            refused == 0 ==> final(self).view().refusals == old(self).view().refusals,
            old(self).view().outputs.len() <= final(self).view().outputs.len(),
            old(self).view().outputs =~= final(self).view().outputs.subrange(0, old(self).view().outputs.len() as int),
            forall|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len() ==> match #[trigger] final(self).view().outputs[k] {
                    Output::Fixed(f) => f.spec_owner() == old(self).view().lessee && forall|j: int|
                        0 <= j < f.spec_pages().len() ==> stated_fixity(old(self).view(), #[trigger] f.spec_pages()[j], f.spec_fixed()),
                    Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(old(self).view(), #[trigger] d.spec_pages()[j]),
                    Output::Unpublished(_) => true,
                    Output::Refused(r) => r.spec_count() > 0,
                    _ => false,
                },
            refused > 0 ==> exists|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len()
                    && (#[trigger] final(self).view().outputs[k]) is Refused,
    {
        let ghost c = self.view();
        self.state_fixity(move_fixed, true, Ghost(c));
        let ghost cf = self.view();
        if dealloc_pages.len() > 0 {
            self.outputs.push_back(Output::Deallocate(Deallocate { owner: self.lessee, mover: None, pages: dealloc_pages }));
        }
        let ghost cd = self.view();
        proof {
            assert(c.outputs =~= cd.outputs.subrange(0, c.outputs.len() as int));
            assert forall|k: int| c.outputs.len() <= k < cd.outputs.len() implies match #[trigger] cd.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
                Output::Unpublished(_) => true,
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cf.outputs.len() {
                    assert(cd.outputs[k] == cf.outputs[k]);
                }
            };
        }
        if unplaced.len() > 0 {
            self.outputs.push_back(Output::Unpublished(Unpublished { demands: unplaced }));
        }
        let ghost cu = self.view();
        proof {
            assert(c.outputs =~= cu.outputs.subrange(0, c.outputs.len() as int));
            assert forall|k: int| c.outputs.len() <= k < cu.outputs.len() implies match #[trigger] cu.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
                Output::Unpublished(_) => true,
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cd.outputs.len() {
                    assert(cu.outputs[k] == cd.outputs[k]);
                }
            };
        }
        if refused > 0 {
            self.refuse(refused);
        }
        let ghost s1 = self.view();
        proof {
            assert(c.outputs =~= s1.outputs.subrange(0, c.outputs.len() as int));
            assert forall|k: int| c.outputs.len() <= k < s1.outputs.len() implies match #[trigger] s1.outputs[k] {
                Output::Fixed(f) => f.spec_owner() == c.lessee && forall|j: int|
                    0 <= j < f.spec_pages().len() ==> stated_fixity(c, #[trigger] f.spec_pages()[j], f.spec_fixed()),
                Output::Deallocate(d) => forall|j: int| 0 <= j < d.spec_pages().len() ==> free_page(c, #[trigger] d.spec_pages()[j]),
                Output::Unpublished(_) => true,
                Output::Refused(r) => r.spec_count() > 0,
                _ => false,
            } by {
                if k < cu.outputs.len() {
                    assert(s1.outputs[k] == cu.outputs[k]);
                }
            };
            if refused > 0 {
                let last = (s1.outputs.len() - 1) as int;
                assert(c.outputs.len() <= last < s1.outputs.len());
                assert(s1.outputs[last] is Refused);
            }
        }
    }

    /// Emits fixity, unstarted deallocations, unpublished demands, refusals, drains any queued
    /// `pending_publishes` whose demands all target arenas just refused by `ans`, and opens the
    /// next eligible queued question after `answered_publish` has started every eligible move.
    #[verifier::spinoff_prover]
    pub(super) fn finish_answered_publish(
        &mut self,
        Ghost(ctx): Ghost<PublishContext>,
        move_fixed: Vec<Page>,
        candidates_dealloc: Vec<Page>,
        unplaced: Vec<(BlockId, Demand)>,
        refused_arenas: Vec<u32>,
        refused: u64,
    )
        requires
            spec_inv(ctx.2),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            old(self).indices_wf(),
            match ctx.2.question {
                Question::Publish { id, demands: ds } => id == ctx.0.spec_id() && ds@ == ctx.1,
                _ => false,
            },
            migrating(ctx.2, old(self).view()),
            forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(old(self).view(), #[trigger] move_fixed@[j], true),
            forall|k: int|
                0 <= k < ctx.1.len() && k < ctx.0.offsets@.len()
                    && breaks(ctx.2, #[trigger] ctx.1[k], ctx.0.offsets@[k]) ==> refused > 0,
            forall|k: int|
                0 <= k < ctx.1.len() && (k >= ctx.0.offsets@.len() || ctx.0.offsets@[k] is None)
                    ==> refused_arenas@.contains((#[trigger] ctx.1[k]).1.arena),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).wf(),
            spec_take(ctx.2, final(self).view(), Input::Answered(ctx.0)),
    {
        let ghost ans = ctx.0;
        let ghost demands = ctx.1;
        let ghost pre = ctx.2;
        let ghost c = self.view();
        let mut dealloc_pages: Vec<Page> = Vec::new();
        let mut ci: usize = 0;
        while ci < candidates_dealloc.len()
            invariant
                0 <= ci <= candidates_dealloc@.len(),
                self.arenas@ == old(self).arenas@,
                self.view() == c,
                spec_arenas_wf(c),
                forall|j: int| 0 <= j < dealloc_pages@.len() ==> free_page(c, #[trigger] dealloc_pages@[j]),
            decreases candidates_dealloc@.len() - ci,
        {
            let p = candidates_dealloc[ci];
            if self.page_is_free(p) {
                dealloc_pages.push(p);
            }
            ci = ci + 1;
        }
        let had_unstarted = candidates_dealloc.len() > 0;
        self.emit_publish_outputs(move_fixed, dealloc_pages, unplaced, refused);
        let ghost s1 = self.view();
        self.drain_refused_pending_publishes(&refused_arenas);
        let ghost s2 = self.view();
        if had_unstarted && self.pending.len() > 0 {
            // A publish demand whose source moved during compaction could not start: drain the
            // refreshed publish right behind it before a retrying `Step` triggers another move.
            self.finish_question_prefer_publish();
        } else {
            self.finish_question();
        }
        proof {
            let post = self.view();
            let input = Input::Answered(ans);
            assert forall|k: int| s1.outputs.len() <= k < post.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
                if k < s2.outputs.len() {
                    assert(post.outputs[k] == s2.outputs[k]);
                    assert(s2.outputs[k] is Unpublished);
                } else if post.next_id != u64::MAX {
                    assert(k == s2.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
            lemma_backpressure_after_drain(pre, s2, post, ans, demands, refused_arenas@);
            lemma_answered_publish_done(pre, c, s1, post, ans, demands, refused);
        }
    }

    /// Drains every queued batch in `self.pending_publishes` whose demands all target arenas in
    /// `refused_arenas`, emitting each drained batch in FIFO order as `Output::Unpublished` and
    /// keeping `self.publish_demand_counts` synchronized with the surviving queue.
    #[verifier::spinoff_prover]
    pub(super) fn drain_refused_pending_publishes(&mut self, refused_arenas: &Vec<u32>)
        requires
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            old(self).publish_demand_counts.wf(),
            !is_publish_question(old(self).question),
            spec_publish_index_wf(
                old(self).question,
                old(self).pending_publishes.view(),
                old(self).publish_demand_counts.map_view(),
            ),
        ensures
            final(self).arenas@ == old(self).arenas@,
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).names == old(self).names,
            final(self).page_pins == old(self).page_pins,
            final(self).late == old(self).late,
            final(self).late_retired == old(self).late_retired,
            final(self).flights == old(self).flights,
            final(self).all_flight_pages == old(self).all_flight_pages,
            final(self).external_flight_pages == old(self).external_flight_pages,
            final(self).publish_demand_counts.wf(),
            spec_publish_index_wf(
                final(self).question,
                final(self).pending_publishes.view(),
                final(self).publish_demand_counts.map_view(),
            ),
            final(self).view() == (ArenasView {
                pending_publishes: final(self).view().pending_publishes,
                outputs: final(self).view().outputs,
                ..old(self).view()
            }),
            super::seq_extends(old(self).view().outputs, final(self).view().outputs),
            forall|k: int|
                old(self).view().outputs.len() <= k < final(self).view().outputs.len()
                    ==> (#[trigger] final(self).view().outputs[k]) is Unpublished,
            forall|p: int|
                0 <= p < final(self).view().pending_publishes.len()
                    ==> !spec_batch_all_in_arenas((#[trigger] final(self).view().pending_publishes[p])@, refused_arenas@),
    {
        if refused_arenas.len() == 0 {
            proof {
                assert forall|p: int|
                    0 <= p < self.view().pending_publishes.len()
                        implies !spec_batch_all_in_arenas((#[trigger] self.view().pending_publishes[p])@, refused_arenas@) by {
                    let b = self.view().pending_publishes[p]@;
                    if b.len() > 0 {
                        assert(!refused_arenas@.contains(b[0].1.arena));
                    }
                };
            }
            return;
        }
        if self.pending_publishes.is_empty() {
            return;
        }
        let ghost pre = self.view();
        let mut kept: FifoQueue<Vec<(BlockId, Demand)>> = FifoQueue::new();
        while !self.pending_publishes.is_empty()
            invariant
                self.arenas@ == old(self).arenas@,
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                kept.wf(),
                self.names == old(self).names,
                self.page_pins == old(self).page_pins,
                self.late == old(self).late,
                self.late_retired == old(self).late_retired,
                self.flights == old(self).flights,
                self.all_flight_pages == old(self).all_flight_pages,
                self.external_flight_pages == old(self).external_flight_pages,
                self.view() == (ArenasView {
                    pending_publishes: self.view().pending_publishes,
                    outputs: self.view().outputs,
                    ..pre
                }),
                super::seq_extends(pre.outputs, self.view().outputs),
                forall|k: int|
                    pre.outputs.len() <= k < self.view().outputs.len()
                        ==> (#[trigger] self.view().outputs[k]) is Unpublished,
                forall|p: int|
                    0 <= p < kept.view().len()
                        ==> !spec_batch_all_in_arenas((#[trigger] kept.view()[p])@, refused_arenas@),
            decreases self.pending_publishes.view().len(),
        {
            let batch = match self.pending_publishes.pop_front() {
                Some(b) => b,
                None => break,
            };
            if batch_all_in_arenas(&batch, refused_arenas) {
                let ghost before = self.view().outputs;
                self.outputs.push_back(Output::Unpublished(Unpublished { demands: batch }));
                proof {
                    let after = self.view().outputs;
                    assert(before =~= after.subrange(0, before.len() as int));
                    assert(pre.outputs =~= after.subrange(0, pre.outputs.len() as int));
                }
            } else {
                let ghost before_kept = kept.view();
                kept.push_back(batch);
                proof {
                    assert forall|p: int| 0 <= p < kept.view().len()
                        implies !spec_batch_all_in_arenas((#[trigger] kept.view()[p])@, refused_arenas@) by {
                        if p < before_kept.len() {
                            assert(kept.view()[p] == before_kept[p]);
                        }
                    };
                }
            }
        }
        self.pending_publishes = kept;
        let mut counts: DenseMap<(u32, u64, u64), u64> = DenseMap::new();
        proof {
            reveal(spec_publish_index_wf);
            assert(self.pending_publishes.view().subrange(0, 0) =~= Seq::<Vec<(BlockId, Demand)>>::empty());
            assert forall|k: (u32, u64, u64)| {
                let c = spec_question_page_count(self.question, k)
                    + spec_batches_page_count(self.pending_publishes.view().subrange(0, 0), k);
                &&& (c > 0 ==> #[trigger] counts.map_view().dom().contains(k))
                &&& (counts.map_view().dom().contains(k) ==> counts.map_view()[k] > 0)
                &&& (counts.map_view().dom().contains(k) && counts.map_view()[k] < u64::MAX ==> counts.map_view()[k] as nat == c)
                &&& (!counts.map_view().dom().contains(k) ==> c == 0)
            } by {
                assert(spec_question_page_count(self.question, k) == 0);
                assert(spec_batches_page_count(self.pending_publishes.view().subrange(0, 0), k) == 0);
            };
        }
        let pp_len = self.pending_publishes.len();
        let mut ppi: usize = 0;
        while ppi < pp_len
            invariant
                0 <= ppi <= pp_len,
                pp_len == self.pending_publishes.view().len(),
                self.pending_publishes.wf(),
                counts.wf(),
                spec_publish_index_wf(
                    self.question,
                    self.pending_publishes.view().subrange(0, ppi as int),
                    counts.map_view(),
                ),
            decreases pp_len - ppi,
        {
            if let Some(batch) = self.pending_publishes.get(ppi) {
                let ghost prefix = self.pending_publishes.view().subrange(0, ppi as int);
                index_demands_into(
                    &mut counts,
                    batch,
                    Ghost(self.question),
                    Ghost(prefix),
                );
                proof {
                    reveal(spec_publish_index_wf);
                    let next_prefix = self.pending_publishes.view().subrange(0, ppi as int + 1);
                    assert(next_prefix =~= prefix.push(*batch));
                    assert forall|k: (u32, u64, u64)| {
                        let c = spec_question_page_count(self.question, k)
                            + spec_batches_page_count(next_prefix, k);
                        &&& (c > 0 ==> #[trigger] counts.map_view().dom().contains(k))
                        &&& (counts.map_view().dom().contains(k) ==> counts.map_view()[k] > 0)
                        &&& (counts.map_view().dom().contains(k) && counts.map_view()[k] < u64::MAX ==> counts.map_view()[k] as nat == c)
                        &&& (!counts.map_view().dom().contains(k) ==> c == 0)
                    } by {
                        lemma_batches_page_count_push(prefix, *batch, k);
                    };
                }
            }
            ppi = ppi + 1;
        }
        self.publish_demand_counts = counts;
        proof {
            assert(self.pending_publishes.view().subrange(0, pp_len as int) =~= self.pending_publishes.view());
        }
    }

    /// Processes the allocator's offsets for an open `Question::Publish`: each valid offset whose
    /// source page is still live (or external to this ledger for cross-ledger publish), movable,
    /// and belongs to the demand's block starts a `Move` flight; offsets whose source was released
    /// or fixed are returned via `Deallocate`; `None` demands leave their sources live and emit
    /// `Unpublished`.
    #[verifier::spinoff_prover]
    pub(super) fn answered_publish(&mut self, ans: Answered, demands: Vec<(BlockId, Demand)>, Ghost(pre): Ghost<ArenasView>)
        requires
            spec_inv(pre),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            old(self).page_pins.wf(),
            page_pins_wf(old(self).page_pins.map_view()),
            old(self).late.wf(),
            old(self).late_retired.wf(),
            old(self).flights.wf(),
            spec_flights_map_wf(old(self).flights.keys_spec(), old(self).flights.vals_spec()),
            old(self).all_flight_pages.wf(),
            old(self).external_flight_pages.wf(),
            old(self).publish_demand_counts.wf(),
            spec_flight_index_wf(
                old(self).flights.vals_spec(),
                old(self).all_flight_pages.map_view(),
                old(self).external_flight_pages.map_view(),
            ),
            spec_publish_index_wf(
                pre.question,
                old(self).pending_publishes.view(),
                old(self).publish_demand_counts.map_view(),
            ),
            match pre.question {
                Question::Publish { id, demands: ds } => id == ans.spec_id() && ds@ == demands@,
                _ => false,
            },
            old(self).view() == (ArenasView { question: Question::Idle, ..pre }),
        ensures
            final(self).wf(),
            spec_take(pre, final(self).view(), Input::Answered(ans)),
            unheld_monotone(*old(self), *final(self)),
    {
        proof {
            reveal(spec_publish_index_wf);
        }
        self.unindex_publish_demands(&demands, Ghost(self.pending_publishes.view()));
        proof {
            let c = self.view();
            assert(c.arenas == pre.arenas);
            lemma_ledger_kept(pre, c);
            assert(spec_ledger_wf(c));
            assert forall|b: int, k: int|
                #![trigger c.arenas[b].held[k]]
                0 <= b < c.arenas.len() && 0 <= k < c.arenas[b].held.len() implies starts_in(
                pre.arenas[b].held,
                c.arenas[b].held[k].offset,
            ) by {
                assert(pre.arenas[b].held[k] == c.arenas[b].held[k]);
            };
            assert forall|b: int, x: Held| 0 <= b < pre.arenas.len() && pre.arenas[b].held.contains(x)
                implies #[trigger] c.arenas[b].held.contains(x) by {};
            assert(migrating(pre, c));
        }
        let mut refused: u64 = 0;
        let mut move_fixed: Vec<Page> = Vec::new();
        let mut candidates_dealloc: Vec<Page> = Vec::new();
        let mut unplaced: Vec<(BlockId, Demand)> = Vec::new();
        let mut refused_arenas: Vec<u32> = Vec::new();
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                0 <= i <= demands@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                self.indices_wf(),
                migrating(pre, self.view()),
                unheld_monotone(*old(self), *self),
                forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(self.view(), #[trigger] move_fixed@[j], true),
                forall|k: int| 0 <= k < i && k < ans.offsets@.len()
                    && breaks(pre, #[trigger] demands@[k], ans.offsets@[k]) ==> refused > 0,
                forall|k: int| 0 <= k < i && (k >= ans.offsets@.len() || ans.offsets@[k] is None)
                    ==> refused_arenas@.contains((#[trigger] demands@[k]).1.arena),
            decreases demands@.len() - i,
        {
            let d = demands[i];
            let opt_o = if i < ans.offsets.len() { ans.offsets[i] } else { None };
            match opt_o {
                None => {
                    unplaced.push(d);
                    push_unique_arena(&mut refused_arenas, d.1.arena);
                },
                Some(o) => {
                    let ghost c0 = self.view();
                    let ok_i1 = self.check_demand_offset(d, o);
                    proof {
                        if ok_i1 {
                            Self::lemma_demand_offset_no_break(pre, c0, d, o);
                        }
                    }
                    if !ok_i1 {
                        refused = if refused < u64::MAX { refused + 1 } else { refused };
                    } else {
                        let dst = Page { arena: d.1.arena, offset: o, bytes: d.1.bytes };
                        let to = Location::Page(dst);
                        let mut started = false;
                        if let Some(Location::Page(src)) = d.1.copy_of {
                            if self.next_id < u64::MAX {
                                if let Some((block, align, qa)) = self.check_move(src, to) {
                                    if block == d.0 && !self.is_fixed(block) && !self.is_page_pinned(src) {
                                        self.start_publish_move(
                                            (src, dst),
                                            (block, align),
                                            qa,
                                            false,
                                            &mut move_fixed,
                                            Ghost(pre),
                                        );
                                        started = true;
                                    }
                                } else if let Some(qa) = self.check_external_publish(src, d.1, o) {
                                    if !self.is_fixed(d.0) && !self.is_page_pinned(src) {
                                        self.start_publish_move(
                                            (src, dst),
                                            (d.0, d.1.align),
                                            qa,
                                            true,
                                            &mut move_fixed,
                                            Ghost(pre),
                                        );
                                        started = true;
                                    }
                                }
                            }
                        }
                        if !started {
                            candidates_dealloc.push(dst);
                            if let Some(Location::Page(src)) = d.1.copy_of {
                                if position(&self.arenas, src.arena).is_none()
                                    && self.flight_from(src).is_none()
                                {
                                    unplaced.push(d);
                                }
                            }
                        }
                    }
                },
            }
            i = i + 1;
        }
        let mut x: usize = demands.len();
        while x < ans.offsets.len()
            invariant
                forall|k: int| 0 <= k < demands@.len() && k < ans.offsets@.len()
                    && breaks(pre, #[trigger] demands@[k], ans.offsets@[k]) ==> refused > 0,
            decreases ans.offsets@.len() - x,
        {
            if ans.offsets[x].is_some() {
                refused = if refused < u64::MAX { refused + 1 } else { refused };
            }
            x = x + 1;
        }
        self.finish_answered_publish(
            Ghost((ans, demands@, pre)),
            move_fixed,
            candidates_dealloc,
            unplaced,
            refused_arenas,
            refused,
        );
    }


    /// O(1) check whether this ledger still tracks any in-flight external move or open/pending
    /// publish demand whose source is `page` (`#1433` A2).
    pub(crate) fn has_external_publish_for_page(&self, page: Page) -> bool
        requires
            self.wf(),
    {
        let k = page_key(page);
        self.external_flight_pages.find(&k).is_some() || self.publish_demand_counts.find(&k).is_some()
    }

    /// O(1) check whether this ledger still tracks any in-flight move or open/pending publish
    /// demand whose source is `page`.
    pub(crate) fn has_publish_from_page(&self, page: Page) -> (yes: bool)
        requires
            self.wf(),
        ensures
            !yes ==> !moving_from(self.view(), page),
    {
        let k = page_key(page);
        let in_flight = self.all_flight_pages.find(&k).is_some();
        let in_demand = self.publish_demand_counts.find(&k).is_some();
        let yes = in_flight || in_demand;
        proof {
            if !yes {
                reveal(spec_flight_index_wf);
                if moving_from(self.view(), page) {
                    let j = choose|j: int|
                        0 <= j < self.flights.vals_spec().len()
                            && (#[trigger] self.flights.vals_spec()[j]).from == page;
                    assert(spec_page_key(self.flights.vals_spec()[j].from) == k);
                }
            }
        }
        yes
    }

    /// O(1) check whether any open or queued `Publish` demand on this ledger references `page`,
    /// letting callers skip [`Self::cancel_external_publish`] without mutating maps.
    pub(crate) fn has_publish_demand_for_page(&self, page: Page) -> bool
        requires
            self.wf(),
    {
        self.publish_demand_counts.find(&page_key(page)).is_some()
    }

    /// Clears `copy_of` on any open or pending `Publish` demand whose source is `page`, so an
    /// unstarted cross-ledger publish cannot launch from a source page that its owning ledger is
    /// releasing. Skips scanning in O(1) when `publish_demand_counts` proves no demand names
    /// `page`.
    pub(crate) fn cancel_external_publish(&mut self, page: Page)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view().owner == old(self).view().owner,
            final(self).view().tag == old(self).view().tag,
            final(self).view().lessee == old(self).view().lessee,
            final(self).view().arenas == old(self).view().arenas,
            final(self).view().flights == old(self).view().flights,
            final(self).view().retirements == old(self).view().retirements,
            final(self).spec_ledger() == old(self).spec_ledger(),
            unheld_monotone(*old(self), *final(self)),
    {
        let k = page_key(page);
        if self.publish_demand_counts.find(&k).is_none() {
            return;
        }
        let ghost pre = self.view();
        let ghost pre_counts = self.publish_demand_counts.map_view();
        let mut q = Question::Idle;
        core::mem::swap(&mut self.question, &mut q);
        let q = match q {
            Question::Publish { id, mut demands } => {
                let ghost orig_ds = demands@;
                let mut i: usize = 0;
                while i < demands.len()
                    invariant
                        0 <= i <= demands@.len(),
                        k == spec_page_key(page),
                        demands@.len() == orig_ds.len(),
                        forall|m: int| 0 <= m < i ==> match (#[trigger] demands@[m]).1.copy_of {
                            Some(Location::Page(p)) => spec_page_key(p) != k,
                            _ => true,
                        },
                        forall|m: int| 0 <= m < demands@.len() ==> (
                            demands@[m] == orig_ds[m] || (
                                orig_ds[m].1.copy_of == Some(Location::Page(page))
                                    && demands@[m].1.copy_of.is_none()
                            )
                        ),
                        forall|m: int| i <= m < demands@.len() ==> demands@[m] == orig_ds[m],
                    decreases demands@.len() - i,
                {
                    if let Some(Location::Page(src)) = demands[i].1.copy_of {
                        if page_eq(src, page) {
                            let (blk, d) = demands[i];
                            demands.set(i, (blk, Demand { copy_of: None, ..d }));
                        } else {
                            proof {
                                if spec_page_key(src) == k {
                                    lemma_page_key_injective(src, page);
                                }
                            }
                        }
                    }
                    i = i + 1;
                }
                proof {
                    lemma_demands_cleared_zero(demands@, k);
                    assert forall|other: (u32, u64, u64)| other != k implies
                        spec_demands_page_count(demands@, other) == spec_demands_page_count(orig_ds, other) by {
                        lemma_demands_cleared_other(orig_ds, demands@, page, other);
                    };
                }
                Question::Publish { id, demands }
            },
            other => other,
        };
        self.question = q;
        let n = self.pending_publishes.len();
        if n > 0 {
            let mut rebuilt: FifoQueue<Vec<(BlockId, Demand)>> = FifoQueue::new();
            let mut idx: usize = 0;
            while idx < n
                invariant
                    0 <= idx <= n,
                    k == spec_page_key(page),
                    n == pre.pending_publishes.len(),
                    self.pending_publishes.wf(),
                    self.pending_publishes.view() =~= pre.pending_publishes.subrange(idx as int, n as int),
                    rebuilt.wf(),
                    rebuilt.view().len() == idx,
                    spec_batches_page_count(rebuilt.view(), k) == 0,
                    forall|other: (u32, u64, u64)| other != k ==>
                        spec_batches_page_count(rebuilt.view(), other)
                            + spec_batches_page_count(self.pending_publishes.view(), other)
                        == spec_batches_page_count(pre.pending_publishes, other),
                decreases n - idx,
            {
                let ghost prev_rem = self.pending_publishes.view();
                let ghost prev_reb = rebuilt.view();
                if let Some(mut batch) = self.pending_publishes.pop_front() {
                    let ghost orig_b = batch@;
                    let mut j: usize = 0;
                    while j < batch.len()
                        invariant
                            0 <= j <= batch@.len(),
                            k == spec_page_key(page),
                            batch@.len() == orig_b.len(),
                            forall|m: int| 0 <= m < j ==> match (#[trigger] batch@[m]).1.copy_of {
                                Some(Location::Page(p)) => spec_page_key(p) != k,
                                _ => true,
                            },
                            forall|m: int| 0 <= m < batch@.len() ==> (
                                batch@[m] == orig_b[m] || (
                                    orig_b[m].1.copy_of == Some(Location::Page(page))
                                        && batch@[m].1.copy_of.is_none()
                                )
                            ),
                            forall|m: int| j <= m < batch@.len() ==> batch@[m] == orig_b[m],
                        decreases batch@.len() - j,
                    {
                        if let Some(Location::Page(src)) = batch[j].1.copy_of {
                            if page_eq(src, page) {
                                let (blk, d) = batch[j];
                                batch.set(j, (blk, Demand { copy_of: None, ..d }));
                            } else {
                                proof {
                                    if spec_page_key(src) == k {
                                        lemma_page_key_injective(src, page);
                                    }
                                }
                            }
                        }
                        j = j + 1;
                    }
                    rebuilt.push_back(batch);
                    proof {
                        lemma_demands_cleared_zero(batch@, k);
                        lemma_batches_page_count_push(prev_reb, batch, k);
                        assert(self.pending_publishes.view() =~= pre.pending_publishes.subrange(idx as int + 1, n as int));
                        assert forall|other: (u32, u64, u64)| other != k implies
                            spec_batches_page_count(rebuilt.view(), other)
                                + spec_batches_page_count(self.pending_publishes.view(), other)
                            == spec_batches_page_count(pre.pending_publishes, other) by {
                            assert(k == spec_page_key(page));
                            lemma_demands_cleared_other(orig_b, batch@, page, other);
                            lemma_batches_page_count_push(prev_reb, batch, other);
                            assert(prev_rem[0]@ == orig_b);
                            assert(prev_rem.subrange(1, prev_rem.len() as int) =~= self.pending_publishes.view());
                        };
                    }
                }
                idx = idx + 1;
            }
            self.pending_publishes = rebuilt;
        }
        let _ = self.publish_demand_counts.remove(&k);
        proof {
            let post = self.view();
            assert(post.arenas == pre.arenas);
            assert(post.retirements == pre.retirements);
            assert(post.flights == pre.flights);
            assert(post.next_id == pre.next_id);
            assert(is_idle(post.question) == is_idle(pre.question));
            assert(question_below(post.question, post.next_id));
            assert(post.pending_publishes.len() == pre.pending_publishes.len());
            reveal(spec_publish_index_wf);
            assert(spec_publish_index_wf(
                self.question,
                self.pending_publishes.view(),
                self.publish_demand_counts.map_view(),
            )) by {
                assert forall|other: (u32, u64, u64)| {
                    let c = spec_question_page_count(self.question, other)
                        + spec_batches_page_count(self.pending_publishes.view(), other);
                    &&& (c > 0 ==> #[trigger] self.publish_demand_counts.dom_spec().contains(other))
                    &&& (self.publish_demand_counts.dom_spec().contains(other) ==> self.publish_demand_counts.map_view()[other] > 0)
                    &&& (self.publish_demand_counts.dom_spec().contains(other) && self.publish_demand_counts.map_view()[other] < u64::MAX ==> self.publish_demand_counts.map_view()[other] as nat == c)
                    &&& (!self.publish_demand_counts.dom_spec().contains(other) ==> c == 0)
                } by {
                    if other == k {
                        assert(spec_question_page_count(self.question, k) == 0);
                        assert(spec_batches_page_count(self.pending_publishes.view(), k) == 0);
                    } else {
                        assert(self.publish_demand_counts.dom_spec().contains(other) == pre_counts.dom().contains(other));
                        if pre_counts.dom().contains(other) {
                            assert(self.publish_demand_counts.map_view()[other] == pre_counts[other]);
                        }
                        assert(spec_question_page_count(self.question, other) == spec_question_page_count(pre.question, other));
                        if n == 0 {
                            assert(self.pending_publishes.view() =~= pre.pending_publishes);
                        } else {
                            assert(pre.pending_publishes.subrange(n as int, n as int) =~= Seq::<Vec<(BlockId, Demand)>>::empty());
                        }
                    }
                };
            };
            lemma_inv_kept(pre, post);
        }
    }

    /// Whether every location in `pages` is a distinct live, unfixed, unpinned, non-moving page of
    /// `block` in this ledger and `next_id` has room for all of them to start zero-copy repoint
    /// flights (`Input::Repoint`).
    pub(crate) fn can_repoint(&self, block: BlockId, pages: &Vec<Location>) -> bool
        requires
            self.wf(),
    {
        if pages.len() == 0 {
            return false;
        }
        if (pages.len() as u64) > u64::MAX - self.next_id {
            return false;
        }
        if fixed_in(&self.names, self.lessee, block) {
            return false;
        }
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                self.wf(),
            decreases pages@.len() - i,
        {
            let p = match pages[i] {
                Location::Page(p) => p,
                Location::Tier(_) => return false,
            };
            let k = page_key(p);
            if self.page_pins.contains_key(&k) || self.all_flight_pages.contains_key(&k) {
                return false;
            }
            if !self.holds_at(p, Hold::Live(block)) {
                return false;
            }
            let mut j: usize = 0;
            while j < i
                invariant
                    0 <= j <= i < pages@.len(),
                decreases i - j,
            {
                if let Location::Page(prev) = pages[j] {
                    if page_eq(prev, p) {
                        return false;
                    }
                }
                j = j + 1;
            }
            i = i + 1;
        }
        true
    }

    /// Pure proof step for adding one zero-copy repoint flight `fl` and its `Output::Move(mv)`.
    #[verifier::spinoff_prover]
    proof fn lemma_repoint_step(
        pre: ArenasView,
        c0: ArenasView,
        c1: ArenasView,
        input: Input,
        fl: Flight,
        mv: Move,
        src: Page,
        dst: Page,
        block: BlockId,
        fid: u64,
    )
        requires
            spec_inv(c0),
            is_repoint(input),
            !fixed(pre, block),
            !page_pinned(pre, src),
            !moving_from(c0, src),
            holds(c0, src, Hold::Live(block)),
            fid == c0.next_id,
            fid < u64::MAX,
            pre.next_id <= c0.next_id,
            c0.owner == pre.owner,
            c0.tag == pre.tag,
            c0.lessee == pre.lessee,
            c0.lessee_open == pre.lessee_open,
            c0.names == pre.names,
            c0.page_pins == pre.page_pins,
            c0.completed == pre.completed,
            c0.writers == pre.writers,
            c0.retirements == pre.retirements,
            c0.question == pre.question,
            c0.pending == pre.pending,
            c0.pending_publishes == pre.pending_publishes,
            c0.fresh == pre.fresh,
            c0.refusals == pre.refusals,
            fl.id == fid,
            fl.block == block,
            fl.from == src,
            fl.to == Location::Page(dst),
            fl.released.is_none(),
            fl.owner == pre.lessee,
            !fl.external,
            fl.repoint,
            mv.spec_id() == fid,
            mv.spec_owner() == pre.lessee,
            mv.spec_ledger() == (pre.owner, pre.tag),
            mv.spec_block() == block,
            mv.spec_page() == src,
            mv.spec_to() == Location::Page(dst),
            mv.spec_after() == pre.writers,
            mv.spec_repoint(),
            c1 == (ArenasView {
                flights: c0.flights.push(fl),
                outputs: c0.outputs.push(Output::Move(mv)),
                next_id: (fid + 1) as u64,
                ..c0
            }),
            super::seq_extends(pre.outputs, c0.outputs),
            spec_flights(pre, c0, input),
            forall|k: int| pre.outputs.len() <= k < c0.outputs.len() ==> match #[trigger] c0.outputs[k] {
                Output::Move(m) => emitted_one(pre, c0, input, Output::Move(m)),
                _ => false,
            },
        ensures
            spec_inv(c1),
            super::seq_extends(pre.outputs, c1.outputs),
            spec_flights(pre, c1, input),
            forall|k: int| pre.outputs.len() <= k < c1.outputs.len() ==> match #[trigger] c1.outputs[k] {
                Output::Move(m) => emitted_one(pre, c1, input, Output::Move(m)),
                _ => false,
            },
            stated_fixity(c1, src, true),
    {
        assert(c1.arenas == c0.arenas);
        assert(spec_arenas_wf(c1));
        assert(spec_ids_wf(c1)) by {
            assert forall|j: int, k: int|
                #![trigger c1.flights[j], c1.flights[k]]
                0 <= j < c1.flights.len() && 0 <= k < c1.flights.len() && j != k
                implies c1.flights[j].id != c1.flights[k].id && c1.flights[j].from != c1.flights[k].from
            by {
                if j < c0.flights.len() && k < c0.flights.len() {
                    assert(c1.flights[j] == c0.flights[j]);
                    assert(c1.flights[k] == c0.flights[k]);
                } else if j < c0.flights.len() {
                    assert(c1.flights[j] == c0.flights[j]);
                    assert(c1.flights[k] == fl);
                    if c0.flights[j].from == src {
                        assert(moving_from(c0, src));
                    }
                } else {
                    assert(c1.flights[k] == c0.flights[k]);
                    assert(c1.flights[j] == fl);
                    if c0.flights[k].from == src {
                        assert(moving_from(c0, src));
                    }
                }
            };
        };
        assert(spec_flights_wf(c1)) by {
            assert forall|j: int| 0 <= j < c1.flights.len() implies {
                &&& (!c1.flights[j].external ==> holds(c1, (#[trigger] c1.flights[j]).from, Hold::Live(c1.flights[j].block)))
                &&& (c1.flights[j].external ==> external_arena(c1, c1.flights[j].from.arena) && !c1.flights[j].repoint)
                &&& match c1.flights[j].to {
                    Location::Page(q) => c1.flights[j].repoint || holds(c1, q, Hold::Moving { move_id: c1.flights[j].id }),
                    Location::Tier(_) => !c1.flights[j].external && !c1.flights[j].repoint,
                }
            } by {
                if j < c0.flights.len() {
                    assert(c1.flights[j] == c0.flights[j]);
                } else {
                    assert(c1.flights[j] == fl);
                    assert(holds(c1, src, Hold::Live(block)));
                }
            };
        };
        assert(spec_holds_wf(c1)) by {
            assert forall|a: int, k: int|
                #![trigger c1.arenas[a].held[k]]
                0 <= a < c1.arenas.len() && 0 <= k < c1.arenas[a].held.len()
                implies match c1.arenas[a].held[k].hold {
                    Hold::Retired { retirement } => exists|r: int|
                        0 <= r < c1.retirements.len() && (#[trigger] c1.retirements[r]).id == retirement,
                    Hold::Moving { move_id } => exists|j: int|
                        0 <= j < c1.flights.len() && (#[trigger] c1.flights[j]).id == move_id
                            && !c1.flights[j].repoint
                            && c1.flights[j].to == Location::Page(page_of(c1.arenas[a].index, c1.arenas[a].held[k])),
                    Hold::Live(_) => true,
                }
            by {
                assert(c1.arenas[a].held[k] == c0.arenas[a].held[k]);
                match c0.arenas[a].held[k].hold {
                    Hold::Moving { move_id } => {
                        let j = choose|j: int|
                            0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).id == move_id
                                && !c0.flights[j].repoint
                                && c0.flights[j].to == Location::Page(page_of(c0.arenas[a].index, c0.arenas[a].held[k]));
                        assert(c1.flights[j] == c0.flights[j]);
                    },
                    _ => {},
                }
            };
        };
        assert(spec_flights(pre, c1, input)) by {
            assert forall|j: int| 0 <= j < pre.flights.len() implies c1.flights.contains(#[trigger] pre.flights[j]) by {
                assert(c0.flights.contains(pre.flights[j]));
                let idx = choose|idx: int| 0 <= idx < c0.flights.len() && c0.flights[idx] == pre.flights[j];
                assert(c1.flights[idx] == pre.flights[j]);
            };
            assert forall|k: int| 0 <= k < c1.flights.len() implies pre.flights.contains(#[trigger] c1.flights[k]) || (
                c1.flights[k].id >= pre.next_id && c1.flights[k].released.is_none()
                    && c1.flights[k].repoint && !c1.flights[k].external
                    && !fixed(pre, c1.flights[k].block)
                    && !page_pinned(pre, c1.flights[k].from)
                    && c1.flights[k].owner == pre.lessee)
            by {
                if k < c0.flights.len() {
                    assert(c1.flights[k] == c0.flights[k]);
                } else {
                    assert(c1.flights[k] == fl);
                }
            };
        };
        assert forall|k: int| pre.outputs.len() <= k < c1.outputs.len()
            implies match #[trigger] c1.outputs[k] {
                Output::Move(m) => emitted_one(pre, c1, input, Output::Move(m)),
                _ => false,
            }
        by {
            if k < c0.outputs.len() {
                assert(c1.outputs[k] == c0.outputs[k]);
                match c0.outputs[k] {
                    Output::Move(m) => {
                        assert(emitted_one(pre, c0, input, Output::Move(m)));
                        let j = choose|j: int|
                            0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).id == m.spec_id()
                                && c0.flights[j].block == m.spec_block()
                                && c0.flights[j].from == m.spec_page()
                                && c0.flights[j].to == m.spec_to()
                                && c0.flights[j].released.is_none()
                                && c0.flights[j].repoint == m.spec_repoint()
                                && (!c0.flights[j].external ==> holds(c0, m.spec_page(), Hold::Live(m.spec_block())));
                        assert(c1.flights[j] == c0.flights[j]);
                        assert(emitted_one(pre, c1, input, Output::Move(m)));
                    },
                    _ => {},
                }
            } else {
                assert(c1.outputs[k] == Output::Move(mv));
                let last = c1.flights.len() - 1;
                assert(c1.flights[last] == fl);
                assert(emitted_one(pre, c1, input, Output::Move(mv)));
            }
        };
        assert(c1.flights[c1.flights.len() - 1] == fl);
        assert(moving_from(c1, src));
    }

    /// Adds one zero-copy repoint flight `(src -> dst)` for `block` when `src` is an unpinned,
    /// non-moving live page of `block` and `next_id < u64::MAX`.
    #[verifier::spinoff_prover]
    fn start_repoint_page(
        &mut self,
        block: BlockId,
        src: Page,
        dst: Page,
        fixed_pages: &mut Vec<Page>,
        Ghost(pre): Ghost<ArenasView>,
        Ghost(input): Ghost<Input>,
    )
        requires
            old(self).wf(),
            is_repoint(input),
            !fixed(pre, block),
            old(self).owner == pre.owner,
            old(self).tag == pre.tag,
            old(self).lessee == pre.lessee,
            old(self).lessee_open == pre.lessee_open,
            old(self).names.map_view() == pre.names,
            old(self).page_pins.map_view() == pre.page_pins,
            old(self).completed@ == pre.completed,
            old(self).writers@ == pre.writers,
            old(self).retirements@ == pre.retirements,
            old(self).question == pre.question,
            old(self).pending.view() == pre.pending,
            old(self).pending_publishes.view() == pre.pending_publishes,
            old(self).fresh == pre.fresh,
            old(self).refusals == pre.refusals,
            pre.next_id <= old(self).next_id,
            super::seq_extends(pre.outputs, old(self).view().outputs),
            spec_flights(pre, old(self).view(), input),
            forall|k: int| pre.outputs.len() <= k < old(self).view().outputs.len() ==> match #[trigger] old(self).view().outputs[k] {
                Output::Move(m) => emitted_one(pre, old(self).view(), input, Output::Move(m)),
                _ => false,
            },
            forall|j: int| 0 <= j < old(fixed_pages)@.len() ==>
                stated_fixity(old(self).view(), #[trigger] old(fixed_pages)@[j], true),
        ensures
            final(self).wf(),
            final(self).arenas@ == old(self).arenas@,
            final(self).owner == pre.owner,
            final(self).tag == pre.tag,
            final(self).lessee == pre.lessee,
            final(self).lessee_open == pre.lessee_open,
            final(self).names.map_view() == pre.names,
            final(self).page_pins.map_view() == pre.page_pins,
            final(self).completed@ == pre.completed,
            final(self).writers@ == pre.writers,
            final(self).retirements@ == pre.retirements,
            final(self).question == pre.question,
            final(self).pending.view() == pre.pending,
            final(self).pending_publishes.view() == pre.pending_publishes,
            final(self).fresh == pre.fresh,
            final(self).refusals == pre.refusals,
            pre.next_id <= final(self).next_id,
            super::seq_extends(pre.outputs, final(self).view().outputs),
            spec_flights(pre, final(self).view(), input),
            forall|k: int| pre.outputs.len() <= k < final(self).view().outputs.len() ==> match #[trigger] final(self).view().outputs[k] {
                Output::Move(m) => emitted_one(pre, final(self).view(), input, Output::Move(m)),
                _ => false,
            },
            forall|j: int| 0 <= j < final(fixed_pages)@.len() ==>
                stated_fixity(final(self).view(), #[trigger] final(fixed_pages)@[j], true),
    {
        hide(spec_ids_wf);
        hide(spec_flights_wf);
        hide(spec_holds_wf);
        if self.next_id == u64::MAX {
            return;
        }
        let src_key = page_key(src);
        if self.page_pins.contains_key(&src_key) || self.all_flight_pages.contains_key(&src_key) {
            return;
        }
        let Some(sa) = position(&self.arenas, src.arena) else {
            return;
        };
        proof {
            assert(self.view().arenas[sa as int] == self.arenas@[sa as int].view());
            assert(arena_wf(self.view().arenas[sa as int].held, self.view().arenas[sa as int].bytes));
        }
        let Some(h) = self.arenas[sa].held.find(src.offset) else {
            return;
        };
        let live_block = match h.hold {
            Hold::Live(b) => b == block,
            _ => false,
        };
        if h.bytes != src.bytes || !live_block {
            return;
        }
        let ghost c0 = self.view();
        proof {
            assert(c0.arenas[sa as int].held[super::extents::place(c0.arenas[sa as int].held, src.offset)] == h);
            assert(at_arena(c0, sa as int, src.arena));
            assert(holds(c0, src, Hold::Live(block)));
        }
        let fid = self.next_id;
        self.next_id = fid + 1;
        let owner = self.lessee;
        let to = Location::Page(dst);
        let fl = Flight {
            id: fid,
            block,
            from: src,
            to,
            align: h.align,
            released: None,
            owner,
            external: false,
            repoint: true,
        };
        let ghost pre_all = self.all_flight_pages.map_view();
        let ghost pre_ext = self.external_flight_pages.map_view();
        let ghost pre_keys = self.flights.keys_spec();
        let ghost pre_vals = self.flights.vals_spec();
        proof {
            reveal(spec_flights_map_wf);
            reveal(spec_flight_index_wf);
            reveal(spec_ids_wf);
            if self.flights.dom_spec().contains(fid) {
                let idx = choose|idx: int| 0 <= idx < pre_keys.len() && pre_keys[idx] == fid;
                assert(pre_vals[idx].id == fid);
                assert(c0.flights[idx].id < c0.next_id);
            }
            assert(!self.flights.dom_spec().contains(fid));
            assert(!moving_from(c0, src)) by {
                if moving_from(c0, src) {
                    let j = choose|j: int| 0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).from == src;
                    assert(spec_page_key(c0.flights[j].from) == src_key);
                    assert(pre_all.dom().contains(src_key));
                }
            };
        }
        let _prev = self.flights.insert(fid, fl);
        let _ = self.all_flight_pages.insert(src_key, fid);
        let after = copy_stamps(&self.writers);
        let mv = Move {
            id: fid,
            owner,
            ledger: (self.owner, self.tag),
            block,
            page: src,
            to,
            after,
            repoint: true,
        };
        self.outputs.push_back(Output::Move(mv));
        let ghost c1 = self.view();
        let ghost fp0 = fixed_pages@;
        fixed_pages.push(src);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            reveal(spec_flights_map_wf);
            assert(_prev.is_none());
            assert(self.flights.keys_spec() =~= pre_keys.push(fid));
            assert(self.flights.vals_spec() =~= pre_vals.push(fl));
            assert forall|j: int| 0 <= j < self.flights.keys_spec().len() implies
                #[trigger] self.flights.keys_spec()[j] == self.flights.vals_spec()[j].id
            by {
                if j < pre_keys.len() {
                    assert(self.flights.keys_spec()[j] == pre_keys[j]);
                    assert(self.flights.vals_spec()[j] == pre_vals[j]);
                }
            };
            lemma_flight_index_push(
                c0.flights,
                self.flights.vals_spec(),
                pre_all,
                self.all_flight_pages.map_view(),
                pre_ext,
                self.external_flight_pages.map_view(),
                fl,
            );
            assert(c1 == (ArenasView {
                flights: c0.flights.push(fl),
                outputs: c0.outputs.push(Output::Move(mv)),
                next_id: (fid + 1) as u64,
                ..c0
            }));
            Self::lemma_repoint_step(pre, c0, c1, input, fl, mv, src, dst, block, fid);
            assert forall|k: int| 0 <= k < fixed_pages@.len()
                implies stated_fixity(c1, #[trigger] fixed_pages@[k], true)
            by {
                if k < fp0.len() {
                    let p = fp0[k];
                    assert(fixed_pages@[k] == p);
                    assert(page_fixed(c0, p));
                    assert(c1.arenas == c0.arenas && c1.names == c0.names && c1.lessee == c0.lessee && c1.page_pins == c0.page_pins);
                    if moving_from(c0, p) {
                        let j = choose|j: int| 0 <= j < c0.flights.len() && (#[trigger] c0.flights[j]).from == p;
                        assert(c1.flights[j] == c0.flights[j]);
                        assert(moving_from(c1, p));
                    }
                    if exists|b: BlockId| #[trigger] holds(c0, p, Hold::Live(b))
                        && (fixed_by(c0.names, c0.lessee, b) || moving_from(c0, p) || page_pinned(c0, p))
                    {
                        let b = choose|b: BlockId| #[trigger] holds(c0, p, Hold::Live(b))
                            && (fixed_by(c0.names, c0.lessee, b) || moving_from(c0, p) || page_pinned(c0, p));
                        assert(holds(c1, p, Hold::Live(b)));
                    } else if exists|r: u64| #[trigger] holds(c0, p, Hold::Retired { retirement: r }) {
                        let r = choose|r: u64| #[trigger] holds(c0, p, Hold::Retired { retirement: r });
                        assert(holds(c1, p, Hold::Retired { retirement: r }));
                    } else {
                        let m = choose|m: u64| #[trigger] holds(c0, p, Hold::Moving { move_id: m });
                        assert(holds(c1, p, Hold::Moving { move_id: m }));
                    }
                } else {
                    assert(fixed_pages@[k] == src);
                    assert(holds(c1, src, Hold::Live(block)));
                    assert(moving_from(c1, src));
                }
            };
        }
    }

    /// Starts zero-copy page-table repoint flights (`Input::Repoint`) from each live page `src` of
    /// `block` in this ledger to its already-resident destination page `dst` without allocating a
    /// `Hold::Moving` destination range. Each flight retires `src` when `Input::Finished` lands.
    pub(super) fn repoint(&mut self, block: BlockId, pages: Vec<(Page, Page)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Repoint { block, pages }),
            unheld_monotone(*old(self), *final(self)),
    {
        let ghost pre_self = *self;
        let ghost pre = self.view();
        let ghost input = Input::Repoint { block, pages };
        if fixed_in(&self.names, self.lessee, block) {
            proof {
                lemma_held_unchanged(pre, self.view(), input);
                lemma_records_same(pre, self.view(), input);
                super::lemma_unheld_monotone_same_arenas(pre_self, *self);
            }
            return;
        }
        let mut fixed_pages: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
                is_repoint(input),
                self.wf(),
                self.arenas@ == pre_self.arenas@,
                self.owner == pre.owner,
                self.tag == pre.tag,
                self.lessee == pre.lessee,
                self.lessee_open == pre.lessee_open,
                self.names.map_view() == pre.names,
                self.page_pins.map_view() == pre.page_pins,
                self.completed@ == pre.completed,
                self.writers@ == pre.writers,
                self.retirements@ == pre.retirements,
                self.question == pre.question,
                self.pending.view() == pre.pending,
                self.pending_publishes.view() == pre.pending_publishes,
                self.fresh == pre.fresh,
                self.refusals == pre.refusals,
                pre.next_id <= self.next_id,
                !fixed(pre, block),
                super::seq_extends(pre.outputs, self.view().outputs),
                spec_flights(pre, self.view(), input),
                forall|k: int| pre.outputs.len() <= k < self.view().outputs.len() ==> match #[trigger] self.view().outputs[k] {
                    Output::Move(m) => emitted_one(pre, self.view(), input, Output::Move(m)),
                    _ => false,
                },
                forall|j: int| 0 <= j < fixed_pages@.len() ==>
                    stated_fixity(self.view(), #[trigger] fixed_pages@[j], true),
            decreases pages@.len() - i,
        {
            let (src, dst) = pages[i];
            self.start_repoint_page(block, src, dst, &mut fixed_pages, Ghost(pre), Ghost(input));
            i = i + 1;
        }
        let ghost before_fix = self.view();
        if fixed_pages.len() > 0 {
            self.outputs.push_back(Output::Fixed(Fixed { owner: self.lessee, pages: fixed_pages, fixed: true }));
        }
        proof {
            let post = self.view();
            lemma_same_held(pre, post, input);
            lemma_records_same(pre, post, input);
            super::lemma_unheld_monotone_same_arenas(pre_self, *self);
            assert(post.flights == before_fix.flights);
            assert(post.arenas == before_fix.arenas);
            assert(spec_emitted(pre, post, input)) by {
                assert forall|k: int| pre.outputs.len() <= k < post.outputs.len()
                    implies emitted_one(pre, post, input, #[trigger] post.outputs[k])
                by {
                    if k < before_fix.outputs.len() {
                        assert(post.outputs[k] == before_fix.outputs[k]);
                        match before_fix.outputs[k] {
                            Output::Move(m) => {
                                assert(emitted_one(pre, before_fix, input, Output::Move(m)));
                                let j = choose|j: int|
                                    0 <= j < before_fix.flights.len() && (#[trigger] before_fix.flights[j]).id == m.spec_id()
                                        && before_fix.flights[j].block == m.spec_block()
                                        && before_fix.flights[j].from == m.spec_page()
                                        && before_fix.flights[j].to == m.spec_to()
                                        && before_fix.flights[j].released.is_none()
                                        && before_fix.flights[j].repoint == m.spec_repoint()
                                        && (!before_fix.flights[j].external ==> holds(before_fix, m.spec_page(), Hold::Live(m.spec_block())));
                                assert(post.flights[j] == before_fix.flights[j]);
                            },
                            _ => {},
                        }
                    } else {
                        assert(fixed_pages@.len() > 0);
                        assert forall|j: int| 0 <= j < fixed_pages@.len()
                            implies stated_fixity(post, #[trigger] fixed_pages@[j], true)
                        by {
                            lemma_stated_same(before_fix, post, fixed_pages@[j], true);
                        };
                    }
                };
            };
        }
    }
}

/// If no element of `ds` references page key `k`, then `spec_demands_page_count(ds, k) == 0`.
proof fn lemma_demands_cleared_zero(ds: Seq<(BlockId, Demand)>, k: (u32, u64, u64))
    requires
        forall|m: int| 0 <= m < ds.len() ==> match (#[trigger] ds[m]).1.copy_of {
            Some(Location::Page(p)) => spec_page_key(p) != k,
            _ => true,
        },
    ensures
        spec_demands_page_count(ds, k) == 0,
    decreases ds.len(),
{
    if ds.len() > 0 {
        let last = ds.len() - 1;
        assert(ds[last] == ds.last());
        assert forall|m: int| 0 <= m < ds.drop_last().len() implies match (#[trigger] ds.drop_last()[m]).1.copy_of {
            Some(Location::Page(p)) => spec_page_key(p) != k,
            _ => true,
        } by {
            assert(ds.drop_last()[m] == ds[m]);
        };
        lemma_demands_cleared_zero(ds.drop_last(), k);
    }
}

/// Clearing `copy_of` only on demands targeting `page` preserves counts for every other key `other`.
proof fn lemma_demands_cleared_other(orig: Seq<(BlockId, Demand)>, cleared: Seq<(BlockId, Demand)>, page: Page, other: (u32, u64, u64))
    requires
        orig.len() == cleared.len(),
        other != spec_page_key(page),
        forall|m: int| 0 <= m < orig.len() ==> (
            cleared[m] == orig[m] || (
                orig[m].1.copy_of == Some(Location::Page(page)) && cleared[m].1.copy_of.is_none()
            )
        ),
    ensures
        spec_demands_page_count(cleared, other) == spec_demands_page_count(orig, other),
    decreases orig.len(),
{
    if orig.len() > 0 {
        let last = orig.len() - 1;
        assert(orig[last] == orig.last());
        assert(cleared[last] == cleared.last());
        assert forall|m: int| 0 <= m < orig.drop_last().len() implies (
            cleared.drop_last()[m] == orig.drop_last()[m] || (
                orig.drop_last()[m].1.copy_of == Some(Location::Page(page))
                    && cleared.drop_last()[m].1.copy_of.is_none()
            )
        ) by {
            assert(orig.drop_last()[m] == orig[m]);
            assert(cleared.drop_last()[m] == cleared[m]);
        };
        lemma_demands_cleared_other(orig.drop_last(), cleared.drop_last(), page, other);
    }
}

/// Shared backpressure proof: once `drain_refused_pending_publishes` has stripped every batch in
/// `mid.pending_publishes` whose demands all target `refused_arenas` (a superset of all arenas
/// refused by `(pre, Input::Answered(ans))`), any `finish_question*` transition into `post`
/// preserves [`spec_publish_backpressure`].
#[verifier::spinoff_prover]
pub(super) proof fn lemma_backpressure_after_drain(
    pre: ArenasView,
    mid: ArenasView,
    post: ArenasView,
    ans: Answered,
    demands: Seq<(BlockId, Demand)>,
    refused_arenas: Seq<u32>,
)
    requires
        match pre.question {
            Question::Publish { id, demands: ds } | Question::Allocate { id, demands: ds, .. } => {
                id == ans.spec_id() && ds@ == demands
            },
            _ => false,
        },
        forall|k: int|
            0 <= k < demands.len() && (k >= ans.spec_offsets().len() || ans.spec_offsets()[k] is None)
                ==> refused_arenas.contains((#[trigger] demands[k]).1.arena),
        forall|p: int|
            0 <= p < mid.pending_publishes.len()
                ==> !spec_batch_all_in_arenas((#[trigger] mid.pending_publishes[p])@, refused_arenas),
        match post.question {
            Question::Publish { demands: qd, .. } => {
                mid.pending_publishes.len() > 0 && qd@ == mid.pending_publishes[0]@
            },
            _ => true,
        },
        post.pending_publishes == mid.pending_publishes
            || (mid.pending_publishes.len() > 0
                && post.pending_publishes == mid.pending_publishes.subrange(1, mid.pending_publishes.len() as int))
            || post.pending_publishes.len() == 0,
    ensures
        spec_publish_backpressure(pre, post, Input::Answered(ans)),
{
    let input = Input::Answered(ans);
    assert forall|batch: Seq<(BlockId, Demand)>|
        !spec_batch_all_in_arenas(batch, refused_arenas)
            implies !spec_batch_all_refused(pre, input, batch) by {
        if spec_batch_all_refused(pre, input, batch) {
            assert forall|j: int| 0 <= j < batch.len()
                implies refused_arenas.contains((#[trigger] batch[j]).1.arena) by {
                assert(spec_arena_refused(pre, input, batch[j].1.arena));
                let idx = choose|idx: int|
                    0 <= idx < demands.len()
                        && (#[trigger] demands[idx]).1.arena == batch[j].1.arena
                        && (idx >= ans.spec_offsets().len() || ans.spec_offsets()[idx] is None);
                assert(refused_arenas.contains(demands[idx].1.arena));
            };
            assert(spec_batch_all_in_arenas(batch, refused_arenas));
        }
    };
    match post.question {
        Question::Publish { demands: qd, .. } => {
            assert(!spec_batch_all_in_arenas(mid.pending_publishes[0]@, refused_arenas));
            assert(!spec_batch_all_refused(pre, input, qd@));
        },
        _ => {},
    }
    assert forall|p: int| 0 <= p < post.pending_publishes.len()
        implies !spec_batch_all_refused(pre, input, (#[trigger] post.pending_publishes[p])@) by {
        if post.pending_publishes == mid.pending_publishes {
            assert(!spec_batch_all_in_arenas(mid.pending_publishes[p]@, refused_arenas));
        } else if mid.pending_publishes.len() > 0
            && post.pending_publishes == mid.pending_publishes.subrange(1, mid.pending_publishes.len() as int)
        {
            assert(post.pending_publishes[p] == mid.pending_publishes[p + 1]);
            assert(!spec_batch_all_in_arenas(mid.pending_publishes[p + 1]@, refused_arenas));
        }
    };
}

/// Whether every demand in `batch` targets an arena listed in `arenas`.
pub open spec fn spec_batch_all_in_arenas(
    batch: Seq<(BlockId, Demand)>,
    arenas: Seq<u32>,
) -> bool {
    batch.len() > 0
        && forall|j: int| 0 <= j < batch.len() ==> arenas.contains((#[trigger] batch[j]).1.arena)
}

/// Returns whether `arena` appears in `list`.
fn arena_in_list(arena: u32, list: &Vec<u32>) -> (yes: bool)
    ensures
        yes <==> list@.contains(arena),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
            forall|k: int| 0 <= k < i ==> list@[k] != arena,
        decreases list@.len() - i,
    {
        if list[i] == arena {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Inserts `arena` into `list` if not already present, preserving all existing elements.
pub(super) fn push_unique_arena(list: &mut Vec<u32>, arena: u32)
    ensures
        forall|a: u32| old(list)@.contains(a) ==> final(list)@.contains(a),
        final(list)@.contains(arena),
{
    if !arena_in_list(arena, list) {
        let ghost pre = list@;
        list.push(arena);
        proof {
            assert(list@[pre.len() as int] == arena);
            assert forall|a: u32| pre.contains(a) implies list@.contains(a) by {
                let idx = choose|idx: int| 0 <= idx < pre.len() && pre[idx] == a;
                assert(list@[idx] == a);
            };
        }
    }
}

/// Returns whether `batch` is non-empty and every demand in `batch` targets an arena in `arenas`.
fn batch_all_in_arenas(batch: &Vec<(BlockId, Demand)>, arenas: &Vec<u32>) -> (yes: bool)
    ensures
        yes <==> spec_batch_all_in_arenas(batch@, arenas@),
{
    if batch.len() == 0 {
        return false;
    }
    let mut i: usize = 0;
    while i < batch.len()
        invariant
            0 <= i <= batch@.len(),
            forall|j: int| 0 <= j < i ==> arenas@.contains((#[trigger] batch@[j]).1.arena),
        decreases batch@.len() - i,
    {
        if !arena_in_list(batch[i].1.arena, arenas) {
            return false;
        }
        i = i + 1;
    }
    true
}

/// Collects every arena for which `offsets` returned `None` (or omitted the entry) for a demand
/// in `demands`.
pub(super) fn collect_refused_arenas(
    demands: &Vec<(BlockId, Demand)>,
    offsets: &Vec<Option<u64>>,
) -> (arenas: Vec<u32>)
    ensures
        forall|k: int|
            0 <= k < demands@.len() && (k >= offsets@.len() || offsets@[k] is None)
                ==> arenas@.contains((#[trigger] demands@[k]).1.arena),
{
    let mut arenas: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < demands.len()
        invariant
            0 <= i <= demands@.len(),
            forall|k: int|
                0 <= k < i && (k >= offsets@.len() || offsets@[k] is None)
                    ==> arenas@.contains((#[trigger] demands@[k]).1.arena),
        decreases demands@.len() - i,
    {
        if i >= offsets.len() || offsets[i].is_none() {
            push_unique_arena(&mut arenas, demands[i].1.arena);
        }
        i = i + 1;
    }
    arenas
}

/// Appends every demand arena in `demands` to `arenas` (deduped), preserving all existing entries.
pub(super) fn append_demand_arenas(arenas: &mut Vec<u32>, demands: &Vec<(BlockId, Demand)>)
    ensures
        forall|a: u32| old(arenas)@.contains(a) ==> final(arenas)@.contains(a),
        forall|k: int| 0 <= k < demands@.len() ==> final(arenas)@.contains((#[trigger] demands@[k]).1.arena),
{
    let mut i: usize = 0;
    while i < demands.len()
        invariant
            0 <= i <= demands@.len(),
            forall|a: u32| old(arenas)@.contains(a) ==> arenas@.contains(a),
            forall|k: int| 0 <= k < i ==> arenas@.contains((#[trigger] demands@[k]).1.arena),
        decreases demands@.len() - i,
    {
        push_unique_arena(arenas, demands[i].1.arena);
        i = i + 1;
    }
}

/// Helper used by [`Arenas::restore`] to accumulate a demand slice into a fresh count map.
pub(super) fn index_demands_into(
    counts: &mut DenseMap<(u32, u64, u64), u64>,
    demands: &Vec<(BlockId, Demand)>,
    Ghost(base_q): Ghost<Question>,
    Ghost(base_pp): Ghost<Seq<Vec<(BlockId, Demand)>>>,
)
    requires
        old(counts).wf(),
        spec_publish_index_wf(base_q, base_pp, old(counts).map_view()),
    ensures
        final(counts).wf(),
        forall|k: (u32, u64, u64)| {
            let c = spec_question_page_count(base_q, k) + spec_batches_page_count(base_pp, k)
                + spec_demands_page_count(demands@, k);
            &&& (c > 0 ==> #[trigger] final(counts).map_view().dom().contains(k))
            &&& (final(counts).map_view().dom().contains(k) ==> final(counts).map_view()[k] > 0)
            &&& (final(counts).map_view().dom().contains(k) && final(counts).map_view()[k] < u64::MAX ==> final(counts).map_view()[k] as nat == c)
            &&& (!final(counts).map_view().dom().contains(k) ==> c == 0)
        },
{
    proof {
        reveal(spec_publish_index_wf);
        assert(demands@.subrange(0, 0) =~= Seq::<(BlockId, Demand)>::empty());
    }
    let mut i: usize = 0;
    while i < demands.len()
        invariant
            0 <= i <= demands@.len(),
            counts.wf(),
            forall|k: (u32, u64, u64)| {
                let c = spec_question_page_count(base_q, k) + spec_batches_page_count(base_pp, k)
                    + spec_demands_page_count(demands@.subrange(0, i as int), k);
                &&& (c > 0 ==> #[trigger] counts.map_view().dom().contains(k))
                &&& (counts.map_view().dom().contains(k) ==> counts.map_view()[k] > 0)
                &&& (counts.map_view().dom().contains(k) && counts.map_view()[k] < u64::MAX ==> counts.map_view()[k] as nat == c)
                &&& (!counts.map_view().dom().contains(k) ==> c == 0)
            },
        decreases demands@.len() - i,
    {
        let ghost prev_map = counts.map_view();
        let ghost prefix = demands@.subrange(0, i as int);
        let ghost next_prefix = demands@.subrange(0, i as int + 1);
        if let Some(Location::Page(src)) = demands[i].1.copy_of {
            let k = page_key(src);
            match counts.find(&k) {
                Some(idx) => {
                    let cur = *counts.val_at(idx);
                    proof {
                        counts.lemma_map_view_at(idx as int);
                    }
                    if cur < u64::MAX {
                        counts.set_val(idx, cur + 1);
                    }
                }
                None => {
                    let _ = counts.insert(k, 1u64);
                }
            }
        }
        proof {
            assert(next_prefix.drop_last() =~= prefix);
            assert(next_prefix.last() == demands@[i as int]);
            assert forall|k: (u32, u64, u64)| {
                let c = spec_question_page_count(base_q, k) + spec_batches_page_count(base_pp, k)
                    + spec_demands_page_count(next_prefix, k);
                &&& (c > 0 ==> #[trigger] counts.map_view().dom().contains(k))
                &&& (counts.map_view().dom().contains(k) ==> counts.map_view()[k] > 0)
                &&& (counts.map_view().dom().contains(k) && counts.map_view()[k] < u64::MAX ==> counts.map_view()[k] as nat == c)
                &&& (!counts.map_view().dom().contains(k) ==> c == 0)
            } by {
                let hit: nat = match demands@[i as int].1.copy_of {
                    Some(Location::Page(p)) if spec_page_key(p) == k => 1,
                    _ => 0,
                };
                assert(spec_demands_page_count(next_prefix, k) == spec_demands_page_count(prefix, k) + hit);
                if hit == 0 {
                    assert(counts.map_view().dom().contains(k) == prev_map.dom().contains(k));
                    if prev_map.dom().contains(k) {
                        assert(counts.map_view()[k] == prev_map[k]);
                    }
                }
            };
        }
        i = i + 1;
    }
    proof {
        assert(demands@.subrange(0, demands@.len() as int) =~= demands@);
    }
}

} // verus!
