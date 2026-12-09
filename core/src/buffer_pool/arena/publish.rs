//! Cross-arena publish relocation and external-source move management for [`Arenas`].

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::storage::{Location, Page};

#[cfg(verus_keep_ghost)]
use super::extents;
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::migrate::*;
use super::types::*;
use super::{Arenas, BlockId};

verus! {

/// The moves of an answered `publish` question are a step of the ledger, and keep its invariant.
#[verifier::spinoff_prover]
pub(super) proof fn lemma_answered_publish_done(
    pre: ArenasView,
    c: ArenasView,
    s1: ArenasView,
    post: ArenasView,
    ans: Answered,
    demands: Seq<Demand>,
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
        post.lessee == s1.lessee,
        post.names == s1.names,
        post.lessee_open == s1.lessee_open,
        s1.refusals <= post.refusals,
        s1.next_id <= post.next_id,
        super::seq_extends(s1.outputs, post.outputs),
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
        forall|k: int| s1.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, Input::Answered(ans), #[trigger] post.outputs[k]),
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
    pub(super) fn check_demand_offset(&self, d: Demand, o: u64) -> (ok: bool)
        requires
            spec_arenas_wf(self.view()),
        ensures
            ok ==> !breaks(self.view(), d, Some(o)),
    {
        let ghost v = self.view();
        let p = match position(&self.arenas, d.arena) {
            Some(p) => p,
            None => return false,
        };
        proof {
            assert(self.arenas@[p as int].view() == v.arenas[p as int]);
            assert(arena_wf(v.arenas[p as int].held, v.arenas[p as int].bytes));
        }
        let bytes = self.arenas[p].bytes;
        if d.bytes == 0 || d.align == 0 || d.bytes > bytes || o > bytes - d.bytes || o % d.align != 0 {
            return false;
        }
        if !self.arenas[p].held.fits(o, d.bytes) {
            return false;
        }
        proof {
            let e = Held { offset: o, bytes: d.bytes, align: d.align, hold: Hold::Live(d.block) };
            assert(at_arena(v, p as int, d.arena));
            assert(within(e, v.arenas[p as int].bytes));
            assert(free_in(v.arenas[p as int].held, o as int, d.bytes as int));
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

    /// Queues publish relocation demands: asked immediately if idle, otherwise behind active step
    /// demands.
    #[verifier::spinoff_prover]
    pub(super) fn publish(&mut self, demands: Vec<Demand>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_take(old(self).view(), final(self).view(), Input::Publish { demands }),
    {
        let ghost pre = self.view();
        let ghost input = Input::Publish { demands };
        if demands.len() > 0 {
            let idle = match self.question {
                Question::Idle => true,
                _ => false,
            };
            if idle {
                self.ask_publish(demands);
            } else {
                self.pending_publishes.push_back(demands);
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
            migrating(pre, old(self).view()),
            old(self).next_id < u64::MAX,
            !fixed(old(self).view(), block),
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
            migrating(pre, final(self).view()),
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
        self.flights.push(Flight { id: fid, block, from: src, to, align, released: None, owner, external });
        let after = copy_stamps(&self.writers);
        self.outputs.push_back(Output::Move(Move { id: fid, owner, block, page: src, to, after }));
        let ghost c1 = self.view();
        let ghost mf0 = move_fixed@;
        if !external {
            move_fixed.push(src);
        }
        move_fixed.push(dst);
        proof {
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
    pub(super) proof fn lemma_demand_offset_no_break(pre: ArenasView, c0: ArenasView, d: Demand, o: u64)
        requires
            migrating(pre, c0),
            !breaks(c0, d, Some(o)),
        ensures
            !breaks(pre, d, Some(o)),
    {
        let a = choose|a: int| {
            &&& #[trigger] at_arena(c0, a, d.arena)
            &&& d.bytes > 0
            &&& within(
                Held { offset: o, bytes: d.bytes, align: d.align, hold: Hold::Live(d.block) },
                c0.arenas[a].bytes,
            )
            &&& free_in(c0.arenas[a].held, o as int, d.bytes as int)
        };
        assert(at_arena(pre, a, d.arena));
        assert(pre.arenas[a].bytes == c0.arenas[a].bytes);
        assert forall|m: int| 0 <= m < pre.arenas[a].held.len() implies apart(
            #[trigger] pre.arenas[a].held[m],
            o as int,
            d.bytes as int,
        ) by {
            assert(pre.arenas[a].held.contains(pre.arenas[a].held[m]));
            assert(c0.arenas[a].held.contains(pre.arenas[a].held[m]));
            let r = choose|r: int|
                0 <= r < c0.arenas[a].held.len() && c0.arenas[a].held[r] == pre.arenas[a].held[m];
            assert(apart(c0.arenas[a].held[r], o as int, d.bytes as int));
        };
    }

    /// Appends the post-migration fixity, unstarted deallocation, unpublished, and refusal outputs
    /// for `finish_answered_publish` without mutating any arena or flight state.
    pub(super) fn emit_publish_outputs(
        &mut self,
        move_fixed: Vec<Page>,
        dealloc_pages: Vec<Page>,
        unplaced: Vec<Demand>,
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
            final(self).outputs.wf(),
            final(self).pending.wf(),
            final(self).pending_publishes.wf(),
            final(self).names.wf(),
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

    /// Emits fixity, unstarted deallocations, unpublished demands, refusals, and the next queued
    /// question after `answered_publish` has started every eligible move flight.
    #[verifier::spinoff_prover]
    pub(super) fn finish_answered_publish(
        &mut self,
        Ghost(ctx): Ghost<(Answered, Seq<Demand>, ArenasView)>,
        move_fixed: Vec<Page>,
        candidates_dealloc: Vec<Page>,
        unplaced: Vec<Demand>,
        refused: u64,
    )
        requires
            spec_inv(ctx.2),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            match ctx.2.question {
                Question::Publish { id, demands: ds } => id == ctx.0.spec_id() && ds@ == ctx.1,
                _ => false,
            },
            migrating(ctx.2, old(self).view()),
            forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(old(self).view(), #[trigger] move_fixed@[j], true),
            forall|k: int|
                0 <= k < ctx.1.len() && k < ctx.0.offsets@.len()
                    && breaks(ctx.2, #[trigger] ctx.1[k], ctx.0.offsets@[k]) ==> refused > 0,
        ensures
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
        if had_unstarted {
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
                if post.next_id != u64::MAX {
                    assert(k == s1.outputs.len());
                    assert(post.outputs[k] == post.outputs.last());
                }
            };
            lemma_answered_publish_done(pre, c, s1, post, ans, demands, refused);
        }
    }

    /// Processes the allocator's offsets for an open `Question::Publish`: each valid offset whose
    /// source page is still live (or external to this ledger for cross-ledger publish), movable,
    /// and belongs to the demand's block starts a `Move` flight; offsets whose source was released
    /// or fixed are returned via `Deallocate`; `None` demands leave their sources live and emit
    /// `Unpublished`.
    #[verifier::spinoff_prover]
    pub(super) fn answered_publish(&mut self, ans: Answered, demands: Vec<Demand>, Ghost(pre): Ghost<ArenasView>)
        requires
            spec_inv(pre),
            old(self).outputs.wf(),
            old(self).pending.wf(),
            old(self).pending_publishes.wf(),
            old(self).names.wf(),
            match pre.question {
                Question::Publish { id, demands: ds } => id == ans.spec_id() && ds@ == demands@,
                _ => false,
            },
            old(self).view() == (ArenasView { question: Question::Idle, ..pre }),
        ensures
            final(self).wf(),
            spec_take(pre, final(self).view(), Input::Answered(ans)),
    {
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
        let mut unplaced: Vec<Demand> = Vec::new();
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                0 <= i <= demands@.len(),
                self.outputs.wf(),
                self.pending.wf(),
                self.pending_publishes.wf(),
                self.names.wf(),
                migrating(pre, self.view()),
                forall|j: int| 0 <= j < move_fixed@.len() ==> stated_fixity(self.view(), #[trigger] move_fixed@[j], true),
                forall|k: int| 0 <= k < i && k < ans.offsets@.len()
                    && breaks(pre, #[trigger] demands@[k], ans.offsets@[k]) ==> refused > 0,
            decreases demands@.len() - i,
        {
            let d = demands[i];
            let opt_o = if i < ans.offsets.len() { ans.offsets[i] } else { None };
            match opt_o {
                None => {
                    unplaced.push(d);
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
                        let dst = Page { arena: d.arena, offset: o, bytes: d.bytes };
                        let to = Location::Page(dst);
                        let mut started = false;
                        if let Some(Location::Page(src)) = d.copy_of {
                            if self.next_id < u64::MAX {
                                if let Some((block, align, qa)) = self.check_move(src, to) {
                                    if block == d.block && !self.is_fixed(block) {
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
                                } else if let Some(qa) = self.check_external_publish(src, d, o) {
                                    if !self.is_fixed(d.block) {
                                        self.start_publish_move(
                                            (src, dst),
                                            (d.block, d.align),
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
                            if let Some(Location::Page(src)) = d.copy_of {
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
            refused,
        );
    }


    /// Whether this ledger still tracks any in-flight external move or open/pending publish demand
    /// referencing `block` with a non-cancelled source page.
    pub(crate) fn has_external_publish_for(&self, block: BlockId) -> bool
        requires
            self.wf(),
    {
        let mut f: usize = 0;
        while f < self.flights.len()
            invariant
                0 <= f <= self.flights@.len(),
            decreases self.flights@.len() - f,
        {
            if self.flights[f].external && self.flights[f].block == block {
                return true;
            }
            f = f + 1;
        }
        if let Question::Publish { demands, .. } = &self.question {
            let mut i: usize = 0;
            while i < demands.len()
                invariant
                    0 <= i <= demands@.len(),
                decreases demands@.len() - i,
            {
                if demands[i].block == block && demands[i].copy_of.is_some() {
                    return true;
                }
                i = i + 1;
            }
        }
        let n = self.pending_publishes.len();
        let mut p: usize = 0;
        while p < n
            invariant
                self.pending_publishes.wf(),
                0 <= p <= n,
                n == self.pending_publishes.view().len(),
            decreases n - p,
        {
            if let Some(batch) = self.pending_publishes.get(p) {
                let mut i: usize = 0;
                while i < batch.len()
                    invariant
                        0 <= i <= batch@.len(),
                    decreases batch@.len() - i,
                {
                    if batch[i].block == block && batch[i].copy_of.is_some() {
                        return true;
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        false
    }

    /// Whether this ledger still tracks any in-flight external move or open/pending publish demand
    /// whose source is `page`.
    pub(crate) fn has_external_publish_for_page(&self, page: Page) -> bool
        requires
            self.wf(),
    {
        let mut f: usize = 0;
        while f < self.flights.len()
            invariant
                0 <= f <= self.flights@.len(),
            decreases self.flights@.len() - f,
        {
            if self.flights[f].external && page_eq(self.flights[f].from, page) {
                return true;
            }
            f = f + 1;
        }
        if let Question::Publish { demands, .. } = &self.question {
            let mut i: usize = 0;
            while i < demands.len()
                invariant
                    0 <= i <= demands@.len(),
                decreases demands@.len() - i,
            {
                if let Some(Location::Page(src)) = demands[i].copy_of {
                    if page_eq(src, page) {
                        return true;
                    }
                }
                i = i + 1;
            }
        }
        let n = self.pending_publishes.len();
        let mut p: usize = 0;
        while p < n
            invariant
                self.pending_publishes.wf(),
                0 <= p <= n,
                n == self.pending_publishes.view().len(),
            decreases n - p,
        {
            if let Some(batch) = self.pending_publishes.get(p) {
                let mut i: usize = 0;
                while i < batch.len()
                    invariant
                        0 <= i <= batch@.len(),
                    decreases batch@.len() - i,
                {
                    if let Some(Location::Page(src)) = batch[i].copy_of {
                        if page_eq(src, page) {
                            return true;
                        }
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        false
    }

    /// Whether this ledger still tracks any in-flight move or open/pending publish demand whose
    /// source is `page`.
    pub(crate) fn has_publish_from_page(&self, page: Page) -> bool
        requires
            self.wf(),
    {
        if self.has_flight_from(page) {
            return true;
        }
        if let Question::Publish { demands, .. } = &self.question {
            let mut i: usize = 0;
            while i < demands.len()
                invariant
                    0 <= i <= demands@.len(),
                decreases demands@.len() - i,
            {
                if let Some(Location::Page(src)) = demands[i].copy_of {
                    if page_eq(src, page) {
                        return true;
                    }
                }
                i = i + 1;
            }
        }
        let n = self.pending_publishes.len();
        let mut p: usize = 0;
        while p < n
            invariant
                self.pending_publishes.wf(),
                0 <= p <= n,
                n == self.pending_publishes.view().len(),
            decreases n - p,
        {
            if let Some(batch) = self.pending_publishes.get(p) {
                let mut i: usize = 0;
                while i < batch.len()
                    invariant
                        0 <= i <= batch@.len(),
                    decreases batch@.len() - i,
                {
                    if let Some(Location::Page(src)) = batch[i].copy_of {
                        if page_eq(src, page) {
                            return true;
                        }
                    }
                    i = i + 1;
                }
            }
            p = p + 1;
        }
        false
    }

    /// O(1) check whether any open or queued cross-ledger `Publish` question exists on this
    /// ledger, letting callers skip [`Self::cancel_external_publish`] without mutating maps.
    pub(crate) fn has_publish_work(&self) -> bool
        requires
            self.wf(),
    {
        let open_publish = match self.question {
            Question::Publish { .. } => true,
            _ => false,
        };
        open_publish || !self.pending_publishes.is_empty()
    }

    /// Clears `copy_of` on any open or pending `Publish` demand whose source is `page`, so an
    /// unstarted cross-ledger publish cannot launch from a source page that its owning ledger is
    /// releasing.
    pub(crate) fn cancel_external_publish(&mut self, page: Page)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view().owner == old(self).view().owner,
            final(self).view().lessee == old(self).view().lessee,
            final(self).view().arenas == old(self).view().arenas,
            final(self).view().flights == old(self).view().flights,
            final(self).view().retirements == old(self).view().retirements,
    {
        if !self.has_publish_work() {
            return;
        }
        let ghost pre = self.view();
        let mut q = Question::Idle;
        core::mem::swap(&mut self.question, &mut q);
        let q = match q {
            Question::Publish { id, mut demands } => {
                let mut i: usize = 0;
                while i < demands.len()
                    invariant
                        0 <= i <= demands@.len(),
                    decreases demands@.len() - i,
                {
                    if let Some(Location::Page(src)) = demands[i].copy_of {
                        if page_eq(src, page) {
                            let d = demands[i];
                            demands.set(i, Demand { copy_of: None, ..d });
                        }
                    }
                    i = i + 1;
                }
                Question::Publish { id, demands }
            },
            other => other,
        };
        self.question = q;
        let n = self.pending_publishes.len();
        if n > 0 {
            let mut rebuilt: FifoQueue<Vec<Demand>> = FifoQueue::new();
            let mut k: usize = 0;
            while k < n
                invariant
                    0 <= k <= n,
                    n == pre.pending_publishes.len(),
                    self.pending_publishes.wf(),
                    self.pending_publishes.view().len() == n - k,
                    rebuilt.wf(),
                    rebuilt.view().len() == k,
                decreases n - k,
            {
                if let Some(mut batch) = self.pending_publishes.pop_front() {
                    let mut j: usize = 0;
                    while j < batch.len()
                        invariant
                            0 <= j <= batch@.len(),
                        decreases batch@.len() - j,
                    {
                        if let Some(Location::Page(src)) = batch[j].copy_of {
                            if page_eq(src, page) {
                                let d = batch[j];
                                batch.set(j, Demand { copy_of: None, ..d });
                            }
                        }
                        j = j + 1;
                    }
                    rebuilt.push_back(batch);
                }
                k = k + 1;
            }
            self.pending_publishes = rebuilt;
        }
        proof {
            let post = self.view();
            assert(post.arenas == pre.arenas);
            assert(post.retirements == pre.retirements);
            assert(post.flights == pre.flights);
            assert(post.next_id == pre.next_id);
            assert(is_idle(post.question) == is_idle(pre.question));
            assert(question_below(post.question, post.next_id));
            assert(post.pending_publishes.len() == pre.pending_publishes.len());
            lemma_inv_kept(pre, post);
        }
    }


}

} // verus!
