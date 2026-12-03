//! A change of group: a request moves to another group with every position it holds, and
//! the copy of its shared blocks ends.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// The request `request`, running or preempted, with no step in flight, no reservation of
    /// the pending answer and no row on the device, moves to `group`, keeping every position it
    /// holds: `Contexts` moves it (the shared blocks it holds that `group` does not know are
    /// copied there under their keys), the pool performs the copy ([`Migrate`]), and its later
    /// steps run on `group`. Any other request, an unknown group, or the request's own group is
    /// refused.
    pub(super) fn move_group(&mut self, request: RequestId, group: GroupId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        let (idle, from) = match &self.entries[slot] {
            Some(e) => (
                e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none()
                    && e.unanswered.is_none(),
                e.group,
            ),
            None => (false, 0),
        };
        let held = match self.contexts.reqs[slot].state {
            RequestState::Running | RequestState::Waiting => true,
            _ => false,
        };
        if !idle || !held || self.contexts.reqs[slot].steps.len() > 0 || group == from
            || group as usize >= self.contexts.shared.len()
        {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, request);
        }

        // `Contexts` moves the request: it keeps its positions, cells and steps.
        let ghost before = self.contexts;
        self.contexts.move_group(slot, group as usize);
        let ghost moved = self.contexts;
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        proof {
            if !spec_stutter(before, moved) {
                lemma_moved(before, moved, slot, group as usize);
            }
        }
        let there = self.contexts.reqs[slot].group == group as usize;
        if there {
            e.group = group;
        }
        let ghost unput = *self;
        self.put_entry(slot, Some(e));
        if !there {
            self.refuse();
        }
        proof {
            // Moved or not, the slot's request keeps every field the agreements read.
            if spec_stutter(before, moved) {
                assert(moved.reqs@ == before.reqs@);
            }
            lemma_ctx_frame(taken, unput, slot as int, request);
            lemma_frame_trans(pre, taken, unput, slot as int, request);
            lemma_same_frame(unput, *self, slot as int, request);
            lemma_frame_trans(pre, unput, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c0 = pre.contexts.reqs@[slot as int];
            let c = self.contexts.reqs@[slot as int];
            let e0 = pre.entries@[slot as int].unwrap();
            let e1 = self.entries@[slot as int].unwrap();
            assert(r == pre.requests.records_spec()[request]);
            assert(self.spec_scheduled(request) == pre.spec_scheduled(request));
            assert(c.steps@ == c0.steps@);
            assert(c.state == c0.state && c.n == c0.n && c.rec@ == c0.rec@);
            if c0.state == RequestState::Waiting {
                assert(spec_waits(r, c0, e0, pre.spec_scheduled(request)));
                assert(spec_waits(r, c, e1, self.spec_scheduled(request)));
            } else {
                assert(spec_runs(r, c0, e0, pre.spec_scheduled(request), 0));
                assert(spec_runs(r, c, e1, self.spec_scheduled(request), 0));
            }
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
    }

    /// The pool's identities of the shared blocks a [`Migrate`] copied: each binds the copy
    /// `Contexts` keeps in the group under its digest, so a later [`Input::Reclaim`] of it finds
    /// it. A digest the group does not know, or one already bound, binds nothing.
    pub(super) fn migrated(&mut self, migrated: Migrated)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Migrated { group, blocks } = migrated;
        let mut keys: Vec<(usize, BlockKey)> = Vec::new();
        let mut blocks = blocks;
        if (group as usize) < self.contexts.shared.len() {
            while blocks.len() > 0
                invariant
                    self.spec_inv(),
                    (group as usize) < self.contexts.shared@.len(),
                decreases blocks@.len(),
            {
                let (block, digest) = match blocks.pop() {
                    Some(b) => b,
                    None => break,
                };
                proof {
                    assert(self.contexts.shared@[group as int].wf());
                }
                match self.contexts.shared[group as usize].get(&digest) {
                    Some(entry) => {
                        let unbound = entry.id.is_none();
                        if unbound {
                            keys.push((block, BlockKey {
                                ver: entry.ver,
                                ctx: entry.ctx,
                                form: entry.form,
                                digest,
                                tokens: Ghost(entry.tokens@),
                            }));
                        }
                    },
                    None => {},
                }
            }
        }
        self.learned(Learned { group, blocks: keys });
    }
}

/// `MoveGroup` of an idle request: it is in the new group with every position, cell, step and
/// its record kept, and no other request changed.
pub(super) proof fn lemma_moved(pre: Contexts, post: Contexts, slot: usize, group: usize)
    requires
        spec_move(pre, post, slot, group),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].group == group,
        post.reqs@[slot as int].state == pre.reqs@[slot as int].state,
        post.reqs@[slot as int].rec@ == pre.reqs@[slot as int].rec@,
        post.reqs@[slot as int].n == pre.reqs@[slot as int].n,
        post.reqs@[slot as int].steps@ == pre.reqs@[slot as int].steps@,
{
    reveal(spec_move);
}

/// `Preempt` of an idle running request: it waits with no position and no step, its record
/// kept, and no other request changed.
pub(super) proof fn lemma_preempted(pre: Contexts, post: Contexts, slot: usize)
    requires
        spec_preempt(pre, post, slot),
    ensures
        post.reqs@.len() == pre.reqs@.len(),
        forall|s: int| 0 <= s < pre.reqs@.len() && s != slot ==> #[trigger] post.reqs@[s] == pre.reqs@[s],
        post.reqs@[slot as int].state == RequestState::Waiting,
        post.reqs@[slot as int].rec@ == pre.reqs@[slot as int].rec@,
        post.reqs@[slot as int].n == 0,
        post.reqs@[slot as int].steps@.len() == 0,
        post.ver == pre.ver,
        post.max_ahead == pre.max_ahead,
{
    reveal(spec_preempt);
}

/// After `forget`, the slot is free, no request is held there, and the tables hold.
pub(super) proof fn lemma_forgotten(pre: Serving, post: Serving, slot: int, id: RequestId, l: Set<int>)
    requires
        pre.spec_linked(l),
        !l.contains(slot),
        0 <= slot < pre.entries@.len(),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.entries@[slot].unwrap().ended is Some,
        post.entries@ == pre.entries@.update(slot, None),
        post.contexts.reqs@.len() == pre.contexts.reqs@.len(),
        post.contexts.reqs@[slot].state == RequestState::Free,
        forall|s2: int| 0 <= s2 < pre.contexts.reqs@.len() && s2 != slot ==> #[trigger] post.contexts.reqs@[s2] == pre.contexts.reqs@[s2],
        post.ids.map_view() == pre.ids.map_view().remove(id),
        post.requests.records_spec() == pre.requests.records_spec().remove(id),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
    ensures
        post.spec_linked(l),
{
    assert(pre.spec_link(slot, spec_lag(l, slot)));
    assert(!pre.scheduler.spec_requests_map().dom().contains(id));
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        if s != slot {
            assert(pre.spec_link(s, spec_lag(l, s)));
            if pre.entries@[s] is Some {
                let x = pre.entries@[s].unwrap().id;
                assert(pre.ids.map_view()[x] == s);
                assert(x != id);
                assert(post.spec_scheduled(x) == pre.spec_scheduled(x));
            }
        }
    };
    assert forall|x: RequestId| #[trigger] post.ids.map_view().dom().contains(x) implies {
        let s = post.ids.map_view()[x];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == x
    } by {
        let s = pre.ids.map_view()[x];
        assert(pre.entries@[s as int].is_some());
        assert(s != slot);
    };
    assert forall|x: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(x)
        implies post.ids.map_view().dom().contains(x) by {
        assert(x != id);
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
    assert(post.requests.records_spec().dom() =~= post.ids.map_view().dom());
}

} // verus!
