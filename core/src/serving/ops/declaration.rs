//! A change of the deployment's declaration ([`Input::Replace`]), taken once no request has
//! a reservation, a row on the device, a copy between hosts or an unanswered withdrawn
//! reservation.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// Whether no request `Serving` holds has a reservation of the pending answer, a row on the
    /// device, a copy of its positions between hosts the pool performs ([`Handoff`]) or a
    /// withdrawn reservation whose `Grow` the pool has not answered ([`Unanswered`]): the pool
    /// reads or may still change the cells of each, so none of them is released or renamed.
    pub(super) fn all_idle(&self) -> (res: bool)
        ensures
            res ==> forall|s: int| 0 <= s < self.entries@.len() && (#[trigger] self.entries@[s]) is Some
                ==> spec_idle(self.entries@[s].unwrap()),
    {
        let mut slot: usize = 0;
        while slot < self.entries.len()
            invariant
                slot <= self.entries@.len(),
                forall|s: int| 0 <= s < slot && (#[trigger] self.entries@[s]) is Some
                    ==> spec_idle(self.entries@[s].unwrap()),
            decreases self.entries@.len() - slot,
        {
            match &self.entries[slot] {
                Some(e) => {
                    if e.reserved || e.rows > 0 || e.handoff.is_some() || e.unanswered.is_some() {
                        return false;
                    }
                },
                None => {},
            }
            slot += 1;
        }
        true
    }

    /// The deployment's packages are replaced at a step boundary by ones whose numerical
    /// computation identity is `computation`, whose context declaration is `decls` (the same
    /// declaration when `None`) and whose commits snapshot the overwritten contexts `snapshots`
    /// (the same when `None`): every running request is preempted ([`Release`] of its cells; it
    /// waits with its record), then `Contexts` switches its active computation identity and takes
    /// the new declaration's tables for every slot, so keys of another computation name no block
    /// a request maps again while restoring an earlier `computation` re-hits blocks cached for it.
    /// The backend resumes the preempted requests ([`Input::Resume`]). Refused, changing nothing,
    /// while an answer waits for its placements, a request has a reservation or a row on the
    /// device, a copy of a request's positions between hosts runs (its cells are read until the
    /// copy ends), a withdrawn reservation awaits the pool's answer, a step is in flight, or a
    /// declaration is one the layer cannot run.
    pub(super) fn replace(
        &mut self,
        computation: Key,
        decls: Option<Vec<ContextDecl>>,
        snapshots: Option<Vec<usize>>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let ghost arg = decls_view(decls);
        if self.pending.is_some() || !self.all_idle() || !self.contexts.replaceable(&decls) {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }

        // Every running request gives up its positions, as a preemption does.
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                slot <= n,
                n == self.entries@.len(),
                spec_replace_enabled(self.contexts, arg),
                forall|s: int| 0 <= s < n && (#[trigger] self.entries@[s]) is Some
                    ==> spec_idle(self.entries@[s].unwrap()),
                forall|s: int| 0 <= s < slot && s < self.contexts.reqs@.len()
                    ==> (#[trigger] self.contexts.reqs@[s]).state != RequestState::Running,
            decreases n - slot,
        {
            let ghost before = *self;
            let live = match &self.entries[slot] {
                Some(e) => e.ended.is_none(),
                None => false,
            };
            let runs = live && slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
                RequestState::Running => true,
                _ => false,
            };
            if runs {
                self.preempt_slot(slot);
                proof {
                    assert forall|s: int| 0 <= s < n && (#[trigger] self.entries@[s]) is Some implies
                        spec_idle(self.entries@[s].unwrap()) by {
                        if s != slot {
                            assert(self.entries@[s] == before.entries@[s]);
                        }
                    };
                    assert forall|r: int| 0 <= r < self.contexts.reqs@.len() implies
                        (#[trigger] self.contexts.reqs@[r]).steps@.len() == 0 by {
                        if r != slot {
                            assert(self.contexts.reqs@[r] == before.contexts.reqs@[r]);
                        }
                    };
                    match arg {
                        Some(ds) => {
                            assert forall|c: int| 0 <= c < ds.len() implies self.contexts.decl_ok(#[trigger] ds[c]) by {
                                assert(before.contexts.decl_ok(ds[c]));
                            };
                        },
                        None => {},
                    }
                }
            } else {
                proof {
                    // A slot no running request holds: free, ended or preempted.
                    if (slot as int) < self.contexts.reqs@.len() {
                        assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
                    }
                }
            }
            slot += 1;
        }
        proof {
            assert forall|s: int| 0 <= s < self.contexts.reqs@.len() implies
                (#[trigger] self.contexts.reqs@[s]).state != RequestState::Running by {
                if s >= n {
                    assert(self.contexts.reqs@[s].state == RequestState::Free);
                }
            };
        }

        // `Contexts` switches its active computation identity and takes the new declaration in
        // every slot.
        let ghost before = *self;
        self.contexts.replace(computation, decls);
        let ghost replaced = self.contexts;
        // `Replace` queues no output the backend performs: a waiting request holds no cell.
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(RequestId(0), 0, 0, 0, &mut none);
        proof {
            lemma_replaced(before, replaced, *self, computation, arg);
        }
        match snapshots {
            Some(snapshots) => {
                let ghost unset = *self;
                self.snapshots = snapshots;
                proof {
                    lemma_same_links(unset, *self, Set::empty());
                }
            },
            None => {},
        }
    }

    /// Pauses (`false`) or resumes (`true`) publication of newly filled blocks and snapshots into
    /// the shared catalogue (`Contexts::set_publishing`).
    pub(super) fn set_publishing(&mut self, publishing: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.contexts.set_publishing(publishing);
        proof {
            reveal(spec_set_publishing);
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    /// Updates the periodic overwritten-context checkpoint interval (`>= 1`) and refreshes every
    /// idle entry (no steps in flight) so `Grow` and `Commit` remain synchronized.
    pub(super) fn set_checkpoint_interval(&mut self, interval: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let clamped = if interval == 0 { 1 } else { interval };
        let ghost pre = *self;
        self.checkpoint_interval = clamped;
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                n == self.entries@.len(),
                0 <= slot <= n,
            decreases n - slot,
        {
            let idle = slot < self.contexts.reqs.len() && self.contexts.reqs[slot].steps.len() == 0;
            if idle && self.entries[slot].is_some() {
                let ghost before = *self;
                self.refresh_checkpoint_interval(slot);
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
            }
            slot = slot + 1;
        }
    }

    /// Marks (`fenced == true`) or unmarks (`fenced == false`) cached block `keys` in `group`
    /// inside `Contexts` without disturbing any running request or link invariant.
    pub(super) fn set_fenced(&mut self, group: GroupId, keys: Vec<Key>, fenced: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let g = group as usize;
        if g >= self.contexts.shared.len() {
            return;
        }
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.spec_inv(),
                i <= keys@.len(),
            decreases keys@.len() - i,
        {
            let ghost pre = *self;
            let key = keys[i];
            self.contexts.set_fenced(g, key, fenced);
            proof {
                reveal(spec_set_fenced);
                lemma_same_links(pre, *self, Set::empty());
            }
            i = i + 1;
        }
    }
}

/// The entry has no reservation of the pending answer, no row on the device, no copy between
/// hosts and no unanswered withdrawn reservation: nothing the pool reads or may still change
/// names its cells.
pub(super) open spec fn spec_idle(e: Entry) -> bool {
    &&& !e.reserved
    &&& e.rows == 0
    &&& e.handoff is None
    &&& e.unanswered is None
}

/// `Replace` with no running request: every slot keeps its agreements, a preempted request's
/// link reading its context request with no position and no step, its record kept, under the
/// new declaration's tables.
pub(super) proof fn lemma_replaced(
    pre: Serving,
    replaced: Contexts,
    post: Serving,
    computation: Key,
    decls: Option<Seq<ContextDecl>>,
)
    requires
        pre.spec_inv(),
        spec_replace(pre.contexts, replaced, computation, decls),
        forall|s: int| 0 <= s < pre.contexts.reqs@.len()
            ==> (#[trigger] pre.contexts.reqs@[s]).state != RequestState::Running,
        post.wf(),
        post.contexts.reqs@ == replaced.reqs@,
        post.requests == pre.requests,
        post.scheduler == pre.scheduler,
        post.entries@ == pre.entries@,
        post.ids == pre.ids,
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
    ensures
        post.spec_inv(),
{
    reveal(spec_replace);
    lemma_same_answers(pre, post, Seq::empty());
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(Set::empty(), s)) by {
        assert(pre.spec_link(s, spec_lag(Set::empty(), s)));
        let c0 = pre.contexts.reqs@[s];
        let c = post.contexts.reqs@[s];
        assert(c.state == c0.state);
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let r = pre.requests.records_spec()[e.id];
                let sched = pre.spec_scheduled(e.id);
                assert(post.spec_scheduled(e.id) == sched);
                if e.ended is None {
                    assert(spec_waits(r, c0, e, sched));
                    assert(c.rec@ == c0.rec@);
                    assert(spec_waits(r, c, e, sched));
                }
            },
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
}

} // verus!
