//! Shared blocks and the time: blocks learned, stored, prefetched, loaded, listed and
//! reclaimed, and the clock that makes a drain's deadline pass.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    pub(super) fn learned(&mut self, learned: Learned)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Learned { group, blocks } = learned;
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.spec_inv(),
            decreases blocks@.len(),
        {
            let (block, key) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            let ghost before = *self;
            self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_learned);
                lemma_same_links(before, *self, Set::empty());
            }
        }
    }

    /// The pool keeps a copy of shared block `block` in the host tier, or (`demote`) evicts it
    /// there: [`Store`] asks for the copy when the layer knows the block and the tier does not
    /// hold its digest. A demotion of a block whose digest the tier holds needs no copy and is
    /// decided at once, as [`Input::Reclaim`] is. Anything else is refused.
    pub(super) fn store(&mut self, block: usize, demote: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let (g, digest) = match self.contexts.find_block(block) {
            Some(found) => found,
            None => {
                if demote {
                    self.emit(Output::Reclaim(Reclaim { block, granted: false }));
                } else {
                    self.refuse();
                }
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        if self.contexts.tier_holds(&digest) {
            if demote {
                self.stored(Stored { block, demote: true });
            } else {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
            }
            return;
        }
        self.emit(Output::Store(Store { group: g as GroupId, block, digest, demote }));
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    /// The pool stored block `block`'s copy in the host tier: the tier counts it from now on
    /// (`Contexts` `Store`), and a demotion evicts the block from its group when no request of
    /// the group holds it ([`Reclaim`], granted or not; `Contexts` `Demote`).
    pub(super) fn stored(&mut self, stored: Stored)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let Stored { block, demote } = stored;
        let mut none: Vec<(usize, usize)> = Vec::new();
        if demote {
            self.contexts.take(CtxInput::Demote { block });
            let drained = self.drain_contexts(0, 0, 0, 0, &mut none);
            if !drained.reclaimed {
                self.emit(Output::Reclaim(Reclaim { block, granted: false }));
            }
            proof {
                reveal(spec_demote);
                lemma_same_links(pre, *self, Set::empty());
            }
        } else {
            let group = match self.contexts.find_block(block) {
                Some((g, _)) => g,
                None => {
                    self.refuse();
                    proof {
                        lemma_same_links(pre, *self, Set::empty());
                    }
                    return;
                },
            };
            self.contexts.take(CtxInput::Store { group, block });
            let _ = self.drain_contexts(0, 0, 0, 0, &mut none);
            proof {
                reveal(spec_store);
                lemma_same_links(pre, *self, Set::empty());
            }
        }
    }

    /// Asks the pool to load the tier's blocks under `digests` that `group` lacks into it
    /// ([`Prefetch`]); none asked when every one is in the group or not in the tier.
    pub(super) fn prefetch(&mut self, group: GroupId, digests: Vec<Key>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        if group as usize >= self.contexts.shared.len() {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let mut wanted: Vec<Key> = Vec::new();
        let mut i: usize = 0;
        while i < digests.len()
            invariant
                self.wf(),
                *self == pre,
                (group as usize) < self.contexts.shared@.len(),
            decreases digests@.len() - i,
        {
            let x = digests[i];
            if self.contexts.tier_holds(&x) && !self.contexts.shared[group as usize].contains_key(&x) {
                wanted.push(x);
            }
            i += 1;
        }
        if wanted.len() > 0 {
            self.emit(Output::Prefetch(Prefetch { group, digests: wanted }));
        }
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    /// The pool loaded tier blocks into a group: `Contexts` takes each (`Load`), which the group
    /// knows from now on; a request waiting for them is admitted then.
    pub(super) fn loaded(&mut self, loaded: Loaded)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Loaded { request, group, blocks } = loaded;
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.spec_inv(),
            decreases blocks@.len(),
        {
            let (block, digest) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            let ghost before = *self;
            self.contexts.take(CtxInput::Load { group: group as usize, block, digest });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_load);
                lemma_same_links(before, *self, Set::empty());
            }
        }
        match request {
            Some(request) => self.admit_waiting(request),
            None => {},
        }
    }

    /// The pool listed the shared blocks it holds in a group for a continuation waiting for
    /// them ([`List`]): the group's catalogue learns them ([`Self::learn`]), and the request is
    /// admitted then (or waits for the host tier's blocks that would let it start deeper,
    /// [`Load`]).
    pub(super) fn listed(&mut self, listed: Listed)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Listed { request, group, blocks, tiered } = listed;
        self.learn(group, blocks, tiered);
        self.resume(request);
    }

    /// The pool listed the shared blocks it holds in a group with no request waiting
    /// ([`Catalogue`]): the group's catalogue learns them ([`Self::learn`]), and nothing else
    /// changes.
    pub(super) fn catalogued(&mut self, catalogue: Catalogue)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Catalogue { group, blocks, tiered } = catalogue;
        self.learn(group, blocks, tiered);
    }

    /// Drops `digests` from the context layer's host tier when the underlying host region was
    /// detached or evicted.
    pub(super) fn forget_tier(&mut self, digests: Vec<Key>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut digests = digests;
        while digests.len() > 0
            invariant
                self.spec_inv(),
            decreases digests@.len(),
        {
            let digest = match digests.pop() {
                Some(d) => d,
                None => break,
            };
            let ghost before = *self;
            self.contexts.take(CtxInput::TierEvict { digest });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, 0, 0, &mut none);
            proof {
                reveal(spec_tier_evict);
                lemma_same_links(before, *self, Set::empty());
            }
        }
    }

    /// `Contexts` learns each block of `blocks` its catalogue does not know in `group`, under the
    /// stated digest, context and form of the declaration version in effect (`Learned`; a block
    /// it knows, or an identity it knows, changes nothing), then each block of `tiered`, which
    /// the pool's host tier holds, that its tier does not (`TierLearned`, under the same version;
    /// one it holds changes nothing).
    fn learn(&mut self, group: GroupId, blocks: Vec<(usize, Key, usize, KeyForm)>, tiered: Vec<(Key, usize, KeyForm)>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut blocks = blocks;
        while blocks.len() > 0
            invariant
                self.spec_inv(),
            decreases blocks@.len(),
        {
            let (block, digest, ctx, form) = match blocks.pop() {
                Some(b) => b,
                None => break,
            };
            let key = BlockKey::stated(self.contexts.ver, ctx, form, digest);
            let ghost before = *self;
            self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_learned);
                lemma_same_links(before, *self, Set::empty());
            }
        }
        let mut tiered = tiered;
        while tiered.len() > 0
            invariant
                self.spec_inv(),
            decreases tiered@.len(),
        {
            let (digest, ctx, form) = match tiered.pop() {
                Some(t) => t,
                None => break,
            };
            let key = BlockKey::stated(self.contexts.ver, ctx, form, digest);
            let ghost before = *self;
            self.contexts.take(CtxInput::TierLearned { key });
            let mut none: Vec<(usize, usize)> = Vec::new();
            let _ = self.drain_contexts(0, 0, group, 0, &mut none);
            proof {
                reveal(spec_tier_learned);
                lemma_same_links(before, *self, Set::empty());
            }
        }
    }

    pub(super) fn reclaim(&mut self, block: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.contexts.take(CtxInput::Reclaim { block });
        let mut none: Vec<(usize, usize)> = Vec::new();
        let drained = self.drain_contexts(0, 0, 0, 0, &mut none);
        if !drained.reclaimed {
            self.emit(Output::Reclaim(Reclaim { block, granted: false }));
        }
        proof {
            reveal(spec_reclaim);
            lemma_same_links(pre, *self, Set::empty());
        }
    }

    pub(super) fn tick(&mut self, now: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        self.scheduler.take(SchedInput::Tick { now });
        let ghost taken = self.scheduler;
        let _ = self.drain_scheduler();
        proof {
            crate::scheduler::lemma_sched_step(pre.scheduler, taken, SchedInput::Tick { now });
            lemma_same_links(pre, *self, Set::empty());
        }
        let ghost ticked = *self;
        self.now = now;
        proof {
            lemma_same_links(ticked, *self, Set::empty());
        }
        self.evict_due();
    }

    /// Specification: whether any live request currently has a pending handoff import.
    pub open(crate) spec fn spec_has_pending_imports(&self) -> bool {
        exists|s: int|
            0 <= s < self.entries@.len()
            && (#[trigger] self.entries@[s]) is Some
            && self.entries@[s].unwrap().ended is None
            && self.entries@[s].unwrap().handoff == Some(Handoff::Import)
    }

    /// Whether any live request currently has a pending handoff import.
    pub fn has_pending_imports(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_has_pending_imports(),
    {
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                i <= self.entries@.len(),
                forall|s: int| 0 <= s < i ==> !(
                    (#[trigger] self.entries@[s]) is Some
                    && self.entries@[s].unwrap().ended is None
                    && self.entries@[s].unwrap().handoff == Some(Handoff::Import)
                ),
            decreases self.entries@.len() - i,
        {
            if let Some(e) = &self.entries[i] {
                if e.ended.is_none() && matches!(e.handoff, Some(Handoff::Import)) {
                    proof {
                        assert(self.entries@[i as int] is Some);
                    }
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// Whether a waiting/preempted request may be admitted now: while handoff imports are pending,
    /// only continuations are admitted so fresh prefills never starve pending handoffs.
    pub fn allow_admission(&self, is_continuation: bool) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == (is_continuation || !self.spec_has_pending_imports()),
    {
        if is_continuation {
            true
        } else {
            !self.has_pending_imports()
        }
    }

    /// Marks the pending import of `request` as submitted to the buffer pool and clears its
    /// shortage-wait flag.
    pub(super) fn import_submitted(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => return,
        };
        let eligible = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none() && matches!(e.handoff, Some(Handoff::Import)),
            None => false,
        };
        if !eligible {
            return;
        }
        if let Some(mut e) = self.take_entry(slot) {
            e.import_submitted = true;
            e.shortage_wait = false;
            self.put_entry(slot, Some(e));
        }
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
    }

    /// Whether `request` has a live pending import currently submitted to the buffer pool.
    pub fn is_import_submitted(&self, request: RequestId) -> (res: bool)
        requires
            self.wf(),
    {
        match self.slot_of(request) {
            Some(slot) => match &self.entries[slot] {
                Some(e) => e.ended.is_none()
                    && matches!(e.handoff, Some(Handoff::Import))
                    && e.import_submitted,
                None => false,
            },
            None => false,
        }
    }

    /// Authoritative submission order of unsubmitted, non-shortage-waiting pending imports:
    /// `(request, group, import_top)` sorted by descending `import_top` (most-progressed requests
    /// first, tie-broken by ascending `request`).
    pub fn pending_import_order(&self) -> (order: Vec<(RequestId, GroupId, usize)>)
        requires
            self.wf(),
        ensures
            forall|i: int, j: int| 0 <= i < j < order@.len() ==> order@[i].2 >= order@[j].2,
    {
        let mut order: Vec<(RequestId, GroupId, usize)> = Vec::new();
        let mut s: usize = 0;
        while s < self.entries.len()
            invariant
                s <= self.entries@.len(),
                forall|i: int, j: int| 0 <= i < j < order@.len() ==> order@[i].2 >= order@[j].2,
            decreases self.entries@.len() - s,
        {
            if let Some(e) = &self.entries[s] {
                if e.ended.is_none()
                    && matches!(e.handoff, Some(Handoff::Import))
                    && !e.import_submitted
                    && !e.shortage_wait
                {
                    let item = (e.id, e.group, e.import_top);
                    order.push(item);
                    // Insertion step maintaining descending `top` (ascending `id` on tie).
                    let mut idx = order.len() - 1;
                    let mut placed = false;
                    while idx > 0 && !placed
                        invariant
                            idx < order@.len(),
                            forall|a: int, b: int|
                                0 <= a < b < order@.len() && a != idx && b != idx
                                ==> order@[a].2 >= order@[b].2,
                            forall|b: int| idx < b < order@.len() ==> order@[idx as int].2 >= order@[b].2,
                            placed ==> (idx == 0 || order@[idx - 1].2 >= order@[idx as int].2),
                        decreases idx, if placed { 0int } else { 1int },
                    {
                        let prev = order[idx - 1];
                        let cur = order[idx];
                        let swap = cur.2 > prev.2 || (cur.2 == prev.2 && cur.0 < prev.0);
                        if !swap {
                            placed = true;
                        } else {
                            order.set(idx - 1, cur);
                            order.set(idx, prev);
                            idx -= 1;
                        }
                    }
                    proof {
                        assert forall|i: int, j: int| 0 <= i < j < order@.len()
                            implies order@[i].2 >= order@[j].2 by {
                            if i == idx {
                                assert(idx < j && j < order@.len());
                            } else if j == idx {
                                assert(idx > 0);
                                assert(order@[idx - 1].2 >= order@[idx as int].2);
                                if i < idx - 1 {
                                    assert(order@[i].2 >= order@[idx - 1].2);
                                }
                            }
                        };
                    }
                }
            }
            s += 1;
        }
        order
    }

    /// Specification: `req` is a live running non-continuation on `group` holding at least one
    /// position (`upper > 0`).
    pub open(crate) spec fn spec_is_non_continuation_holder(
        &self,
        group: GroupId,
        req: RequestId,
    ) -> bool {
        exists|s: int|
            0 <= s < self.entries@.len()
            && (#[trigger] self.entries@[s]) is Some
            && self.entries@[s].unwrap().id == req
            && !self.entries@[s].unwrap().is_continuation
            && self.entries@[s].unwrap().group == group
            && self.entries@[s].unwrap().ended is None
            && s < self.contexts.reqs@.len()
            && crate::contexts::spec_upper(self.contexts.reqs@[s]) > 0
    }

    /// Running non-continuation requests on `group` that must yield while post-switch imports wait
    /// for room: returns `(holders, zero_page)` where every entry in `holders` has strictly
    /// positive held positions (`contexts.upper_of(slot) > 0`, honoring `NoZeroPagePreemption`)
    /// and every entry in `zero_page` holds zero positions and should be parked via
    /// [`Input::DeferShortage`] rather than preempted.
    pub fn non_continuations_to_yield(&self, group: GroupId) -> (res: (Vec<RequestId>, Vec<RequestId>))
        requires
            self.spec_inv(),
        ensures
            forall|k: int| 0 <= k < res.0@.len() ==>
                self.spec_is_non_continuation_holder(group, #[trigger] res.0@[k]),
    {
        let mut holders: Vec<RequestId> = Vec::new();
        let mut zero_page: Vec<RequestId> = Vec::new();
        let mut s: usize = 0;
        while s < self.entries.len()
            invariant
                self.spec_inv(),
                s <= self.entries@.len(),
                forall|k: int| 0 <= k < holders@.len() ==>
                    self.spec_is_non_continuation_holder(group, #[trigger] holders@[k]),
            decreases self.entries@.len() - s,
        {
            if let Some(e) = &self.entries[s] {
                let runs = s < self.contexts.reqs.len() && match self.contexts.reqs[s].state {
                    RequestState::Running => true,
                    _ => false,
                };
                if e.ended.is_none() && e.group == group && !e.is_continuation && runs {
                    let upper = self.contexts.upper_of(s);
                    if upper > 0 {
                        proof {
                            assert(self.entries@[s as int] is Some);
                            assert(self.spec_is_non_continuation_holder(group, e.id));
                        }
                        holders.push(e.id);
                    } else if !e.shortage_wait {
                        zero_page.push(e.id);
                    }
                }
            }
            s += 1;
        }
        (holders, zero_page)
    }
}

} // verus!
