//! Shared blocks and the time: blocks learned, stored, prefetched, loaded, listed and
//! reclaimed, and the clock that makes a drain's deadline pass.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// Advances one [`PendingWork`] item by at most `budget` context-layer updates.
    /// Returns `(remaining_item, consumed)`.
    pub(super) fn step_one_work(
        &mut self,
        item: PendingWork,
        budget: usize,
    ) -> (res: (Option<PendingWork>, usize))
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            res.1 <= budget,
    {
        match item {
            PendingWork::LearnBlocks { group, mut blocks } => {
                let mut consumed: usize = 0;
                while blocks.len() > 0 && consumed < budget
                    invariant
                        self.spec_inv(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let (block, key) = match blocks.pop() {
                        Some(b) => b,
                        None => break,
                    };
                    let ghost before = *self;
                    self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
                    if self.contexts.outputs.len() > 0 {
                        let mut none: Vec<(usize, usize)> = Vec::new();
                        let _ = self.drain_contexts(RequestId(0), 0, group, 0, &mut none);
                    }
                    proof {
                        reveal(spec_learned);
                        lemma_same_links(before, *self, Set::empty());
                    }
                    consumed = consumed + 1;
                }
                if blocks.len() == 0 {
                    (None, consumed)
                } else {
                    (Some(PendingWork::LearnBlocks { group, blocks }), consumed)
                }
            },
            PendingWork::LearnCatalogue {
                group,
                request,
                mut blocks,
                mut tiered,
            } => {
                let mut consumed: usize = 0;
                while blocks.len() > 0 && consumed < budget
                    invariant
                        self.spec_inv(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let (block, digest, ctx, form) = match blocks.pop() {
                        Some(b) => b,
                        None => break,
                    };
                    let key = BlockKey::stated(self.contexts.computation, ctx, form, digest);
                    let ghost before = *self;
                    self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
                    if self.contexts.outputs.len() > 0 {
                        let mut none: Vec<(usize, usize)> = Vec::new();
                        let _ = self.drain_contexts(RequestId(0), 0, group, 0, &mut none);
                    }
                    proof {
                        reveal(spec_learned);
                        lemma_same_links(before, *self, Set::empty());
                    }
                    consumed = consumed + 1;
                }
                while tiered.len() > 0 && consumed < budget
                    invariant
                        self.spec_inv(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let (digest, ctx, form) = match tiered.pop() {
                        Some(t) => t,
                        None => break,
                    };
                    let key = BlockKey::stated(self.contexts.computation, ctx, form, digest);
                    let ghost before = *self;
                    self.contexts.take(CtxInput::TierLearned { key });
                    if self.contexts.outputs.len() > 0 {
                        let mut none: Vec<(usize, usize)> = Vec::new();
                        let _ = self.drain_contexts(RequestId(0), 0, group, 0, &mut none);
                    }
                    proof {
                        reveal(spec_tier_learned);
                        lemma_same_links(before, *self, Set::empty());
                    }
                    consumed = consumed + 1;
                }
                if blocks.len() == 0 && tiered.len() == 0 {
                    if let Some(req) = request {
                        self.resume(req);
                    }
                    (None, consumed)
                } else {
                    (
                        Some(PendingWork::LearnCatalogue {
                            group,
                            request,
                            blocks,
                            tiered,
                        }),
                        consumed,
                    )
                }
            },
            PendingWork::ForgetTier { mut digests } => {
                let mut consumed: usize = 0;
                while digests.len() > 0 && consumed < budget
                    invariant
                        self.spec_inv(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let digest = match digests.pop() {
                        Some(d) => d,
                        None => break,
                    };
                    let ghost before = *self;
                    self.contexts.take(CtxInput::TierEvict { digest });
                    if self.contexts.outputs.len() > 0 {
                        let mut none: Vec<(usize, usize)> = Vec::new();
                        let _ = self.drain_contexts(RequestId(0), 0, 0, 0, &mut none);
                    }
                    proof {
                        reveal(spec_tier_evict);
                        lemma_same_links(before, *self, Set::empty());
                    }
                    consumed = consumed + 1;
                }
                if digests.len() == 0 {
                    (None, consumed)
                } else {
                    (Some(PendingWork::ForgetTier { digests }), consumed)
                }
            },
            PendingWork::MigrateBlocks { group, blocks, mut next } => {
                let mut consumed: usize = 0;
                while next < blocks.len() && consumed < budget
                    invariant
                        self.spec_inv(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    if (group as usize) >= self.contexts.shared.len() {
                        return (None, consumed);
                    }
                    let (block, digest) = blocks[next];
                    next = next + 1;
                    proof {
                        assert(self.contexts.shared@[group as int].wf());
                    }
                    let key_opt: Option<BlockKey> = match self.contexts.shared[group as usize].get(&digest) {
                        Some(entry) => {
                            if entry.id.is_none() {
                                Some(BlockKey {
                                    computation: entry.computation,
                                    ctx: entry.ctx,
                                    form: entry.form,
                                    digest,
                                    tokens: Ghost(entry.tokens@),
                                })
                            } else {
                                None
                            }
                        },
                        None => None,
                    };
                    if let Some(key) = key_opt {
                        let ghost before = *self;
                        self.contexts.take(CtxInput::Learned { group: group as usize, block, key });
                        if self.contexts.outputs.len() > 0 {
                            let mut none: Vec<(usize, usize)> = Vec::new();
                            let _ = self.drain_contexts(RequestId(0), 0, group, 0, &mut none);
                        }
                        proof {
                            reveal(spec_learned);
                            lemma_same_links(before, *self, Set::empty());
                        }
                    }
                    consumed = consumed + 1;
                }
                if next >= blocks.len() {
                    (None, consumed)
                } else {
                    (Some(PendingWork::MigrateBlocks { group, blocks, next }), consumed)
                }
            },
            PendingWork::LoadBlocks { group, request, mut blocks } => {
                let mut consumed: usize = 0;
                while blocks.len() > 0 && consumed < budget
                    invariant
                        self.spec_inv(),
                        consumed <= budget,
                    decreases budget - consumed,
                {
                    let (block, digest) = match blocks.pop() {
                        Some(b) => b,
                        None => break,
                    };
                    let ghost before = *self;
                    self.contexts.take(CtxInput::Load { group: group as usize, block, digest });
                    if self.contexts.outputs.len() > 0 {
                        let mut none: Vec<(usize, usize)> = Vec::new();
                        let _ = self.drain_contexts(RequestId(0), 0, group, 0, &mut none);
                    }
                    proof {
                        reveal(spec_load);
                        lemma_same_links(before, *self, Set::empty());
                    }
                    consumed = consumed + 1;
                }
                if blocks.len() == 0 {
                    if let Some(req) = request {
                        self.admit_waiting(req);
                    }
                    (None, consumed)
                } else {
                    (Some(PendingWork::LoadBlocks { group, request, blocks }), consumed)
                }
            },
        }
    }

    /// Advances queued internal bulk work in strict FIFO order by up to `budget` items (`budget > 0`).
    fn step_pending_work(&mut self, budget: usize)
        requires
            old(self).spec_inv(),
            budget > 0,
        ensures
            final(self).spec_inv(),
    {
        let ghost pre_swap = *self;
        let mut active = self.active_work.take();
        let mut pending: FifoQueue<PendingWork> = FifoQueue::new();
        core::mem::swap(&mut self.pending_work, &mut pending);
        proof {
            lemma_same_links(pre_swap, *self, Set::empty());
        }

        let mut remaining: usize = budget;
        while remaining > 0
            invariant
                self.spec_inv(),
                pending.wf(),
            decreases
                remaining,
                (if active.is_some() { 1nat } else { 0nat }) + pending.view().len(),
        {
            let item = match active.take() {
                Some(a) => a,
                None => match pending.pop_front() {
                    Some(next) => next,
                    None => break,
                },
            };
            let (rem, consumed) = self.step_one_work(item, remaining);
            match rem {
                Some(still) => {
                    active = Some(still);
                    break;
                },
                None => {
                    if consumed > 0 {
                        remaining = remaining - consumed;
                    }
                },
            }
        }

        while !self.pending_work.is_empty()
            invariant
                self.spec_inv(),
                pending.wf(),
            decreases self.pending_work.view().len(),
        {
            let ghost pre_pop = *self;
            if let Some(extra) = self.pending_work.pop_front() {
                pending.push_back(extra);
                proof {
                    lemma_same_links(pre_pop, *self, Set::empty());
                }
            }
        }
        let ghost pre_restore = *self;
        if let Some(new_active) = self.active_work.take() {
            if active.is_none() {
                active = Some(new_active);
            } else {
                pending.push_back(new_active);
            }
        }
        self.active_work = active;
        self.pending_work = pending;
        proof {
            lemma_same_links(pre_restore, *self, Set::empty());
        }
    }

    /// Runs `item` inline up to `budget` items when no earlier bulk work is queued (`0` = enqueue
    /// only), or appends `item` to `self.pending_work` and advances from the FIFO head so newly
    /// arrived work never overtakes already-queued work.
    pub(super) fn run_or_enqueue_work(&mut self, item: PendingWork, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.has_pending() {
            let ghost pre = *self;
            self.pending_work.push_back(item);
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            if budget > 0 {
                self.step_pending_work(budget);
            }
            return;
        }
        if budget == 0 {
            let ghost pre = *self;
            self.pending_work.push_back(item);
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let (rem, _consumed) = self.step_one_work(item, budget);
        if let Some(pending) = rem {
            let ghost pre = *self;
            self.active_work = Some(pending);
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
        }
    }

    /// Whether any bounded-step catalogue/tier work is currently active or queued.
    pub fn has_pending(&self) -> (res: bool)
        requires
            self.spec_inv(),
    {
        self.active_work.is_some() || !self.pending_work.is_empty()
    }

    /// Advances queued internal catalogue/tier work (`Learned`, `Listed`, `Catalogued`,
    /// `ForgetTier`, `Migrated`, `Loaded`) by at most `budget.max(1)` items in FIFO order,
    /// preserving `self.spec_inv()` across every call. Returns `true` iff more work remains queued.
    pub(crate) fn step_pending(&mut self, budget: usize) -> (more: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        self.step_pending_work(if budget == 0 { 1 } else { budget });
        self.try_launch();
        self.lend_due();
        self.has_pending()
    }

    pub(super) fn learned_budgeted(&mut self, learned: Learned, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let group = learned.group;
        let blocks = learned.blocks;
        if blocks.len() == 0 {
            return;
        }
        self.run_or_enqueue_work(PendingWork::LearnBlocks { group, blocks }, budget);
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
                    self.emit(Output::Reclaim(Reclaim { block, granted: false, group: None }));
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
        let block = stored.block;
        let demote = stored.demote;
        let mut none: Vec<(usize, usize)> = Vec::new();
        if demote {
            self.contexts.take(CtxInput::Demote { block });
            let drained = self.drain_contexts(RequestId(0), 0, 0, 0, &mut none);
            if !drained.reclaimed {
                self.emit(Output::Reclaim(Reclaim { block, granted: false, group: None }));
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
            let _ = self.drain_contexts(RequestId(0), 0, 0, 0, &mut none);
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

    /// The pool loaded tier blocks into a group: `Contexts` takes each (`Load`), bounded by
    /// `budget` per step via `PendingWork::LoadBlocks`; a request waiting for them is admitted
    /// once all blocks are loaded.
    pub(super) fn loaded_budgeted(&mut self, loaded: Loaded, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let request = loaded.request;
        let group = loaded.group;
        let blocks = loaded.blocks;
        if blocks.len() == 0 {
            match request {
                Some(request) => self.admit_waiting(request),
                None => {},
            }
            return;
        }
        self.run_or_enqueue_work(PendingWork::LoadBlocks { group, request, blocks }, budget);
    }

    /// The pool listed the shared blocks it holds in a group for a continuation waiting for
    /// them ([`List`]): the group's catalogue learns them ([`Self::learn`]), and the request is
    /// admitted then (or waits for the host tier's blocks that would let it start deeper,
    /// [`Load`]).
    pub(super) fn listed_budgeted(&mut self, listed: Listed, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let request = listed.request;
        let group = listed.group;
        let blocks = listed.blocks;
        let tiered = listed.tiered;
        if blocks.len() == 0 && tiered.len() == 0 {
            self.resume(request);
            return;
        }
        self.run_or_enqueue_work(
            PendingWork::LearnCatalogue {
                group,
                request: Some(request),
                blocks,
                tiered,
            },
            budget,
        );
    }

    pub(super) fn catalogued_budgeted(&mut self, catalogue: Catalogue, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let group = catalogue.group;
        let blocks = catalogue.blocks;
        let tiered = catalogue.tiered;
        if blocks.len() == 0 && tiered.len() == 0 {
            return;
        }
        self.run_or_enqueue_work(
            PendingWork::LearnCatalogue {
                group,
                request: None,
                blocks,
                tiered,
            },
            budget,
        );
    }

    /// Drops `digests` from the context layer's host tier when the underlying host region was
    /// detached or evicted.
    pub(super) fn forget_tier_budgeted(&mut self, digests: Vec<Key>, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if digests.len() == 0 {
            return;
        }
        self.run_or_enqueue_work(PendingWork::ForgetTier { digests }, budget);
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
        let drained = self.drain_contexts(RequestId(0), 0, 0, 0, &mut none);
        if !drained.reclaimed {
            self.emit(Output::Reclaim(Reclaim { block, granted: false, group: None }));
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

    /// Whether any live request currently has a pending handoff import (`O(1)` via the cached
    /// entry count).
    pub fn has_pending_imports(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_has_pending_imports(),
    {
        let res = self.pending_imports > 0;
        proof {
            reveal(spec_counts_inv);
            if res {
                crate::collections::lemma_seq_sum_pos(self.entries@, spec_pending_import_fn());
                let s = choose|s: int|
                    0 <= s < self.entries@.len()
                        && spec_pending_import_fn()(self.entries@[s]) > 0;
                assert(self.entries@[s] is Some);
            } else {
                assert forall|s: int| 0 <= s < self.entries@.len() implies !(
                    (#[trigger] self.entries@[s]) is Some
                    && self.entries@[s].unwrap().ended is None
                    && self.entries@[s].unwrap().handoff == Some(Handoff::Import)
                ) by {
                    crate::collections::lemma_seq_sum_at(
                        self.entries@,
                        s,
                        spec_pending_import_fn(),
                    );
                };
            }
        }
        res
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

    /// Records a shortage on `request`'s pending import: clears `import_submitted` and sets
    /// `shortage_wait = park` on `request` alone, leaving every other request's entry untouched.
    pub(super) fn import_short(&mut self, request: RequestId, park: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int|
                0 <= s < old(self).entries@.len()
                && (old(self).entries@[s] is None
                    || old(self).entries@[s].unwrap().id != request)
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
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
            e.import_submitted = false;
            e.shortage_wait = park;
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
        if self.pending_imports == 0 {
            return Vec::new();
        }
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
                        let swap = cur.2 > prev.2 || (cur.2 == prev.2 && cur.0.0 < prev.0.0);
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
        if self.ids.is_empty() {
            return (Vec::new(), Vec::new());
        }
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
