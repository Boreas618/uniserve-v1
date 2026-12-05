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
}

} // verus!
