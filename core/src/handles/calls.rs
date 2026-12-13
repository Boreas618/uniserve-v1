//! The call frames: ending a call or its last lend, nesting and unnesting calls, reborrowing
//! and inheriting objects across frames, and the table's size.

// The table's imports, types and specification views.
use super::*;

verus! {

impl<T> Handles<T> {
    /// Frees the last handle of the lent list.
    pub(super) fn end_last(&mut self)
        requires
            old(self).wf(),
            old(self).lent@.len() > 0,
        ensures
            final(self).wf(),
            final(self).depth == old(self).depth,
            final(self).next == old(self).next,
            final(self).lent@ == old(self).lent@.drop_last(),
            old(self).view_map().dom().contains(old(self).lent@.last()),
            old(self).view_map()[old(self).lent@.last()].term == Lifetime::Call,
            final(self).view_map() =~= old(self).view_map().remove(old(self).lent@.last()),
            final(self).stale(old(self).lent@.last()),
            forall|h: Handle| old(self).stale(h) && spec_number(h) != spec_number(old(self).lent@.last())
                ==> final(self).stale(h),
            final(self).slots@.len() == old(self).slots@.len(),
            1 <= spec_number(old(self).lent@.last()) <= old(self).slots@.len(),
            old(self).slots@[spec_number(old(self).lent@.last()) - 1].is_some(),
            final(self).slots@ == old(self).slots@.update(spec_number(old(self).lent@.last()) - 1, None),
            old(self).reachable(final(self)),
    {
        let ghost last = self.lent@.last();
        let handle = match self.lent.pop() {
            Some(h) => h,
            None => {
                proof { assert(false); }
                return;
            }
        };
        proof {
            old(self).lemma_view_map_dom();
            assert(old(self).lent@[old(self).lent@.len() - 1] == handle);
        }
        let idx = match self.index_of(handle) {
            Some(idx) => idx,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let _ = self.remove_slot(idx);
        proof {
            let at = old(self).lent@.len() - 1;
            assert(old(self).lent@.remove(at) =~= old(self).lent@.drop_last());
            old(self).lemma_removed(self, handle, at);
            old(self).lemma_free_abstraction(self, idx as int);
        }
    }

    /// Ends every handle lent for the call that returned, and every nested call with it, and
    /// keeps every handle of another term.
    pub fn end_call(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).lent_len() == 0,
            final(self).spec_depth() == 0,
            final(self).spec_next() == old(self).spec_next(),
            // No handle lent for a call remains.
            forall|h: Handle| final(self).view_map().dom().contains(h) ==>
                final(self).view_map()[h].term != Lifetime::Call,
            // Every handle lent for a call ended, and is recognised as stale.
            forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term == Lifetime::Call ==>
                    !final(self).view_map().dom().contains(h) && final(self).stale(h),
            // Every handle of another term is preserved unchanged.
            forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term != Lifetime::Call ==>
                    final(self).view_map().dom().contains(h)
                    && final(self).view_map()[h] == old(self).view_map()[h],
            // No new handle appeared.
            forall|h: Handle| final(self).view_map().dom().contains(h) ==>
                old(self).view_map().dom().contains(h),
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_view_map_dom();
            old(self).lemma_reachable_refl();
        }
        let mut more = self.lent.len() > 0;
        while more
            invariant
                old(self).wf(),
                self.wf(),
                old(self).reachable(self),
                self.depth == old(self).depth,
                self.next == old(self).next,
                self.slots@.len() == old(self).slots@.len(),
                more == (self.lent@.len() > 0),
                forall|h: Handle| #[trigger] self.view_map().dom().contains(h) ==>
                    old(self).view_map().dom().contains(h)
                    && self.view_map()[h] == old(self).view_map()[h],
                forall|h: Handle|
                    old(self).view_map().dom().contains(h) && old(self).view_map()[h].term != Lifetime::Call ==>
                        #[trigger] self.view_map().dom().contains(h),
                forall|h: Handle|
                    old(self).view_map().dom().contains(h) && !self.view_map().dom().contains(h) ==>
                        #[trigger] self.stale(h) && self.slots@[spec_number(h) - 1].is_none(),
            decreases self.lent@.len(),
        {
            let ghost before = *self;
            self.end_last();
            proof {
                before.lemma_view_map_dom();
                old(self).lemma_reachable_trans(&before, self);
                assert forall|h: Handle|
                    old(self).view_map().dom().contains(h) && !self.view_map().dom().contains(h) implies
                        #[trigger] self.stale(h) && self.slots@[spec_number(h) - 1].is_none() by {
                    let last = before.lent@.last();
                    if before.view_map().dom().contains(h) {
                        assert(h == last);
                    } else {
                        assert(before.stale(h));
                        assert(before.slots@[spec_number(h) - 1].is_none());
                        assert(before.slots@[spec_number(last) - 1].is_some());
                        assert(spec_number(h) != spec_number(last));
                        assert(self.slots@[spec_number(h) - 1] == before.slots@[spec_number(h) - 1]);
                    }
                };
            }
            more = self.lent.len() > 0;
        }
        // Every call has returned: no frame is deeper than none.
        let ghost ended = *self;
        self.depth = 0;
        proof {
            ended.lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert(self.view_map() =~= ended.view_map());
            ended.lemma_same_abstraction(self);
            old(self).lemma_reachable_trans(&ended, self);
            assert forall|h: Handle| self.view_map().dom().contains(h) implies
                self.view_map()[h].term != Lifetime::Call
            by {
                if self.view_map()[h].term == Lifetime::Call {
                    assert(ended.lent@.contains(h));
                }
            };
            assert(self.lent_wf());
            assert(self.loan_wf());
            assert forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term == Lifetime::Call
                    implies !self.view_map().dom().contains(h) && self.stale(h) by {
                if self.view_map().dom().contains(h) {
                    assert(ended.view_map().dom().contains(h));
                    assert(ended.view_map()[h] == old(self).view_map()[h]);
                    assert(ended.lent@.contains(h));
                }
                assert(!ended.view_map().dom().contains(h));
                assert(ended.stale(h));
            };
            assert forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term != Lifetime::Call
                    implies self.view_map().dom().contains(h)
                    && self.view_map()[h] == old(self).view_map()[h]
            by {
                assert(self.view_map().dom().contains(h));
            };
        }
    }

    /// Begins a call into this instance nested in the call in progress (another instance's call
    /// into it): what is lent from now on ends when it returns ([`Handles::unnest`]).
    pub fn nest(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view_map() == old(self).view_map(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            final(self).spec_depth() as int == if old(self).spec_depth() == u32::MAX {
                u32::MAX as int
            } else {
                old(self).spec_depth() + 1
            },
    {
        if self.depth < u32::MAX {
            self.depth = self.depth + 1;
        }
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert(self.view_map() =~= old(self).view_map());
            old(self).lemma_same_abstraction(self);
        }
    }

    /// Ends the innermost nested call ([`Handles::nest`]): every handle lent for it ends; handles
    /// lent for the calls around it stay.
    pub fn unnest(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_next() == old(self).spec_next(),
            final(self).spec_depth() as int == if old(self).spec_depth() == 0 {
                0
            } else {
                old(self).spec_depth() - 1
            },
            // What stays is unchanged, and no handle appears.
            forall|h: Handle| #[trigger] final(self).view_map().dom().contains(h) ==>
                old(self).view_map().dom().contains(h)
                && final(self).view_map()[h] == old(self).view_map()[h],
            // What ends is exactly what was lent for the innermost call, and it is stale.
            forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) ==> (
                !final(self).view_map().dom().contains(h) <==> (
                    old(self).spec_depth() > 0
                    && old(self).view_map()[h].term == Lifetime::Call
                    && old(self).view_map()[h].frame == old(self).spec_depth()
                )
            ),
            forall|h: Handle| old(self).view_map().dom().contains(h)
                && !final(self).view_map().dom().contains(h) ==> #[trigger] final(self).stale(h),
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        if self.depth == 0 {
            return;
        }
        let depth = self.depth;
        proof {
            old(self).lemma_view_map_dom();
        }
        let mut more = self.lent.len() > 0;
        if more {
            more = self.frame_of_last() == depth;
        }
        while more
            invariant
                self.wf(),
                self.depth == depth,
                self.next == old(self).next,
                depth > 0,
                depth == old(self).depth,
                more ==> self.lent@.len() > 0 && self.view_map()[self.lent@.last()].frame == depth,
                !more ==> self.lent@.len() == 0 || self.view_map()[self.lent@.last()].frame != depth,
                forall|h: Handle| #[trigger] self.view_map().dom().contains(h) ==>
                    old(self).view_map().dom().contains(h)
                    && self.view_map()[h] == old(self).view_map()[h],
                self.slots@.len() == old(self).slots@.len(),
                old(self).wf(),
                old(self).reachable(self),
                forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h)
                    && !self.view_map().dom().contains(h) ==>
                        old(self).view_map()[h].term == Lifetime::Call
                        && old(self).view_map()[h].frame == depth
                        && self.stale(h)
                        && self.slots@[spec_number(h) - 1].is_none(),
            decreases self.lent@.len(),
        {
            let ghost before = *self;
            self.end_last();
            proof {
                before.lemma_view_map_dom();
                old(self).lemma_reachable_trans(&before, self);
                assert forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h)
                    && !self.view_map().dom().contains(h) implies
                        old(self).view_map()[h].term == Lifetime::Call
                        && old(self).view_map()[h].frame == depth
                        && self.stale(h)
                        && self.slots@[spec_number(h) - 1].is_none()
                by {
                    if before.view_map().dom().contains(h) {
                        assert(h == before.lent@.last());
                    } else {
                        assert(spec_number(h) != spec_number(before.lent@.last()));
                    }
                };
            }
            more = self.lent.len() > 0;
            if more {
                more = self.frame_of_last() == depth;
            }
        }
        // The frames left are below the ended one: the last is, and none is above the last.
        let ghost ended = *self;
        self.depth = depth - 1;
        proof {
            ended.lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert(self.view_map() =~= ended.view_map());
            ended.lemma_same_abstraction(self);
            old(self).lemma_reachable_trans(&ended, self);
            let m = self.view_map();
            assert forall|k: int| 0 <= k < self.lent@.len() implies
                m[#[trigger] self.lent@[k]].frame <= self.depth by {
                let last = self.lent@.len() - 1;
                assert(m[self.lent@[k]].frame <= m[self.lent@[last]].frame);
                assert(m[self.lent@[last]].frame <= depth);
                assert(m[self.lent@[last]].frame != depth);
            };
            assert(self.lent_wf());
            assert(self.loan_wf());
            assert forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) implies (
                !self.view_map().dom().contains(h) <==> (
                    old(self).depth > 0
                    && old(self).view_map()[h].term == Lifetime::Call
                    && old(self).view_map()[h].frame == old(self).depth
                )
            ) by {
                if self.view_map().dom().contains(h) && old(self).view_map()[h].term == Lifetime::Call {
                    assert(self.view_map()[h].term == Lifetime::Call);
                    assert(self.lent@.contains(h));
                    let k = choose|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == h;
                    assert(m[self.lent@[k]].frame <= self.depth);
                }
            };
            assert forall|h: Handle| old(self).view_map().dom().contains(h)
                && !self.view_map().dom().contains(h) implies #[trigger] self.stale(h) by {
                assert(ended.stale(h));
            };
        }
    }

    /// The frame of the last handle of the lent list.
    pub(super) fn frame_of_last(&self) -> (frame: u32)
        requires
            self.wf(),
            self.lent@.len() > 0,
        ensures
            frame == self.view_map()[self.lent@.last()].frame,
    {
        let handle = self.lent[self.lent.len() - 1];
        proof {
            assert(self.lent@[self.lent@.len() - 1] == handle);
        }
        match self.index_of(handle) {
            Some(idx) => match &self.slots[idx] {
                Some(entry) => entry.frame,
                None => 0,
            },
            None => {
                proof { assert(false); }
                0
            }
        }
    }

    /// Lends on the object `handle` names for the instance to another instance's call: the
    /// object leaves the entry (`placeholder` takes its place) and is returned with what the
    /// handle names, for the base to lend it to the callee with `access`; until
    /// [`Handles::inherit`] the handle stays named but reaches nothing, and the instance's loan
    /// of it has returned.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches; [`Fault::ReadOnly`] when `access` writes an object the handle only reads.
    pub fn reborrow(&mut self, handle: Handle, access: Access, mut placeholder: T) -> (res: Result<
        (T, HandleInfo),
        Fault,
    >)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok((object, info)) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& access_allows(old_e.access, access)
                    &&& object == old_e.object
                    &&& info == HandleInfo { interface: old_e.interface, extent: old_e.extent, access: old_e.access, term: old_e.term }
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object: placeholder, reborrowed: true, ..old_e },
                    )
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                },
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        let info = match &self.slots[idx] {
            Some(entry) => HandleInfo {
                interface: entry.interface,
                extent: entry.extent,
                access: entry.access,
                term: entry.term,
            },
            None => vstd::pervasive::unreached(),
        };
        if access_lt(info.access, access) {
            return Err(Fault::ReadOnly(handle));
        }
        if let Some(entry) = &mut self.slots[idx] {
            core::mem::swap(&mut entry.object, &mut placeholder);
            entry.reborrowed = true;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
            // The instance's loan of it returns.
            old(self).lemma_free_abstraction(self, idx as int);
        }
        Ok((placeholder, info))
    }

    /// Whether [`Handles::inherit`] can accept an object back into `handle`: the handle names
    /// a currently reborrowed entry and a loan generation remains available.
    pub fn can_inherit(&self, handle: Handle) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> (
                self.view_map().dom().contains(handle)
                && self.view_map()[handle].reborrowed
                && self.spec_next() < u64::MAX
            ),
    {
        if self.next == u64::MAX {
            return false;
        }
        match self.index_of(handle) {
            Some(idx) => match &self.slots[idx] {
                Some(entry) => entry.reborrowed,
                None => false,
            },
            None => false,
        }
    }

    /// Gives back to the entry `handle` names the object [`Handles::reborrow`] reborrowed, once the
    /// callee's call returned it: the handle reaches it again, as a loan of a new generation, and
    /// the placeholder is returned.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names no reborrowed entry, [`Fault::Full`] when no
    /// generation is left; `object` is dropped and the entry stays reborrowed.
    pub fn inherit(&mut self, handle: Handle, mut object: T) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(_) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).view_map().dom().contains(handle)
                    &&& old_e.reborrowed
                    &&& final(self).spec_next() == old(self).spec_next() + 1
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object, reborrowed: false, loan: old(self).spec_next(), ..old_e },
                    )
                }
                Err(_) => {
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                },
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.index_of(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        let away = match &self.slots[idx] {
            Some(entry) => entry.reborrowed,
            None => false,
        };
        if !away {
            return Err(Fault::NoHandle(handle));
        }
        if self.next == u64::MAX {
            return Err(Fault::Full);
        }
        let loan = self.next;
        self.next = self.next + 1;
        if let Some(entry) = &mut self.slots[idx] {
            core::mem::swap(&mut entry.object, &mut object);
            entry.reborrowed = false;
            entry.loan = loan;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
            // The instance is lent it again, under a new loan.
            old(self).lemma_lend_abstraction(self, idx as int);
        }
        Ok(object)
    }

    /// How many handles name an object, reborrowed or not.
    pub fn len(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as int == self.view_map().dom().len(),
    {
        proof {
            self.lemma_len_relation();
        }
        self.slots.len() - self.free.len()
    }

    /// Whether no handle names an object.
    pub fn is_empty(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.view_map().dom().is_empty(),
    {
        self.len() == 0
    }
}

} // verus!
