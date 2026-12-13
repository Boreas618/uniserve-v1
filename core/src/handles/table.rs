//! The table's slots: inserting and removing an entry, and finding a handle's slot or the
//! fault that refuses it.

// The table's imports, types and specification views.
use super::*;

verus! {

impl<T> Handles<T> {
    /// Inserts an entry, reusing a freed slot at its generation or extending `slots`.
    /// When `entry.term == Lifetime::Call`, the caller pushes the returned handle to `self.lent`.
    pub(super) fn insert_slot(&mut self, entry: Entry<T>) -> (handle: Handle)
        requires
            old(self).slots_bounded(),
            old(self).free_wf(),
            old(self).has_room(),
        ensures
            final(self).slots_bounded(),
            final(self).free_wf(),
            handle != 0,
            !old(self).view_map().dom().contains(handle),
            final(self).view_map() =~= old(self).view_map().insert(handle, entry),
            final(self).lent@ == old(self).lent@,
            final(self).depth == old(self).depth,
            final(self).next == old(self).next,
            old(self).free@.len() > 0 ==> {
                &&& final(self).slots@.len() == old(self).slots@.len()
                &&& final(self).generations@ == old(self).generations@
                &&& 1 <= spec_number(handle) <= old(self).slots@.len()
                &&& old(self).slots@[spec_number(handle) - 1].is_none()
                &&& final(self).slots@ == old(self).slots@.update(spec_number(handle) - 1, Some(entry))
            },
            old(self).free@.len() == 0 ==> {
                &&& final(self).slots@ == old(self).slots@.push(Some(entry))
                &&& final(self).generations@ == old(self).generations@.push(0)
                &&& spec_number(handle) == final(self).slots@.len()
            },
            forall|h: Handle| old(self).stale(h) ==> final(self).stale(h),
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        match self.free.pop() {
            Some(number) => {
                proof {
                    let k = old(self).free@.len() - 1;
                    assert(old(self).free@[k] == number);
                    assert(1 <= number as int <= old(self).slots@.len());
                    assert(old(self).slots@[number as int - 1].is_none());
                }
                let idx = number as usize - 1;
                let ghost entry_ghost = entry;
                self.slots.set(idx, Some(entry));
                let handle = handle_from(number, self.generations[idx]);
                proof {
                    self.lemma_view_map_dom();
                    self.lemma_handle_at(idx as int);
                    assert(handle == self.handle_at(idx as int));
                    assert forall|j: int|
                        0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none()
                    implies
                        exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (j + 1) as u32
                    by {
                        assert(j != idx as int);
                        assert(old(self).slots@[j].is_none());
                        let k = choose|k: int|
                            0 <= k < old(self).free@.len() && old(self).free@[k] == (j + 1) as u32;
                        assert(old(self).free@[k] != number);
                        assert(k < self.free@.len());
                        assert(self.free@[k] == (j + 1) as u32);
                    };
                    assert(self.free_wf());
                    assert(!old(self).valid_handle(handle));
                    assert forall|h: Handle| self.valid_handle(h) <==> (old(self).valid_handle(h) || h == handle) by {
                        if spec_number(h) == number && spec_generation(h) == self.generations@[idx as int] {
                            assert(h == handle);
                        }
                    };
                    assert forall|h: Handle| old(self).valid_handle(h) implies self.get_entry(h) == old(self).get_entry(h) by {
                        assert(spec_number(h) != number);
                    };
                    assert(self.view_map() =~= old(self).view_map().insert(handle, entry_ghost));
                    assert(self.slots@ =~= old(self).slots@.update(spec_number(handle) - 1, Some(entry_ghost)));
                }
                handle
            }
            None => {
                let ghost entry_ghost = entry;
                self.slots.push(Some(entry));
                self.generations.push(0);
                let number = self.slots.len() as u32;
                let handle = handle_from(number, 0);
                proof {
                    self.lemma_view_map_dom();
                    let idx = number as int - 1;
                    self.lemma_handle_at(idx);
                    assert(handle == self.handle_at(idx));
                    assert(self.free@.len() == 0);
                    assert forall|j: int|
                        0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none()
                    implies
                        exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (j + 1) as u32
                    by {
                        assert(j < old(self).slots@.len());
                        assert(old(self).slots@[j].is_none());
                        let k = choose|k: int|
                            0 <= k < old(self).free@.len() && old(self).free@[k] == (j + 1) as u32;
                        assert(false);
                    };
                    assert(self.free_wf());
                    assert(self.slots_bounded());
                    assert(!old(self).valid_handle(handle));
                    assert forall|h: Handle| self.valid_handle(h) <==> (old(self).valid_handle(h) || h == handle) by {
                        if spec_number(h) == number && spec_generation(h) == 0 {
                            assert(h == handle);
                        }
                    };
                    assert forall|h: Handle| old(self).valid_handle(h) implies self.get_entry(h) == old(self).get_entry(h) by {
                        assert(spec_number(h) != number);
                    };
                    assert(self.view_map() =~= old(self).view_map().insert(handle, entry_ghost));
                    assert forall|h: Handle| old(self).stale(h) implies self.stale(h) by {
                        assert(spec_number(h) as int - 1 < old(self).slots@.len());
                    };
                }
                handle
            }
        }
    }

    /// Frees slot `idx`: its entry leaves the table, and its generation advances so the handle
    /// that named it names nothing and is recognised as stale.
    pub(super) fn remove_slot(&mut self, idx: usize) -> (entry: Entry<T>)
        requires
            old(self).slots_bounded(),
            old(self).free_wf(),
            idx < old(self).slots@.len(),
            old(self).slots@[idx as int].is_some(),
        ensures
            final(self).slots_bounded(),
            final(self).free_wf(),
            entry == old(self).slots@[idx as int].unwrap(),
            old(self).view_map().dom().contains(old(self).handle_at(idx as int)),
            old(self).view_map()[old(self).handle_at(idx as int)] == entry,
            final(self).view_map() =~= old(self).view_map().remove(old(self).handle_at(idx as int)),
            final(self).lent@ == old(self).lent@,
            final(self).depth == old(self).depth,
            final(self).next == old(self).next,
            final(self).slots@ == old(self).slots@.update(idx as int, None),
            final(self).stale(old(self).handle_at(idx as int)),
            forall|h: Handle| old(self).stale(h) && spec_number(h) as int != idx + 1
                ==> final(self).stale(h),
    {
        proof {
            old(self).lemma_view_map_dom();
            old(self).lemma_handle_at(idx as int);
        }
        let removed = self.slots[idx].take();
        let generation = self.generations[idx];
        self.generations.set(idx, next_generation(generation));
        self.free.push((idx + 1) as u32);
        let entry = match removed {
            Some(entry) => entry,
            None => vstd::pervasive::unreached(),
        };
        proof {
            let handle = old(self).handle_at(idx as int);
            self.lemma_view_map_dom();
            assert(self.slots@.len() == old(self).slots@.len());
            assert(self.slots@[idx as int].is_none());
            assert(self.slots_bounded());
            assert forall|k: int| 0 <= k < old(self).free@.len() implies old(self).free@[k] != (idx + 1) as u32 by {
                assert(old(self).slots@[old(self).free@[k] as int - 1].is_none());
            };
            assert forall|j: int|
                0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none()
            implies
                exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (j + 1) as u32
            by {
                if j == idx as int {
                    assert(self.free@[self.free@.len() - 1] == (idx + 1) as u32);
                } else {
                    assert(old(self).slots@[j].is_none());
                    let k = choose|k: int|
                        0 <= k < old(self).free@.len() && old(self).free@[k] == (j + 1) as u32;
                    assert(self.free@[k] == (j + 1) as u32);
                }
            };
            assert(self.free_wf());
            assert forall|h: Handle| self.valid_handle(h) <==> (old(self).valid_handle(h) && h != handle) by {
                if old(self).valid_handle(h) && spec_number(h) as int == idx + 1 {
                    assert(h == handle);
                }
            };
            assert forall|h: Handle| self.valid_handle(h) implies self.get_entry(h) == old(self).get_entry(h) by {};
            assert(self.view_map() =~= old(self).view_map().remove(handle));
            assert(self.slots@ =~= old(self).slots@.update(idx as int, None));
            assert(self.stale(handle));
        }
        entry
    }

    /// The slot of the live entry `handle` names, reborrowed or not.
    pub(super) fn index_of(&self, handle: Handle) -> (res: Option<usize>)
        requires
            self.slots_bounded(),
        ensures
            match res {
                Some(idx) => {
                    &&& self.view_map().dom().contains(handle)
                    &&& idx as int == spec_number(handle) as int - 1
                    &&& idx < self.slots@.len()
                    &&& self.slots@[idx as int].is_some()
                    &&& handle == self.handle_at(idx as int)
                    &&& self.view_map()[handle] == self.slots@[idx as int].unwrap()
                }
                None => !self.view_map().dom().contains(handle),
            },
    {
        proof {
            self.lemma_view_map_dom();
        }
        let number = number_of(handle);
        if number == 0 || number as usize > self.slots.len() {
            return None;
        }
        let idx = number as usize - 1;
        if self.slots[idx].is_none() || self.generations[idx] != generation_of(handle) {
            return None;
        }
        proof {
            self.lemma_handle_at(idx as int);
        }
        Some(idx)
    }

    /// The slot of the entry `handle` names for the instance: live and not reborrowed; otherwise why
    /// the handle reaches nothing.
    pub(super) fn visible_index(&self, handle: Handle) -> (res: Result<usize, Fault>)
        requires
            self.slots_bounded(),
        ensures
            match res {
                Ok(idx) => {
                    &&& self.visible(handle)
                    &&& idx as int == spec_number(handle) as int - 1
                    &&& idx < self.slots@.len()
                    &&& self.slots@[idx as int].is_some()
                    &&& handle == self.handle_at(idx as int)
                    &&& self.view_map()[handle] == self.slots@[idx as int].unwrap()
                }
                Err(fault) => self.failed_lookup(handle, fault),
            },
    {
        proof {
            self.lemma_view_map_dom();
        }
        let number = number_of(handle);
        if number == 0 || number as usize > self.slots.len() {
            return Err(Fault::NoHandle(handle));
        }
        let idx = number as usize - 1;
        if self.generations[idx] != generation_of(handle) {
            return Err(Fault::Stale(handle));
        }
        proof {
            self.lemma_handle_at(idx as int);
        }
        let reached = match &self.slots[idx] {
            Some(entry) => !entry.reborrowed,
            None => false,
        };
        if !reached {
            return Err(Fault::NoHandle(handle));
        }
        Ok(idx)
    }

    /// The entry `handle` names for the instance.
    pub(super) fn entry(&self, handle: Handle) -> (res: Result<&Entry<T>, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(e) => self.visible(handle) && *e == self.view_map()[handle],
                Err(fault) => self.failed_lookup(handle, fault),
            },
    {
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        match &self.slots[idx] {
            Some(entry) => Ok(entry),
            None => vstd::pervasive::unreached(),
        }
    }
}

} // verus!
