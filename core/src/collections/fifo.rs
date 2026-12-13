//! The verified FIFO queue (`FifoQueue<T>`).

use super::*;

verus! {

/// Amortized O(1) FIFO queue backed by `Vec<Option<T>>` with a moving `head` index.
///
/// Compacts automatically when empty or when `head >= 64 && head >= remaining`.
#[derive(Clone, Debug)]
pub struct FifoQueue<T> {
    slots: Vec<Option<T>>,
    head: usize,
}

impl<T> Default for FifoQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FifoQueue<T> {
    /// Every slot in `[head, slots.len())` holds `Some(_)`; every slot in `[0, head)` holds `None`.
    pub closed spec fn wf(&self) -> bool {
        &&& self.head <= self.slots@.len()
        &&& forall|i: int| 0 <= i < self.head ==> self.slots@[i].is_none()
        &&& forall|i: int| self.head <= i < self.slots@.len() ==> self.slots@[i].is_some()
    }

    /// Logical FIFO sequence of queued elements.
    pub closed spec fn view(&self) -> Seq<T> {
        if self.head <= self.slots@.len() {
            Seq::new(
                (self.slots@.len() - self.head) as nat,
                |i: int| self.slots@[self.head as int + i].unwrap(),
            )
        } else {
            Seq::empty()
        }
    }

    /// Creates an empty queue.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view() =~= Seq::empty(),
    {
        Self {
            slots: Vec::new(),
            head: 0,
        }
    }

    /// Number of queued elements.
    pub fn len(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.view().len(),
    {
        self.slots.len() - self.head
    }

    /// Whether the queue is empty.
    pub fn is_empty(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.view().len() == 0,
    {
        self.head == self.slots.len()
    }

    /// Pushes `value` to the back of the queue in O(1).
    pub fn push_back(&mut self, value: T)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() =~= old(self).view().push(value),
    {
        self.slots.push(Some(value));
        proof {
            let old_v = old(self).view();
            let new_v = final(self).view();
            assert(new_v.len() == old_v.len() + 1);
            assert forall|i: int| 0 <= i < new_v.len() implies
                new_v[i] == old_v.push(value)[i]
            by {
                if i < old_v.len() {
                    assert(final(self).slots@[final(self).head as int + i]
                        == old(self).slots@[old(self).head as int + i]);
                } else {
                    assert(final(self).slots@[final(self).head as int + i] == Some(value));
                }
            };
        }
    }

    /// Returns a reference to the oldest element at the front of the queue in O(1), if any.
    pub fn peek_front(&self) -> (res: Option<&T>)
        requires
            self.wf(),
        ensures
            self.view().len() == 0 ==> res.is_none(),
            self.view().len() > 0 ==> res == Some(&self.view()[0]),
    {
        if self.head == self.slots.len() {
            None
        } else {
            self.slots[self.head].as_ref()
        }
    }

    /// Returns a reference to the `i`-th element from the front of the queue in O(1), if any.
    pub fn get(&self, i: usize) -> (res: Option<&T>)
        requires
            self.wf(),
        ensures
            (i as int) >= self.view().len() ==> res.is_none(),
            (i as int) < self.view().len() ==> res == Some(&self.view()[i as int]),
    {
        if i >= self.slots.len() - self.head {
            None
        } else {
            self.slots[self.head + i].as_ref()
        }
    }

    /// Pops the oldest element from the front of the queue in amortized O(1).
    pub fn pop_front(&mut self) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).view().len() == 0 ==> res.is_none() && final(self).view() =~= Seq::empty(),
            old(self).view().len() > 0 ==> res == Some(old(self).view()[0])
                && final(self).view() =~= old(self).view().subrange(1, old(self).view().len() as int),
    {
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            return None;
        }
        let idx = self.head;
        let taken = self.slots[idx].take();
        self.head = idx + 1;
        let ghost post_seq = old(self).view().subrange(1, old(self).view().len() as int);
        proof {
            assert(taken == Some(old(self).view()[0]));
            assert(self.wf());
            assert(self.view() =~= post_seq);
        }
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            proof {
                assert(self.wf());
                assert(self.view() =~= post_seq);
            }
        } else if self.head >= 64 && self.head >= self.slots.len() - self.head {
            let remaining = self.slots.len() - self.head;
            let mut compacted: Vec<Option<T>> = Vec::with_capacity(remaining);
            let mut i = self.head;
            let ghost n = self.slots@.len();
            while i < self.slots.len()
                invariant
                    self.head <= i <= n,
                    self.slots@.len() == n,
                    compacted@.len() == i - self.head,
                    post_seq.len() == n - self.head,
                    forall|j: int| i <= j < n ==> (#[trigger] self.slots@[j]).is_some()
                        && self.slots@[j].unwrap() == post_seq[j - self.head],
                    forall|k: int| 0 <= k < compacted@.len() ==> (#[trigger] compacted@[k]).is_some()
                        && compacted@[k].unwrap() == post_seq[k],
                decreases n - i,
            {
                let ghost elem = self.slots@[i as int];
                let v = self.slots[i].take();
                compacted.push(v);
                proof {
                    assert(v == elem);
                    assert(v.is_some() && v.unwrap() == post_seq[i - self.head]);
                    assert forall|k: int| 0 <= k < compacted@.len() implies
                        (#[trigger] compacted@[k]).is_some() && compacted@[k].unwrap() == post_seq[k]
                    by {
                        if k == compacted@.len() - 1 {
                            assert(compacted@[k] == v);
                        }
                    };
                }
                i += 1;
            }
            self.slots = compacted;
            self.head = 0;
            proof {
                assert forall|k: int| 0 <= k < self.slots@.len() implies (#[trigger] self.slots@[k]).is_some() by {};
                assert(self.wf());
                assert(self.view() =~= post_seq);
            }
        }
        taken
    }

    /// Pops the newest element from the back of the queue in O(1).
    pub fn pop_back(&mut self) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).view().len() == 0 ==> res.is_none() && final(self).view() =~= Seq::empty(),
            old(self).view().len() > 0 ==> res == Some(old(self).view().last())
                && final(self).view() =~= old(self).view().drop_last(),
    {
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            return None;
        }
        let popped = self.slots.pop();
        let taken = match popped {
            Some(v) => v,
            None => None,
        };
        let ghost post_seq = old(self).view().drop_last();
        proof {
            assert(taken == Some(old(self).view().last()));
            assert(self.wf());
            assert(self.view() =~= post_seq);
        }
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            proof {
                assert(self.wf());
                assert(self.view() =~= post_seq);
            }
        }
        taken
    }

    /// Clears all queued elements.
    pub fn clear(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() =~= Seq::empty(),
    {
        self.slots.clear();
        self.head = 0;
    }
}

} // verus!

impl<T> FifoQueue<T> {
    /// Active raw slice of queued slots (`&slots[head..]`), where every entry is `Some(v)`.
    pub(crate) fn active_slice(&self) -> &[Option<T>] {
        &self.slots[self.head.min(self.slots.len())..]
    }

    /// Iterates over the queued values from the front.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.active_slice().iter().flatten()
    }
}

impl<T: PartialEq> PartialEq for FifoQueue<T> {
    /// Logical FIFO equality independent of internal `head` offset or compaction state.
    fn eq(&self, other: &Self) -> bool {
        self.active_slice().len() == other.active_slice().len() && self.iter().eq(other.iter())
    }
}

impl<T: Eq> Eq for FifoQueue<T> {}
