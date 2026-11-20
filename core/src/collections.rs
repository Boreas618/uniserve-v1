//! Verified, zero-`external_body` fundamental collections for `uniserve-core`:
//! - [`FifoQueue<T>`]: amortized O(1) FIFO queue backed by `Vec<Option<T>>` with a moving read
//!   cursor, abstracted as `Seq<T>` (`view()`).
//! - [`VecMap<K, V>`]: `Vec<(K, V)>` unique-key associative map abstracted as `Map<K, V>`.
//! - [`VecSet<K>`]: `Vec<K>` duplicate-free set abstracted as `Set<K>`.
//!
//! Every operation is verified in place by Verus with zero `assume`, `admit`, or `external_body`,
//! and compiles identically with the workspace Rust toolchain.

use vstd::prelude::*;

verus! {

/// Amortized O(1) FIFO queue backed by `Vec<Option<T>>` with a moving `head` index.
///
/// Compacts automatically when empty or when `head >= 64 && head >= remaining`.
#[derive(Clone, Debug, PartialEq, Eq)]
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

/// Unique-key associative map over `Vec<(K, V)>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VecMap<K, V> {
    entries: Vec<(K, V)>,
}

impl<K, V> Default for VecMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> VecMap<K, V> {
    /// Structural invariant: keys in `entries` are pairwise distinct.
    pub closed spec fn wf(&self) -> bool {
        forall|i: int, j: int|
            0 <= i < self.entries@.len() && 0 <= j < self.entries@.len() && i != j
                ==> self.entries@[i].0 != self.entries@[j].0
    }

    /// Backing entry sequence.
    pub closed spec fn entries_spec(&self) -> Seq<(K, V)> {
        self.entries@
    }

    /// Key set.
    pub closed spec fn dom_spec(&self) -> Set<K> {
        self.entries@.map_values(|p: (K, V)| p.0).to_set()
    }

    /// Abstract mathematical map view.
    pub closed spec fn map_view(&self) -> Map<K, V> {
        Map::new(
            self.dom_spec(),
            |k: K| {
                let i = choose|i: int| 0 <= i < self.entries@.len() && self.entries@[i].0 == k;
                self.entries@[i].1
            },
        )
    }

    /// Creates an empty map.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.map_view() =~= Map::empty(),
            res.entries_spec().len() == 0,
    {
        let res = Self { entries: Vec::new() };
        proof {
            assert(res.dom_spec() =~= Set::empty());
            assert(res.map_view() =~= Map::empty());
        }
        res
    }

    /// Number of stored key-value entries.
    pub fn len(&self) -> (res: usize)
        ensures
            res as nat == self.entries_spec().len(),
    {
        self.entries.len()
    }

    /// Whether the map is empty.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.entries_spec().len() == 0,
    {
        self.entries.is_empty()
    }

    /// Slice view of stored entries.
    pub fn as_slice(&self) -> (res: &[(K, V)])
        ensures
            res@ == self.entries_spec(),
    {
        self.entries.as_slice()
    }

    /// Clears all entries.
    pub fn clear(&mut self)
        ensures
            final(self).wf(),
            final(self).map_view() =~= Map::empty(),
            final(self).entries_spec().len() == 0,
    {
        self.entries.clear();
        proof {
            assert(final(self).dom_spec() =~= Set::empty());
            assert(final(self).map_view() =~= Map::empty());
        }
    }
}

/// Unique-key set over `Vec<K>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VecSet<K> {
    items: Vec<K>,
}

impl<K> Default for VecSet<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> VecSet<K> {
    /// Structural invariant: elements are pairwise distinct.
    pub closed spec fn wf(&self) -> bool {
        forall|i: int, j: int|
            0 <= i < self.items@.len() && 0 <= j < self.items@.len() && i != j
                ==> self.items@[i] != self.items@[j]
    }

    /// Backing sequence.
    pub closed spec fn items_spec(&self) -> Seq<K> {
        self.items@
    }

    /// Abstract mathematical set view.
    pub closed spec fn set_view(&self) -> Set<K> {
        self.items@.to_set()
    }

    /// Creates an empty set.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.set_view() =~= Set::empty(),
            res.items_spec().len() == 0,
    {
        let res = Self { items: Vec::new() };
        proof {
            assert(res.set_view() =~= Set::empty());
        }
        res
    }

    /// Number of stored elements.
    pub fn len(&self) -> (res: usize)
        ensures
            res as nat == self.items_spec().len(),
    {
        self.items.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.items_spec().len() == 0,
    {
        self.items.is_empty()
    }

    /// Slice view of stored elements.
    pub fn as_slice(&self) -> (res: &[K])
        ensures
            res@ == self.items_spec(),
    {
        self.items.as_slice()
    }

    /// Clears all elements.
    pub fn clear(&mut self)
        ensures
            final(self).wf(),
            final(self).set_view() =~= Set::empty(),
            final(self).items_spec().len() == 0,
    {
        self.items.clear();
        proof {
            assert(final(self).set_view() =~= Set::empty());
        }
    }
}

} // verus!
