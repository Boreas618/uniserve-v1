//! The handles of one instance: every object of the base a package can reach.
//!
//! A package names an object of the base by a handle. It holds a handle only because the call in
//! progress lent it one, or because it made the object itself. Each entry records the interface
//! the object is of, what the holder may do with it, and how long the handle lasts. The registry
//! checks all three before a call reaches the object's implementation, so a package reaches
//! nothing it was not lent and writes nothing it was lent to read.
//!
//! Verified in place with Verus (zero `assume`, `admit`, `external_body`, or `unsafe`) against
//! the 1-to-1 TLA+ specification of `Registry.tla` handle actions and safety properties R1 and R2.

// Verus does not support `?` propagation or `if let ... && ...` chains inside `verus!`.
#![allow(clippy::question_mark, clippy::collapsible_if)]

use core::cmp::Ordering;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use crate::fault::Fault;

verus! {

/// The name of an object in one instance's table. `0` names nothing.
pub type Handle = u32;

/// What the holder of a handle may do with its object: the `&T` and the `&mut T` of the function
/// that lent it. Writing includes reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// How long a handle names its object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// Lent for the call in progress: it ends when the call returns.
    Lent,
    /// The package's own (a tensor `open` made, a compiled module): it ends when the package
    /// releases it or its instance ends.
    Owned,
}

/// One live handle slot entry.
#[derive(Debug)]
pub struct Entry<T> {
    pub object: T,
    /// The name of the interface whose functions take this object.
    pub interface: &'static str,
    pub access: Access,
    pub hold: Hold,
}

/// Spec predicate: `held` permits a request requiring `required` (`Registry.tla` `AccessAllows`).
pub open spec fn access_allows(held: Access, required: Access) -> bool {
    match (held, required) {
        (Access::Read, Access::Write) => false,
        _ => true,
    }
}

/// Executable check matching `!access_allows(held, required)`.
pub fn access_lt(held: Access, required: Access) -> (res: bool)
    ensures
        res == !access_allows(held, required),
{
    matches!((held, required), (Access::Read, Access::Write))
}

/// The objects one instance names.
#[derive(Debug)]
pub struct Handles<T> {
    /// `slots[handle - 1]` is the entry `handle` names.
    slots: Vec<Option<Entry<T>>>,
    /// Handles that name nothing and may be given again.
    free: Vec<Handle>,
    /// The handles lent for the call in progress.
    lent: Vec<Handle>,
}

/// The sequence of handle numbers `[1, 2, ..., n]`.
pub open spec fn handle_seq(n: nat) -> Seq<Handle> {
    Seq::new(n, |i: int| (i + 1) as Handle)
}

/// The finite set of all handle numbers `{1, ..., n}`.
pub open spec fn handle_range(n: nat) -> Set<Handle> {
    handle_seq(n).to_set()
}

proof fn lemma_no_dup_seq_to_set_len(s: Seq<Handle>)
    requires
        forall|i: int, j: int|
            0 <= i < s.len() && 0 <= j < s.len() && i != j ==> s[i] != s[j],
    ensures
        s.to_set().len() == s.len(),
    decreases s.len(),
{
    if s.len() == 0 {
        assert(s.to_set() =~= Set::<Handle>::empty());
    } else {
        let prefix = s.drop_last();
        let last = s.last();
        lemma_no_dup_seq_to_set_len(prefix);
        assert(!prefix.to_set().contains(last)) by {
            if prefix.to_set().contains(last) {
                let idx = choose|k: int| 0 <= k < prefix.len() && prefix[k] == last;
                assert(s[idx] == s[s.len() - 1]);
            }
        };
        assert(s.to_set() =~= prefix.to_set().insert(last)) by {
            assert forall|x: Handle|
                s.to_set().contains(x) <==> prefix.to_set().insert(last).contains(x)
            by {
                if s.to_set().contains(x) {
                    let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
                    if k == s.len() - 1 {
                        assert(x == last);
                    } else {
                        assert(prefix[k] == x);
                    }
                }
                if prefix.to_set().insert(last).contains(x) {
                    if x == last {
                        assert(s[s.len() - 1] == x);
                    } else {
                        let k = choose|k: int| 0 <= k < prefix.len() && prefix[k] == x;
                        assert(s[k] == x);
                    }
                }
            };
        };
    }
}

proof fn lemma_handle_range_spec(n: nat)
    requires
        n <= u32::MAX as nat,
    ensures
        forall|h: Handle| #[trigger] handle_range(n).contains(h) <==> 1 <= h as int <= n as int,
        handle_range(n).len() == n,
{
    let s = handle_seq(n);
    assert forall|i: int, j: int|
        0 <= i < s.len() && 0 <= j < s.len() && i != j
    implies s[i] != s[j] by {
        assert(s[i] == (i + 1) as Handle);
        assert(s[j] == (j + 1) as Handle);
    };
    lemma_no_dup_seq_to_set_len(s);
    assert forall|h: Handle| #[trigger] handle_range(n).contains(h) <==> 1 <= h as int <= n as int by {
        if handle_range(n).contains(h) {
            let k = choose|k: int| 0 <= k < s.len() && s[k] == h;
            assert(h == (k + 1) as Handle);
        }
        if 1 <= h as int <= n as int {
            let k = h as int - 1;
            assert(0 <= k < s.len());
            assert(s[k] == h);
        }
    };
}

impl<T> Default for Handles<T> {
    fn default() -> (res: Self)
        ensures
            res.wf(),
            res.view_map() =~= Map::empty(),
            res.lent_len() == 0,
    {
        Self::new()
    }
}

impl<T> Handles<T> {
    /// Table slot count fits in `u32::MAX` so every slot index maps to a non-zero `Handle`.
    pub closed spec fn slots_bounded(&self) -> bool {
        self.slots@.len() <= u32::MAX as int
    }

    /// Capacity precondition for inserting a new handle: either a free slot exists or `slots` can grow.
    pub closed spec fn has_room(&self) -> bool {
        self.free@.len() > 0 || self.slots@.len() < u32::MAX as int
    }

    /// Number of currently tracked lent handles.
    pub closed spec fn lent_len(&self) -> nat {
        self.lent@.len()
    }

    /// Bidirectional structural consistency between `slots` (`None`) and `free` (duplicate-free).
    pub closed spec fn free_wf(&self) -> bool {
        &&& forall|k: int| 0 <= k < self.free@.len() ==> {
            let h = #[trigger] self.free@[k];
            &&& 1 <= h as int <= self.slots@.len()
            &&& self.slots@[h as int - 1].is_none()
        }
        &&& forall|i: int, j: int|
            0 <= i < self.free@.len() && 0 <= j < self.free@.len() && i != j ==>
                self.free@[i] != self.free@[j]
        &&& forall|idx: int|
            0 <= idx < self.slots@.len() && (#[trigger] self.slots@[idx]).is_none() ==>
                exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (idx + 1) as Handle
    }

    /// Bidirectional structural consistency between `slots` (`Hold::Lent`) and `lent` (duplicate-free).
    pub closed spec fn lent_wf(&self) -> bool {
        &&& forall|k: int| 0 <= k < self.lent@.len() ==> {
            let h = #[trigger] self.lent@[k];
            &&& 1 <= h as int <= self.slots@.len()
            &&& match self.slots@[h as int - 1] {
                Some(e) => e.hold == Hold::Lent,
                None => false,
            }
        }
        &&& forall|i: int, j: int|
            0 <= i < self.lent@.len() && 0 <= j < self.lent@.len() && i != j ==>
                self.lent@[i] != self.lent@[j]
        &&& forall|idx: int| 0 <= idx < self.slots@.len() ==>
            match #[trigger] self.slots@[idx] {
                Some(e) => e.hold == Hold::Lent ==>
                    exists|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == (idx + 1) as Handle,
                None => true,
            }
    }

    /// Inductive structural invariant of `Handles<T>`.
    pub closed spec fn wf(&self) -> bool {
        &&& self.slots_bounded()
        &&& self.free_wf()
        &&& self.lent_wf()
    }

    /// Whether `h` names a live entry in `slots`.
    pub closed spec fn valid_handle(&self, h: Handle) -> bool {
        1 <= h as int <= self.slots@.len() && self.slots@[h as int - 1].is_some()
    }

    /// Entry stored for live handle `h`.
    pub closed spec fn get_entry(&self, h: Handle) -> Entry<T>
        recommends
            self.valid_handle(h),
    {
        self.slots@[h as int - 1].unwrap()
    }

    /// Finite set of all live handle identifiers.
    pub closed spec fn valid_set(&self) -> Set<Handle> {
        handle_range(self.slots@.len()).filter(|h: Handle| self.valid_handle(h))
    }

    /// Abstract map from every live handle to its entry.
    pub closed spec fn view_map(&self) -> Map<Handle, Entry<T>> {
        Map::new(
            self.valid_set(),
            |h: Handle| self.get_entry(h),
        )
    }

    /// Spec-level validity predicate for a single handle check (R1 + interface + R2 access).
    pub open spec fn check_spec(&self, handle: Handle, interface: &'static str, access: Access) -> bool {
        &&& self.view_map().dom().contains(handle)
        &&& self.view_map()[handle].interface@ == interface@
        &&& access_allows(self.view_map()[handle].access, access)
    }

    /// Spec-level non-aliasing predicate for a multi-handle call (R2).
    pub open spec fn no_write_alias_spec(arguments: Seq<(Handle, Access)>) -> bool {
        forall|i: int, j: int|
            0 <= i < arguments.len() && 0 <= j < arguments.len() && i != j
                && arguments[i].0 == arguments[j].0
            ==> arguments[i].1 == Access::Read && arguments[j].1 == Access::Read
    }

    /// Spec-level validity predicate for `borrow`.
    pub open spec fn borrow_spec(&self, interface: &'static str, arguments: Seq<(Handle, Access)>) -> bool {
        &&& forall|i: int| 0 <= i < arguments.len() ==>
            self.check_spec(#[trigger] arguments[i].0, interface, arguments[i].1)
        &&& Self::no_write_alias_spec(arguments)
    }

    proof fn lemma_view_map_dom(&self)
        requires
            self.slots_bounded(),
        ensures
            forall|h: Handle| #[trigger] self.view_map().dom().contains(h) <==> self.valid_handle(h),
            forall|h: Handle| self.valid_handle(h) ==> #[trigger] self.view_map()[h] == self.get_entry(h),
            !self.view_map().dom().contains(0),
    {
        lemma_handle_range_spec(self.slots@.len());
    }

    proof fn lemma_len_relation(&self)
        requires
            self.wf(),
        ensures
            self.free@.len() <= self.slots@.len(),
            self.view_map().dom().len() == self.slots@.len() - self.free@.len(),
    {
        let n = self.slots@.len();
        let all = handle_range(n);
        let free_set = self.free@.to_set();
        let valid_set = self.view_map().dom();

        lemma_handle_range_spec(n);
        lemma_no_dup_seq_to_set_len(self.free@);
        self.lemma_view_map_dom();

        assert(free_set.disjoint(valid_set)) by {
            assert forall|h: Handle| !(free_set.contains(h) && valid_set.contains(h)) by {
                if free_set.contains(h) && valid_set.contains(h) {
                    let k = choose|k: int| 0 <= k < self.free@.len() && self.free@[k] == h;
                    assert(self.slots@[h as int - 1].is_none());
                    assert(self.slots@[h as int - 1].is_some());
                }
            };
        };

        assert(free_set.union(valid_set) =~= all) by {
            assert forall|h: Handle| free_set.union(valid_set).contains(h) <==> all.contains(h) by {
                if free_set.contains(h) {
                    let k = choose|k: int| 0 <= k < self.free@.len() && self.free@[k] == h;
                    assert(1 <= h as int <= n);
                }
                if valid_set.contains(h) {
                    assert(1 <= h as int <= n);
                }
                if all.contains(h) {
                    let idx = h as int - 1;
                    if self.slots@[idx].is_some() {
                        assert(valid_set.contains(h));
                    } else {
                        let k = choose|k: int| 0 <= k < self.free@.len() && self.free@[k] == (idx + 1) as Handle;
                        assert(self.free@[k] == h);
                        assert(free_set.contains(h));
                    }
                }
            };
        };

        assert(valid_set.subset_of(all));
        lemma_set_disjoint_lens(free_set, valid_set);
    }

    /// An empty table.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view_map() =~= Map::empty(),
            res.lent_len() == 0,
    {
        let res = Self {
            slots: Vec::new(),
            free: Vec::new(),
            lent: Vec::new(),
        };
        proof {
            res.lemma_view_map_dom();
            assert(res.view_map() =~= Map::empty());
        }
        res
    }

    /// Inserts an entry, reusing a freed slot or extending `slots`.
    /// When `entry.hold == Hold::Lent`, caller pushes the returned handle to `self.lent`.
    fn insert_slot(&mut self, entry: Entry<T>) -> (handle: Handle)
        requires
            old(self).wf(),
            old(self).has_room(),
        ensures
            final(self).slots_bounded(),
            final(self).free_wf(),
            1 <= handle as int <= final(self).slots@.len(),
            !old(self).valid_handle(handle),
            final(self).slots@[handle as int - 1] == Some(entry),
            forall|h: Handle| h != handle ==>
                (final(self).valid_handle(h) <==> old(self).valid_handle(h))
                && (old(self).valid_handle(h) ==> final(self).get_entry(h) == old(self).get_entry(h)),
            final(self).view_map() =~= old(self).view_map().insert(handle, entry),
            final(self).lent@ == old(self).lent@,
            forall|k: int| 0 <= k < final(self).lent@.len() ==> final(self).lent@[k] != handle,
            forall|idx: int| 0 <= idx < old(self).slots@.len() && idx != handle as int - 1 ==>
                final(self).slots@[idx] == old(self).slots@[idx],
            final(self).slots@.len() == old(self).slots@.len()
                || (final(self).slots@.len() == old(self).slots@.len() + 1
                    && handle as int == final(self).slots@.len()),
    {
        match self.free.pop() {
            Some(handle) => {
                proof {
                    let k = old(self).free@.len() - 1;
                    assert(old(self).free@[k] == handle);
                    assert(1 <= handle as int <= old(self).slots@.len());
                    assert(old(self).slots@[handle as int - 1].is_none());
                    assert forall|j: int| 0 <= j < self.lent@.len() implies self.lent@[j] != handle by {
                        let lj = self.lent@[j];
                        assert(old(self).slots@[lj as int - 1].is_some());
                    };
                }
                self.slots.set(handle as usize - 1, Some(entry));
                proof {
                    old(self).lemma_view_map_dom();
                    self.lemma_view_map_dom();
                    assert forall|idx: int|
                        0 <= idx < self.slots@.len() && (#[trigger] self.slots@[idx]).is_none()
                    implies
                        exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (idx + 1) as Handle
                    by {
                        assert(idx != handle as int - 1);
                        assert(old(self).slots@[idx].is_none());
                        let k = choose|k: int|
                            0 <= k < old(self).free@.len() && old(self).free@[k] == (idx + 1) as Handle;
                        assert(old(self).free@[k] != handle);
                        assert(k < self.free@.len());
                        assert(self.free@[k] == (idx + 1) as Handle);
                    };
                    assert(self.free_wf());
                    assert(self.view_map() =~= old(self).view_map().insert(handle, entry));
                }
                handle
            }
            None => {
                self.slots.push(Some(entry));
                let handle = self.slots.len() as Handle;
                proof {
                    old(self).lemma_view_map_dom();
                    self.lemma_view_map_dom();
                    assert(self.free@.len() == 0);
                    assert forall|j: int| 0 <= j < self.lent@.len() implies self.lent@[j] != handle by {
                        assert(self.lent@[j] as int <= old(self).slots@.len());
                    };
                    assert forall|idx: int|
                        0 <= idx < self.slots@.len() && (#[trigger] self.slots@[idx]).is_none()
                    implies
                        exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (idx + 1) as Handle
                    by {
                        assert(idx < old(self).slots@.len());
                        assert(old(self).slots@[idx].is_none());
                        let k = choose|k: int|
                            0 <= k < old(self).free@.len() && old(self).free@[k] == (idx + 1) as Handle;
                        assert(false);
                    };
                    assert(self.free_wf());
                    assert(self.view_map() =~= old(self).view_map().insert(handle, entry));
                }
                handle
            }
        }
    }

    fn entry(&self, handle: Handle) -> (res: Result<&Entry<T>, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(e) => self.valid_handle(handle) && *e == self.get_entry(handle),
                Err(Fault::NoHandle(h)) => h == handle && !self.valid_handle(handle),
                Err(_) => false,
            },
    {
        if handle == 0 {
            return Err(Fault::NoHandle(handle));
        }
        let idx = handle as usize - 1;
        if idx >= self.slots.len() {
            return Err(Fault::NoHandle(handle));
        }
        match &self.slots[idx] {
            Some(entry) => Ok(entry),
            None => Err(Fault::NoHandle(handle)),
        }
    }

    /// Lends `object` for the call in progress: an argument the interface function borrows by
    /// `&T` is lent with [`Access::Read`], one it borrows by `&mut T` with [`Access::Write`].
    pub fn lend(&mut self, interface: &'static str, object: T, access: Access) -> (handle: Handle)
        requires
            old(self).wf(),
            old(self).has_room(),
        ensures
            final(self).wf(),
            handle != 0,
            !old(self).view_map().dom().contains(handle),
            final(self).view_map() =~= old(self).view_map().insert(
                handle,
                Entry { object, interface, access, hold: Hold::Lent },
            ),
    {
        let entry = Entry {
            object,
            interface,
            access,
            hold: Hold::Lent,
        };
        let handle = self.insert_slot(entry);
        self.lent.push(handle);
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert forall|idx: int| 0 <= idx < self.slots@.len() implies
                match #[trigger] self.slots@[idx] {
                    Some(e) => e.hold == Hold::Lent ==>
                        exists|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == (idx + 1) as Handle,
                    None => true,
                }
            by {
                if idx == handle as int - 1 {
                    let k = self.lent@.len() - 1;
                    assert(self.lent@[k] == handle);
                } else if let Some(e) = self.slots@[idx] {
                    if e.hold == Hold::Lent {
                        assert(idx < old(self).slots@.len());
                        assert(old(self).slots@[idx] == Some(e));
                        let k = choose|k: int|
                            0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
                        assert(self.lent@[k] == (idx + 1) as Handle);
                    }
                }
            };
            assert(self.lent_wf());
        }
        handle
    }

    /// Hands the package an object it holds until it releases it: with [`Access::Write`] what it
    /// made itself and still computes, with [`Access::Read`] what the base opened for it (a
    /// weight of the checkpoint).
    pub fn adopt(&mut self, interface: &'static str, object: T, access: Access) -> (handle: Handle)
        requires
            old(self).wf(),
            old(self).has_room(),
        ensures
            final(self).wf(),
            handle != 0,
            !old(self).view_map().dom().contains(handle),
            final(self).view_map() =~= old(self).view_map().insert(
                handle,
                Entry { object, interface, access, hold: Hold::Owned },
            ),
    {
        let entry = Entry {
            object,
            interface,
            access,
            hold: Hold::Owned,
        };
        let handle = self.insert_slot(entry);
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert forall|idx: int| 0 <= idx < self.slots@.len() implies
                match #[trigger] self.slots@[idx] {
                    Some(e) => e.hold == Hold::Lent ==>
                        exists|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == (idx + 1) as Handle,
                    None => true,
                }
            by {
                if idx != handle as int - 1 {
                    if let Some(e) = self.slots@[idx] {
                        if e.hold == Hold::Lent {
                            assert(idx < old(self).slots@.len());
                            assert(old(self).slots@[idx] == Some(e));
                            let k = choose|k: int|
                                0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
                            assert(self.lent@[k] == (idx + 1) as Handle);
                        }
                    }
                }
            };
            assert(self.lent_wf());
        }
        handle
    }

    /// Names a view of `source`'s object (a narrowed or reshaped tensor): of the same interface,
    /// with no more access than its source and the same hold.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `source` names nothing.
    pub fn derive(&mut self, source: Handle, object: T) -> (res: Result<Handle, Fault>)
        requires
            old(self).wf(),
            old(self).has_room(),
        ensures
            final(self).wf(),
            match res {
                Ok(handle) => {
                    &&& old(self).view_map().dom().contains(source)
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: old(self).view_map()[source].interface,
                            access: old(self).view_map()[source].access,
                            hold: old(self).view_map()[source].hold,
                        },
                    )
                    &&& access_allows(
                        old(self).view_map()[source].access,
                        final(self).view_map()[handle].access,
                    )
                    &&& final(self).view_map()[handle].hold == old(self).view_map()[source].hold
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == source
                    &&& !old(self).view_map().dom().contains(source)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        let (interface, access, hold) = match self.entry(source) {
            Ok(e) => (e.interface, e.access, e.hold),
            Err(fault) => return Err(fault),
        };

        let entry = Entry {
            object,
            interface,
            access,
            hold,
        };
        let handle = self.insert_slot(entry);
        match hold {
            Hold::Lent => {
                self.lent.push(handle);
                proof {
                    self.lemma_view_map_dom();
                    assert forall|idx: int| 0 <= idx < self.slots@.len() implies
                        match #[trigger] self.slots@[idx] {
                            Some(e) => e.hold == Hold::Lent ==>
                                exists|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == (idx + 1) as Handle,
                            None => true,
                        }
                    by {
                        if idx == handle as int - 1 {
                            let k = self.lent@.len() - 1;
                            assert(self.lent@[k] == handle);
                        } else if let Some(e) = self.slots@[idx] {
                            if e.hold == Hold::Lent {
                                assert(idx < old(self).slots@.len());
                                assert(old(self).slots@[idx] == Some(e));
                                let k = choose|k: int|
                                    0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
                                assert(self.lent@[k] == (idx + 1) as Handle);
                            }
                        }
                    };
                    assert(self.lent_wf());
                }
            }
            Hold::Owned => {
                proof {
                    self.lemma_view_map_dom();
                    assert forall|idx: int| 0 <= idx < self.slots@.len() implies
                        match #[trigger] self.slots@[idx] {
                            Some(e) => e.hold == Hold::Lent ==>
                                exists|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == (idx + 1) as Handle,
                            None => true,
                        }
                    by {
                        if idx != handle as int - 1 {
                            if let Some(e) = self.slots@[idx] {
                                if e.hold == Hold::Lent {
                                    assert(idx < old(self).slots@.len());
                                    assert(old(self).slots@[idx] == Some(e));
                                    let k = choose|k: int|
                                        0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
                                    assert(self.lent@[k] == (idx + 1) as Handle);
                                }
                            }
                        }
                    };
                    assert(self.lent_wf());
                }
            }
        }
        Ok(handle)
    }

    /// Ends the package's right to write the object `handle` names: what `open` computed is
    /// published as shared blocks when `open` returns, and is read-only from then on.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing.
    pub fn downgrade(&mut self, handle: Handle) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match res {
                Ok(()) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).view_map().dom().contains(handle)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: old_e.object,
                            interface: old_e.interface,
                            access: Access::Read,
                            hold: old_e.hold,
                        },
                    )
                    &&& final(self).view_map()[handle].access == Access::Read
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        if let Err(fault) = self.entry(handle) {
            return Err(fault);
        }
        let idx = handle as usize - 1;
        if let Some(entry) = &mut self.slots[idx] {
            entry.access = Access::Read;
        }
        proof {
            self.lemma_view_map_dom();
            assert(self.slots@.len() == old(self).slots@.len());
            assert forall|i: int| 0 <= i < self.slots@.len() && i != idx as int implies
                self.slots@[i] == old(self).slots@[i]
            by {};
            assert(self.free_wf());
            assert(self.lent_wf());
            let old_e = old(self).view_map()[handle];
            assert(self.view_map() =~= old(self).view_map().insert(
                handle,
                Entry {
                    object: old_e.object,
                    interface: old_e.interface,
                    access: Access::Read,
                    hold: old_e.hold,
                },
            ));
        }
        Ok(())
    }

    /// Ends the package's right to write every owned handle of `interface` currently in the table.
    /// Called when `open` returns so tensors computed during model initialization become read-only
    /// shared weights.
    pub fn downgrade_owned(&mut self, interface: &'static str)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view_map().dom() =~= old(self).view_map().dom(),
            forall|h: Handle| old(self).view_map().dom().contains(h) ==> {
                let old_e = old(self).view_map()[h];
                let new_e = final(self).view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.hold == old_e.hold
                &&& if old_e.interface@ == interface@ && old_e.hold == Hold::Owned {
                    new_e.access == Access::Read
                } else {
                    new_e.access == old_e.access
                }
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        let n = self.slots.len();
        let mut index: usize = 0;
        while index < n
            invariant
                self.wf(),
                n == old(self).slots@.len(),
                self.slots@.len() == n,
                self.free@ == old(self).free@,
                self.lent@ == old(self).lent@,
                0 <= index <= n,
                forall|i: int| index <= i < n ==> self.slots@[i] == old(self).slots@[i],
                forall|i: int| 0 <= i < index ==> match #[trigger] old(self).slots@[i] {
                    None => self.slots@[i].is_none(),
                    Some(old_e) => match self.slots@[i] {
                        None => false,
                        Some(new_e) => {
                            &&& new_e.object == old_e.object
                            &&& new_e.interface == old_e.interface
                            &&& new_e.hold == old_e.hold
                            &&& if old_e.interface@ == interface@ && old_e.hold == Hold::Owned {
                                new_e.access == Access::Read
                            } else {
                                new_e.access == old_e.access
                            }
                        }
                    },
                },
            decreases n - index,
        {
            if let Some(entry) = &mut self.slots[index] {
                if entry.interface == interface && matches!(entry.hold, Hold::Owned) {
                    entry.access = Access::Read;
                }
            }
            proof {
                assert(self.free_wf());
                assert(self.lent_wf());
            }
            index += 1;
        }
        proof {
            self.lemma_view_map_dom();
            assert(self.view_map().dom() =~= old(self).view_map().dom());
        }
    }

    /// The interface name of the live object `handle` names, or `None` if `handle` is not live.
    pub fn interface_of(&self, handle: Handle) -> (res: Option<&'static str>)
        requires
            self.wf(),
        ensures
            match res {
                Some(iface) => {
                    &&& self.view_map().dom().contains(handle)
                    &&& iface == self.view_map()[handle].interface
                }
                None => !self.view_map().dom().contains(handle),
            },
    {
        proof {
            self.lemma_view_map_dom();
        }
        match self.entry(handle) {
            Ok(entry) => Some(entry.interface),
            Err(_) => None,
        }
    }

    /// The object `handle` names, for a function of `interface` that needs `access` to it.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn check(
        &self,
        handle: Handle,
        interface: &'static str,
        access: Access,
    ) -> (res: Result<&T, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(obj) => {
                    &&& self.check_spec(handle, interface, access)
                    &&& *obj == self.view_map()[handle].object
                    &&& (access == Access::Write ==> self.view_map()[handle].access == Access::Write)
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !self.view_map().dom().contains(handle)
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(Fault::WrongInterface { handle: h, expected, found }) => {
                    &&& h == handle
                    &&& expected@ == interface@
                    &&& self.view_map().dom().contains(handle)
                    &&& found@ == self.view_map()[handle].interface@
                    &&& found@ != expected@
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& self.view_map().dom().contains(handle)
                    &&& self.view_map()[handle].interface@ == interface@
                    &&& self.view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(_) => false,
            },
    {
        proof {
            self.lemma_view_map_dom();
        }
        let entry = match self.entry(handle) {
            Ok(e) => e,
            Err(fault) => return Err(fault),
        };
        if entry.interface != interface {
            return Err(Fault::WrongInterface {
                handle,
                expected: interface.to_owned(),
                found: entry.interface.to_owned(),
            });
        }
        if access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }
        Ok(&entry.object)
    }

    proof fn lemma_update_object_forall(&self, idx: int, handle: Handle)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            handle == (idx + 1) as Handle,
            self.slots@[idx].is_some(),
        ensures
            forall|post: Handles<T>|
                #[trigger] post.slots@.len() == self.slots@.len()
                && post.free@ == self.free@
                && post.lent@ == self.lent@
                && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                    post.slots@[i] == self.slots@[i])
                && post.slots@[idx].is_some()
                && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
                && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
                && post.slots@[idx].unwrap().hold == self.slots@[idx].unwrap().hold
            ==> {
                let old_e = self.view_map()[handle];
                &&& post.wf()
                &&& post.view_map() =~= self.view_map().insert(
                    handle,
                    Entry {
                        object: post.slots@[idx].unwrap().object,
                        interface: old_e.interface,
                        access: old_e.access,
                        hold: old_e.hold,
                    },
                )
            },
    {
        self.lemma_view_map_dom();
        assert forall|post: Handles<T>|
            #[trigger] post.slots@.len() == self.slots@.len()
            && post.free@ == self.free@
            && post.lent@ == self.lent@
            && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                post.slots@[i] == self.slots@[i])
            && post.slots@[idx].is_some()
            && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
            && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
            && post.slots@[idx].unwrap().hold == self.slots@[idx].unwrap().hold
        implies {
            let old_e = self.view_map()[handle];
            &&& post.wf()
            &&& post.view_map() =~= self.view_map().insert(
                handle,
                Entry {
                    object: post.slots@[idx].unwrap().object,
                    interface: old_e.interface,
                    access: old_e.access,
                    hold: old_e.hold,
                },
            )
        } by {
            post.lemma_view_map_dom();
            assert(post.free_wf());
            assert(post.lent_wf());
            let old_e = self.view_map()[handle];
            assert(post.view_map() =~= self.view_map().insert(
                handle,
                Entry {
                    object: post.slots@[idx].unwrap().object,
                    interface: old_e.interface,
                    access: old_e.access,
                    hold: old_e.hold,
                },
            ));
        };
    }

    /// Mutable reference to the object `handle` names, after checking `interface` and `access`.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn check_mut(
        &mut self,
        handle: Handle,
        interface: &'static str,
        access: Access,
    ) -> (res: Result<&mut T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match res {
                Ok(obj) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).check_spec(handle, interface, access)
                    &&& *obj == old_e.object
                    &&& (access == Access::Write ==> old_e.access == Access::Write)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: *final(obj),
                            interface: old_e.interface,
                            access: old_e.access,
                            hold: old_e.hold,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::WrongInterface { handle: h, expected, found }) => {
                    &&& h == handle
                    &&& expected@ == interface@
                    &&& old(self).view_map().dom().contains(handle)
                    &&& found@ == old(self).view_map()[handle].interface@
                    &&& found@ != expected@
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& old(self).view_map().dom().contains(handle)
                    &&& old(self).view_map()[handle].interface@ == interface@
                    &&& old(self).view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        if handle == 0 {
            return Err(Fault::NoHandle(handle));
        }
        let idx = handle as usize - 1;
        if idx >= self.slots.len() {
            return Err(Fault::NoHandle(handle));
        }
        if self.slots[idx].is_none() {
            return Err(Fault::NoHandle(handle));
        }
        proof {
            self.lemma_update_object_forall(idx as int, handle);
        }
        match &mut self.slots[idx] {
            None => Err(Fault::NoHandle(handle)),
            Some(entry) => {
                if entry.interface != interface {
                    return Err(Fault::WrongInterface {
                        handle,
                        expected: interface.to_owned(),
                        found: entry.interface.to_owned(),
                    });
                }
                if access_lt(entry.access, access) {
                    return Err(Fault::ReadOnly(handle));
                }
                Ok(&mut entry.object)
            }
        }
    }

    /// Checks the handles one call names together, as Rust checks the borrows of one call: each
    /// by itself ([`Handles::check`]), and no object named twice when one of the two writes it.
    ///
    /// # Errors
    ///
    /// The first fault found, [`Fault::Aliased`] among them.
    pub fn borrow(
        &self,
        interface: &'static str,
        arguments: &[(Handle, Access)],
    ) -> (res: Result<(), Fault>)
        requires
            self.wf(),
        ensures
            res.is_ok() <==> self.borrow_spec(interface, arguments@),
            match res {
                Ok(()) => self.borrow_spec(interface, arguments@),
                Err(Fault::Aliased(h)) => exists|i: int, j: int|
                    0 <= i < j < arguments@.len()
                    && arguments@[i].0 == h
                    && arguments@[j].0 == h
                    && (arguments@[i].1 == Access::Write || arguments@[j].1 == Access::Write),
                Err(_) => !self.borrow_spec(interface, arguments@),
            },
    {
        let n = arguments.len();
        let mut index: usize = 0;
        while index < n
            invariant
                self.wf(),
                0 <= index <= n,
                n == arguments@.len(),
                forall|i: int| 0 <= i < index as int ==>
                    self.check_spec(#[trigger] arguments@[i].0, interface, arguments@[i].1),
                forall|i: int, j: int|
                    0 <= i < j < index as int && arguments@[i].0 == arguments@[j].0 ==>
                        arguments@[i].1 == Access::Read && arguments@[j].1 == Access::Read,
            decreases n - index,
        {
            let (handle, access) = arguments[index];
            if let Err(fault) = self.check(handle, interface, access) {
                return Err(fault);
            }

            let mut other_idx: usize = 0;
            while other_idx < index
                invariant
                    self.wf(),
                    0 <= other_idx <= index < n,
                    n == arguments@.len(),
                    (handle, access) == arguments@[index as int],
                    self.check_spec(handle, interface, access),
                    forall|i: int| 0 <= i < index as int ==>
                        self.check_spec(#[trigger] arguments@[i].0, interface, arguments@[i].1),
                    forall|i: int, j: int|
                        0 <= i < j < index as int && arguments@[i].0 == arguments@[j].0 ==>
                            arguments@[i].1 == Access::Read && arguments@[j].1 == Access::Read,
                    forall|k: int| 0 <= k < other_idx as int && arguments@[k].0 == handle ==>
                        arguments@[k].1 == Access::Read && access == Access::Read,
                decreases index - other_idx,
            {
                let (other, other_access) = arguments[other_idx];
                let writes = matches!(access, Access::Write) || matches!(other_access, Access::Write);
                if other == handle && writes {
                    proof {
                        assert(arguments@[other_idx as int].0 == handle);
                        assert(arguments@[index as int].0 == handle);
                        assert(!Self::no_write_alias_spec(arguments@));
                    }
                    return Err(Fault::Aliased(handle));
                }
                other_idx += 1;
            }
            index += 1;
        }
        Ok(())
    }

    /// Replaces the object named by a writable `handle` of `interface`, keeping its hold and
    /// access.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn rebind(
        &mut self,
        handle: Handle,
        interface: &'static str,
        mut object: T,
    ) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).check_spec(handle, interface, Access::Write)
                    &&& old_e.access == Access::Write
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: old_e.interface,
                            access: old_e.access,
                            hold: old_e.hold,
                        },
                    )
                }
                Err(_) => {
                    &&& !old(self).check_spec(handle, interface, Access::Write)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        match self.check_mut(handle, interface, Access::Write) {
            Ok(slot) => {
                core::mem::swap(slot, &mut object);
                Ok(object)
            }
            Err(fault) => Err(fault),
        }
    }

    /// Swaps the object behind `handle` inside the base (for shadow-compare lending/restoring),
    /// without altering the handle's interface, access, or hold.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing.
    pub fn replace_object(&mut self, handle: Handle, mut object: T) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).view_map().dom().contains(handle)
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: old_e.interface,
                            access: old_e.access,
                            hold: old_e.hold,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        if handle == 0 {
            return Err(Fault::NoHandle(handle));
        }
        let idx = handle as usize - 1;
        if idx >= self.slots.len() {
            return Err(Fault::NoHandle(handle));
        }
        match &mut self.slots[idx] {
            None => Err(Fault::NoHandle(handle)),
            Some(entry) => {
                let ghost new_obj = object;
                core::mem::swap(&mut entry.object, &mut object);
                proof {
                    self.lemma_view_map_dom();
                    assert(self.slots@.len() == old(self).slots@.len());
                    assert forall|i: int| 0 <= i < self.slots@.len() && i != idx as int implies
                        self.slots@[i] == old(self).slots@[i]
                    by {};
                    assert(self.free_wf());
                    assert(self.lent_wf());
                    let old_e = old(self).view_map()[handle];
                    assert(self.view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: new_obj,
                            interface: old_e.interface,
                            access: old_e.access,
                            hold: old_e.hold,
                        },
                    ));
                }
                Ok(object)
            }
        }
    }

    /// Ends the package's hold of an object of its own, and returns the object. A lent handle
    /// stays until its call returns.
    pub fn release(&mut self, handle: Handle) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match res {
                Some(obj) => {
                    &&& old(self).view_map().dom().contains(handle)
                    &&& old(self).view_map()[handle].hold == Hold::Owned
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                }
                None => {
                    &&& (!old(self).view_map().dom().contains(handle)
                        || old(self).view_map()[handle].hold == Hold::Lent)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        let owned = match self.entry(handle) {
            Ok(e) => matches!(e.hold, Hold::Owned),
            Err(_) => false,
        };
        if !owned {
            return None;
        }
        let idx = handle as usize - 1;
        let removed = self.slots[idx].take();
        self.free.push(handle);
        match removed {
            Some(entry) => {
                proof {
                    self.lemma_view_map_dom();
                    assert(self.slots@.len() == old(self).slots@.len());
                    assert(self.slots@[idx as int].is_none());
                    assert forall|k: int| 0 <= k < old(self).free@.len() implies old(self).free@[k] != handle by {
                        assert(old(self).slots@[old(self).free@[k] as int - 1].is_none());
                    };
                    assert forall|k: int| 0 <= k < self.lent@.len() implies self.lent@[k] != handle by {
                        let lh = self.lent@[k];
                        assert(old(self).slots@[lh as int - 1].unwrap().hold == Hold::Lent);
                    };
                    assert forall|j: int|
                        0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none()
                    implies
                        exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (j + 1) as Handle
                    by {
                        if j == idx as int {
                            assert(self.free@[self.free@.len() - 1] == handle);
                        } else {
                            assert(old(self).slots@[j].is_none());
                            let k = choose|k: int|
                                0 <= k < old(self).free@.len() && old(self).free@[k] == (j + 1) as Handle;
                            assert(self.free@[k] == (j + 1) as Handle);
                        }
                    };
                    assert(self.free_wf());
                    assert(self.lent_wf());
                    assert(self.view_map() =~= old(self).view_map().remove(handle));
                }
                Some(entry.object)
            }
            None => {
                proof { assert(false); }
                None
            }
        }
    }

    /// Takes an object out of the table regardless of hold (for outputs returned by a model call
    /// to the base).
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::WrongInterface`].
    pub fn take(&mut self, handle: Handle, interface: &'static str) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            match res {
                Ok(obj) => {
                    &&& old(self).view_map().dom().contains(handle)
                    &&& old(self).view_map()[handle].interface@ == interface@
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                }
                Err(_) => {
                    &&& !old(self).check_spec(handle, interface, Access::Read)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        if let Err(fault) = self.check(handle, interface, Access::Read) {
            return Err(fault);
        }
        let idx = handle as usize - 1;
        let removed = self.slots[idx].take();
        let entry = match removed {
            Some(e) => e,
            None => {
                proof { assert(false); }
                return Err(Fault::NoHandle(handle));
            }
        };
        if matches!(entry.hold, Hold::Lent) {
            let mut k: usize = 0;
            let len = self.lent.len();
            while k < len && self.lent[k] != handle
                invariant
                    0 <= k <= len,
                    len == old(self).lent@.len(),
                    self.lent@ == old(self).lent@,
                    forall|j: int| 0 <= j < k ==> self.lent@[j] != handle,
                    exists|j: int| 0 <= j < len && self.lent@[j] == handle,
                decreases len - k,
            {
                k += 1;
            }
            proof {
                assert(k < len) by {
                    if k == len {
                        let j = choose|j: int| 0 <= j < len && old(self).lent@[j] == handle;
                        assert(old(self).lent@[j] != handle);
                    }
                };
                assert(self.lent@[k as int] == handle);
            }
            let _ = self.lent.swap_remove(k);
            proof {
                assert(self.lent@.len() == old(self).lent@.len() - 1);
                let ghost ridx = k as int;
                assert(old(self).lent@[ridx] == handle);
                assert forall|j: int| 0 <= j < self.lent@.len() implies self.lent@[j] != handle by {
                    if j == ridx {
                        assert(ridx < len - 1);
                        assert(self.lent@[j] == old(self).lent@[len - 1]);
                        assert(old(self).lent@[len - 1] != old(self).lent@[ridx]);
                    } else {
                        assert(self.lent@[j] == old(self).lent@[j]);
                        assert(j != ridx);
                    }
                };
                assert forall|a: int, b: int|
                    0 <= a < self.lent@.len() && 0 <= b < self.lent@.len() && a != b
                implies self.lent@[a] != self.lent@[b] by {
                    let oa = if a == ridx { len - 1 } else { a };
                    let ob = if b == ridx { len - 1 } else { b };
                    assert(0 <= oa < len && 0 <= ob < len && oa != ob);
                    assert(self.lent@[a] == old(self).lent@[oa]);
                    assert(self.lent@[b] == old(self).lent@[ob]);
                };
            }
        }
        self.free.push(handle);
        proof {
            self.lemma_view_map_dom();
            assert(self.slots@.len() == old(self).slots@.len());
            assert(self.slots@[idx as int].is_none());
            assert forall|m: int| 0 <= m < old(self).free@.len() implies old(self).free@[m] != handle by {
                assert(old(self).slots@[old(self).free@[m] as int - 1].is_none());
            };
            assert forall|j: int|
                0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none()
            implies
                exists|m: int| 0 <= m < self.free@.len() && self.free@[m] == (j + 1) as Handle
            by {
                if j == idx as int {
                    assert(self.free@[self.free@.len() - 1] == handle);
                } else {
                    assert(old(self).slots@[j].is_none());
                    let m = choose|m: int|
                        0 <= m < old(self).free@.len() && old(self).free@[m] == (j + 1) as Handle;
                    assert(self.free@[m] == (j + 1) as Handle);
                }
            };
            assert(self.free_wf());
            assert forall|j: int| 0 <= j < self.slots@.len() implies
                match #[trigger] self.slots@[j] {
                    Some(e) => e.hold == Hold::Lent ==>
                        exists|m: int| 0 <= m < self.lent@.len() && self.lent@[m] == (j + 1) as Handle,
                    None => true,
                }
            by {
                if j != idx as int {
                    if let Some(e) = self.slots@[j] {
                        if e.hold == Hold::Lent {
                            assert(old(self).slots@[j] == Some(e));
                            let om = choose|m: int|
                                0 <= m < old(self).lent@.len() && old(self).lent@[m] == (j + 1) as Handle;
                            if matches!(entry.hold, Hold::Lent) {
                                assert(old(self).lent@[om] != handle);
                                let old_len = old(self).lent@.len();
                                if om < self.lent@.len() && self.lent@[om] == (j + 1) as Handle {
                                    assert(self.lent@[om] == (j + 1) as Handle);
                                } else {
                                    let pos = choose|p: int|
                                        0 <= p < old_len && old(self).lent@[p] == handle;
                                    assert(om == old_len - 1);
                                    assert(0 <= pos < self.lent@.len());
                                    assert(self.lent@[pos] == old(self).lent@[old_len - 1]);
                                }
                            } else {
                                assert(self.lent@[om] == (j + 1) as Handle);
                            }
                        }
                    }
                }
            };
            assert forall|m: int| 0 <= m < self.lent@.len() implies {
                let h = #[trigger] self.lent@[m];
                &&& 1 <= h as int <= self.slots@.len()
                &&& match self.slots@[h as int - 1] {
                    Some(e) => e.hold == Hold::Lent,
                    None => false,
                }
            } by {
                let h = self.lent@[m];
                if matches!(entry.hold, Hold::Lent) {
                    assert(h != handle);
                    let old_len = old(self).lent@.len();
                    assert(exists|om: int| 0 <= om < old_len && old(self).lent@[om] == h) by {
                        if m < old_len && old(self).lent@[m] == h {
                            assert(old(self).lent@[m] == h);
                        } else {
                            assert(old(self).lent@[old_len - 1] == h);
                        }
                    };
                } else {
                    assert(h == old(self).lent@[m]);
                    assert(old(self).slots@[h as int - 1].unwrap().hold == Hold::Lent);
                    assert(h != handle);
                }
            };
            assert(self.lent_wf());
            assert(self.view_map() =~= old(self).view_map().remove(handle));
        }
        Ok(entry.object)
    }

    /// Ends every handle lent for the call that returned; preserves every owned handle (R1).
    pub fn end_call(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).lent_len() == 0,
            // No lent handle remains (R1).
            forall|h: Handle| final(self).view_map().dom().contains(h) ==>
                final(self).view_map()[h].hold == Hold::Owned,
            // Every previously lent handle is removed.
            forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].hold == Hold::Lent ==>
                    !final(self).view_map().dom().contains(h),
            // Every previously owned handle is preserved unchanged.
            forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].hold == Hold::Owned ==>
                    final(self).view_map().dom().contains(h)
                    && final(self).view_map()[h] == old(self).view_map()[h],
            // No new handle appeared.
            forall|h: Handle| final(self).view_map().dom().contains(h) ==>
                old(self).view_map().dom().contains(h),
    {
        proof {
            old(self).lemma_view_map_dom();
        }
        while !self.lent.is_empty()
            invariant
                self.wf(),
                self.slots@.len() == old(self).slots@.len(),
                forall|idx: int| 0 <= idx < self.slots@.len() ==> match #[trigger] old(self).slots@[idx] {
                    None => self.slots@[idx].is_none(),
                    Some(e) => match e.hold {
                        Hold::Owned => self.slots@[idx] == Some(e),
                        Hold::Lent => self.slots@[idx] == Some(e) || self.slots@[idx].is_none(),
                    },
                },
            decreases self.lent@.len(),
        {
            let ghost prev_slots = self.slots@;
            let ghost prev_free = self.free@;
            let ghost prev_lent = self.lent@;

            let handle = match self.lent.pop() {
                Some(h) => h,
                None => {
                    proof { assert(false); }
                    return;
                }
            };

            let idx = handle as usize - 1;
            let is_lent = match &self.slots[idx] {
                Some(entry) => matches!(entry.hold, Hold::Lent),
                None => false,
            };
            if is_lent {
                self.slots.set(idx, None);
                self.free.push(handle);
            }
            proof {
                assert(prev_lent[prev_lent.len() - 1] == handle);
                assert(is_lent);
                assert forall|k: int| 0 <= k < prev_free.len() implies prev_free[k] != handle by {
                    assert(prev_slots[prev_free[k] as int - 1].is_none());
                };
                assert forall|k: int| 0 <= k < self.lent@.len() implies self.lent@[k] != handle by {
                    assert(self.lent@[k] == prev_lent[k]);
                    assert(k != prev_lent.len() - 1);
                };
                assert forall|j: int|
                    0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none()
                implies
                    exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (j + 1) as Handle
                by {
                    if j == idx as int {
                        assert(self.free@[self.free@.len() - 1] == handle);
                    } else {
                        assert(prev_slots[j].is_none());
                        let k = choose|k: int|
                            0 <= k < prev_free.len() && prev_free[k] == (j + 1) as Handle;
                        assert(self.free@[k] == (j + 1) as Handle);
                    }
                };
                assert forall|j: int| 0 <= j < self.slots@.len() implies
                    match #[trigger] self.slots@[j] {
                        Some(e) => e.hold == Hold::Lent ==>
                            exists|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == (j + 1) as Handle,
                        None => true,
                    }
                by {
                    if j != idx as int {
                        if let Some(e) = self.slots@[j] {
                            if e.hold == Hold::Lent {
                                assert(prev_slots[j] == Some(e));
                                let k = choose|k: int|
                                    0 <= k < prev_lent.len() && prev_lent[k] == (j + 1) as Handle;
                                assert(k != prev_lent.len() - 1);
                                assert(self.lent@[k] == (j + 1) as Handle);
                            }
                        }
                    }
                };
                assert(self.free_wf());
                assert(self.lent_wf());
            }
        }
        proof {
            self.lemma_view_map_dom();
            assert forall|h: Handle| self.view_map().dom().contains(h) implies
                self.view_map()[h].hold == Hold::Owned
            by {
                let idx = h as int - 1;
                let e = self.slots@[idx].unwrap();
                if e.hold == Hold::Lent {
                    let k = choose|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == h;
                    assert(false);
                }
            };
        }
    }

    /// How many handles name an object.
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

// ===========================================================================
// 1-to-1 TLA+ specification of `Registry.tla` handle actions & R1 / R2 proofs
// ===========================================================================

/// One handle slot in the `Registry.tla` handle-table model (`LiveEntries \cup {NoEntry}`).
pub ghost struct SpecHandleEntry<Obj> {
    pub present: bool,
    pub obj: Obj,
    pub iface: Seq<char>,
    pub access: Access,
    pub hold: Hold,
    pub origin: Hold,
}

/// Snapshot of the most recent `BaseCall1` or `BaseCall2` (`Registry.tla` `lastReach`).
pub ghost struct SpecReach<Inst, Obj> {
    pub present: bool,
    pub inst: Inst,
    pub iface: Seq<char>,
    pub two_arg: bool,
    pub h1: Handle,
    pub a1: Access,
    pub e1: SpecHandleEntry<Obj>,
    pub h2: Handle,
    pub a2: Access,
    pub e2: SpecHandleEntry<Obj>,
    pub active: bool,
}

/// Multi-instance handle-table state matching `Registry.tla` (`htable`, `inCall`, `lastReach`)
/// together with its fixed environment (`shared_objs`, `obj_iface`).
pub ghost struct SpecHandlesState<Inst, Obj> {
    pub htable: Map<Inst, Map<Handle, SpecHandleEntry<Obj>>>,
    pub in_call: Map<Inst, bool>,
    pub last_reach: SpecReach<Inst, Obj>,
    pub shared_objs: Set<Obj>,
    pub obj_iface: Map<Obj, Seq<char>>,
}

/// Helper: slot lookup returning absent entry when not present in the map.
pub open spec fn spec_slot_present<Inst, Obj>(
    s: SpecHandlesState<Inst, Obj>,
    i: Inst,
    h: Handle,
) -> bool {
    s.htable.dom().contains(i)
        && s.htable[i].dom().contains(h)
        && s.htable[i][h].present
}

/// Helper: whether instance `i` currently has an active call (`inCall[i]`).
pub open spec fn spec_in_call<Inst, Obj>(s: SpecHandlesState<Inst, Obj>, i: Inst) -> bool {
    s.in_call.dom().contains(i) && s.in_call[i]
}

/// `Registry.tla` `OtherHoldsWrite(inst, o)`.
pub open spec fn other_holds_write<Inst, Obj>(
    s: SpecHandlesState<Inst, Obj>,
    inst: Inst,
    o: Obj,
) -> bool {
    exists|j: Inst, h: Handle|
        j != inst
        && spec_slot_present(s, j, h)
        && s.htable[j][h].obj == o
        && s.htable[j][h].access == Access::Write
}

/// `Registry.tla` `HandleCheckOk(i, h, iface, reqAcc)` with `Hazards = {}`.
pub open spec fn spec_handle_check_ok<Inst, Obj>(
    s: SpecHandlesState<Inst, Obj>,
    i: Inst,
    h: Handle,
    iface: Seq<char>,
    req_acc: Access,
) -> bool {
    &&& spec_slot_present(s, i, h)
    &&& s.htable[i][h].iface == iface
    &&& access_allows(s.htable[i][h].access, req_acc)
}

/// `Registry.tla` `Init` restricted to handle variables.
pub open spec fn spec_handles_init<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    &&& forall|i: Inst, h: Handle| !spec_slot_present(s, i, h)
    &&& forall|i: Inst| !spec_in_call(s, i)
    &&& !s.last_reach.present
}

/// `Registry.tla` `Invoke` effect on handle-table call state (`inCall[i]` becomes `true`).
pub open spec fn spec_begin_call<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
) -> bool {
    &&& !spec_in_call(pre, i)
    &&& post.htable == pre.htable
    &&& post.in_call == pre.in_call.insert(i, true)
    &&& post.last_reach == pre.last_reach
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `Lend(i, h, o, acc)`.
pub open spec fn spec_lend<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    h: Handle,
    o: Obj,
    acc: Access,
) -> bool {
    let entry = SpecHandleEntry {
        present: true,
        obj: o,
        iface: pre.obj_iface[o],
        access: acc,
        hold: Hold::Lent,
        origin: Hold::Lent,
    };
    let old_tbl = if pre.htable.dom().contains(i) { pre.htable[i] } else { Map::empty() };
    &&& h != 0
    &&& spec_in_call(pre, i)
    &&& !spec_slot_present(pre, i, h)
    &&& pre.obj_iface.dom().contains(o)
    &&& (acc == Access::Write ==> !pre.shared_objs.contains(o))
    &&& (acc == Access::Write ==> !other_holds_write(pre, i, o))
    &&& post.htable == pre.htable.insert(i, old_tbl.insert(h, entry))
    &&& post.in_call == pre.in_call
    &&& post.last_reach == pre.last_reach
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `Adopt(i, h, o, acc)`.
pub open spec fn spec_adopt<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    h: Handle,
    o: Obj,
    acc: Access,
) -> bool {
    let entry = SpecHandleEntry {
        present: true,
        obj: o,
        iface: pre.obj_iface[o],
        access: acc,
        hold: Hold::Owned,
        origin: Hold::Owned,
    };
    let old_tbl = if pre.htable.dom().contains(i) { pre.htable[i] } else { Map::empty() };
    &&& h != 0
    &&& spec_in_call(pre, i)
    &&& !spec_slot_present(pre, i, h)
    &&& pre.obj_iface.dom().contains(o)
    &&& (acc == Access::Write ==> !pre.shared_objs.contains(o))
    &&& (acc == Access::Write ==> !other_holds_write(pre, i, o))
    &&& post.htable == pre.htable.insert(i, old_tbl.insert(h, entry))
    &&& post.in_call == pre.in_call
    &&& post.last_reach == pre.last_reach
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `Derive(i, src, hNew)`.
pub open spec fn spec_derive<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    src: Handle,
    h_new: Handle,
) -> bool {
    &&& h_new != 0
    &&& spec_in_call(pre, i)
    &&& spec_slot_present(pre, i, src)
    &&& !spec_slot_present(pre, i, h_new)
    &&& {
        let e = pre.htable[i][src];
        let derived = SpecHandleEntry {
            present: true,
            obj: e.obj,
            iface: e.iface,
            access: e.access,
            hold: e.hold,
            origin: e.origin,
        };
        post.htable == pre.htable.insert(i, pre.htable[i].insert(h_new, derived))
    }
    &&& post.in_call == pre.in_call
    &&& post.last_reach == pre.last_reach
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `Downgrade(i, h)`.
pub open spec fn spec_downgrade<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    h: Handle,
) -> bool {
    &&& spec_in_call(pre, i)
    &&& spec_slot_present(pre, i, h)
    &&& {
        let e = pre.htable[i][h];
        let updated = SpecHandleEntry {
            present: true,
            obj: e.obj,
            iface: e.iface,
            access: Access::Read,
            hold: e.hold,
            origin: e.origin,
        };
        post.htable == pre.htable.insert(i, pre.htable[i].insert(h, updated))
    }
    &&& post.in_call == pre.in_call
    &&& post.last_reach == pre.last_reach
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `Release(i, h)`.
pub open spec fn spec_release<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    h: Handle,
) -> bool {
    &&& spec_in_call(pre, i)
    &&& spec_slot_present(pre, i, h)
    &&& pre.htable[i][h].hold == Hold::Owned
    &&& post.htable == pre.htable.insert(i, pre.htable[i].remove(h))
    &&& post.in_call == pre.in_call
    &&& post.last_reach == pre.last_reach
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `EndCall(i)` restricted to handle variables.
pub open spec fn spec_end_call<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
) -> bool {
    &&& spec_in_call(pre, i)
    &&& post.in_call == pre.in_call.insert(i, false)
    &&& !post.last_reach.present
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
    &&& forall|j: Inst| j != i ==>
        (post.htable.dom().contains(j) <==> pre.htable.dom().contains(j))
        && (pre.htable.dom().contains(j) ==> post.htable[j] == pre.htable[j])
    &&& forall|h: Handle|
        spec_slot_present(post, i, h) <==>
            (spec_slot_present(pre, i, h) && pre.htable[i][h].hold == Hold::Owned)
    &&& forall|h: Handle|
        spec_slot_present(post, i, h) ==> post.htable[i][h] == pre.htable[i][h]
}

/// `Registry.tla` `BaseCall1(i, iface, h1, a1)`.
pub open spec fn spec_base_call1<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    iface: Seq<char>,
    h1: Handle,
    a1: Access,
) -> bool {
    &&& spec_in_call(pre, i)
    &&& spec_handle_check_ok(pre, i, h1, iface, a1)
    &&& post.htable == pre.htable
    &&& post.in_call == pre.in_call
    &&& post.last_reach == SpecReach {
        present: true,
        inst: i,
        iface,
        two_arg: false,
        h1,
        a1,
        e1: pre.htable[i][h1],
        h2: h1,
        a2: Access::Read,
        e2: pre.htable[i][h1],
        active: true,
    }
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// `Registry.tla` `BaseCall2(i, iface, h1, a1, h2, a2)`.
pub open spec fn spec_base_call2<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
    i: Inst,
    iface: Seq<char>,
    h1: Handle,
    a1: Access,
    h2: Handle,
    a2: Access,
) -> bool {
    &&& spec_in_call(pre, i)
    &&& spec_handle_check_ok(pre, i, h1, iface, a1)
    &&& spec_handle_check_ok(pre, i, h2, iface, a2)
    &&& (h1 == h2 ==> a1 == Access::Read && a2 == Access::Read)
    &&& post.htable == pre.htable
    &&& post.in_call == pre.in_call
    &&& post.last_reach == SpecReach {
        present: true,
        inst: i,
        iface,
        two_arg: true,
        h1,
        a1,
        e1: pre.htable[i][h1],
        h2,
        a2,
        e2: pre.htable[i][h2],
        active: true,
    }
    &&& post.shared_objs == pre.shared_objs
    &&& post.obj_iface == pre.obj_iface
}

/// Disjunction of all `Registry.tla` handle-table actions (plus stuttering).
pub open spec fn spec_handles_next<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
) -> bool {
    ||| post == pre
    ||| (exists|i: Inst| spec_begin_call(pre, post, i))
    ||| (exists|i: Inst, h: Handle, o: Obj, acc: Access| spec_lend(pre, post, i, h, o, acc))
    ||| (exists|i: Inst, h: Handle, o: Obj, acc: Access| spec_adopt(pre, post, i, h, o, acc))
    ||| (exists|i: Inst, src: Handle, h_new: Handle| spec_derive(pre, post, i, src, h_new))
    ||| (exists|i: Inst, h: Handle| spec_downgrade(pre, post, i, h))
    ||| (exists|i: Inst, h: Handle| spec_release(pre, post, i, h))
    ||| (exists|i: Inst| spec_end_call(pre, post, i))
    ||| (exists|i: Inst, iface: Seq<char>, h1: Handle, a1: Access|
            spec_base_call1(pre, post, i, iface, h1, a1))
    ||| (exists|i: Inst, iface: Seq<char>, h1: Handle, a1: Access, h2: Handle, a2: Access|
            spec_base_call2(pre, post, i, iface, h1, a1, h2, a2))
}

/// R1 (`RegistrySafety.tla` `R1_LentBound`): every lent handle (and any handle originating
/// from `lend`, including derived views) exists only while its instance is in an active call.
pub open spec fn r1_lent_bound<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    forall|i: Inst, h: Handle|
        spec_slot_present(s, i, h) ==> {
            &&& (s.htable[i][h].hold == Hold::Lent ==> spec_in_call(s, i))
            &&& (s.htable[i][h].origin == Hold::Lent ==> spec_in_call(s, i))
        }
}

/// R1 (`RegistrySafety.tla` `R1_ReachValid`): every handle that reached a backend was live,
/// matched the interface, and had a valid hold.
pub open spec fn r1_reach_valid<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    s.last_reach.present ==> {
        &&& s.last_reach.e1.present
        &&& s.last_reach.e1.iface == s.last_reach.iface
        &&& (s.last_reach.e1.hold == Hold::Owned || s.last_reach.active)
        &&& (s.last_reach.two_arg ==> {
            &&& s.last_reach.e2.present
            &&& s.last_reach.e2.iface == s.last_reach.iface
            &&& (s.last_reach.e2.hold == Hold::Owned || s.last_reach.active)
        })
    }
}

/// R2 (`RegistrySafety.tla` `R2_WriteAccess`): write calls only reach `Access::Write` handles
/// on non-shared objects.
pub open spec fn r2_write_access<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    s.last_reach.present ==> {
        &&& (s.last_reach.a1 == Access::Write ==>
            s.last_reach.e1.present
            && s.last_reach.e1.access == Access::Write
            && !s.shared_objs.contains(s.last_reach.e1.obj))
        &&& (s.last_reach.two_arg && s.last_reach.a2 == Access::Write ==>
            s.last_reach.e2.present
            && s.last_reach.e2.access == Access::Write
            && !s.shared_objs.contains(s.last_reach.e2.obj))
    }
}

/// R2 (`RegistrySafety.tla` `R2_NoAlias`): two-argument calls never alias a handle when either writes.
pub open spec fn r2_no_alias<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    (s.last_reach.present && s.last_reach.two_arg && s.last_reach.h1 == s.last_reach.h2) ==>
        (s.last_reach.a1 == Access::Read && s.last_reach.a2 == Access::Read)
}

/// R2 (`RegistrySafety.tla` `R2_ExclusiveWriter`): at most one instance holds a write handle to any object.
pub open spec fn r2_exclusive_writer<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    forall|i1: Inst, i2: Inst, h1: Handle, h2: Handle|
        spec_slot_present(s, i1, h1)
        && s.htable[i1][h1].access == Access::Write
        && spec_slot_present(s, i2, h2)
        && s.htable[i2][h2].access == Access::Write
        && s.htable[i1][h1].obj == s.htable[i2][h2].obj
        ==> i1 == i2
}

/// R2 (`RegistrySafety.tla` `R2_SharedReadOnly`): shared read-only objects never carry write access.
pub open spec fn r2_shared_read_only<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    forall|i: Inst, h: Handle|
        spec_slot_present(s, i, h) && s.shared_objs.contains(s.htable[i][h].obj) ==>
            s.htable[i][h].access == Access::Read
}

/// Inductive handle-table invariant (`RegistryInductive.tla` `HandleInv`).
pub open spec fn spec_handles_inv<Inst, Obj>(s: SpecHandlesState<Inst, Obj>) -> bool {
    &&& forall|i: Inst, h: Handle|
        spec_slot_present(s, i, h) ==> s.htable[i][h].hold == s.htable[i][h].origin
    &&& r1_lent_bound(s)
    &&& r1_reach_valid(s)
    &&& r2_write_access(s)
    &&& r2_no_alias(s)
    &&& r2_exclusive_writer(s)
    &&& r2_shared_read_only(s)
}

/// Initiation: `spec_handles_init ==> spec_handles_inv`.
pub proof fn lemma_handles_init_inv<Inst, Obj>(s: SpecHandlesState<Inst, Obj>)
    requires
        spec_handles_init(s),
    ensures
        spec_handles_inv(s),
{
}

/// Safety implication: `spec_handles_inv` directly establishes all six R1/R2 clauses.
pub proof fn lemma_handles_inv_implies_r1_r2<Inst, Obj>(s: SpecHandlesState<Inst, Obj>)
    requires
        spec_handles_inv(s),
    ensures
        r1_lent_bound(s),
        r1_reach_valid(s),
        r2_write_access(s),
        r2_no_alias(s),
        r2_exclusive_writer(s),
        r2_shared_read_only(s),
{
}

/// Inductive step: every action in `spec_handles_next` preserves `spec_handles_inv` (and hence R1 and R2).
pub proof fn lemma_handles_next_preserves_inv<Inst, Obj>(
    pre: SpecHandlesState<Inst, Obj>,
    post: SpecHandlesState<Inst, Obj>,
)
    requires
        spec_handles_inv(pre),
        spec_handles_next(pre, post),
    ensures
        spec_handles_inv(post),
{
    if post == pre {
        return;
    }
    if exists|i: Inst| spec_begin_call(pre, post, i) {
        let i = choose|i: Inst| spec_begin_call(pre, post, i);
        assert forall|j: Inst, h: Handle| spec_slot_present(post, j, h) <==> spec_slot_present(pre, j, h) by {};
        assert forall|j: Inst, h: Handle| spec_slot_present(post, j, h) implies {
            &&& post.htable[j][h].hold == post.htable[j][h].origin
            &&& (post.htable[j][h].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][h].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][h].obj) ==> post.htable[j][h].access == Access::Read)
        } by {
            assert(spec_slot_present(pre, j, h));
            if j == i {
                assert(spec_in_call(post, i));
            } else {
                assert(spec_in_call(post, j) == spec_in_call(pre, j));
            }
        };
        assert(r2_exclusive_writer(post));
        assert(spec_handles_inv(post));
    } else if exists|i: Inst, h: Handle, o: Obj, acc: Access| spec_lend(pre, post, i, h, o, acc) {
        let (i, h, o, acc) = choose|i: Inst, h: Handle, o: Obj, acc: Access|
            spec_lend(pre, post, i, h, o, acc);
        assert forall|j: Inst, k: Handle| spec_slot_present(post, j, k) implies {
            &&& post.htable[j][k].hold == post.htable[j][k].origin
            &&& (post.htable[j][k].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][k].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][k].obj) ==> post.htable[j][k].access == Access::Read)
        } by {
            if j == i && k == h {
                assert(spec_in_call(post, i));
                if post.shared_objs.contains(o) {
                    assert(acc == Access::Read);
                }
            } else {
                assert(spec_slot_present(pre, j, k));
                assert(post.htable[j][k] == pre.htable[j][k]);
            }
        };
        assert forall|i1: Inst, i2: Inst, h1: Handle, h2: Handle|
            spec_slot_present(post, i1, h1)
            && post.htable[i1][h1].access == Access::Write
            && spec_slot_present(post, i2, h2)
            && post.htable[i2][h2].access == Access::Write
            && post.htable[i1][h1].obj == post.htable[i2][h2].obj
        implies i1 == i2 by {
            if i1 == i && h1 == h && i2 != i {
                assert(spec_slot_present(pre, i2, h2));
                assert(other_holds_write(pre, i, o));
                assert(false);
            } else if i2 == i && h2 == h && i1 != i {
                assert(spec_slot_present(pre, i1, h1));
                assert(other_holds_write(pre, i, o));
                assert(false);
            } else if !(i1 == i && h1 == h) && !(i2 == i && h2 == h) {
                assert(spec_slot_present(pre, i1, h1));
                assert(spec_slot_present(pre, i2, h2));
            }
        };
        assert(spec_handles_inv(post));
    } else if exists|i: Inst, h: Handle, o: Obj, acc: Access| spec_adopt(pre, post, i, h, o, acc) {
        let (i, h, o, acc) = choose|i: Inst, h: Handle, o: Obj, acc: Access|
            spec_adopt(pre, post, i, h, o, acc);
        assert forall|j: Inst, k: Handle| spec_slot_present(post, j, k) implies {
            &&& post.htable[j][k].hold == post.htable[j][k].origin
            &&& (post.htable[j][k].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][k].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][k].obj) ==> post.htable[j][k].access == Access::Read)
        } by {
            if j == i && k == h {
                if post.shared_objs.contains(o) {
                    assert(acc == Access::Read);
                }
            } else {
                assert(spec_slot_present(pre, j, k));
                assert(post.htable[j][k] == pre.htable[j][k]);
            }
        };
        assert forall|i1: Inst, i2: Inst, h1: Handle, h2: Handle|
            spec_slot_present(post, i1, h1)
            && post.htable[i1][h1].access == Access::Write
            && spec_slot_present(post, i2, h2)
            && post.htable[i2][h2].access == Access::Write
            && post.htable[i1][h1].obj == post.htable[i2][h2].obj
        implies i1 == i2 by {
            if i1 == i && h1 == h && i2 != i {
                assert(spec_slot_present(pre, i2, h2));
                assert(other_holds_write(pre, i, o));
                assert(false);
            } else if i2 == i && h2 == h && i1 != i {
                assert(spec_slot_present(pre, i1, h1));
                assert(other_holds_write(pre, i, o));
                assert(false);
            } else if !(i1 == i && h1 == h) && !(i2 == i && h2 == h) {
                assert(spec_slot_present(pre, i1, h1));
                assert(spec_slot_present(pre, i2, h2));
            }
        };
        assert(spec_handles_inv(post));
    } else if exists|i: Inst, src: Handle, h_new: Handle| spec_derive(pre, post, i, src, h_new) {
        let (i, src, h_new) = choose|i: Inst, src: Handle, h_new: Handle|
            spec_derive(pre, post, i, src, h_new);
        assert forall|j: Inst, k: Handle| spec_slot_present(post, j, k) implies {
            &&& post.htable[j][k].hold == post.htable[j][k].origin
            &&& (post.htable[j][k].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][k].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][k].obj) ==> post.htable[j][k].access == Access::Read)
        } by {
            let eff_k = if j == i && k == h_new { src } else { k };
            assert(spec_slot_present(pre, j, eff_k));
            assert(post.htable[j][k] == pre.htable[j][eff_k]);
        };
        assert forall|i1: Inst, i2: Inst, h1: Handle, h2: Handle|
            spec_slot_present(post, i1, h1)
            && post.htable[i1][h1].access == Access::Write
            && spec_slot_present(post, i2, h2)
            && post.htable[i2][h2].access == Access::Write
            && post.htable[i1][h1].obj == post.htable[i2][h2].obj
        implies i1 == i2 by {
            let eff_h1 = if i1 == i && h1 == h_new { src } else { h1 };
            let eff_h2 = if i2 == i && h2 == h_new { src } else { h2 };
            assert(spec_slot_present(pre, i1, eff_h1));
            assert(spec_slot_present(pre, i2, eff_h2));
            assert(pre.htable[i1][eff_h1].access == Access::Write);
            assert(pre.htable[i2][eff_h2].access == Access::Write);
            assert(pre.htable[i1][eff_h1].obj == pre.htable[i2][eff_h2].obj);
        };
        assert(spec_handles_inv(post));
    } else if exists|i: Inst, h: Handle| spec_downgrade(pre, post, i, h) {
        let (i, h) = choose|i: Inst, h: Handle| spec_downgrade(pre, post, i, h);
        assert forall|j: Inst, k: Handle| spec_slot_present(post, j, k) implies {
            &&& post.htable[j][k].hold == post.htable[j][k].origin
            &&& (post.htable[j][k].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][k].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][k].obj) ==> post.htable[j][k].access == Access::Read)
        } by {
            assert(spec_slot_present(pre, j, k));
        };
        assert forall|i1: Inst, i2: Inst, h1: Handle, h2: Handle|
            spec_slot_present(post, i1, h1)
            && post.htable[i1][h1].access == Access::Write
            && spec_slot_present(post, i2, h2)
            && post.htable[i2][h2].access == Access::Write
            && post.htable[i1][h1].obj == post.htable[i2][h2].obj
        implies i1 == i2 by {
            assert(!(i1 == i && h1 == h));
            assert(!(i2 == i && h2 == h));
            assert(spec_slot_present(pre, i1, h1));
            assert(spec_slot_present(pre, i2, h2));
        };
        assert(spec_handles_inv(post));
    } else if exists|i: Inst, h: Handle| spec_release(pre, post, i, h) {
        let (i, h) = choose|i: Inst, h: Handle| spec_release(pre, post, i, h);
        assert forall|j: Inst, k: Handle| spec_slot_present(post, j, k) implies {
            &&& spec_slot_present(pre, j, k)
            &&& post.htable[j][k] == pre.htable[j][k]
            &&& post.htable[j][k].hold == post.htable[j][k].origin
            &&& (post.htable[j][k].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][k].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][k].obj) ==> post.htable[j][k].access == Access::Read)
        } by {
            if j == i {
                assert(post.htable[i] == pre.htable[i].remove(h));
                assert(k != h);
                assert(pre.htable[i].dom().contains(k));
                assert(spec_slot_present(pre, i, k));
                assert(post.htable[i][k] == pre.htable[i][k]);
            } else {
                assert(post.htable[j] == pre.htable[j]);
                assert(spec_slot_present(pre, j, k));
            }
        };
        assert(r2_exclusive_writer(post));
        assert(spec_handles_inv(post));
    } else if exists|i: Inst| spec_end_call(pre, post, i) {
        let i = choose|i: Inst| spec_end_call(pre, post, i);
        assert forall|j: Inst, h: Handle| spec_slot_present(post, j, h) implies {
            &&& spec_slot_present(pre, j, h)
            &&& post.htable[j][h] == pre.htable[j][h]
            &&& post.htable[j][h].hold == post.htable[j][h].origin
            &&& (post.htable[j][h].hold == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.htable[j][h].origin == Hold::Lent ==> spec_in_call(post, j))
            &&& (post.shared_objs.contains(post.htable[j][h].obj) ==> post.htable[j][h].access == Access::Read)
        } by {
            if j == i {
                assert(spec_slot_present(pre, i, h));
                assert(post.htable[i][h] == pre.htable[i][h]);
                assert(pre.htable[i][h].hold == Hold::Owned);
                assert(pre.htable[i][h].origin == pre.htable[i][h].hold);
            } else {
                assert(post.htable.dom().contains(j));
                assert(pre.htable.dom().contains(j));
                assert(post.htable[j] == pre.htable[j]);
                assert(spec_slot_present(pre, j, h));
                assert(spec_in_call(post, j) == spec_in_call(pre, j));
            }
        };
        assert(r2_exclusive_writer(post));
        assert(r1_reach_valid(post));
        assert(r2_write_access(post));
        assert(r2_no_alias(post));
        assert(spec_handles_inv(post));
    } else if exists|i: Inst, iface: Seq<char>, h1: Handle, a1: Access|
        spec_base_call1(pre, post, i, iface, h1, a1)
    {
        let (i, iface, h1, a1) = choose|i: Inst, iface: Seq<char>, h1: Handle, a1: Access|
            spec_base_call1(pre, post, i, iface, h1, a1);
        assert forall|j: Inst, h: Handle| spec_slot_present(post, j, h) <==> spec_slot_present(pre, j, h) by {};
        assert forall|j: Inst| spec_in_call(post, j) <==> spec_in_call(pre, j) by {};
        assert(spec_slot_present(pre, i, h1));
        if a1 == Access::Write {
            assert(pre.htable[i][h1].access == Access::Write);
            assert(!pre.shared_objs.contains(pre.htable[i][h1].obj));
        }
        assert(r1_lent_bound(post));
        assert(r2_exclusive_writer(post));
        assert(r2_shared_read_only(post));
        assert(spec_handles_inv(post));
    } else {
        assert(exists|i: Inst, iface: Seq<char>, h1: Handle, a1: Access, h2: Handle, a2: Access|
            spec_base_call2(pre, post, i, iface, h1, a1, h2, a2));
        let (i, iface, h1, a1, h2, a2) =
            choose|i: Inst, iface: Seq<char>, h1: Handle, a1: Access, h2: Handle, a2: Access|
                spec_base_call2(pre, post, i, iface, h1, a1, h2, a2);
        assert forall|j: Inst, h: Handle| spec_slot_present(post, j, h) <==> spec_slot_present(pre, j, h) by {};
        assert forall|j: Inst| spec_in_call(post, j) <==> spec_in_call(pre, j) by {};
        assert(spec_slot_present(pre, i, h1));
        assert(spec_slot_present(pre, i, h2));
        if a1 == Access::Write {
            assert(pre.htable[i][h1].access == Access::Write);
            assert(!pre.shared_objs.contains(pre.htable[i][h1].obj));
        }
        if a2 == Access::Write {
            assert(pre.htable[i][h2].access == Access::Write);
            assert(!pre.shared_objs.contains(pre.htable[i][h2].obj));
        }
        assert(r1_lent_bound(post));
        assert(r2_exclusive_writer(post));
        assert(r2_shared_read_only(post));
        assert(spec_handles_inv(post));
    }
}

/// Projects a concrete `Handles<T>` table into a `SpecHandlesState` slot map for instance `i`.
pub open spec fn handles_to_spec_map<T>(tbl: &Handles<T>) -> Map<Handle, SpecHandleEntry<T>> {
    Map::new(
        tbl.view_map().dom(),
        |h: Handle| {
            let e = tbl.view_map()[h];
            SpecHandleEntry {
                present: true,
                obj: e.object,
                iface: e.interface@,
                access: e.access,
                hold: e.hold,
                origin: e.hold,
            }
        },
    )
}

/// Refinement: `Handles::lend` performs a `spec_lend` step of `spec_handles_next`.
pub proof fn lemma_refines_lend<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    h: Handle,
    interface: &'static str,
    obj: T,
    access: Access,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        h != 0,
        !pre_tbl.view_map().dom().contains(h),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h,
            Entry { object: obj, interface, access, hold: Hold::Lent },
        ),
        spec_in_call(pre_s, i),
        pre_s.obj_iface.dom().contains(obj),
        pre_s.obj_iface[obj] == interface@,
        access == Access::Write ==> !pre_s.shared_objs.contains(obj),
        access == Access::Write ==> !other_holds_write(pre_s, i, obj),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_lend(pre_s, post_s, i, h, obj, access),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    let entry = SpecHandleEntry {
        present: true,
        obj,
        iface: pre_s.obj_iface[obj],
        access,
        hold: Hold::Lent,
        origin: Hold::Lent,
    };
    assert(handles_to_spec_map(post_tbl) =~= pre_s.htable[i].insert(h, entry));
    assert(spec_lend(pre_s, post_s, i, h, obj, access));
    post_s
}

/// Refinement: `Handles::adopt` performs a `spec_adopt` step of `spec_handles_next`.
pub proof fn lemma_refines_adopt<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    h: Handle,
    interface: &'static str,
    obj: T,
    access: Access,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        h != 0,
        !pre_tbl.view_map().dom().contains(h),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h,
            Entry { object: obj, interface, access, hold: Hold::Owned },
        ),
        spec_in_call(pre_s, i),
        pre_s.obj_iface.dom().contains(obj),
        pre_s.obj_iface[obj] == interface@,
        access == Access::Write ==> !pre_s.shared_objs.contains(obj),
        access == Access::Write ==> !other_holds_write(pre_s, i, obj),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_adopt(pre_s, post_s, i, h, obj, access),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    let entry = SpecHandleEntry {
        present: true,
        obj,
        iface: pre_s.obj_iface[obj],
        access,
        hold: Hold::Owned,
        origin: Hold::Owned,
    };
    assert(handles_to_spec_map(post_tbl) =~= pre_s.htable[i].insert(h, entry));
    assert(spec_adopt(pre_s, post_s, i, h, obj, access));
    post_s
}

/// Refinement: `Handles::derive` (same underlying object identity) performs a `spec_derive` step.
pub proof fn lemma_refines_derive<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    src: Handle,
    h_new: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        h_new != 0,
        pre_tbl.view_map().dom().contains(src),
        !pre_tbl.view_map().dom().contains(h_new),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h_new,
            pre_tbl.view_map()[src],
        ),
        spec_in_call(pre_s, i),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_derive(pre_s, post_s, i, src, h_new),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(handles_to_spec_map(post_tbl) =~= pre_s.htable[i].insert(h_new, pre_s.htable[i][src]));
    assert(spec_derive(pre_s, post_s, i, src, h_new));
    post_s
}

/// Refinement: `Handles::downgrade` performs a `spec_downgrade` step of `spec_handles_next`.
pub proof fn lemma_refines_downgrade<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    h: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        pre_tbl.view_map().dom().contains(h),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h,
            Entry {
                object: pre_tbl.view_map()[h].object,
                interface: pre_tbl.view_map()[h].interface,
                access: Access::Read,
                hold: pre_tbl.view_map()[h].hold,
            },
        ),
        spec_in_call(pre_s, i),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_downgrade(pre_s, post_s, i, h),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    let e = pre_s.htable[i][h];
    let updated = SpecHandleEntry {
        present: true,
        obj: e.obj,
        iface: e.iface,
        access: Access::Read,
        hold: e.hold,
        origin: e.origin,
    };
    assert(handles_to_spec_map(post_tbl) =~= pre_s.htable[i].insert(h, updated));
    assert(spec_downgrade(pre_s, post_s, i, h));
    post_s
}

/// Refinement: `Handles::release` performs a `spec_release` step of `spec_handles_next`.
pub proof fn lemma_refines_release<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    h: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        pre_tbl.view_map().dom().contains(h),
        pre_tbl.view_map()[h].hold == Hold::Owned,
        post_tbl.view_map() =~= pre_tbl.view_map().remove(h),
        spec_in_call(pre_s, i),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_release(pre_s, post_s, i, h),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(handles_to_spec_map(post_tbl) =~= pre_s.htable[i].remove(h));
    assert(spec_release(pre_s, post_s, i, h));
    post_s
}

/// Refinement: `Handles::end_call` performs a `spec_end_call` step of `spec_handles_next`.
pub proof fn lemma_refines_end_call<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    cleared_reach: SpecReach<Inst, T>,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        spec_in_call(pre_s, i),
        !cleared_reach.present,
        forall|h: Handle| post_tbl.view_map().dom().contains(h) ==>
            post_tbl.view_map()[h].hold == Hold::Owned,
        forall|h: Handle|
            pre_tbl.view_map().dom().contains(h) && pre_tbl.view_map()[h].hold == Hold::Lent ==>
                !post_tbl.view_map().dom().contains(h),
        forall|h: Handle|
            pre_tbl.view_map().dom().contains(h) && pre_tbl.view_map()[h].hold == Hold::Owned ==>
                post_tbl.view_map().dom().contains(h)
                && post_tbl.view_map()[h] == pre_tbl.view_map()[h],
        forall|h: Handle| post_tbl.view_map().dom().contains(h) ==>
            pre_tbl.view_map().dom().contains(h),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_end_call(pre_s, post_s, i),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call.insert(i, false),
        last_reach: cleared_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(spec_end_call(pre_s, post_s, i));
    post_s
}

/// Refinement: a passing `Handles::check` (or `check_mut`) performs `spec_base_call1`.
pub proof fn lemma_refines_base_call1<Inst, T>(
    tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    interface: &'static str,
    h1: Handle,
    a1: Access,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(tbl),
        spec_in_call(pre_s, i),
        tbl.check_spec(h1, interface, a1),
    ensures
        spec_base_call1(pre_s, post_s, i, interface@, h1, a1),
        spec_handles_next(pre_s, post_s),
{
    let e1 = pre_s.htable[i][h1];
    let post_s = SpecHandlesState {
        htable: pre_s.htable,
        in_call: pre_s.in_call,
        last_reach: SpecReach {
            present: true,
            inst: i,
            iface: interface@,
            two_arg: false,
            h1,
            a1,
            e1,
            h2: h1,
            a2: Access::Read,
            e2: e1,
            active: true,
        },
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(spec_handle_check_ok(pre_s, i, h1, interface@, a1));
    assert(spec_base_call1(pre_s, post_s, i, interface@, h1, a1));
    post_s
}

/// Refinement: a passing two-argument `Handles::borrow` performs `spec_base_call2`.
pub proof fn lemma_refines_base_call2<Inst, T>(
    tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    interface: &'static str,
    h1: Handle,
    a1: Access,
    h2: Handle,
    a2: Access,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(tbl),
        spec_in_call(pre_s, i),
        tbl.borrow_spec(interface, seq![(h1, a1), (h2, a2)]),
    ensures
        spec_base_call2(pre_s, post_s, i, interface@, h1, a1, h2, a2),
        spec_handles_next(pre_s, post_s),
{
    let args = seq![(h1, a1), (h2, a2)];
    assert(args.len() == 2);
    assert(args[0].0 == h1 && args[0].1 == a1);
    assert(args[1].0 == h2 && args[1].1 == a2);
    assert(tbl.check_spec(args[0].0, interface, args[0].1));
    assert(tbl.check_spec(args[1].0, interface, args[1].1));
    assert(h1 == h2 ==> a1 == Access::Read && a2 == Access::Read);
    let post_s = SpecHandlesState {
        htable: pre_s.htable,
        in_call: pre_s.in_call,
        last_reach: SpecReach {
            present: true,
            inst: i,
            iface: interface@,
            two_arg: true,
            h1,
            a1,
            e1: pre_s.htable[i][h1],
            h2,
            a2,
            e2: pre_s.htable[i][h2],
            active: true,
        },
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(spec_base_call2(pre_s, post_s, i, interface@, h1, a1, h2, a2));
    post_s
}

/// Refinement: `Handles::downgrade_owned` preserves `spec_handles_inv` (finite composition of `spec_downgrade`).
pub proof fn lemma_refines_downgrade_owned<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    interface: &'static str,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        spec_handles_inv(pre_s),
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        post_tbl.view_map().dom() =~= pre_tbl.view_map().dom(),
        forall|h: Handle| pre_tbl.view_map().dom().contains(h) ==> {
            let old_e = pre_tbl.view_map()[h];
            let new_e = post_tbl.view_map()[h];
            &&& new_e.object == old_e.object
            &&& new_e.interface == old_e.interface
            &&& new_e.hold == old_e.hold
            &&& if old_e.interface@ == interface@ && old_e.hold == Hold::Owned {
                new_e.access == Access::Read
            } else {
                new_e.access == old_e.access
            }
        },
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_handles_inv(post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert forall|j: Inst, h: Handle| spec_slot_present(post_s, j, h) implies {
        &&& spec_slot_present(pre_s, j, h)
        &&& post_s.htable[j][h].hold == post_s.htable[j][h].origin
        &&& post_s.htable[j][h].hold == pre_s.htable[j][h].hold
        &&& post_s.htable[j][h].obj == pre_s.htable[j][h].obj
        &&& (post_s.htable[j][h].access == Access::Write ==> pre_s.htable[j][h].access == Access::Write)
        &&& (post_s.shared_objs.contains(post_s.htable[j][h].obj) ==> post_s.htable[j][h].access == Access::Read)
    } by {
        if j == i {
            assert(post_tbl.view_map().dom().contains(h));
            assert(pre_tbl.view_map().dom().contains(h));
            assert(spec_slot_present(pre_s, i, h));
            if post_s.shared_objs.contains(post_s.htable[i][h].obj) {
                assert(pre_s.htable[i][h].access == Access::Read);
                assert(post_s.htable[i][h].access == Access::Read);
            }
        } else {
            assert(spec_slot_present(pre_s, j, h));
            assert(post_s.htable[j][h] == pre_s.htable[j][h]);
        }
    };
    assert forall|i1: Inst, i2: Inst, h1: Handle, h2: Handle|
        spec_slot_present(post_s, i1, h1)
        && post_s.htable[i1][h1].access == Access::Write
        && spec_slot_present(post_s, i2, h2)
        && post_s.htable[i2][h2].access == Access::Write
        && post_s.htable[i1][h1].obj == post_s.htable[i2][h2].obj
    implies i1 == i2 by {
        assert(spec_slot_present(pre_s, i1, h1));
        assert(spec_slot_present(pre_s, i2, h2));
        assert(pre_s.htable[i1][h1].access == Access::Write);
        assert(pre_s.htable[i2][h2].access == Access::Write);
    };
    post_s
}

/// Refinement: `Handles::take` removes a single live handle and preserves `spec_handles_inv`.
pub proof fn lemma_refines_take<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    h: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        spec_handles_inv(pre_s),
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl),
        pre_tbl.view_map().dom().contains(h),
        post_tbl.view_map() =~= pre_tbl.view_map().remove(h),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        spec_handles_inv(post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert forall|j: Inst, k: Handle| spec_slot_present(post_s, j, k) implies
        spec_slot_present(pre_s, j, k) && post_s.htable[j][k] == pre_s.htable[j][k]
    by {
        if j == i {
            assert(k != h);
        }
    };
    post_s
}

} // verus!

impl PartialOrd for Access {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Access {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Read, Self::Read) | (Self::Write, Self::Write) => Ordering::Equal,
            (Self::Read, Self::Write) => Ordering::Less,
            (Self::Write, Self::Read) => Ordering::Greater,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TENSOR: &str = "Tensor";
    const QUEUE: &str = "Queue";

    #[test]
    fn a_weight_passed_as_a_written_argument_is_refused() {
        let mut handles = Handles::new();
        let weight = handles.adopt(TENSOR, "weight", Access::Read);
        let present = handles.lend(TENSOR, "present", Access::Write);

        assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
        assert_eq!(
            handles.check(weight, TENSOR, Access::Write),
            Err(Fault::ReadOnly(weight))
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(weight, Access::Read), (present, Access::Write)]),
            Ok(())
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Read), (weight, Access::Write)]),
            Err(Fault::ReadOnly(weight))
        );
    }

    #[test]
    fn a_lent_handle_ends_with_its_call_and_an_owned_one_stays() {
        let mut handles = Handles::new();
        let weight = handles.adopt(TENSOR, "weight", Access::Read);
        let past = handles.lend(TENSOR, "past", Access::Read);

        handles.end_call();

        assert_eq!(
            handles.check(past, TENSOR, Access::Read),
            Err(Fault::NoHandle(past))
        );
        assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
        assert_eq!(handles.len(), 1);
    }

    #[test]
    fn a_view_has_no_more_access_than_its_source_and_ends_with_it() {
        let mut handles = Handles::new();
        let past = handles.lend(TENSOR, "past", Access::Read);
        let head = handles.derive(past, "past[..4]").expect("derive past");

        assert_eq!(
            handles.check(head, TENSOR, Access::Write),
            Err(Fault::ReadOnly(head))
        );

        handles.end_call();

        assert_eq!(
            handles.check(head, TENSOR, Access::Read),
            Err(Fault::NoHandle(head))
        );
    }

    #[test]
    fn a_handle_of_another_interface_is_refused() {
        let mut handles = Handles::new();
        let queue = handles.lend(QUEUE, "queue", Access::Read);

        assert_eq!(
            handles.check(queue, TENSOR, Access::Read),
            Err(Fault::WrongInterface {
                handle: queue,
                expected: TENSOR.to_owned(),
                found: QUEUE.to_owned(),
            })
        );
    }

    #[test]
    fn one_call_cannot_write_an_object_it_names_twice() {
        let mut handles = Handles::new();
        let present = handles.lend(TENSOR, "present", Access::Write);

        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Read), (present, Access::Read)]),
            Ok(())
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Read), (present, Access::Write)]),
            Err(Fault::Aliased(present))
        );
    }

    #[test]
    fn what_open_made_is_read_only_once_published() {
        let mut handles = Handles::new();
        let table = handles.adopt(TENSOR, "rope table", Access::Write);

        assert!(handles.check(table, TENSOR, Access::Write).is_ok());

        handles.downgrade(table).expect("downgrade table");

        assert_eq!(
            handles.check(table, TENSOR, Access::Write),
            Err(Fault::ReadOnly(table))
        );
        assert_eq!(handles.release(table), Some("rope table"));
    }

    #[test]
    fn take_removes_lent_and_owned_handles_cleanly() {
        let mut handles = Handles::new();
        let lent1 = handles.lend(TENSOR, "l1", Access::Write);
        let lent2 = handles.lend(TENSOR, "l2", Access::Read);
        let owned = handles.adopt(TENSOR, "o1", Access::Write);

        assert_eq!(handles.take(lent1, TENSOR), Ok("l1"));
        assert_eq!(handles.len(), 2);
        assert_eq!(
            handles.check(lent1, TENSOR, Access::Read),
            Err(Fault::NoHandle(lent1))
        );

        handles.end_call();
        assert_eq!(handles.len(), 1);
        assert_eq!(
            handles.check(lent2, TENSOR, Access::Read),
            Err(Fault::NoHandle(lent2))
        );
        assert_eq!(handles.take(owned, TENSOR), Ok("o1"));
        assert!(handles.is_empty());
    }
}
