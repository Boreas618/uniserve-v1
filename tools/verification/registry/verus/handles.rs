//! Unbounded Verus proof of `Handles<T>`, isomorphic to `specs/core/src/handles.rs`.
//!
//! Proves for arbitrary table size (`slots.len() <= u32::MAX`) that every operation
//! (`new`, `lend`, `adopt`, `derive`, `downgrade`, `check`, `borrow`, `release`,
//! `end_call`, `len`, `is_empty`) preserves the bidirectional consistency of `slots`,
//! `free`, and `lent`, and satisfies:
//! - R1: a valid handle comes only from a live lent call or an unreleased owned entry;
//!   `end_call` removes every lent handle (including derived views) and preserves every
//!   owned handle; `release` removes only owned handles.
//! - R2: write access succeeds only for `Access::Write` entries; `borrow` rejects any
//!   call that aliases a handle when either access writes.
//! - `derive` never escalates access and preserves `hold`.
//! - `downgrade` permanently strips write access while preserving object, interface, and hold.

use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// The name of an object in one instance's table. `0` names nothing.
pub type Handle = u32;

/// What the holder of a handle may do with its object. Writing includes reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// How long a handle names its object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Lent,
    Owned,
}

/// A fault raised when a handle check or borrow fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    NoHandle(Handle),
    WrongInterface {
        handle: Handle,
        expected: &'static str,
        found: &'static str,
    },
    ReadOnly(Handle),
    Aliased(Handle),
}

pub open spec fn access_allows(held: Access, required: Access) -> bool {
    match (held, required) {
        (Access::Read, Access::Write) => false,
        _ => true,
    }
}

pub fn access_lt(held: Access, required: Access) -> (res: bool)
    ensures
        res == !access_allows(held, required),
{
    match (held, required) {
        (Access::Read, Access::Write) => true,
        _ => false,
    }
}

pub struct Entry<T> {
    pub object: T,
    pub interface: &'static str,
    pub access: Access,
    pub hold: Hold,
}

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
        forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j ==> s[i] != s[j],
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
    assert forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && i != j implies s[i] != s[j] by {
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

impl<T> Handles<T> {
    pub closed spec fn slots_bounded(&self) -> bool {
        self.slots@.len() <= u32::MAX as int
    }

    pub closed spec fn has_room(&self) -> bool {
        self.free@.len() > 0 || self.slots@.len() < u32::MAX as int
    }

    pub closed spec fn lent_len(&self) -> nat {
        self.lent@.len()
    }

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

    pub closed spec fn wf(&self) -> bool {
        &&& self.slots_bounded()
        &&& self.free_wf()
        &&& self.lent_wf()
    }

    pub closed spec fn valid_handle(&self, h: Handle) -> bool {
        1 <= h as int <= self.slots@.len() && self.slots@[h as int - 1].is_some()
    }

    pub closed spec fn get_entry(&self, h: Handle) -> Entry<T>
        recommends
            self.valid_handle(h),
    {
        self.slots@[h as int - 1].unwrap()
    }

    pub closed spec fn valid_set(&self) -> Set<Handle> {
        handle_range(self.slots@.len()).filter(|h: Handle| self.valid_handle(h))
    }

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
            0 <= i < arguments.len() && 0 <= j < arguments.len() && i != j && arguments[i].0 == arguments[j].0 ==>
                arguments[i].1 == Access::Read && arguments[j].1 == Access::Read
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
                        let k = choose|k: int| 0 <= k < old(self).free@.len() && old(self).free@[k] == (idx + 1) as Handle;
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
                        let k = choose|k: int| 0 <= k < old(self).free@.len() && old(self).free@[k] == (idx + 1) as Handle;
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

    /// Lends `object` for the call in progress.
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
                        let k = choose|k: int| 0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
                        assert(self.lent@[k] == (idx + 1) as Handle);
                    }
                }
            };
            assert(self.lent_wf());
        }
        handle
    }

    /// Hands the package an object it holds until it releases it.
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
                            let k = choose|k: int| 0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
                            assert(self.lent@[k] == (idx + 1) as Handle);
                        }
                    }
                }
            };
            assert(self.lent_wf());
        }
        handle
    }

    /// Names a view of `source`'s object: same interface, no more access than `source`, same hold.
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
                    &&& access_allows(old(self).view_map()[source].access, final(self).view_map()[handle].access)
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
                                let k = choose|k: int| 0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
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
                                    let k = choose|k: int| 0 <= k < old(self).lent@.len() && old(self).lent@[k] == (idx + 1) as Handle;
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

    /// Ends the package's right to write the object `handle` names.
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
        // Take the entry out by swapping with a trailing None slot so `T` needs no `Copy`.
        self.slots.push(None);
        let old_slot = self.slots.swap_remove(idx);
        match old_slot {
            Some(e) => {
                let updated = Entry {
                    object: e.object,
                    interface: e.interface,
                    access: Access::Read,
                    hold: e.hold,
                };
                self.slots.push(Some(updated));
                let _ = self.slots.swap_remove(idx);
            }
            None => {
                proof { assert(false); }
            }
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

    /// Checks a single handle for interface and access (R1 + R2 single-handle check).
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
                Err(Fault::Aliased(_)) => false,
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
                expected: interface,
                found: entry.interface,
            });
        }
        if access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }
        Ok(&entry.object)
    }

    /// Checks the handles one call names together: each individually and no aliased writes (R2).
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
                other_idx = other_idx + 1;
            }
            index = index + 1;
        }
        Ok(())
    }

    /// Ends the package's hold of an owned object and returns it. Refuses lent or invalid handles.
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
        self.slots.push(None);
        let removed = self.slots.swap_remove(idx);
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
        while self.lent.len() > 0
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

            let handle = self.lent.pop().unwrap();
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
                assert forall|j: int| 0 <= j < self.slots@.len() && (#[trigger] self.slots@[j]).is_none() implies
                    exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (j + 1) as Handle
                by {
                    if j == idx as int {
                        assert(self.free@[self.free@.len() - 1] == handle);
                    } else {
                        assert(prev_slots[j].is_none());
                        let k = choose|k: int| 0 <= k < prev_free.len() && prev_free[k] == (j + 1) as Handle;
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
                                let k = choose|k: int| 0 <= k < prev_lent.len() && prev_lent[k] == (j + 1) as Handle;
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

fn main() {}

} // verus!
