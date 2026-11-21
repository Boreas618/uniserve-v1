//! The handles of the module instances of one store: every object of the base a package can reach.
//!
//! A package names an object of the base by a handle. It holds a handle only because the call in
//! progress lent it one, or because it made the object itself. Each entry records the interface
//! the object is of, what the holder may do with it, how long the handle lasts, and which module
//! instance holds it. The registry checks all of them before a call reaches the object's
//! implementation, so a package reaches nothing it was not lent, writes nothing it was lent to
//! read, and names nothing another module instance holds.
//!
//! One table holds the handles of every module instance of one store (the built-in packages'
//! module and the deployment's module), each instance its own: the entries a table holds for the
//! holder `i` are `Registry.tla`'s per-instance table `htable[i]`. No two live entries share a
//! number, so the base can key what it lent by the number alone. A number also carries the
//! generation of its slot, which advances each time the slot is freed: a number that named a
//! released entry names nothing until its slot has been reused `2^12` times.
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

/// The name of an object for the module instance that holds it. `0` names nothing.
///
/// Bits `0..20` are the number of the table's slot that holds the entry (`1..=2^20 - 1`), and
/// bits `20..32` the slot's generation, which advances by one (modulo `2^12`) each time the slot
/// is freed.
pub type Handle = u32;

/// A module instance whose handles a table holds (`Registry.tla` `Instances`): the instance whose
/// code runs reaches only the entries it holds.
pub type Holder = u32;

/// The largest slot number, which is also the most entries one table holds.
const MAX_NUMBER: u32 = 0xF_FFFF;

/// The largest generation of a slot: a slot counts its reuses modulo `2^12`.
const MAX_GENERATION: u32 = 0xFFF;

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
    /// The module instance the handle names the object for.
    pub holder: Holder,
    /// Whether the entry is passed in place to `holder` for a call of `holder`'s made by the
    /// instance that held it ([`Handles::pass`]): for `holder` it is lent for that call alone,
    /// whatever its `hold`, and goes back with [`Handles::restore`].
    pub passed: bool,
    /// The nesting depth of the call the entry was made in ([`Handles::nest`]): a lent entry ends
    /// when that call returns.
    pub frame: u32,
}

/// What [`Handles::pass`] changed of an entry, which [`Handles::restore`] puts back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Passed {
    pub holder: Holder,
    pub access: Access,
    pub passed: bool,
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

/// The slot number a handle names.
spec fn spec_number(handle: Handle) -> u32 {
    handle & 0xF_FFFFu32
}

/// The slot generation a handle names.
spec fn spec_generation(handle: Handle) -> u32 {
    handle >> 20u32
}

/// The handle of slot `number` at `generation`.
spec fn spec_handle(number: u32, generation: u32) -> Handle {
    (generation << 20u32) | number
}

/// Every handle is its slot number joined with its generation, each in its bits.
proof fn lemma_split(handle: u32)
    ensures
        handle == (((handle >> 20u32) << 20u32) | (handle & 0xF_FFFFu32)),
        (handle & 0xF_FFFFu32) <= 0xF_FFFFu32,
        (handle >> 20u32) <= 0xFFFu32,
{
    assert(handle == (((handle >> 20u32) << 20u32) | (handle & 0xF_FFFFu32))) by (bit_vector);
    assert((handle & 0xF_FFFFu32) <= 0xF_FFFFu32) by (bit_vector);
    assert((handle >> 20u32) <= 0xFFFu32) by (bit_vector);
}

/// A slot number and a generation joined into a handle are read back from it.
proof fn lemma_join(number: u32, generation: u32)
    requires
        number <= 0xF_FFFFu32,
        generation <= 0xFFFu32,
    ensures
        (((generation << 20u32) | number) & 0xF_FFFFu32) == number,
        (((generation << 20u32) | number) >> 20u32) == generation,
{
    assert((((generation << 20u32) | number) & 0xF_FFFFu32) == number) by (bit_vector)
        requires
            number <= 0xF_FFFFu32,
            generation <= 0xFFFu32,
    ;
    assert((((generation << 20u32) | number) >> 20u32) == generation) by (bit_vector)
        requires
            number <= 0xF_FFFFu32,
            generation <= 0xFFFu32,
    ;
}

/// Two handles of the same slot number and generation are one handle.
proof fn lemma_same_handle(a: u32, b: u32)
    requires
        spec_number(a) == spec_number(b),
        spec_generation(a) == spec_generation(b),
    ensures
        a == b,
{
    lemma_split(a);
    lemma_split(b);
}

/// The slot number of a handle.
fn number_of(handle: Handle) -> (number: u32)
    ensures
        number == spec_number(handle),
        number <= MAX_NUMBER,
{
    proof {
        lemma_split(handle);
    }
    handle & 0xF_FFFF
}

/// The slot generation of a handle.
fn generation_of(handle: Handle) -> (generation: u32)
    ensures
        generation == spec_generation(handle),
{
    handle >> 20
}

/// The handle of slot `number` at `generation`.
fn handle_from(number: u32, generation: u32) -> (handle: Handle)
    requires
        number <= MAX_NUMBER,
        generation <= MAX_GENERATION,
    ensures
        handle == spec_handle(number, generation),
        spec_number(handle) == number,
        spec_generation(handle) == generation,
{
    proof {
        lemma_join(number, generation);
    }
    (generation << 20) | number
}

/// The generation a freed slot takes: one more, modulo `2^12`.
fn next_generation(generation: u32) -> (next: u32)
    requires
        generation <= MAX_GENERATION,
    ensures
        next <= MAX_GENERATION,
{
    let next = (generation + 1) & MAX_GENERATION;
    proof {
        let g1 = (generation + 1) as u32;
        assert((g1 & 0xFFFu32) <= 0xFFFu32) by (bit_vector);
    }
    next
}

/// The handles of the module instances of one store.
#[derive(Debug)]
pub struct Handles<T> {
    /// `slots[number - 1]` is the entry of slot `number`, or none.
    slots: Vec<Option<Entry<T>>>,
    /// `generations[number - 1]` is the generation of slot `number`: the high bits of the handle
    /// that names its entry.
    generations: Vec<u32>,
    /// The numbers of the slots that hold no entry and may be given again.
    free: Vec<u32>,
    /// The handles lent for the calls in progress, in the order they were lent: their entries'
    /// frames never decrease along the list.
    lent: Vec<Handle>,
    /// The module instance whose code runs.
    holder: Holder,
    /// How many calls into another module instance are nested in the call in progress.
    depth: u32,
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
            res.spec_holder() == 0,
            res.spec_depth() == 0,
    {
        Self::new()
    }
}

impl<T> Handles<T> {
    /// The slots fit the numbering, each with its generation.
    pub closed spec fn slots_bounded(&self) -> bool {
        &&& self.slots@.len() <= MAX_NUMBER as int
        &&& self.generations@.len() == self.slots@.len()
        &&& forall|i: int|
            0 <= i < self.generations@.len() ==> #[trigger] self.generations@[i] <= MAX_GENERATION
    }

    /// Whether a new entry fits: a slot is free, or the slots can grow.
    pub closed spec fn has_room(&self) -> bool {
        self.free@.len() > 0 || self.slots@.len() < MAX_NUMBER as int
    }

    /// Number of currently tracked lent handles.
    pub closed spec fn lent_len(&self) -> nat {
        self.lent@.len()
    }

    /// The module instance whose code runs.
    pub closed spec fn spec_holder(&self) -> Holder {
        self.holder
    }

    /// How many calls into another module instance are nested in the call in progress.
    pub closed spec fn spec_depth(&self) -> u32 {
        self.depth
    }

    /// Bidirectional structural consistency between `slots` (`None`) and `free` (duplicate-free).
    pub closed spec fn free_wf(&self) -> bool {
        &&& forall|k: int| 0 <= k < self.free@.len() ==> {
            let n = #[trigger] self.free@[k];
            &&& 1 <= n as int <= self.slots@.len()
            &&& self.slots@[n as int - 1].is_none()
        }
        &&& forall|i: int, j: int|
            0 <= i < self.free@.len() && 0 <= j < self.free@.len() && i != j ==>
                self.free@[i] != self.free@[j]
        &&& forall|idx: int|
            0 <= idx < self.slots@.len() && (#[trigger] self.slots@[idx]).is_none() ==>
                exists|k: int| 0 <= k < self.free@.len() && self.free@[k] == (idx + 1) as u32
    }

    /// Consistency between the live lent entries and `lent` (duplicate-free, in non-decreasing
    /// frame order, no frame deeper than the calls in progress).
    pub closed spec fn lent_wf(&self) -> bool {
        let m = self.view_map();
        &&& forall|k: int| 0 <= k < self.lent@.len() ==> {
            let h = #[trigger] self.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].hold == Hold::Lent
            &&& m[h].frame <= self.depth
        }
        &&& forall|i: int, j: int|
            0 <= i < self.lent@.len() && 0 <= j < self.lent@.len() && i != j ==>
                self.lent@[i] != self.lent@[j]
        &&& forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].hold == Hold::Lent ==>
            self.lent@.contains(h)
        &&& forall|i: int, j: int|
            0 <= i <= j < self.lent@.len() ==>
                m[#[trigger] self.lent@[i]].frame <= m[#[trigger] self.lent@[j]].frame
    }

    /// Inductive structural invariant of `Handles<T>`.
    pub closed spec fn wf(&self) -> bool {
        &&& self.slots_bounded()
        &&& self.free_wf()
        &&& self.lent_wf()
    }

    /// Whether `h` names a live entry: its slot holds one, at its generation.
    pub closed spec fn valid_handle(&self, h: Handle) -> bool {
        let n = spec_number(h) as int;
        &&& 1 <= n <= self.slots@.len()
        &&& self.slots@[n - 1].is_some()
        &&& self.generations@[n - 1] == spec_generation(h)
    }

    /// Entry stored for live handle `h`.
    pub closed spec fn get_entry(&self, h: Handle) -> Entry<T>
        recommends
            self.valid_handle(h),
    {
        self.slots@[spec_number(h) as int - 1].unwrap()
    }

    /// The handle that names slot `idx` at its generation.
    pub closed spec fn handle_at(&self, idx: int) -> Handle {
        spec_handle((idx + 1) as u32, self.generations@[idx])
    }

    /// Finite set of all live handle identifiers.
    pub closed spec fn valid_set(&self) -> Set<Handle> {
        handle_range(u32::MAX as nat).filter(|h: Handle| self.valid_handle(h))
    }

    /// Abstract map from every live handle to its entry, whichever instance holds it.
    pub closed spec fn view_map(&self) -> Map<Handle, Entry<T>> {
        Map::new(
            self.valid_set(),
            |h: Handle| self.get_entry(h),
        )
    }

    /// Whether `handle` names an entry the running instance holds.
    pub open spec fn visible(&self, handle: Handle) -> bool {
        &&& self.view_map().dom().contains(handle)
        &&& self.view_map()[handle].holder == self.spec_holder()
    }

    /// Spec-level validity predicate for a single handle check (R1 + holder + interface + R2
    /// access).
    pub open spec fn check_spec(&self, handle: Handle, interface: &'static str, access: Access) -> bool {
        &&& self.visible(handle)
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
        lemma_handle_range_spec(u32::MAX as nat);
        assert(spec_number(0) == 0) by {
            assert((0u32 & 0xF_FFFFu32) == 0u32) by (bit_vector);
        };
        assert forall|h: Handle| self.valid_handle(h) implies 1 <= h as int by {
            if h == 0 {
                assert(spec_number(h) == 0);
            }
        };
    }

    /// The handle of slot `idx` reads back as its number and generation, names nothing but that
    /// slot at that generation, and names the slot's entry when it holds one.
    proof fn lemma_handle_at(&self, idx: int)
        requires
            self.slots_bounded(),
            0 <= idx < self.slots@.len(),
        ensures
            spec_number(self.handle_at(idx)) as int == idx + 1,
            spec_generation(self.handle_at(idx)) == self.generations@[idx],
            self.handle_at(idx) != 0,
            forall|h: Handle|
                spec_number(h) as int == idx + 1 && spec_generation(h) == self.generations@[idx]
                    ==> h == self.handle_at(idx),
            self.slots@[idx].is_some() ==> {
                &&& self.view_map().dom().contains(self.handle_at(idx))
                &&& self.view_map()[self.handle_at(idx)] == self.slots@[idx].unwrap()
            },
    {
        self.lemma_view_map_dom();
        let number = (idx + 1) as u32;
        let generation = self.generations@[idx];
        lemma_join(number, generation);
        assert((0u32 & 0xF_FFFFu32) == 0u32) by (bit_vector);
        assert forall|h: Handle|
            spec_number(h) as int == idx + 1 && spec_generation(h) == self.generations@[idx]
                implies h == self.handle_at(idx) by {
            lemma_same_handle(h, self.handle_at(idx));
        };
    }

    /// Two tables of the same slots, generations, free and lent lists, and depth, whose slots
    /// hold entries at the same places with the same hold and frame: the second is well formed
    /// and its handles are the first's, each naming the entry in its slot.
    proof fn lemma_reshape(&self, new: &Self)
        requires
            self.wf(),
            new.slots@.len() == self.slots@.len(),
            new.generations@ == self.generations@,
            new.free@ == self.free@,
            new.lent@ == self.lent@,
            new.depth == self.depth,
            forall|i: int| 0 <= i < self.slots@.len() ==>
                (#[trigger] new.slots@[i]).is_some() == self.slots@[i].is_some(),
            forall|i: int| 0 <= i < self.slots@.len() && self.slots@[i].is_some() ==> {
                &&& (#[trigger] new.slots@[i]).unwrap().hold == self.slots@[i].unwrap().hold
                &&& new.slots@[i].unwrap().frame == self.slots@[i].unwrap().frame
            },
        ensures
            new.wf(),
            new.view_map().dom() =~= self.view_map().dom(),
            forall|h: Handle| #[trigger] self.view_map().dom().contains(h) ==> {
                &&& self.view_map()[h] == self.slots@[spec_number(h) as int - 1].unwrap()
                &&& new.view_map()[h] == new.slots@[spec_number(h) as int - 1].unwrap()
                &&& new.view_map()[h].hold == self.view_map()[h].hold
                &&& new.view_map()[h].frame == self.view_map()[h].frame
            },
    {
        self.lemma_view_map_dom();
        new.lemma_view_map_dom();
        assert forall|h: Handle| new.valid_handle(h) <==> self.valid_handle(h) by {
            let n = spec_number(h) as int;
            if 1 <= n <= self.slots@.len() {
                assert(new.slots@[n - 1].is_some() == self.slots@[n - 1].is_some());
            }
        };
        assert(new.view_map().dom() =~= self.view_map().dom());
        assert(new.slots_bounded());
        assert(new.free_wf()) by {
            assert forall|idx: int|
                0 <= idx < new.slots@.len() && (#[trigger] new.slots@[idx]).is_none() implies
                    exists|k: int| 0 <= k < new.free@.len() && new.free@[k] == (idx + 1) as u32
            by {
                assert(self.slots@[idx].is_none());
            };
            assert forall|k: int| 0 <= k < new.free@.len() implies {
                let n = #[trigger] new.free@[k];
                &&& 1 <= n as int <= new.slots@.len()
                &&& new.slots@[n as int - 1].is_none()
            } by {
                let n = new.free@[k];
                assert(self.slots@[n as int - 1].is_none());
            };
        };
        assert(new.lent_wf()) by {
            let m = new.view_map();
            let o = self.view_map();
            assert forall|k: int| 0 <= k < new.lent@.len() implies {
                let h = #[trigger] new.lent@[k];
                &&& m.dom().contains(h)
                &&& m[h].hold == Hold::Lent
                &&& m[h].frame <= new.depth
            } by {
                let h = new.lent@[k];
                assert(self.lent@[k] == h);
                assert(o.dom().contains(h));
            };
            assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].hold == Hold::Lent implies
                new.lent@.contains(h)
            by {
                assert(o.dom().contains(h));
            };
            assert forall|i: int, j: int|
                0 <= i <= j < new.lent@.len() implies
                    m[#[trigger] new.lent@[i]].frame <= m[#[trigger] new.lent@[j]].frame
            by {
                assert(self.lent@[i] == new.lent@[i]);
                assert(self.lent@[j] == new.lent@[j]);
                assert(o.dom().contains(self.lent@[i]));
                assert(o.dom().contains(self.lent@[j]));
                assert(o[self.lent@[i]].frame <= o[self.lent@[j]].frame);
            };
        };
    }

    /// As [`Self::lemma_reshape`], for a table whose slots differ from this one's at `idx` alone.
    proof fn lemma_update_at(&self, new: &Self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            self.slots@[idx].is_some(),
            new.slots@.len() == self.slots@.len(),
            new.generations@ == self.generations@,
            new.free@ == self.free@,
            new.lent@ == self.lent@,
            new.depth == self.depth,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> new.slots@[i] == self.slots@[i],
            new.slots@[idx].is_some(),
            new.slots@[idx].unwrap().hold == self.slots@[idx].unwrap().hold,
            new.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame,
        ensures
            new.wf(),
            self.view_map().dom().contains(self.handle_at(idx)),
            self.view_map()[self.handle_at(idx)] == self.slots@[idx].unwrap(),
            new.view_map() =~= self.view_map().insert(self.handle_at(idx), new.slots@[idx].unwrap()),
    {
        self.lemma_handle_at(idx);
        assert forall|i: int| 0 <= i < self.slots@.len() implies
            (#[trigger] new.slots@[i]).is_some() == self.slots@[i].is_some() by {
            if i != idx {
                assert(new.slots@[i] == self.slots@[i]);
            }
        };
        assert forall|i: int| 0 <= i < self.slots@.len() && self.slots@[i].is_some() implies {
            &&& (#[trigger] new.slots@[i]).unwrap().hold == self.slots@[i].unwrap().hold
            &&& new.slots@[i].unwrap().frame == self.slots@[i].unwrap().frame
        } by {
            if i != idx {
                assert(new.slots@[i] == self.slots@[i]);
            }
        };
        self.lemma_reshape(new);
        let handle = self.handle_at(idx);
        assert forall|h: Handle| #[trigger] new.view_map().dom().contains(h) implies
            new.view_map()[h] == self.view_map().insert(handle, new.slots@[idx].unwrap())[h]
        by {
            if h != handle {
                if spec_number(h) as int == idx + 1 {
                    self.lemma_view_map_dom();
                    assert(spec_generation(h) == self.generations@[idx]);
                    assert(h == handle);
                }
                assert(new.slots@[spec_number(h) as int - 1] == self.slots@[spec_number(h) as int - 1]);
            }
        };
    }

    /// A table whose entries are this one's and `entry` at the new handle `handle`, lent (and
    /// then last of the lent list) or owned, made at the depth of the calls in progress, is well
    /// formed.
    proof fn lemma_inserted(&self, new: &Self, handle: Handle, entry: Entry<T>)
        requires
            self.wf(),
            new.slots_bounded(),
            new.free_wf(),
            !self.view_map().dom().contains(handle),
            new.view_map() =~= self.view_map().insert(handle, entry),
            new.depth == self.depth,
            entry.frame == self.depth,
            entry.hold == Hold::Lent ==> new.lent@ == self.lent@.push(handle),
            entry.hold == Hold::Owned ==> new.lent@ == self.lent@,
        ensures
            new.wf(),
    {
        let m = new.view_map();
        let o = self.view_map();
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            let h = #[trigger] new.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].hold == Hold::Lent
            &&& m[h].frame <= new.depth
        } by {
            if k < self.lent@.len() {
                let h = self.lent@[k];
                assert(new.lent@[k] == h);
                assert(o.dom().contains(h));
                assert(h != handle);
            }
        };
        assert forall|i: int, j: int|
            0 <= i < new.lent@.len() && 0 <= j < new.lent@.len() && i != j implies
                new.lent@[i] != new.lent@[j]
        by {
            if i < self.lent@.len() && j < self.lent@.len() {
                assert(new.lent@[i] == self.lent@[i]);
                assert(new.lent@[j] == self.lent@[j]);
            } else if i < self.lent@.len() {
                assert(o.dom().contains(self.lent@[i]));
                assert(new.lent@[i] == self.lent@[i]);
            } else {
                assert(o.dom().contains(self.lent@[j]));
                assert(new.lent@[j] == self.lent@[j]);
            }
        };
        assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].hold == Hold::Lent implies
            new.lent@.contains(h)
        by {
            if h == handle {
                assert(new.lent@[new.lent@.len() - 1] == handle);
            } else {
                assert(o.dom().contains(h));
                let k = choose|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == h;
                assert(new.lent@[k] == h);
            }
        };
        assert forall|i: int, j: int|
            0 <= i <= j < new.lent@.len() implies
                m[#[trigger] new.lent@[i]].frame <= m[#[trigger] new.lent@[j]].frame
        by {
            if j < self.lent@.len() {
                assert(new.lent@[i] == self.lent@[i]);
                assert(new.lent@[j] == self.lent@[j]);
                assert(o.dom().contains(self.lent@[i]));
                assert(o.dom().contains(self.lent@[j]));
                assert(self.lent@[i] != handle);
                assert(self.lent@[j] != handle);
            } else if i < self.lent@.len() {
                assert(new.lent@[i] == self.lent@[i]);
                assert(o.dom().contains(self.lent@[i]));
                assert(self.lent@[i] != handle);
            }
        };
    }

    /// A table whose entries are this one's without `handle`, whose lent list is this one's
    /// without its place `at` when the entry was lent, is well formed.
    proof fn lemma_removed(&self, new: &Self, handle: Handle, at: int)
        requires
            self.wf(),
            new.slots_bounded(),
            new.free_wf(),
            self.view_map().dom().contains(handle),
            new.view_map() =~= self.view_map().remove(handle),
            new.depth == self.depth,
            self.view_map()[handle].hold == Hold::Owned ==> new.lent@ == self.lent@,
            self.view_map()[handle].hold == Hold::Lent ==> {
                &&& 0 <= at < self.lent@.len()
                &&& self.lent@[at] == handle
                &&& new.lent@ == self.lent@.remove(at)
            },
        ensures
            new.wf(),
    {
        let m = new.view_map();
        let o = self.view_map();
        let lent = self.lent@;
        // The place in this table's lent list of the new list's `k`th handle.
        let old_index = |k: int| if self.view_map()[handle].hold == Hold::Lent && k >= at { k + 1 } else { k };
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            &&& 0 <= old_index(k) < lent.len()
            &&& lent[old_index(k)] == #[trigger] new.lent@[k]
            &&& (o[handle].hold == Hold::Lent ==> old_index(k) != at)
        } by {};
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            let h = #[trigger] new.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].hold == Hold::Lent
            &&& m[h].frame <= new.depth
        } by {
            let h = new.lent@[k];
            let ok = old_index(k);
            assert(lent[ok] == h);
            assert(o.dom().contains(h));
            if h == handle {
                if o[handle].hold == Hold::Lent {
                    assert(lent[at] == handle);
                    assert(ok != at);
                } else {
                    assert(o[h].hold == Hold::Lent);
                }
            }
        };
        assert forall|i: int, j: int|
            0 <= i < new.lent@.len() && 0 <= j < new.lent@.len() && i != j implies
                new.lent@[i] != new.lent@[j]
        by {
            assert(lent[old_index(i)] == new.lent@[i]);
            assert(lent[old_index(j)] == new.lent@[j]);
        };
        assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].hold == Hold::Lent implies
            new.lent@.contains(h)
        by {
            assert(o.dom().contains(h));
            assert(h != handle);
            let k = choose|k: int| 0 <= k < lent.len() && lent[k] == h;
            if o[handle].hold == Hold::Lent {
                assert(k != at);
                if k < at {
                    assert(new.lent@[k] == h);
                } else {
                    assert(new.lent@[k - 1] == h);
                }
            } else {
                assert(new.lent@[k] == h);
            }
        };
        assert forall|i: int, j: int|
            0 <= i <= j < new.lent@.len() implies
                m[#[trigger] new.lent@[i]].frame <= m[#[trigger] new.lent@[j]].frame
        by {
            let oi = old_index(i);
            let oj = old_index(j);
            assert(lent[oi] == new.lent@[i]);
            assert(lent[oj] == new.lent@[j]);
            assert(oi <= oj);
            assert(o.dom().contains(lent[oi]));
            assert(o.dom().contains(lent[oj]));
            assert(o[lent[oi]].frame <= o[lent[oj]].frame);
            assert(lent[oi] != handle) by {
                if o[handle].hold == Hold::Lent {
                    assert(oi != at);
                } else {
                    assert(o[lent[oi]].hold == Hold::Lent);
                }
            };
            assert(lent[oj] != handle) by {
                if o[handle].hold == Hold::Lent {
                    assert(oj != at);
                } else {
                    assert(o[lent[oj]].hold == Hold::Lent);
                }
            };
        };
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
        let live = all.filter(|s: u32| self.slots@[s as int - 1].is_some());

        lemma_handle_range_spec(n);
        lemma_no_dup_seq_to_set_len(self.free@);
        self.lemma_view_map_dom();

        assert(free_set.disjoint(live)) by {
            assert forall|s: u32| !(free_set.contains(s) && live.contains(s)) by {
                if free_set.contains(s) && live.contains(s) {
                    let k = choose|k: int| 0 <= k < self.free@.len() && self.free@[k] == s;
                    assert(self.slots@[s as int - 1].is_none());
                }
            };
        };
        assert(free_set.union(live) =~= all) by {
            assert forall|s: u32| free_set.union(live).contains(s) <==> all.contains(s) by {
                if free_set.contains(s) {
                    let k = choose|k: int| 0 <= k < self.free@.len() && self.free@[k] == s;
                    assert(1 <= s as int <= n);
                }
                if all.contains(s) {
                    let idx = s as int - 1;
                    if self.slots@[idx].is_none() {
                        let k = choose|k: int| 0 <= k < self.free@.len() && self.free@[k] == (idx + 1) as u32;
                        assert(self.free@[k] == s);
                    }
                }
            };
        };
        lemma_set_disjoint_lens(free_set, live);
        assert(live.subset_of(all));

        // Each live slot is named by one handle, and each handle by one live slot.
        let name = |s: u32| spec_handle(s, self.generations@[s as int - 1]);
        let dom = self.view_map().dom();
        assert(live.map(name) =~= dom) by {
            broadcast use Set::lemma_map_contains;
            assert forall|h: Handle| live.map(name).contains(h) <==> dom.contains(h) by {
                if dom.contains(h) {
                    let s = spec_number(h);
                    self.lemma_handle_at(s as int - 1);
                    lemma_same_handle(h, name(s));
                    assert(live.contains(s));
                    assert(h == name(s));
                }
                if live.map(name).contains(h) {
                    let s = choose|s: u32| live.contains(s) && h == name(s);
                    self.lemma_handle_at(s as int - 1);
                    assert(h == self.handle_at(s as int - 1));
                }
            };
        };
        assert(live.injective_on(name)) by {
            assert forall|a: u32, b: u32|
                live.contains(a) && live.contains(b) && #[trigger] name(a) == #[trigger] name(b)
                    implies a == b by {
                self.lemma_handle_at(a as int - 1);
                self.lemma_handle_at(b as int - 1);
            };
        };
        lemma_map_size(live, dom, name);
    }

    /// An empty table, with no instance running.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view_map() =~= Map::empty(),
            res.lent_len() == 0,
            res.spec_holder() == 0,
            res.spec_depth() == 0,
    {
        let res = Self {
            slots: Vec::new(),
            generations: Vec::new(),
            free: Vec::new(),
            lent: Vec::new(),
            holder: 0,
            depth: 0,
        };
        proof {
            res.lemma_view_map_dom();
            assert(res.view_map() =~= Map::empty());
        }
        res
    }

    /// The module instance whose code runs.
    pub fn holder(&self) -> (res: Holder)
        ensures
            res == self.spec_holder(),
    {
        self.holder
    }

    /// Makes `holder` the module instance whose code runs: what is lent or made from now on is
    /// `holder`'s, and `holder` reaches only its own entries.
    pub fn enter(&mut self, holder: Holder)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view_map() == old(self).view_map(),
            final(self).spec_holder() == holder,
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).lent_len() == old(self).lent_len(),
    {
        self.holder = holder;
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert(self.view_map() =~= old(self).view_map());
        }
    }

    /// Whether the table has room for one more entry.
    fn room(&self) -> (res: bool)
        requires
            self.slots_bounded(),
        ensures
            res == self.has_room(),
    {
        self.free.len() > 0 || self.slots.len() < MAX_NUMBER as usize
    }

    /// Inserts an entry, reusing a freed slot at its generation or extending `slots`.
    /// When `entry.hold == Hold::Lent`, the caller pushes the returned handle to `self.lent`.
    fn insert_slot(&mut self, entry: Entry<T>) -> (handle: Handle)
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
            final(self).holder == old(self).holder,
            final(self).depth == old(self).depth,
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
                }
                handle
            }
        }
    }

    /// Frees slot `idx`: its entry leaves the table, and its generation advances so the handle
    /// that named it names nothing.
    fn remove_slot(&mut self, idx: usize) -> (entry: Entry<T>)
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
            final(self).holder == old(self).holder,
            final(self).depth == old(self).depth,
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
        }
        entry
    }

    /// The slot of the live entry `handle` names, whichever instance holds it.
    fn index_of(&self, handle: Handle) -> (res: Option<usize>)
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

    /// The entry `handle` names for the running instance.
    fn entry(&self, handle: Handle) -> (res: Result<&Entry<T>, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(e) => self.visible(handle) && *e == self.view_map()[handle],
                Err(Fault::NoHandle(h)) => h == handle && !self.visible(handle),
                Err(_) => false,
            },
    {
        let idx = match self.index_of(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        match &self.slots[idx] {
            Some(entry) => {
                if entry.holder == self.holder {
                    Ok(entry)
                } else {
                    Err(Fault::NoHandle(handle))
                }
            }
            None => Err(Fault::NoHandle(handle)),
        }
    }

    /// The slot of the entry `handle` names for the running instance.
    fn visible_index(&self, handle: Handle) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            match res {
                Some(idx) => {
                    &&& self.visible(handle)
                    &&& idx < self.slots@.len()
                    &&& self.slots@[idx as int].is_some()
                    &&& handle == self.handle_at(idx as int)
                    &&& self.view_map()[handle] == self.slots@[idx as int].unwrap()
                }
                None => !self.visible(handle),
            },
    {
        let idx = match self.index_of(handle) {
            Some(idx) => idx,
            None => return None,
        };
        let held = match &self.slots[idx] {
            Some(entry) => entry.holder == self.holder,
            None => false,
        };
        if held {
            Some(idx)
        } else {
            None
        }
    }

    /// Lends `object` for the call in progress: an argument the interface function borrows by
    /// `&T` is lent with [`Access::Read`], one it borrows by `&mut T` with [`Access::Write`]. The
    /// handle is the running instance's, and ends when the innermost call in progress returns.
    ///
    /// Returns `0`, which names nothing, and changes nothing when the table is full.
    pub fn lend(&mut self, interface: &'static str, object: T, access: Access) -> (handle: Handle)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            old(self).has_room() ==> {
                &&& handle != 0
                &&& !old(self).view_map().dom().contains(handle)
                &&& final(self).view_map() =~= old(self).view_map().insert(
                    handle,
                    Entry {
                        object,
                        interface,
                        access,
                        hold: Hold::Lent,
                        holder: old(self).spec_holder(),
                        passed: false,
                        frame: old(self).spec_depth(),
                    },
                )
            },
            !old(self).has_room() ==> handle == 0 && final(self).view_map() =~= old(self).view_map(),
    {
        if !self.room() {
            return 0;
        }
        let entry = Entry {
            object,
            interface,
            access,
            hold: Hold::Lent,
            holder: self.holder,
            passed: false,
            frame: self.depth,
        };
        let ghost entry_ghost = entry;
        let handle = self.insert_slot(entry);
        self.lent.push(handle);
        proof {
            old(self).lemma_inserted(self, handle, entry_ghost);
        }
        handle
    }

    /// Hands the running instance an object it holds until it releases it: with
    /// [`Access::Write`] what it made itself and still computes, with [`Access::Read`] what the
    /// base opened for it (a weight of the checkpoint).
    ///
    /// Returns `0`, which names nothing, and changes nothing when the table is full.
    pub fn adopt(&mut self, interface: &'static str, object: T, access: Access) -> (handle: Handle)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            old(self).has_room() ==> {
                &&& handle != 0
                &&& !old(self).view_map().dom().contains(handle)
                &&& final(self).view_map() =~= old(self).view_map().insert(
                    handle,
                    Entry {
                        object,
                        interface,
                        access,
                        hold: Hold::Owned,
                        holder: old(self).spec_holder(),
                        passed: false,
                        frame: old(self).spec_depth(),
                    },
                )
            },
            !old(self).has_room() ==> handle == 0 && final(self).view_map() =~= old(self).view_map(),
    {
        if !self.room() {
            return 0;
        }
        let entry = Entry {
            object,
            interface,
            access,
            hold: Hold::Owned,
            holder: self.holder,
            passed: false,
            frame: self.depth,
        };
        let ghost entry_ghost = entry;
        let handle = self.insert_slot(entry);
        proof {
            old(self).lemma_inserted(self, handle, entry_ghost);
        }
        handle
    }

    /// Names a view of `source`'s object (a narrowed or reshaped tensor) for the running
    /// instance: of the same interface, with no more access than its source and the same hold.
    /// A view of a handle passed to the running instance is lent for the innermost call.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `source` names nothing the running instance holds;
    /// [`Fault::Full`] when the table is full.
    pub fn derive(&mut self, source: Handle, object: T) -> (res: Result<Handle, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(handle) => {
                    let src = old(self).view_map()[source];
                    &&& old(self).visible(source)
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: src.interface,
                            access: src.access,
                            hold: if src.passed { Hold::Lent } else { src.hold },
                            holder: old(self).spec_holder(),
                            passed: false,
                            frame: old(self).spec_depth(),
                        },
                    )
                    &&& access_allows(src.access, final(self).view_map()[handle].access)
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == source
                    &&& !old(self).visible(source)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::Full) => {
                    &&& old(self).visible(source)
                    &&& !old(self).has_room()
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let (interface, access, hold) = match self.entry(source) {
            Ok(e) => {
                let hold = if e.passed {
                    Hold::Lent
                } else {
                    e.hold
                };
                (e.interface, e.access, hold)
            }
            Err(fault) => return Err(fault),
        };
        if !self.room() {
            return Err(Fault::Full);
        }

        let entry = Entry {
            object,
            interface,
            access,
            hold,
            holder: self.holder,
            passed: false,
            frame: self.depth,
        };
        let ghost entry_ghost = entry;
        let handle = self.insert_slot(entry);
        let ghost inserted = *self;
        if matches!(hold, Hold::Lent) {
            self.lent.push(handle);
        }
        proof {
            inserted.lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert(self.view_map() =~= inserted.view_map());
            old(self).lemma_inserted(self, handle, entry_ghost);
            assert(entry_ghost.access == old(self).view_map()[source].access);
            assert(self.view_map()[handle] == entry_ghost);
        }
        Ok(handle)
    }

    /// Ends the package's right to write the object `handle` names: what `open` computed is
    /// published as shared blocks when `open` returns, and is read-only from then on.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing the running instance holds.
    pub fn downgrade(&mut self, handle: Handle) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(()) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: old_e.object,
                            interface: old_e.interface,
                            access: Access::Read,
                            hold: old_e.hold,
                            holder: old_e.holder,
                            passed: old_e.passed,
                            frame: old_e.frame,
                        },
                    )
                    &&& final(self).view_map()[handle].access == Access::Read
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).visible(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        if let Some(entry) = &mut self.slots[idx] {
            entry.access = Access::Read;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
        }
        Ok(())
    }

    /// Ends the package's right to write every owned handle of `interface` currently in the
    /// table, whichever instance holds it. Called when `open` returns so tensors computed during
    /// model initialization become read-only shared weights.
    pub fn downgrade_owned(&mut self, interface: &'static str)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).view_map().dom() =~= old(self).view_map().dom(),
            forall|h: Handle| old(self).view_map().dom().contains(h) ==> {
                let old_e = old(self).view_map()[h];
                let new_e = final(self).view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.hold == old_e.hold
                &&& new_e.holder == old_e.holder
                &&& new_e.passed == old_e.passed
                &&& new_e.frame == old_e.frame
                &&& if old_e.interface@ == interface@ && old_e.hold == Hold::Owned {
                    new_e.access == Access::Read
                } else {
                    new_e.access == old_e.access
                }
            },
    {
        let n = self.slots.len();
        let mut index: usize = 0;
        while index < n
            invariant
                old(self).wf(),
                n == old(self).slots@.len(),
                self.slots@.len() == n,
                self.generations@ == old(self).generations@,
                self.free@ == old(self).free@,
                self.lent@ == old(self).lent@,
                self.holder == old(self).holder,
                self.depth == old(self).depth,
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
                            &&& new_e.holder == old_e.holder
                            &&& new_e.passed == old_e.passed
                            &&& new_e.frame == old_e.frame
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
            index += 1;
        }
        proof {
            assert forall|i: int| 0 <= i < old(self).slots@.len() implies
                (#[trigger] self.slots@[i]).is_some() == old(self).slots@[i].is_some() by {
                assert(0 <= i < index);
                match old(self).slots@[i] {
                    None => {},
                    Some(_) => {},
                }
            };
            assert forall|i: int| 0 <= i < old(self).slots@.len() && old(self).slots@[i].is_some() implies {
                &&& (#[trigger] self.slots@[i]).unwrap().hold == old(self).slots@[i].unwrap().hold
                &&& self.slots@[i].unwrap().frame == old(self).slots@[i].unwrap().frame
            } by {
                assert(0 <= i < index);
                match old(self).slots@[i] {
                    None => {},
                    Some(_) => {},
                }
            };
            old(self).lemma_reshape(self);
            assert forall|h: Handle| old(self).view_map().dom().contains(h) implies {
                let old_e = old(self).view_map()[h];
                let new_e = self.view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.hold == old_e.hold
                &&& new_e.holder == old_e.holder
                &&& new_e.passed == old_e.passed
                &&& new_e.frame == old_e.frame
                &&& if old_e.interface@ == interface@ && old_e.hold == Hold::Owned {
                    new_e.access == Access::Read
                } else {
                    new_e.access == old_e.access
                }
            } by {
                let i = spec_number(h) as int - 1;
                old(self).lemma_view_map_dom();
                assert(0 <= i < index);
                match old(self).slots@[i] {
                    None => {},
                    Some(_) => {},
                }
            };
        }
    }

    /// The interface name of the object `handle` names for the running instance, or `None`.
    pub fn interface_of(&self, handle: Handle) -> (res: Option<&'static str>)
        requires
            self.wf(),
        ensures
            match res {
                Some(iface) => {
                    &&& self.visible(handle)
                    &&& iface == self.view_map()[handle].interface
                }
                None => !self.visible(handle),
            },
    {
        match self.entry(handle) {
            Ok(entry) => Some(entry.interface),
            Err(_) => None,
        }
    }

    /// The object `handle` names for the running instance, for a function of `interface` that
    /// needs `access` to it.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] (also for a handle another instance holds), [`Fault::WrongInterface`]
    /// or [`Fault::ReadOnly`].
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
                    &&& !self.visible(handle)
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(Fault::WrongInterface { handle: h, expected, found }) => {
                    &&& h == handle
                    &&& expected@ == interface@
                    &&& self.visible(handle)
                    &&& found@ == self.view_map()[handle].interface@
                    &&& found@ != expected@
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& self.visible(handle)
                    &&& self.view_map()[handle].interface@ == interface@
                    &&& self.view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(_) => false,
            },
    {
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

    proof fn lemma_update_object_forall(&self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            self.slots@[idx].is_some(),
        ensures
            forall|post: Handles<T>|
                #[trigger] post.slots@.len() == self.slots@.len()
                && post.generations@ == self.generations@
                && post.free@ == self.free@
                && post.lent@ == self.lent@
                && post.holder == self.holder
                && post.depth == self.depth
                && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                    post.slots@[i] == self.slots@[i])
                && post.slots@[idx].is_some()
                && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
                && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
                && post.slots@[idx].unwrap().hold == self.slots@[idx].unwrap().hold
                && post.slots@[idx].unwrap().holder == self.slots@[idx].unwrap().holder
                && post.slots@[idx].unwrap().passed == self.slots@[idx].unwrap().passed
                && post.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame
            ==> {
                let old_e = self.view_map()[self.handle_at(idx)];
                &&& post.wf()
                &&& post.spec_holder() == self.spec_holder()
                &&& post.spec_depth() == self.spec_depth()
                &&& post.view_map() =~= self.view_map().insert(
                    self.handle_at(idx),
                    Entry {
                        object: post.slots@[idx].unwrap().object,
                        interface: old_e.interface,
                        access: old_e.access,
                        hold: old_e.hold,
                        holder: old_e.holder,
                        passed: old_e.passed,
                        frame: old_e.frame,
                    },
                )
            },
    {
        assert forall|post: Handles<T>|
            #[trigger] post.slots@.len() == self.slots@.len()
            && post.generations@ == self.generations@
            && post.free@ == self.free@
            && post.lent@ == self.lent@
            && post.holder == self.holder
            && post.depth == self.depth
            && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                post.slots@[i] == self.slots@[i])
            && post.slots@[idx].is_some()
            && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
            && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
            && post.slots@[idx].unwrap().hold == self.slots@[idx].unwrap().hold
            && post.slots@[idx].unwrap().holder == self.slots@[idx].unwrap().holder
            && post.slots@[idx].unwrap().passed == self.slots@[idx].unwrap().passed
            && post.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame
        implies {
            let old_e = self.view_map()[self.handle_at(idx)];
            &&& post.wf()
            &&& post.spec_holder() == self.spec_holder()
            &&& post.spec_depth() == self.spec_depth()
            &&& post.view_map() =~= self.view_map().insert(
                self.handle_at(idx),
                Entry {
                    object: post.slots@[idx].unwrap().object,
                    interface: old_e.interface,
                    access: old_e.access,
                    hold: old_e.hold,
                    holder: old_e.holder,
                    passed: old_e.passed,
                    frame: old_e.frame,
                },
            )
        } by {
            self.lemma_update_at(&post, idx);
        };
    }

    /// Mutable reference to the object `handle` names for the running instance, after checking
    /// `interface` and `access`.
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
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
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
                            holder: old_e.holder,
                            passed: old_e.passed,
                            frame: old_e.frame,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).visible(handle)
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::WrongInterface { handle: h, expected, found }) => {
                    &&& h == handle
                    &&& expected@ == interface@
                    &&& old(self).visible(handle)
                    &&& found@ == old(self).view_map()[handle].interface@
                    &&& found@ != expected@
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].interface@ == interface@
                    &&& old(self).view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        proof {
            self.lemma_update_object_forall(idx as int);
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
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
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
                            holder: old_e.holder,
                            passed: old_e.passed,
                            frame: old_e.frame,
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
    /// without altering the handle's interface, access, hold or holder.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing the running instance holds.
    pub fn replace_object(&mut self, handle: Handle, mut object: T) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: old_e.interface,
                            access: old_e.access,
                            hold: old_e.hold,
                            holder: old_e.holder,
                            passed: old_e.passed,
                            frame: old_e.frame,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).visible(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        let ghost new_obj = object;
        if let Some(entry) = &mut self.slots[idx] {
            core::mem::swap(&mut entry.object, &mut object);
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
        }
        Ok(object)
    }

    /// Ends the running instance's hold of an object of its own, and returns the object. A lent
    /// handle stays until its call returns, and a passed one goes back to its holder.
    pub fn release(&mut self, handle: Handle) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Some(obj) => {
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].hold == Hold::Owned
                    &&& !old(self).view_map()[handle].passed
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                }
                None => {
                    &&& (!old(self).visible(handle)
                        || old(self).view_map()[handle].hold == Hold::Lent
                        || old(self).view_map()[handle].passed)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return None,
        };
        let releasable = match &self.slots[idx] {
            Some(entry) => matches!(entry.hold, Hold::Owned) && !entry.passed,
            None => false,
        };
        if !releasable {
            return None;
        }
        let entry = self.remove_slot(idx);
        proof {
            old(self).lemma_removed(self, handle, 0);
        }
        Some(entry.object)
    }

    /// The place of `handle` in the lent list.
    fn lent_index(&self, handle: Handle) -> (k: usize)
        requires
            self.lent@.contains(handle),
        ensures
            k < self.lent@.len(),
            self.lent@[k as int] == handle,
    {
        let mut k: usize = 0;
        let len = self.lent.len();
        while k < len && self.lent[k] != handle
            invariant
                0 <= k <= len,
                len == self.lent@.len(),
                forall|j: int| 0 <= j < k ==> self.lent@[j] != handle,
                self.lent@.contains(handle),
            decreases len - k,
        {
            k += 1;
        }
        proof {
            assert(k < len) by {
                if k == len {
                    let j = choose|j: int| 0 <= j < len && self.lent@[j] == handle;
                    assert(self.lent@[j] != handle);
                }
            };
        }
        k
    }

    /// Takes an object the running instance holds out of the table regardless of hold (for
    /// outputs returned by a model call to the base).
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::WrongInterface`].
    pub fn take(&mut self, handle: Handle, interface: &'static str) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(obj) => {
                    &&& old(self).visible(handle)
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
        if let Err(fault) = self.check(handle, interface, Access::Read) {
            return Err(fault);
        }
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        let lent = match &self.slots[idx] {
            Some(entry) => matches!(entry.hold, Hold::Lent),
            None => false,
        };
        let ghost mut at: int = 0;
        if lent {
            let place = self.lent_index(handle);
            proof {
                at = place as int;
            }
            // Order-preserving: the frames of the lent list stay non-decreasing.
            let _ = self.lent.remove(place);
        }
        let entry = self.remove_slot(idx);
        proof {
            old(self).lemma_removed(self, handle, at);
        }
        Ok(entry.object)
    }

    /// Frees the last handle of the lent list.
    fn end_last(&mut self)
        requires
            old(self).wf(),
            old(self).lent@.len() > 0,
        ensures
            final(self).wf(),
            final(self).holder == old(self).holder,
            final(self).depth == old(self).depth,
            final(self).lent@ == old(self).lent@.drop_last(),
            old(self).view_map().dom().contains(old(self).lent@.last()),
            old(self).view_map()[old(self).lent@.last()].hold == Hold::Lent,
            final(self).view_map() =~= old(self).view_map().remove(old(self).lent@.last()),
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
        }
    }

    /// Ends every handle lent for the call that returned, whichever instance holds it, and
    /// every nested call with it; preserves every owned handle (R1).
    pub fn end_call(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).lent_len() == 0,
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == 0,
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
        // Every frame is ended: the frames left in the lent list are all zero once the depth is.
        self.depth = 0;
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert(self.view_map() =~= old(self).view_map());
        }
        while !self.lent.is_empty()
            invariant
                self.slots_bounded(),
                self.free_wf(),
                self.depth == 0,
                self.holder == old(self).holder,
                // The lent list is a well-formed one but for frames, all of which end now.
                ({
                    let m = self.view_map();
                    &&& forall|k: int| 0 <= k < self.lent@.len() ==> {
                        let h = #[trigger] self.lent@[k];
                        &&& m.dom().contains(h)
                        &&& m[h].hold == Hold::Lent
                    }
                    &&& forall|i: int, j: int|
                        0 <= i < self.lent@.len() && 0 <= j < self.lent@.len() && i != j ==>
                            self.lent@[i] != self.lent@[j]
                    &&& forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].hold == Hold::Lent ==>
                        self.lent@.contains(h)
                }),
                forall|h: Handle| #[trigger] self.view_map().dom().contains(h) ==>
                    old(self).view_map().dom().contains(h)
                    && self.view_map()[h] == old(self).view_map()[h],
                forall|h: Handle|
                    old(self).view_map().dom().contains(h) && old(self).view_map()[h].hold == Hold::Owned ==>
                        #[trigger] self.view_map().dom().contains(h),
            decreases self.lent@.len(),
        {
            let ghost before = *self;
            let handle = match self.lent.pop() {
                Some(h) => h,
                None => {
                    proof { assert(false); }
                    return;
                }
            };
            proof {
                before.lemma_view_map_dom();
                assert(before.lent@[before.lent@.len() - 1] == handle);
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
                let m = self.view_map();
                let o = before.view_map();
                assert(m =~= o.remove(handle));
                assert forall|k: int| 0 <= k < self.lent@.len() implies {
                    let h = #[trigger] self.lent@[k];
                    &&& m.dom().contains(h)
                    &&& m[h].hold == Hold::Lent
                } by {
                    assert(self.lent@[k] == before.lent@[k]);
                    assert(before.lent@[k] != handle);
                };
                assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].hold == Hold::Lent implies
                    self.lent@.contains(h)
                by {
                    assert(o.dom().contains(h));
                    let k = choose|k: int| 0 <= k < before.lent@.len() && before.lent@[k] == h;
                    assert(k != before.lent@.len() - 1);
                    assert(self.lent@[k] == h);
                };
            }
        }
        proof {
            self.lemma_view_map_dom();
            assert forall|h: Handle| self.view_map().dom().contains(h) implies
                self.view_map()[h].hold == Hold::Owned
            by {
                if self.view_map()[h].hold == Hold::Lent {
                    assert(self.lent@.contains(h));
                }
            };
            assert(self.lent_wf());
            assert forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].hold == Hold::Owned
                    implies self.view_map().dom().contains(h)
                    && self.view_map()[h] == old(self).view_map()[h]
            by {
                assert(self.view_map().dom().contains(h));
            };
        }
    }

    /// Begins a call into another module instance nested in the call in progress: what is lent
    /// from now on ends when it returns ([`Handles::unnest`]).
    pub fn nest(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view_map() == old(self).view_map(),
            final(self).spec_holder() == old(self).spec_holder(),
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
        }
    }

    /// Ends the innermost nested call ([`Handles::nest`]): every handle lent for it, whichever
    /// instance holds it, ends; handles lent for the calls around it stay.
    pub fn unnest(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() as int == if old(self).spec_depth() == 0 {
                0
            } else {
                old(self).spec_depth() - 1
            },
            // What stays is unchanged, and no handle appears.
            forall|h: Handle| #[trigger] final(self).view_map().dom().contains(h) ==>
                old(self).view_map().dom().contains(h)
                && final(self).view_map()[h] == old(self).view_map()[h],
            // What ends is exactly what was lent for the innermost call.
            forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) ==> (
                !final(self).view_map().dom().contains(h) <==> (
                    old(self).spec_depth() > 0
                    && old(self).view_map()[h].hold == Hold::Lent
                    && old(self).view_map()[h].frame == old(self).spec_depth()
                )
            ),
    {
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
                depth > 0,
                depth == old(self).depth,
                self.holder == old(self).holder,
                more ==> self.lent@.len() > 0 && self.view_map()[self.lent@.last()].frame == depth,
                !more ==> self.lent@.len() == 0 || self.view_map()[self.lent@.last()].frame != depth,
                forall|h: Handle| #[trigger] self.view_map().dom().contains(h) ==>
                    old(self).view_map().dom().contains(h)
                    && self.view_map()[h] == old(self).view_map()[h],
                forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h)
                    && !self.view_map().dom().contains(h) ==>
                        old(self).view_map()[h].hold == Hold::Lent
                        && old(self).view_map()[h].frame == depth,
            decreases self.lent@.len(),
        {
            let ghost before = *self;
            self.end_last();
            proof {
                assert forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h)
                    && !self.view_map().dom().contains(h) implies
                        old(self).view_map()[h].hold == Hold::Lent
                        && old(self).view_map()[h].frame == depth
                by {
                    if before.view_map().dom().contains(h) {
                        assert(h == before.lent@.last());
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
            let m = self.view_map();
            assert forall|k: int| 0 <= k < self.lent@.len() implies
                m[#[trigger] self.lent@[k]].frame <= self.depth by {
                let last = self.lent@.len() - 1;
                assert(m[self.lent@[k]].frame <= m[self.lent@[last]].frame);
                assert(m[self.lent@[last]].frame <= depth);
                assert(m[self.lent@[last]].frame != depth);
            };
            assert(self.lent_wf());
            assert forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) implies (
                !self.view_map().dom().contains(h) <==> (
                    old(self).depth > 0
                    && old(self).view_map()[h].hold == Hold::Lent
                    && old(self).view_map()[h].frame == old(self).depth
                )
            ) by {
                if self.view_map().dom().contains(h) && old(self).view_map()[h].hold == Hold::Lent {
                    assert(self.view_map()[h].hold == Hold::Lent);
                    assert(self.lent@.contains(h));
                    let k = choose|k: int| 0 <= k < self.lent@.len() && self.lent@[k] == h;
                    assert(m[self.lent@[k]].frame <= self.depth);
                }
            };
        }
    }

    /// The frame of the last handle of the lent list.
    fn frame_of_last(&self) -> (frame: u32)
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

    /// Passes the object `handle` names for the running instance to `holder`, in place, for a
    /// call of `holder`'s that the running instance makes: until [`Handles::restore`], `holder`
    /// reaches it with `access` and only for that call (a view it derives is lent, and it cannot
    /// release it), and the running instance does not reach it.
    ///
    /// In `Registry.tla` terms the entry leaves `htable[caller]` and `Lend(holder, handle, o,
    /// access)` adds it to `htable[holder]`: no instance but `holder` holds it, so R2's exclusive
    /// writer holds for a written argument.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing the running instance holds;
    /// [`Fault::ReadOnly`] when `access` writes an object the handle only reads.
    pub fn pass(&mut self, handle: Handle, holder: Holder, access: Access) -> (res: Result<Passed, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(passed) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& access_allows(old_e.access, access)
                    &&& passed == Passed { holder: old_e.holder, access: old_e.access, passed: old_e.passed }
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: old_e.object,
                            interface: old_e.interface,
                            access,
                            hold: old_e.hold,
                            holder,
                            passed: true,
                            frame: old_e.frame,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& !old(self).visible(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        let previous = match &self.slots[idx] {
            Some(entry) => Passed { holder: entry.holder, access: entry.access, passed: entry.passed },
            None => return Err(Fault::NoHandle(handle)),
        };
        if access_lt(previous.access, access) {
            return Err(Fault::ReadOnly(handle));
        }
        if let Some(entry) = &mut self.slots[idx] {
            entry.holder = holder;
            entry.access = access;
            entry.passed = true;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
        }
        Ok(previous)
    }

    /// Gives back what [`Handles::pass`] passed: the entry `handle` names is held again as it was
    /// before (`passed`). In `Registry.tla` terms the entry leaves the callee's `htable` and is
    /// lent or adopted again into the caller's, with the hold and access it had.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names no entry that is passed.
    pub fn restore(&mut self, handle: Handle, passed: Passed) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(()) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).view_map().dom().contains(handle)
                    &&& old_e.passed
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: old_e.object,
                            interface: old_e.interface,
                            access: passed.access,
                            hold: old_e.hold,
                            holder: passed.holder,
                            passed: passed.passed,
                            frame: old_e.frame,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& (!old(self).view_map().dom().contains(handle) || !old(self).view_map()[handle].passed)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let idx = match self.index_of(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        let lent_out = match &self.slots[idx] {
            Some(entry) => entry.passed,
            None => false,
        };
        if !lent_out {
            return Err(Fault::NoHandle(handle));
        }
        if let Some(entry) = &mut self.slots[idx] {
            entry.holder = passed.holder;
            entry.access = passed.access;
            entry.passed = passed.passed;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
        }
        Ok(())
    }

    /// Gives the object of its own that `handle` names for the running instance to `holder`: a
    /// tensor a callee made for its caller. In `Registry.tla` terms, `Release(callee, handle)`
    /// then `Adopt(holder, handle, o, acc)`.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing the running instance holds as its own.
    pub fn give(&mut self, handle: Handle, holder: Holder) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_holder() == old(self).spec_holder(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(()) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& old_e.hold == Hold::Owned
                    &&& !old_e.passed
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object: old_e.object,
                            interface: old_e.interface,
                            access: old_e.access,
                            hold: old_e.hold,
                            holder,
                            passed: old_e.passed,
                            frame: old_e.frame,
                        },
                    )
                }
                Err(Fault::NoHandle(h)) => {
                    &&& h == handle
                    &&& (!old(self).visible(handle)
                        || old(self).view_map()[handle].hold == Hold::Lent
                        || old(self).view_map()[handle].passed)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(_) => false,
            },
    {
        let idx = match self.visible_index(handle) {
            Some(idx) => idx,
            None => return Err(Fault::NoHandle(handle)),
        };
        let own = match &self.slots[idx] {
            Some(entry) => matches!(entry.hold, Hold::Owned) && !entry.passed,
            None => false,
        };
        if !own {
            return Err(Fault::NoHandle(handle));
        }
        if let Some(entry) = &mut self.slots[idx] {
            entry.holder = holder;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
        }
        Ok(())
    }

    /// How many handles name an object, whichever instance holds them.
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

/// Projects the entries a concrete `Handles<T>` table holds for `holder` into the slot map
/// `htable[holder]` of a `SpecHandlesState`: one table holds the per-instance tables of every
/// instance of its store. An entry passed to `holder` for a call ([`Handles::pass`]) is lent to it
/// (`Lend(holder, h, o, acc)`), whatever its hold for the instance that passed it.
pub open spec fn handles_to_spec_map<T>(tbl: &Handles<T>, holder: Holder) -> Map<Handle, SpecHandleEntry<T>> {
    Map::new(
        tbl.view_map().dom().filter(|h: Handle| tbl.view_map()[h].holder == holder),
        |h: Handle| {
            let e = tbl.view_map()[h];
            let hold = if e.passed { Hold::Lent } else { e.hold };
            SpecHandleEntry {
                present: true,
                obj: e.object,
                iface: e.interface@,
                access: e.access,
                hold,
                origin: hold,
            }
        },
    )
}

/// Refinement: `Handles::lend` by the instance `holder` performs a `spec_lend` step of
/// `spec_handles_next` for the instance `i` whose table `htable[i]` the entries of `holder` are.
pub proof fn lemma_refines_lend<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    h: Handle,
    interface: &'static str,
    obj: T,
    access: Access,
    frame: u32,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        h != 0,
        !pre_tbl.view_map().dom().contains(h),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h,
            Entry { object: obj, interface, access, hold: Hold::Lent, holder, passed: false, frame },
        ),
        spec_in_call(pre_s, i),
        pre_s.obj_iface.dom().contains(obj),
        pre_s.obj_iface[obj] == interface@,
        access == Access::Write ==> !pre_s.shared_objs.contains(obj),
        access == Access::Write ==> !other_holds_write(pre_s, i, obj),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_lend(pre_s, post_s, i, h, obj, access),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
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
    assert(handles_to_spec_map(post_tbl, holder) =~= pre_s.htable[i].insert(h, entry));
    assert(spec_lend(pre_s, post_s, i, h, obj, access));
    post_s
}

/// Refinement: `Handles::adopt` by the instance `holder` performs a `spec_adopt` step of
/// `spec_handles_next`.
pub proof fn lemma_refines_adopt<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    h: Handle,
    interface: &'static str,
    obj: T,
    access: Access,
    frame: u32,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        h != 0,
        !pre_tbl.view_map().dom().contains(h),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h,
            Entry { object: obj, interface, access, hold: Hold::Owned, holder, passed: false, frame },
        ),
        spec_in_call(pre_s, i),
        pre_s.obj_iface.dom().contains(obj),
        pre_s.obj_iface[obj] == interface@,
        access == Access::Write ==> !pre_s.shared_objs.contains(obj),
        access == Access::Write ==> !other_holds_write(pre_s, i, obj),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_adopt(pre_s, post_s, i, h, obj, access),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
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
    assert(handles_to_spec_map(post_tbl, holder) =~= pre_s.htable[i].insert(h, entry));
    assert(spec_adopt(pre_s, post_s, i, h, obj, access));
    post_s
}

/// Refinement: `Handles::derive` by the instance `holder` (same underlying object identity)
/// performs a `spec_derive` step: a view of a handle passed to `holder` is lent, as the passed
/// handle is in `htable[holder]`.
pub proof fn lemma_refines_derive<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    src: Handle,
    h_new: Handle,
    frame: u32,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        h_new != 0,
        pre_tbl.view_map().dom().contains(src),
        pre_tbl.view_map()[src].holder == holder,
        !pre_tbl.view_map().dom().contains(h_new),
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h_new,
            Entry {
                object: pre_tbl.view_map()[src].object,
                interface: pre_tbl.view_map()[src].interface,
                access: pre_tbl.view_map()[src].access,
                hold: if pre_tbl.view_map()[src].passed { Hold::Lent } else { pre_tbl.view_map()[src].hold },
                holder,
                passed: false,
                frame,
            },
        ),
        spec_in_call(pre_s, i),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_derive(pre_s, post_s, i, src, h_new),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(pre_s.htable[i].dom().contains(src));
    assert(handles_to_spec_map(post_tbl, holder) =~= pre_s.htable[i].insert(h_new, pre_s.htable[i][src]));
    assert(spec_derive(pre_s, post_s, i, src, h_new));
    post_s
}

/// Refinement: `Handles::downgrade` by the instance `holder` performs a `spec_downgrade` step of
/// `spec_handles_next`.
pub proof fn lemma_refines_downgrade<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    h: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        pre_tbl.view_map().dom().contains(h),
        pre_tbl.view_map()[h].holder == holder,
        post_tbl.view_map() =~= pre_tbl.view_map().insert(
            h,
            Entry {
                object: pre_tbl.view_map()[h].object,
                interface: pre_tbl.view_map()[h].interface,
                access: Access::Read,
                hold: pre_tbl.view_map()[h].hold,
                holder: pre_tbl.view_map()[h].holder,
                passed: pre_tbl.view_map()[h].passed,
                frame: pre_tbl.view_map()[h].frame,
            },
        ),
        spec_in_call(pre_s, i),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_downgrade(pre_s, post_s, i, h),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(pre_s.htable[i].dom().contains(h));
    let e = pre_s.htable[i][h];
    let updated = SpecHandleEntry {
        present: true,
        obj: e.obj,
        iface: e.iface,
        access: Access::Read,
        hold: e.hold,
        origin: e.origin,
    };
    assert(handles_to_spec_map(post_tbl, holder) =~= pre_s.htable[i].insert(h, updated));
    assert(spec_downgrade(pre_s, post_s, i, h));
    post_s
}

/// Refinement: `Handles::release` by the instance `holder` performs a `spec_release` step of
/// `spec_handles_next`.
pub proof fn lemma_refines_release<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    h: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        pre_tbl.view_map().dom().contains(h),
        pre_tbl.view_map()[h].holder == holder,
        pre_tbl.view_map()[h].hold == Hold::Owned,
        !pre_tbl.view_map()[h].passed,
        post_tbl.view_map() =~= pre_tbl.view_map().remove(h),
        spec_in_call(pre_s, i),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_release(pre_s, post_s, i, h),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(pre_s.htable[i].dom().contains(h));
    assert(handles_to_spec_map(post_tbl, holder) =~= pre_s.htable[i].remove(h));
    assert(spec_release(pre_s, post_s, i, h));
    post_s
}

/// Refinement: `Handles::end_call` performs a `spec_end_call` step of `spec_handles_next` for
/// every instance `holder` of the table, once no handle is passed for a call between instances
/// (`Handles::restore` gives each back before that call returns).
pub proof fn lemma_refines_end_call<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    cleared_reach: SpecReach<Inst, T>,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        spec_in_call(pre_s, i),
        !cleared_reach.present,
        forall|h: Handle| #[trigger] pre_tbl.view_map().dom().contains(h) ==> !pre_tbl.view_map()[h].passed,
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
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_end_call(pre_s, post_s, i),
        spec_handles_next(pre_s, post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        in_call: pre_s.in_call.insert(i, false),
        last_reach: cleared_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert forall|h: Handle|
        spec_slot_present(post_s, i, h) <==>
            (spec_slot_present(pre_s, i, h) && pre_s.htable[i][h].hold == Hold::Owned)
    by {
        if post_tbl.view_map().dom().contains(h) {
            assert(pre_tbl.view_map().dom().contains(h));
            if pre_tbl.view_map()[h].hold == Hold::Lent {
                assert(!post_tbl.view_map().dom().contains(h));
            }
        }
        if pre_tbl.view_map().dom().contains(h) && pre_tbl.view_map()[h].hold == Hold::Owned {
            assert(post_tbl.view_map().dom().contains(h));
        }
    };
    assert forall|h: Handle|
        spec_slot_present(post_s, i, h) implies post_s.htable[i][h] == pre_s.htable[i][h]
    by {
        assert(pre_tbl.view_map().dom().contains(h));
        assert(post_tbl.view_map()[h] == pre_tbl.view_map()[h]);
    };
    assert(spec_end_call(pre_s, post_s, i));
    post_s
}

/// Refinement: a passing `Handles::check` (or `check_mut`) by the running instance performs
/// `spec_base_call1` for the instance whose table its entries are.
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
        pre_s.htable[i] == handles_to_spec_map(tbl, tbl.spec_holder()),
        spec_in_call(pre_s, i),
        tbl.check_spec(h1, interface, a1),
    ensures
        spec_base_call1(pre_s, post_s, i, interface@, h1, a1),
        spec_handles_next(pre_s, post_s),
{
    assert(pre_s.htable[i].dom().contains(h1));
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

/// Refinement: a passing two-argument `Handles::borrow` by the running instance performs
/// `spec_base_call2`.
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
        pre_s.htable[i] == handles_to_spec_map(tbl, tbl.spec_holder()),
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
    assert(pre_s.htable[i].dom().contains(h1));
    assert(pre_s.htable[i].dom().contains(h2));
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
    assert(spec_handle_check_ok(pre_s, i, h1, interface@, a1));
    assert(spec_handle_check_ok(pre_s, i, h2, interface@, a2));
    assert(spec_base_call2(pre_s, post_s, i, interface@, h1, a1, h2, a2));
    post_s
}

/// Refinement: `Handles::downgrade_owned` preserves `spec_handles_inv` for the instance
/// `holder` (finite composition of `spec_downgrade`).
pub proof fn lemma_refines_downgrade_owned<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    interface: &'static str,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        spec_handles_inv(pre_s),
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        post_tbl.view_map().dom() =~= pre_tbl.view_map().dom(),
        forall|h: Handle| pre_tbl.view_map().dom().contains(h) ==> {
            let old_e = pre_tbl.view_map()[h];
            let new_e = post_tbl.view_map()[h];
            &&& new_e.object == old_e.object
            &&& new_e.interface == old_e.interface
            &&& new_e.hold == old_e.hold
            &&& new_e.holder == old_e.holder
            &&& new_e.passed == old_e.passed
            &&& if old_e.interface@ == interface@ && old_e.hold == Hold::Owned {
                new_e.access == Access::Read
            } else {
                new_e.access == old_e.access
            }
        },
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_handles_inv(post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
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

/// Refinement: `Handles::take` by the instance `holder` removes a single live handle and
/// preserves `spec_handles_inv`.
pub proof fn lemma_refines_take<Inst, T>(
    pre_tbl: &Handles<T>,
    post_tbl: &Handles<T>,
    pre_s: SpecHandlesState<Inst, T>,
    i: Inst,
    holder: Holder,
    h: Handle,
) -> (post_s: SpecHandlesState<Inst, T>)
    requires
        spec_handles_inv(pre_s),
        pre_s.htable.dom().contains(i),
        pre_s.htable[i] == handles_to_spec_map(pre_tbl, holder),
        pre_tbl.view_map().dom().contains(h),
        pre_tbl.view_map()[h].holder == holder,
        post_tbl.view_map() =~= pre_tbl.view_map().remove(h),
    ensures
        post_s.htable == pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        spec_handles_inv(post_s),
{
    let post_s = SpecHandlesState {
        htable: pre_s.htable.insert(i, handles_to_spec_map(post_tbl, holder)),
        in_call: pre_s.in_call,
        last_reach: pre_s.last_reach,
        shared_objs: pre_s.shared_objs,
        obj_iface: pre_s.obj_iface,
    };
    assert(handles_to_spec_map(post_tbl, holder) =~= pre_s.htable[i].remove(h));
    assert forall|j: Inst, k: Handle| spec_slot_present(post_s, j, k) implies
        spec_slot_present(pre_s, j, k) && post_s.htable[j][k] == pre_s.htable[j][k]
    by {
        if j == i {
            assert(k != h);
        }
    };
    post_s
}

// The calls between module instances (`Handles::pass`, `Handles::restore`, `Handles::give`,
// `Handles::nest`, `Handles::unnest`) compose the actions above on the per-instance tables of
// `Registry.tla`:
//
// - `pass(h, callee, acc)` moves the entry from `handles_to_spec_map(tbl, caller)` to
//   `handles_to_spec_map(tbl, callee)`, projected there as lent with access `acc`: the entry
//   leaves `htable[caller]` (a removal, which weakens no R1/R2 clause) and `Lend(callee, h, o,
//   acc)` adds it to `htable[callee]`, whose `OtherHoldsWrite` guard holds because no other
//   instance holds the entry any more.
// - `restore(h, passed)` is the converse: the entry leaves `htable[callee]` (as `EndCall(callee)`
//   cleans a lent entry) and returns to `htable[caller]` with the hold and access it had there
//   (`Lend(caller, ..)` for a handle lent or passed to the caller, `Adopt(caller, ..)` for its
//   own).
// - `give(h, caller)` of the callee's own entry is `Release(callee, h)` then `Adopt(caller, h,
//   o, acc)`.
// - `nest` begins the callee's call (`Invoke(callee, k)`), and `unnest` ends it: when the callee
//   holds no handle lent for an outer call, it removes exactly the callee's lent entries
//   (`EndCall(callee)`). A call of an instance nested inside a call of the same instance, which
//   `Registry.tla` does not model (`Invoke` requires `~inCall[i]`), ends only what was lent for
//   the inner call.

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

    /// The slot number a handle names (bits `0..20`).
    fn slot(handle: Handle) -> u32 {
        handle & MAX_NUMBER
    }

    #[test]
    fn a_released_number_names_nothing_once_its_slot_is_given_again() {
        let mut handles = Handles::new();
        let first = handles.adopt(TENSOR, "first", Access::Write);
        assert_eq!(handles.release(first), Some("first"));

        let second = handles.adopt(TENSOR, "second", Access::Write);
        assert_eq!(slot(second), slot(first));
        assert_ne!(second, first);
        assert_eq!(
            handles.check(first, TENSOR, Access::Read),
            Err(Fault::NoHandle(first))
        );
        assert_eq!(handles.check(second, TENSOR, Access::Read), Ok(&"second"));

        // A lent handle's number names nothing after its call, even once its slot is lent again.
        let lent = handles.lend(TENSOR, "lent", Access::Read);
        handles.end_call();
        let again = handles.lend(TENSOR, "again", Access::Read);
        assert_eq!(slot(again), slot(lent));
        assert_ne!(again, lent);
        assert_eq!(
            handles.check(lent, TENSOR, Access::Read),
            Err(Fault::NoHandle(lent))
        );
    }

    #[test]
    fn a_handle_of_one_instance_names_nothing_for_another() {
        let mut handles = Handles::new();
        handles.enter(1);
        let present = handles.lend(TENSOR, "present", Access::Write);
        let table = handles.adopt(TENSOR, "table", Access::Write);

        handles.enter(2);
        assert_eq!(
            handles.check(present, TENSOR, Access::Read),
            Err(Fault::NoHandle(present))
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Write)]),
            Err(Fault::NoHandle(present))
        );
        assert_eq!(
            handles.derive(present, "present[..4]"),
            Err(Fault::NoHandle(present))
        );
        assert_eq!(handles.interface_of(present), None);
        assert_eq!(handles.release(table), None);
        assert_eq!(handles.take(table, TENSOR), Err(Fault::NoHandle(table)));

        handles.enter(1);
        assert_eq!(
            handles.check(present, TENSOR, Access::Write),
            Ok(&"present")
        );
        assert_eq!(handles.release(table), Some("table"));
    }

    #[test]
    fn a_passed_handle_is_the_callees_for_its_call_and_then_the_callers_again() {
        let mut handles = Handles::new();
        handles.enter(1);
        let written = handles.lend(TENSOR, "written", Access::Write);
        let owned = handles.adopt(TENSOR, "owned", Access::Write);
        let outer = handles.lend(TENSOR, "outer", Access::Read);

        // A call of instance 2 that writes `written` and reads `owned`.
        let written_back = handles
            .pass(written, 2, Access::Write)
            .expect("pass written");
        let owned_back = handles.pass(owned, 2, Access::Read).expect("pass owned");
        assert_eq!(
            handles.pass(outer, 2, Access::Write),
            Err(Fault::ReadOnly(outer))
        );
        assert_eq!(
            handles.check(written, TENSOR, Access::Read),
            Err(Fault::NoHandle(written))
        );
        handles.nest();
        handles.enter(2);

        assert_eq!(
            handles.check(written, TENSOR, Access::Write),
            Ok(&"written")
        );
        assert_eq!(
            handles.check(owned, TENSOR, Access::Write),
            Err(Fault::ReadOnly(owned))
        );
        assert_eq!(handles.release(owned), None);
        assert_eq!(
            handles.check(outer, TENSOR, Access::Read),
            Err(Fault::NoHandle(outer))
        );
        let view = handles.derive(owned, "owned[..4]").expect("derive owned");
        let made = handles.adopt(TENSOR, "made", Access::Write);

        // The callee returns: what was lent for its call ends, what it made goes to the caller.
        handles.unnest();
        assert_eq!(
            handles.check(view, TENSOR, Access::Read),
            Err(Fault::NoHandle(view))
        );
        assert_eq!(handles.give(made, 1), Ok(()));
        handles.enter(1);
        assert_eq!(handles.restore(written, written_back), Ok(()));
        assert_eq!(handles.restore(owned, owned_back), Ok(()));
        assert_eq!(
            handles.restore(owned, owned_back),
            Err(Fault::NoHandle(owned))
        );

        assert_eq!(
            handles.check(written, TENSOR, Access::Write),
            Ok(&"written")
        );
        assert_eq!(handles.check(owned, TENSOR, Access::Write), Ok(&"owned"));
        assert_eq!(handles.check(outer, TENSOR, Access::Read), Ok(&"outer"));
        assert_eq!(handles.check(made, TENSOR, Access::Write), Ok(&"made"));

        handles.end_call();
        assert_eq!(
            handles.check(outer, TENSOR, Access::Read),
            Err(Fault::NoHandle(outer))
        );
        assert_eq!(handles.release(owned), Some("owned"));
        assert_eq!(handles.release(made), Some("made"));
    }

    #[test]
    fn a_full_table_names_no_new_handle() {
        let mut handles = Handles::new();
        let first = handles.adopt(TENSOR, (), Access::Read);
        for _ in 1..MAX_NUMBER {
            assert_ne!(handles.adopt(TENSOR, (), Access::Read), 0);
        }
        assert_eq!(handles.len(), MAX_NUMBER as usize);

        assert_eq!(handles.lend(TENSOR, (), Access::Read), 0);
        assert_eq!(handles.adopt(TENSOR, (), Access::Read), 0);
        assert_eq!(handles.derive(first, ()), Err(Fault::Full));
        assert_eq!(handles.len(), MAX_NUMBER as usize);

        // A released slot makes room for one more.
        assert_eq!(handles.release(first), Some(()));
        assert_ne!(handles.lend(TENSOR, (), Access::Read), 0);
    }
}
