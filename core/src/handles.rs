//! The handles of one module instance: the names by which its code reaches what the base lent it.
//!
//! A module instance names an object of the base (a tensor, a compiled module, a checkpoint, a
//! service such as the device) only by a handle of its own table: every instance has one
//! [`Handles`] table, and a number means something only in the table of the instance that uses
//! it, so no instance can name what another holds. A handle is the pair of the number of the slot
//! that holds its entry and the slot's generation. The entry records the byte range of the object
//! the handle names ([`Extent`]), what its holder may do with it ([`Access`]), and its term: how
//! long the name lasts ([`Term`], the ledger's). The registry checks all of them before a call
//! reaches the object's implementation, so a package reaches nothing it was not lent, writes
//! nothing it was lent to read, and keeps nothing past the term it was lent for.
//!
//! Each live entry names one fragment of the ledger ([`crate::ledger`]): the fragment of the
//! loan whose generation the entry records ([`Entry::loan`]), held by the table's instance, with
//! the entry's access and term. [`refinement`] gives the abstraction function from a table to the
//! ledger state it names: the table's invariant implies the ledger's invariant of its
//! abstraction, and every operation of the table is a sequence of steps the ledger accepts (lend,
//! return, commit, publish, reclaim), so the ledger's theorems of isolation and reclamation hold
//! of the tables.
//!
//! - **No number 0.** Slot numbers start at 1, so the handle `0` names nothing in any table and
//!   every use of it is refused ([`Fault::NoHandle`]).
//! - **Terms.** A handle lent for a call ([`Term::Call`]) ends when the call returns
//!   ([`Handles::end_call`], [`Handles::unnest`]); one lent until the instance ends
//!   ([`Term::Mount`]: what the instance made, what the base lent it when it started) ends when the
//!   instance releases it or its table is dropped; the base takes back what it lent with any
//!   term ([`Handles::take`]). Freeing a slot advances its generation, so a handle whose term
//!   ended is refused as stale ([`Fault::Stale`]) until its slot has been given `2^12` more
//!   times.
//! - **Views.** A view is derived from a handle the instance holds ([`Handles::derive`]): its byte
//!   range lies within its source's and it has no more access than its source and the same term,
//!   which is the derivation rule of seL4's capabilities. An instance's access to a name only
//!   shrinks ([`Handles::downgrade`]).
//! - **Calls between instances.** An argument an instance passes to another instance's call is
//!   reborrowed ([`Handles::reborrow`], RustBelt's reborrow): it stays named in the caller's table
//!   but reaches nothing there until the callee's call ends and the caller inherits it back
//!   ([`Handles::inherit`], the inheritance of RustBelt's lifetime logic), and the base lends it
//!   to the callee in the callee's own table for that call.
//!
//! Verified in place with Verus (zero `assume`, `admit`, `external_body`, or `unsafe`).

// Verus does not support `?` propagation or `if let ... && ...` chains inside `verus!`.
#![allow(clippy::question_mark, clippy::collapsible_if)]

use core::cmp::Ordering;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use crate::fault::Fault;
use crate::ledger::{Generation, Term};

pub mod refinement;

verus! {

/// The name of an object for the module instance whose table holds it.
///
/// Bits `0..20` are the number of the table's slot that holds the entry (`1..=2^20 - 1`; no slot
/// is numbered 0, so `0` names nothing), and bits `20..32` the slot's generation, which advances
/// by one (modulo `2^12`) each time the slot is freed.
pub type Handle = u32;

/// The largest slot number, which is also the most entries one table holds.
pub const MAX_NUMBER: u32 = 0xF_FFFF;

/// The largest generation of a slot: a slot counts its reuses modulo `2^12`.
const MAX_GENERATION: u32 = 0xFFF;

/// What the holder of a handle may do with its object: the `&T` and the `&mut T` of the function
/// that lent it. Writing includes reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

// NAME-PENDING: Extent
/// The byte range of the object a handle names: `length` bytes from `offset`, both counted from
/// the start of the object (for a tensor, of the storage it views). An object that is no byte
/// range (a queue, a compiled module, a service) is named whole ([`Extent::whole`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub offset: u64,
    pub length: u64,
}

impl Extent {
    /// Every byte an object may have: the extent of an object named whole.
    pub const fn whole() -> (res: Extent)
        ensures
            res.offset == 0,
            res.length == u64::MAX,
    {
        Extent { offset: 0, length: u64::MAX }
    }

    /// The extent lies within `outer`: it starts no earlier and ends no later.
    pub open spec fn spec_subset_of(self, outer: Extent) -> bool {
        &&& outer.offset <= self.offset
        &&& self.offset + self.length <= outer.offset + outer.length
    }

    /// Whether the extent lies within `outer` ([`Extent::spec_subset_of`]), computed without
    /// overflow.
    pub fn subset_of(&self, outer: &Extent) -> (res: bool)
        ensures
            res == self.spec_subset_of(*outer),
    {
        self.offset >= outer.offset && self.length <= outer.length && self.offset - outer.offset
            <= outer.length - self.length
    }
}

/// One live entry of a table: what the handle of its slot names.
#[derive(Debug)]
pub struct Entry<T> {
    pub object: T,
    /// The name of the interface whose functions take this object.
    pub interface: &'static str,
    /// The bytes of the object the handle names.
    pub extent: Extent,
    pub access: Access,
    /// How long the handle names its object.
    pub term: Term,
    /// For a handle lent for a call, the nesting depth of that call in the instance
    /// ([`Handles::nest`]): the handle ends when that call returns.
    pub frame: u32,
    /// The generation of the loan whose fragment the handle names: a number the table gives
    /// each loan once.
    pub loan: Generation,
    /// Whether the object is reborrowed by another instance's call ([`Handles::reborrow`]): the
    /// handle stays named and reaches nothing until the object comes back
    /// ([`Handles::inherit`]).
    pub reborrowed: bool,
}

// NAME-PENDING: HandleInfo
/// What a handle names apart from its object (Zircon's basic handle information,
/// `ZX_INFO_HANDLE_BASIC`): the attributes of its entry a base reads to lend the same bytes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandleInfo {
    pub interface: &'static str,
    pub extent: Extent,
    pub access: Access,
    pub term: Term,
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

/// Whether `term` is a call's.
fn is_call(term: Term) -> (res: bool)
    ensures
        res == (term == Term::Call),
{
    matches!(term, Term::Call)
}

/// Whether `term` lasts until the instance ends.
fn is_mount(term: Term) -> (res: bool)
    ensures
        res == (term == Term::Mount),
{
    matches!(term, Term::Mount)
}

/// The slot number a handle names.
pub open spec fn spec_number(handle: Handle) -> u32 {
    handle & 0xF_FFFFu32
}

/// The slot generation a handle names.
pub open spec fn spec_generation(handle: Handle) -> u32 {
    handle >> 20u32
}

/// The handle of slot `number` at `generation`.
pub open spec fn spec_handle(number: u32, generation: u32) -> Handle {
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

/// The handle 0 names slot 0, which no table has.
proof fn lemma_zero()
    ensures
        spec_number(0) == 0,
{
    assert((0u32 & 0xF_FFFFu32) == 0u32) by (bit_vector);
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

/// The generation a freed slot takes: one more, modulo `2^12`, so never the one it had.
fn next_generation(generation: u32) -> (next: u32)
    requires
        generation <= MAX_GENERATION,
    ensures
        next <= MAX_GENERATION,
        next != generation,
{
    let next = (generation + 1) & MAX_GENERATION;
    proof {
        let g1 = (generation + 1) as u32;
        assert((g1 & 0xFFFu32) <= 0xFFFu32) by (bit_vector);
        assert(((generation + 1) as u32 & 0xFFFu32) != generation) by (bit_vector)
            requires
                generation <= 0xFFFu32,
        ;
    }
    next
}

/// The handles of one module instance.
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
    /// How many calls into this instance are nested in the call in progress.
    depth: u32,
    /// The generation the next loan gets: every loan the table names has a smaller one, and none
    /// is given twice.
    next: Generation,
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

    /// Whether the table can name one more loan: it has room, and generations are left for the
    /// loan and for the preparation of a new slot.
    pub closed spec fn spec_can_lend(&self) -> bool {
        &&& self.has_room()
        &&& self.next <= u64::MAX - 2
    }

    /// Number of currently tracked lent handles.
    pub closed spec fn lent_len(&self) -> nat {
        self.lent@.len()
    }

    /// How many calls into this instance are nested in the call in progress.
    pub closed spec fn spec_depth(&self) -> u32 {
        self.depth
    }

    /// The generation the next loan gets.
    pub closed spec fn spec_next(&self) -> Generation {
        self.next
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

    /// Consistency between the live entries lent for a call and `lent` (duplicate-free, in
    /// non-decreasing frame order, no frame deeper than the calls in progress).
    pub closed spec fn lent_wf(&self) -> bool {
        let m = self.view_map();
        &&& forall|k: int| 0 <= k < self.lent@.len() ==> {
            let h = #[trigger] self.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].term == Term::Call
            &&& m[h].frame <= self.depth
        }
        &&& forall|i: int, j: int|
            0 <= i < self.lent@.len() && 0 <= j < self.lent@.len() && i != j ==>
                self.lent@[i] != self.lent@[j]
        &&& forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Term::Call ==>
            self.lent@.contains(h)
        &&& forall|i: int, j: int|
            0 <= i <= j < self.lent@.len() ==>
                m[#[trigger] self.lent@[i]].frame <= m[#[trigger] self.lent@[j]].frame
    }

    /// Every live entry names a loan of a generation given before `next`, and no two the same.
    pub closed spec fn loan_wf(&self) -> bool {
        let m = self.view_map();
        &&& forall|h: Handle| #[trigger] m.dom().contains(h) ==> m[h].loan < self.next
        &&& forall|h1: Handle, h2: Handle|
            #[trigger] m.dom().contains(h1) && #[trigger] m.dom().contains(h2) && h1 != h2
                ==> m[h1].loan != m[h2].loan
    }

    /// Inductive structural invariant of `Handles<T>`.
    pub closed spec fn wf(&self) -> bool {
        &&& self.slots_bounded()
        &&& self.free_wf()
        &&& self.lent_wf()
        &&& self.loan_wf()
    }

    /// Whether `h` names a live entry: its slot holds one, at its generation.
    pub closed spec fn valid_handle(&self, h: Handle) -> bool {
        let n = spec_number(h) as int;
        &&& 1 <= n <= self.slots@.len()
        &&& self.slots@[n - 1].is_some()
        &&& self.generations@[n - 1] == spec_generation(h)
    }

    /// Whether `h` names a slot of the table at another generation than the slot's: the entry it
    /// named has ended (its term ended, it was released or taken), and the slot's generation
    /// advanced past it.
    pub closed spec fn stale(&self, h: Handle) -> bool {
        let n = spec_number(h) as int;
        &&& 1 <= n <= self.slots@.len()
        &&& self.generations@[n - 1] != spec_generation(h)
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

    /// Abstract map from every live handle to its entry.
    pub closed spec fn view_map(&self) -> Map<Handle, Entry<T>> {
        Map::new(
            self.valid_set(),
            |h: Handle| self.get_entry(h),
        )
    }

    /// Whether `handle` names an entry the instance reaches: live, and not reborrowed.
    pub open spec fn visible(&self, handle: Handle) -> bool {
        &&& self.view_map().dom().contains(handle)
        &&& !self.view_map()[handle].reborrowed
    }

    /// Spec-level validity predicate for a single handle check (reach, interface and access).
    pub open spec fn check_spec(&self, handle: Handle, interface: &'static str, access: Access) -> bool {
        &&& self.visible(handle)
        &&& self.view_map()[handle].interface@ == interface@
        &&& access_allows(self.view_map()[handle].access, access)
    }

    /// Spec-level non-aliasing predicate for a multi-handle call.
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

    /// The entry `handle` names as a fault describes it: [`Fault::Stale`] for a handle whose
    /// entry ended, [`Fault::NoHandle`] for any other the instance does not reach.
    pub open spec fn failed_lookup(&self, handle: Handle, fault: Fault) -> bool {
        match fault {
            Fault::NoHandle(h) => h == handle && !self.visible(handle) && !self.stale(handle),
            Fault::Stale(h) => h == handle && !self.visible(handle) && self.stale(handle),
            _ => false,
        }
    }

    proof fn lemma_view_map_dom(&self)
        requires
            self.slots_bounded(),
        ensures
            forall|h: Handle| #[trigger] self.view_map().dom().contains(h) <==> self.valid_handle(h),
            forall|h: Handle| self.valid_handle(h) ==> #[trigger] self.view_map()[h] == self.get_entry(h),
            !self.view_map().dom().contains(0),
            forall|h: Handle| #[trigger] self.stale(h) ==> !self.view_map().dom().contains(h),
    {
        lemma_handle_range_spec(u32::MAX as nat);
        lemma_zero();
        assert forall|h: Handle| self.valid_handle(h) implies 1 <= h as int by {
            if h == 0 {
                assert(spec_number(h) == 0);
            }
        };
    }

    /// The handles of the table are the handles of its live slots, each naming the entry in its
    /// slot, and the loans of the live slots are of generations before `next`, no two the same.
    proof fn lemma_slots(&self)
        requires
            self.wf(),
        ensures
            forall|h: Handle| #[trigger] self.view_map().dom().contains(h) ==> {
                &&& 1 <= spec_number(h) <= self.slots@.len()
                &&& self.slots@[spec_number(h) - 1] == Some(self.view_map()[h])
                &&& h == self.handle_at(spec_number(h) - 1)
            },
            forall|i: int| 0 <= i < self.slots@.len() && (#[trigger] self.slots@[i]) is Some ==> {
                &&& self.view_map().dom().contains(self.handle_at(i))
                &&& self.view_map()[self.handle_at(i)] == self.slots@[i]->Some_0
                &&& spec_number(self.handle_at(i)) == i + 1
                &&& self.slots@[i]->Some_0.loan < self.next
            },
            forall|i: int, j: int|
                0 <= i < self.slots@.len() && 0 <= j < self.slots@.len() && i != j
                    && (#[trigger] self.slots@[i]) is Some && (#[trigger] self.slots@[j]) is Some
                    ==> self.slots@[i]->Some_0.loan != self.slots@[j]->Some_0.loan,
    {
        self.lemma_view_map_dom();
        assert forall|h: Handle| #[trigger] self.view_map().dom().contains(h) implies {
            &&& 1 <= spec_number(h) <= self.slots@.len()
            &&& self.slots@[spec_number(h) - 1] == Some(self.view_map()[h])
            &&& h == self.handle_at(spec_number(h) - 1)
        } by {
            self.lemma_handle_at(spec_number(h) - 1);
        }
        assert forall|i: int| 0 <= i < self.slots@.len() && (#[trigger] self.slots@[i]) is Some implies {
            &&& self.view_map().dom().contains(self.handle_at(i))
            &&& self.view_map()[self.handle_at(i)] == self.slots@[i]->Some_0
            &&& spec_number(self.handle_at(i)) == i + 1
            &&& self.slots@[i]->Some_0.loan < self.next
        } by {
            self.lemma_handle_at(i);
        }
        assert forall|i: int, j: int|
            0 <= i < self.slots@.len() && 0 <= j < self.slots@.len() && i != j
                && (#[trigger] self.slots@[i]) is Some && (#[trigger] self.slots@[j]) is Some
                implies self.slots@[i]->Some_0.loan != self.slots@[j]->Some_0.loan by {
            self.lemma_handle_at(i);
            self.lemma_handle_at(j);
            assert(self.handle_at(i) != self.handle_at(j));
        }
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
        lemma_zero();
        assert forall|h: Handle|
            spec_number(h) as int == idx + 1 && spec_generation(h) == self.generations@[idx]
                implies h == self.handle_at(idx) by {
            lemma_same_handle(h, self.handle_at(idx));
        };
    }

    /// A table whose slots differ from this one's at `idx` alone, whose entry keeps its term and
    /// frame and either keeps its loan or names a new one, of a generation given since: it is well
    /// formed, and its handles are this one's, the one of slot `idx` naming the new entry.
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
            new.next >= self.next,
            forall|i: int| 0 <= i < self.slots@.len() && i != idx ==> new.slots@[i] == self.slots@[i],
            new.slots@[idx].is_some(),
            new.slots@[idx].unwrap().term == self.slots@[idx].unwrap().term,
            new.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame,
            new.slots@[idx].unwrap().loan == self.slots@[idx].unwrap().loan || (self.next
                <= new.slots@[idx].unwrap().loan && new.slots@[idx].unwrap().loan < new.next),
        ensures
            new.wf(),
            self.view_map().dom().contains(self.handle_at(idx)),
            self.view_map()[self.handle_at(idx)] == self.slots@[idx].unwrap(),
            new.view_map() =~= self.view_map().insert(self.handle_at(idx), new.slots@[idx].unwrap()),
            forall|h: Handle| new.stale(h) == self.stale(h),
    {
        self.lemma_handle_at(idx);
        self.lemma_view_map_dom();
        new.lemma_view_map_dom();
        let handle = self.handle_at(idx);
        assert forall|h: Handle| new.valid_handle(h) <==> self.valid_handle(h) by {
            let n = spec_number(h) as int;
            if 1 <= n <= self.slots@.len() && n - 1 != idx {
                assert(new.slots@[n - 1] == self.slots@[n - 1]);
            }
        };
        assert forall|h: Handle| #[trigger] new.view_map().dom().contains(h) implies
            new.view_map()[h] == self.view_map().insert(handle, new.slots@[idx].unwrap())[h]
        by {
            if h != handle {
                if spec_number(h) as int == idx + 1 {
                    assert(spec_generation(h) == self.generations@[idx]);
                    assert(h == handle);
                }
                assert(new.slots@[spec_number(h) as int - 1] == self.slots@[spec_number(h) as int - 1]);
            }
        };
        assert(new.view_map() =~= self.view_map().insert(handle, new.slots@[idx].unwrap()));
        assert(new.slots_bounded());
        assert(new.free_wf()) by {
            assert forall|j: int|
                0 <= j < new.slots@.len() && (#[trigger] new.slots@[j]).is_none() implies
                    exists|k: int| 0 <= k < new.free@.len() && new.free@[k] == (j + 1) as u32
            by {
                assert(j != idx);
                assert(self.slots@[j].is_none());
            };
            assert forall|k: int| 0 <= k < new.free@.len() implies {
                let n = #[trigger] new.free@[k];
                &&& 1 <= n as int <= new.slots@.len()
                &&& new.slots@[n as int - 1].is_none()
            } by {
                let n = new.free@[k];
                assert(self.slots@[n as int - 1].is_none());
                assert(n as int - 1 != idx);
            };
        };
        let m = new.view_map();
        let o = self.view_map();
        assert(new.lent_wf()) by {
            assert forall|k: int| 0 <= k < new.lent@.len() implies {
                let h = #[trigger] new.lent@[k];
                &&& m.dom().contains(h)
                &&& m[h].term == Term::Call
                &&& m[h].frame <= new.depth
            } by {
                let h = new.lent@[k];
                assert(self.lent@[k] == h);
                assert(o.dom().contains(h));
            };
            assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Term::Call implies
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
        assert(new.loan_wf()) by {
            assert forall|h: Handle| #[trigger] m.dom().contains(h) implies m[h].loan < new.next by {
                assert(o.dom().contains(h));
            };
            assert forall|h1: Handle, h2: Handle|
                #[trigger] m.dom().contains(h1) && #[trigger] m.dom().contains(h2) && h1 != h2
                    implies m[h1].loan != m[h2].loan by {
                assert(o.dom().contains(h1));
                assert(o.dom().contains(h2));
                if h1 != handle && h2 != handle {
                } else if h1 == handle {
                    assert(o[h2].loan < self.next);
                } else {
                    assert(o[h1].loan < self.next);
                }
            };
        };
        assert forall|h: Handle| new.stale(h) == self.stale(h) by {};
    }

    /// A table whose entries are this one's and `entry` at the new handle `handle`, lent for a
    /// call (and then last of the lent list) or for another term, made at the depth of the calls
    /// in progress and naming a loan of a generation given since, is well formed.
    proof fn lemma_inserted(&self, new: &Self, handle: Handle, entry: Entry<T>)
        requires
            self.wf(),
            new.slots_bounded(),
            new.free_wf(),
            !self.view_map().dom().contains(handle),
            new.view_map() =~= self.view_map().insert(handle, entry),
            new.depth == self.depth,
            entry.frame == self.depth,
            self.next <= entry.loan,
            entry.loan < new.next,
            entry.term == Term::Call ==> new.lent@ == self.lent@.push(handle),
            entry.term != Term::Call ==> new.lent@ == self.lent@,
        ensures
            new.wf(),
    {
        let m = new.view_map();
        let o = self.view_map();
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            let h = #[trigger] new.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].term == Term::Call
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
        assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Term::Call implies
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
        assert(new.loan_wf()) by {
            assert forall|h: Handle| #[trigger] m.dom().contains(h) implies m[h].loan < new.next by {
                if h != handle {
                    assert(o.dom().contains(h));
                }
            };
            assert forall|h1: Handle, h2: Handle|
                #[trigger] m.dom().contains(h1) && #[trigger] m.dom().contains(h2) && h1 != h2
                    implies m[h1].loan != m[h2].loan by {
                if h1 != handle && h2 != handle {
                    assert(o.dom().contains(h1));
                    assert(o.dom().contains(h2));
                } else if h1 == handle {
                    assert(o.dom().contains(h2));
                } else {
                    assert(o.dom().contains(h1));
                }
            };
        };
    }

    /// A table whose entries are this one's without `handle`, whose lent list is this one's
    /// without its place `at` when the entry was lent for a call, is well formed.
    proof fn lemma_removed(&self, new: &Self, handle: Handle, at: int)
        requires
            self.wf(),
            new.slots_bounded(),
            new.free_wf(),
            self.view_map().dom().contains(handle),
            new.view_map() =~= self.view_map().remove(handle),
            new.depth == self.depth,
            new.next == self.next,
            self.view_map()[handle].term != Term::Call ==> new.lent@ == self.lent@,
            self.view_map()[handle].term == Term::Call ==> {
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
        let old_index = |k: int| if self.view_map()[handle].term == Term::Call && k >= at { k + 1 } else { k };
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            &&& 0 <= old_index(k) < lent.len()
            &&& lent[old_index(k)] == #[trigger] new.lent@[k]
            &&& (o[handle].term == Term::Call ==> old_index(k) != at)
        } by {};
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            let h = #[trigger] new.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].term == Term::Call
            &&& m[h].frame <= new.depth
        } by {
            let h = new.lent@[k];
            let ok = old_index(k);
            assert(lent[ok] == h);
            assert(o.dom().contains(h));
            if h == handle {
                if o[handle].term == Term::Call {
                    assert(lent[at] == handle);
                    assert(ok != at);
                } else {
                    assert(o[h].term == Term::Call);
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
        assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Term::Call implies
            new.lent@.contains(h)
        by {
            assert(o.dom().contains(h));
            assert(h != handle);
            let k = choose|k: int| 0 <= k < lent.len() && lent[k] == h;
            if o[handle].term == Term::Call {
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
                if o[handle].term == Term::Call {
                    assert(oi != at);
                } else {
                    assert(o[lent[oi]].term == Term::Call);
                }
            };
            assert(lent[oj] != handle) by {
                if o[handle].term == Term::Call {
                    assert(oj != at);
                } else {
                    assert(o[lent[oj]].term == Term::Call);
                }
            };
        };
        assert(new.loan_wf()) by {
            assert forall|h: Handle| #[trigger] m.dom().contains(h) implies m[h].loan < new.next by {
                assert(o.dom().contains(h));
            };
            assert forall|h1: Handle, h2: Handle|
                #[trigger] m.dom().contains(h1) && #[trigger] m.dom().contains(h2) && h1 != h2
                    implies m[h1].loan != m[h2].loan by {
                assert(o.dom().contains(h1));
                assert(o.dom().contains(h2));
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

    /// An empty table, in no call.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view_map() =~= Map::empty(),
            res.lent_len() == 0,
            res.spec_depth() == 0,
            res.spec_next() == 0,
    {
        let res = Self {
            slots: Vec::new(),
            generations: Vec::new(),
            free: Vec::new(),
            lent: Vec::new(),
            depth: 0,
            next: 0,
        };
        proof {
            res.lemma_view_map_dom();
            assert(res.view_map() =~= Map::empty());
        }
        res
    }

    /// Whether the table can name one more loan.
    pub fn can_lend(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_can_lend(),
    {
        (self.free.len() > 0 || self.slots.len() < MAX_NUMBER as usize) && self.next <= u64::MAX
            - 2
    }

    /// Inserts an entry, reusing a freed slot at its generation or extending `slots`.
    /// When `entry.term == Term::Call`, the caller pushes the returned handle to `self.lent`.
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

    /// The slot of the entry `handle` names for the instance: live and not reborrowed; otherwise why
    /// the handle reaches nothing.
    fn visible_index(&self, handle: Handle) -> (res: Result<usize, Fault>)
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
    fn entry(&self, handle: Handle) -> (res: Result<&Entry<T>, Fault>)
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

    /// Lends `object` to the instance until `term` ends: an argument the interface function
    /// borrows by `&T` is lent with [`Access::Read`], one it borrows by `&mut T` with
    /// [`Access::Write`]; `extent` is the bytes of the object the handle names. A handle lent for
    /// a call ([`Term::Call`]) ends when the innermost call in progress returns; one lent with
    /// [`Term::Mount`] (what the instance made, what the base lends it for its life) when the
    /// instance releases it or ends.
    ///
    /// # Errors
    ///
    /// [`Fault::Full`], changing nothing, when the table is full.
    pub fn lend(
        &mut self,
        interface: &'static str,
        object: T,
        extent: Extent,
        access: Access,
        term: Term,
    ) -> (res: Result<Handle, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(handle) => {
                    &&& old(self).spec_can_lend()
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& old(self).spec_next() < final(self).spec_next()
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface,
                            extent,
                            access,
                            term,
                            frame: old(self).spec_depth(),
                            loan: (final(self).spec_next() - 1) as Generation,
                            reborrowed: false,
                        },
                    )
                }
                Err(Fault::Full) => {
                    &&& !old(self).spec_can_lend()
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(_) => false,
            },
            forall|h: Handle| old(self).stale(h) ==> final(self).stale(h),
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        if !self.can_lend() {
            return Err(Fault::Full);
        }
        // A new slot is prepared by the base before its first loan: drawn, written and committed,
        // which takes the base a loan of its own.
        if self.free.len() == 0 {
            self.next = self.next + 1;
        }
        let loan = self.next;
        self.next = self.next + 1;
        let entry = Entry {
            object,
            interface,
            extent,
            access,
            term,
            frame: self.depth,
            loan,
            reborrowed: false,
        };
        let ghost entry_ghost = entry;
        let ghost before = *self;
        let handle = self.insert_slot(entry);
        if is_call(term) {
            self.lent.push(handle);
        }
        proof {
            before.lemma_view_map_dom();
            old(self).lemma_view_map_dom();
            assert(before.view_map() =~= old(self).view_map());
            old(self).lemma_inserted(self, handle, entry_ghost);
            // The new entry is the Lend of its loan, after the new slot's preparation if it has
            // one.
            let idx = spec_number(handle) - 1;
            assert(refinement::cap(self.slots@[idx]) == Some((loan, access, term)));
            old(self).lemma_insert_abstraction(self, idx);
        }
        Ok(handle)
    }

    /// Names a view of `source`'s object (a narrowed or reshaped tensor) for the instance, its
    /// bytes `extent` with `access`: of the same interface and term as its source, within its
    /// source's bytes, with no more access (the derivation rule of seL4's capabilities). A view
    /// of a handle lent for a call is lent for the innermost call in progress.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `source` names nothing the instance
    /// reaches; [`Fault::ReadOnly`] when `access` writes what `source` only reads;
    /// [`Fault::OutOfRange`] when `extent` reaches a byte `source` does not; [`Fault::Full`]
    /// when the table is full. A refused view changes nothing.
    pub fn derive(&mut self, source: Handle, object: T, extent: Extent, access: Access) -> (res:
        Result<Handle, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(handle) => {
                    let src = old(self).view_map()[source];
                    &&& old(self).visible(source)
                    &&& access_allows(src.access, access)
                    &&& extent.spec_subset_of(src.extent)
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& old(self).spec_next() < final(self).spec_next()
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: src.interface,
                            extent,
                            access,
                            term: src.term,
                            frame: old(self).spec_depth(),
                            loan: (final(self).spec_next() - 1) as Generation,
                            reborrowed: false,
                        },
                    )
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == source
                    &&& old(self).visible(source)
                    &&& !access_allows(old(self).view_map()[source].access, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(Fault::OutOfRange(h)) => {
                    &&& h == source
                    &&& old(self).visible(source)
                    &&& !extent.spec_subset_of(old(self).view_map()[source].extent)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(Fault::Full) => {
                    &&& old(self).visible(source)
                    &&& !old(self).spec_can_lend()
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(source, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                },
            },
            forall|h: Handle| old(self).stale(h) ==> final(self).stale(h),
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let (interface, outer, held, term) = match self.entry(source) {
            Ok(e) => (e.interface, e.extent, e.access, e.term),
            Err(fault) => return Err(fault),
        };
        if access_lt(held, access) {
            return Err(Fault::ReadOnly(source));
        }
        if !extent.subset_of(&outer) {
            return Err(Fault::OutOfRange(source));
        }
        self.lend(interface, object, extent, access, term)
    }

    /// Ends the instance's right to write the object `handle` names: what `open` computed is
    /// published as shared blocks when `open` returns, and is read-only from then on. The handle
    /// names a share of the published content from then on, a loan of a new generation. A handle
    /// that only reads is left as it is.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches; [`Fault::Full`] when no generation is left.
    pub fn downgrade(&mut self, handle: Handle) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            match res {
                Ok(()) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& old_e.access == Access::Read ==> {
                        &&& final(self).view_map() =~= old(self).view_map()
                        &&& final(self).spec_next() == old(self).spec_next()
                    }
                    &&& old_e.access == Access::Write ==> {
                        &&& final(self).spec_next() == old(self).spec_next() + 1
                        &&& final(self).view_map() =~= old(self).view_map().insert(
                            handle,
                            Entry {
                                access: Access::Read,
                                loan: old(self).spec_next(),
                                ..old_e
                            },
                        )
                    }
                    &&& final(self).view_map()[handle].access == Access::Read
                }
                Err(Fault::Full) => {
                    &&& old(self).visible(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                },
            },
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        let writes = match &self.slots[idx] {
            Some(entry) => matches!(entry.access, Access::Write),
            None => false,
        };
        if !writes {
            return Ok(());
        }
        if self.next == u64::MAX {
            return Err(Fault::Full);
        }
        let loan = self.next;
        self.next = self.next + 1;
        if let Some(entry) = &mut self.slots[idx] {
            entry.access = Access::Read;
            entry.loan = loan;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
            // The whole returns and is committed, published, and every share of it lent anew.
            old(self).lemma_renew_abstraction(self, idx as int);
        }
        Ok(())
    }

    /// Ends the instance's right to write every handle of `interface` it holds until it ends
    /// ([`Term::Mount`]): called when `open` returns, so tensors computed during the model's
    /// initialization become read-only shared weights. Each such handle the instance reaches that
    /// writes names a share of the published content from then on ([`Handles::downgrade`]); one is
    /// left writing only when no generation is left.
    pub fn downgrade_owned(&mut self, interface: &'static str)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() >= old(self).spec_next(),
            final(self).view_map().dom() =~= old(self).view_map().dom(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) ==> {
                let old_e = old(self).view_map()[h];
                let new_e = final(self).view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.extent == old_e.extent
                &&& new_e.term == old_e.term
                &&& new_e.frame == old_e.frame
                &&& new_e.reborrowed == old_e.reborrowed
                &&& (new_e.access == old_e.access && new_e.loan == old_e.loan) || (
                    old_e.interface@ == interface@
                    && old_e.term == Term::Mount
                    && old_e.access == Access::Write
                    && new_e.access == Access::Read
                    && old(self).spec_next() <= new_e.loan
                )
            },
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let n = self.slots.len();
        let mut index: usize = 0;
        while index < n
            invariant
                old(self).wf(),
                self.wf(),
                old(self).reachable(self),
                n == old(self).slots@.len(),
                self.slots@.len() == n,
                self.generations@ == old(self).generations@,
                self.depth == old(self).depth,
                self.next >= old(self).next,
                0 <= index <= n,
                forall|i: int| 0 <= i < n ==> (#[trigger] self.slots@[i]).is_some() == old(self).slots@[i].is_some(),
                forall|i: int| 0 <= i < n && self.slots@[i].is_some() ==> {
                    let old_e = old(self).slots@[i].unwrap();
                    let new_e = (#[trigger] self.slots@[i]).unwrap();
                    &&& new_e.object == old_e.object
                    &&& new_e.interface == old_e.interface
                    &&& new_e.extent == old_e.extent
                    &&& new_e.term == old_e.term
                    &&& new_e.frame == old_e.frame
                    &&& new_e.reborrowed == old_e.reborrowed
                    &&& (new_e.access == old_e.access && new_e.loan == old_e.loan) || (
                        old_e.interface@ == interface@
                        && old_e.term == Term::Mount
                        && old_e.access == Access::Write
                        && new_e.access == Access::Read
                        && old(self).next <= new_e.loan
                    )
                },
            decreases n - index,
        {
            let downgrades = match &self.slots[index] {
                Some(entry) => entry.interface == interface && is_mount(entry.term) && matches!(
                    entry.access,
                    Access::Write
                ) && !entry.reborrowed,
                None => false,
            };
            if downgrades && self.next < u64::MAX {
                let ghost before = *self;
                let loan = self.next;
                self.next = self.next + 1;
                if let Some(entry) = &mut self.slots[index] {
                    entry.access = Access::Read;
                    entry.loan = loan;
                }
                proof {
                    before.lemma_update_at(self, index as int);
                    before.lemma_renew_abstraction(self, index as int);
                    old(self).lemma_reachable_trans(&before, self);
                }
            }
            index += 1;
        }
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert forall|h: Handle| self.valid_handle(h) <==> old(self).valid_handle(h) by {};
            assert(self.view_map().dom() =~= old(self).view_map().dom());
            assert forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) implies {
                let old_e = old(self).view_map()[h];
                let new_e = self.view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.extent == old_e.extent
                &&& new_e.term == old_e.term
                &&& new_e.frame == old_e.frame
                &&& new_e.reborrowed == old_e.reborrowed
                &&& (new_e.access == old_e.access && new_e.loan == old_e.loan) || (
                    old_e.interface@ == interface@
                    && old_e.term == Term::Mount
                    && old_e.access == Access::Write
                    && new_e.access == Access::Read
                    && old(self).spec_next() <= new_e.loan
                )
            } by {
                let i = spec_number(h) as int - 1;
                assert(self.slots@[i].is_some());
            };
        }
    }

    /// The interface of the object `handle` names for the instance.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches.
    pub fn interface_of(&self, handle: Handle) -> (res: Result<&'static str, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(iface) => {
                    &&& self.visible(handle)
                    &&& iface == self.view_map()[handle].interface
                }
                Err(fault) => self.failed_lookup(handle, fault),
            },
    {
        match self.entry(handle) {
            Ok(entry) => Ok(entry.interface),
            Err(fault) => Err(fault),
        }
    }

    /// What `handle` names for the instance, apart from its object.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches.
    pub fn info(&self, handle: Handle) -> (res: Result<HandleInfo, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(name) => {
                    let e = self.view_map()[handle];
                    &&& self.visible(handle)
                    &&& name == HandleInfo { interface: e.interface, extent: e.extent, access: e.access, term: e.term }
                }
                Err(fault) => self.failed_lookup(handle, fault),
            },
    {
        match self.entry(handle) {
            Ok(entry) => Ok(
                HandleInfo {
                    interface: entry.interface,
                    extent: entry.extent,
                    access: entry.access,
                    term: entry.term,
                },
            ),
            Err(fault) => Err(fault),
        }
    }

    /// The object `handle` names for the instance, for a function of `interface` that needs
    /// `access` to it.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] (also for a handle reborrowed by another instance's call),
    /// [`Fault::Stale`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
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
                Err(fault) => self.failed_lookup(handle, fault) && !self.check_spec(handle, interface, access),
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
                && post.depth == self.depth
                && post.next == self.next
                && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                    post.slots@[i] == self.slots@[i])
                && post.slots@[idx].is_some()
                && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
                && post.slots@[idx].unwrap().extent == self.slots@[idx].unwrap().extent
                && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
                && post.slots@[idx].unwrap().term == self.slots@[idx].unwrap().term
                && post.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame
                && post.slots@[idx].unwrap().loan == self.slots@[idx].unwrap().loan
                && post.slots@[idx].unwrap().reborrowed == self.slots@[idx].unwrap().reborrowed
            ==> {
                let old_e = self.view_map()[self.handle_at(idx)];
                &&& post.wf()
                &&& post.spec_depth() == self.spec_depth()
                &&& post.spec_next() == self.spec_next()
                &&& self.reachable(&post)
                &&& (forall|h: Handle| post.stale(h) == self.stale(h))
                &&& post.view_map() =~= self.view_map().insert(
                    self.handle_at(idx),
                    Entry { object: post.slots@[idx].unwrap().object, ..old_e },
                )
            },
    {
        assert forall|post: Handles<T>|
            #[trigger] post.slots@.len() == self.slots@.len()
            && post.generations@ == self.generations@
            && post.free@ == self.free@
            && post.lent@ == self.lent@
            && post.depth == self.depth
            && post.next == self.next
            && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                post.slots@[i] == self.slots@[i])
            && post.slots@[idx].is_some()
            && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
            && post.slots@[idx].unwrap().extent == self.slots@[idx].unwrap().extent
            && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
            && post.slots@[idx].unwrap().term == self.slots@[idx].unwrap().term
            && post.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame
            && post.slots@[idx].unwrap().loan == self.slots@[idx].unwrap().loan
            && post.slots@[idx].unwrap().reborrowed == self.slots@[idx].unwrap().reborrowed
        implies {
            let old_e = self.view_map()[self.handle_at(idx)];
            &&& post.wf()
            &&& post.spec_depth() == self.spec_depth()
            &&& post.spec_next() == self.spec_next()
            &&& self.reachable(&post)
            &&& (forall|h: Handle| post.stale(h) == self.stale(h))
            &&& post.view_map() =~= self.view_map().insert(
                self.handle_at(idx),
                Entry { object: post.slots@[idx].unwrap().object, ..old_e },
            )
        } by {
            self.lemma_update_at(&post, idx);
            assert forall|i: int| 0 <= i < self.slots@.len() implies #[trigger] refinement::cap(
                post.slots@[i],
            ) == refinement::cap(self.slots@[i]) by {}
            self.lemma_same_abstraction(&post);
        };
    }

    /// Mutable reference to the object `handle` names for the instance, after checking
    /// `interface` and `access`.
    ///
    /// # Errors
    ///
    /// As [`Handles::check`].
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
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(obj) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).check_spec(handle, interface, access)
                    &&& *obj == old_e.object
                    &&& (access == Access::Write ==> old_e.access == Access::Write)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object: *final(obj), ..old_e },
                    )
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
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& !old(self).check_spec(handle, interface, access)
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
        proof {
            self.lemma_update_object_forall(idx as int);
        }
        match &mut self.slots[idx] {
            None => vstd::pervasive::unreached(),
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

    /// Replaces the object named by a writable `handle` of `interface`, keeping everything else
    /// its entry records.
    ///
    /// # Errors
    ///
    /// As [`Handles::check`] for [`Access::Write`].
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
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).check_spec(handle, interface, Access::Write)
                    &&& old_e.access == Access::Write
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object, ..old_e },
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
    /// without altering anything else its entry records.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches.
    pub fn replace_object(&mut self, handle: Handle, mut object: T) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object, ..old_e },
                    )
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        if let Some(entry) = &mut self.slots[idx] {
            core::mem::swap(&mut entry.object, &mut object);
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
            assert forall|i: int| 0 <= i < old(self).slots@.len() implies #[trigger] refinement::cap(
                self.slots@[i],
            ) == refinement::cap(old(self).slots@[i]) by {}
            old(self).lemma_same_abstraction(self);
        }
        Ok(object)
    }

    /// Ends the instance's hold of an object it holds until it ends ([`Term::Mount`]), and
    /// returns the object: the instance returns its loan. A handle lent for a call stays until
    /// its call returns, and one reborrowed stays until it comes back.
    pub fn release(&mut self, handle: Handle) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            old(self).reachable(final(self)),
            match res {
                Some(obj) => {
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].term == Term::Mount
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                    &&& final(self).stale(handle)
                    &&& forall|h: Handle| old(self).stale(h) && spec_number(h) != spec_number(handle)
                        ==> final(self).stale(h)
                }
                None => {
                    &&& (!old(self).visible(handle) || old(self).view_map()[handle].term != Term::Mount)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& forall|h: Handle| final(self).stale(h) == old(self).stale(h)
                }
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(_) => return None,
        };
        let releasable = match &self.slots[idx] {
            Some(entry) => is_mount(entry.term),
            None => false,
        };
        if !releasable {
            return None;
        }
        let entry = self.remove_slot(idx);
        proof {
            old(self).lemma_removed(self, handle, 0);
            old(self).lemma_free_abstraction(self, idx as int);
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

    /// Takes an object the instance reaches out of the table, whatever its term: the base takes
    /// back what it lent (the outputs a model call returns to the base, the arguments a callee is
    /// done with).
    ///
    /// # Errors
    ///
    /// As [`Handles::check`] for [`Access::Read`].
    pub fn take(&mut self, handle: Handle, interface: &'static str) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            old(self).reachable(final(self)),
            match res {
                Ok(obj) => {
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].interface@ == interface@
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                    &&& final(self).stale(handle)
                    &&& forall|h: Handle| old(self).stale(h) && spec_number(h) != spec_number(handle)
                        ==> final(self).stale(h)
                }
                Err(_) => {
                    &&& !old(self).check_spec(handle, interface, Access::Read)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& forall|h: Handle| final(self).stale(h) == old(self).stale(h)
                }
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        if let Err(fault) = self.check(handle, interface, Access::Read) {
            return Err(fault);
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        let lent = match &self.slots[idx] {
            Some(entry) => is_call(entry.term),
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
            old(self).lemma_free_abstraction(self, idx as int);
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
            final(self).depth == old(self).depth,
            final(self).next == old(self).next,
            final(self).lent@ == old(self).lent@.drop_last(),
            old(self).view_map().dom().contains(old(self).lent@.last()),
            old(self).view_map()[old(self).lent@.last()].term == Term::Call,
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
                final(self).view_map()[h].term != Term::Call,
            // Every handle lent for a call ended, and is recognised as stale.
            forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term == Term::Call ==>
                    !final(self).view_map().dom().contains(h) && final(self).stale(h),
            // Every handle of another term is preserved unchanged.
            forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term != Term::Call ==>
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
                    old(self).view_map().dom().contains(h) && old(self).view_map()[h].term != Term::Call ==>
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
                self.view_map()[h].term != Term::Call
            by {
                if self.view_map()[h].term == Term::Call {
                    assert(ended.lent@.contains(h));
                }
            };
            assert(self.lent_wf());
            assert(self.loan_wf());
            assert forall|h: Handle|
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term == Term::Call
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
                old(self).view_map().dom().contains(h) && old(self).view_map()[h].term != Term::Call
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
                    && old(self).view_map()[h].term == Term::Call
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
                        old(self).view_map()[h].term == Term::Call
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
                        old(self).view_map()[h].term == Term::Call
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
                    && old(self).view_map()[h].term == Term::Call
                    && old(self).view_map()[h].frame == old(self).depth
                )
            ) by {
                if self.view_map().dom().contains(h) && old(self).view_map()[h].term == Term::Call {
                    assert(self.view_map()[h].term == Term::Call);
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

    /// A tensor of 64 bytes, named whole.
    const BYTES: Extent = Extent {
        offset: 0,
        length: 64,
    };

    fn lend<T>(handles: &mut Handles<T>, object: T, access: Access, term: Term) -> Handle {
        handles
            .lend(TENSOR, object, BYTES, access, term)
            .expect("the table has room")
    }

    /// The slot number a handle names (bits `0..20`).
    fn slot(handle: Handle) -> u32 {
        handle & MAX_NUMBER
    }

    #[test]
    fn a_weight_lent_to_read_is_refused_to_a_write() {
        let mut handles = Handles::new();
        let weight = lend(&mut handles, "weight", Access::Read, Term::Mount);
        let present = lend(&mut handles, "present", Access::Write, Term::Call);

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
    fn a_handle_used_after_its_call_returned_is_refused_as_expired() {
        let mut handles = Handles::new();
        let weight = lend(&mut handles, "weight", Access::Read, Term::Mount);
        let past = lend(&mut handles, "past", Access::Read, Term::Call);

        handles.end_call();

        assert_eq!(
            handles.check(past, TENSOR, Access::Read),
            Err(Fault::Stale(past))
        );
        assert_eq!(handles.take(past, TENSOR), Err(Fault::Stale(past)));
        assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
        assert_eq!(handles.len(), 1);

        // The slot is given again under a new generation: the old handle stays stale and
        // names nothing of the new entry.
        let next = lend(
            &mut handles,
            "next call's tensor",
            Access::Write,
            Term::Call,
        );
        assert_eq!(slot(next), slot(past));
        assert_ne!(next, past);
        assert_eq!(
            handles.check(past, TENSOR, Access::Read),
            Err(Fault::Stale(past))
        );
        assert_eq!(
            handles.check(next, TENSOR, Access::Write),
            Ok(&"next call's tensor")
        );
    }

    #[test]
    fn a_released_handle_is_refused_as_expired() {
        let mut handles = Handles::new();
        let made = lend(&mut handles, "made", Access::Write, Term::Mount);
        let lent = lend(&mut handles, "lent", Access::Read, Term::Call);

        // A handle lent for a call is the call's: the instance cannot end it early.
        assert_eq!(handles.release(lent), None);
        assert_eq!(handles.release(made), Some("made"));
        assert_eq!(handles.release(made), None);
        assert_eq!(
            handles.check(made, TENSOR, Access::Read),
            Err(Fault::Stale(made))
        );
    }

    #[test]
    fn a_view_lies_within_its_source_and_has_no_more_access() {
        let mut handles = Handles::new();
        let past = lend(&mut handles, "past", Access::Read, Term::Call);
        let present = lend(&mut handles, "present", Access::Write, Term::Call);
        let head = Extent {
            offset: 16,
            length: 16,
        };

        // Within its source, reading what its source reads.
        let view = handles
            .derive(past, "past[16..32]", head, Access::Read)
            .expect("a view within its source");
        assert_eq!(
            handles.check(view, TENSOR, Access::Read),
            Ok(&"past[16..32]")
        );
        assert_eq!(
            handles.info(view).map(|info| (info.extent, info.term)),
            Ok((head, Term::Call))
        );

        // Writing what its source only reads.
        assert_eq!(
            handles.derive(past, "past written", head, Access::Write),
            Err(Fault::ReadOnly(past))
        );
        // Reaching a byte its source does not, past its end and before its start.
        let past_end = Extent {
            offset: 48,
            length: 32,
        };
        assert_eq!(
            handles.derive(present, "beyond", past_end, Access::Write),
            Err(Fault::OutOfRange(present))
        );
        let inner = handles
            .derive(present, "present[16..32]", head, Access::Write)
            .expect("a view within its source");
        let before = Extent {
            offset: 8,
            length: 16,
        };
        assert_eq!(
            handles.derive(inner, "before its source", before, Access::Read),
            Err(Fault::OutOfRange(inner))
        );
        // A view of a writable source may read only.
        let narrowed = handles
            .derive(present, "present read", head, Access::Read)
            .expect("access only shrinks");
        assert_eq!(
            handles.check(narrowed, TENSOR, Access::Write),
            Err(Fault::ReadOnly(narrowed))
        );

        // A view of a handle lent for a call ends with it.
        handles.end_call();
        assert_eq!(
            handles.check(view, TENSOR, Access::Read),
            Err(Fault::Stale(view))
        );
    }

    #[test]
    fn no_table_names_a_handle_0() {
        let mut handles = Handles::new();
        assert_eq!(
            handles.check(0, TENSOR, Access::Read),
            Err(Fault::NoHandle(0))
        );
        let mut lent = Vec::new();
        for index in 0..64 {
            let term = if index % 2 == 0 {
                Term::Call
            } else {
                Term::Mount
            };
            lent.push(lend(&mut handles, index, Access::Write, term));
        }
        handles.end_call();
        for _ in 0..64 {
            lent.push(lend(&mut handles, 0, Access::Read, Term::Mount));
        }
        assert!(lent.iter().all(|&handle| handle != 0), "{lent:?}");
        assert_eq!(
            handles.check(0, TENSOR, Access::Read),
            Err(Fault::NoHandle(0))
        );
        assert_eq!(handles.interface_of(0), Err(Fault::NoHandle(0)));
        assert_eq!(
            handles.derive(0, 0, BYTES, Access::Read),
            Err(Fault::NoHandle(0))
        );
        assert_eq!(handles.take(0, TENSOR), Err(Fault::NoHandle(0)));
        assert_eq!(handles.release(0), None);
    }

    #[test]
    fn a_handle_of_another_interface_is_refused() {
        let mut handles = Handles::new();
        let queue = handles
            .lend(QUEUE, "queue", Extent::whole(), Access::Read, Term::Mount)
            .expect("the table has room");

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
        let present = lend(&mut handles, "present", Access::Write, Term::Call);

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
        let table = lend(&mut handles, "rope table", Access::Write, Term::Mount);
        let lent = lend(&mut handles, "lent", Access::Write, Term::Call);

        handles.downgrade_owned(TENSOR);

        assert_eq!(
            handles.check(table, TENSOR, Access::Write),
            Err(Fault::ReadOnly(table))
        );
        assert!(handles.check(lent, TENSOR, Access::Write).is_ok());
        assert_eq!(handles.release(table), Some("rope table"));
    }

    #[test]
    fn an_object_lent_on_is_reached_by_nothing_until_it_comes_back() {
        let mut handles = Handles::new();
        let written = lend(&mut handles, "written", Access::Write, Term::Call);
        let read = lend(&mut handles, "read", Access::Read, Term::Mount);

        assert_eq!(
            handles.reborrow(read, Access::Write, "placeholder").err(),
            Some(Fault::ReadOnly(read))
        );
        let (object, info) = handles
            .reborrow(written, Access::Write, "placeholder")
            .expect("reborrowed");
        assert_eq!(
            (object, info.access, info.extent),
            ("written", Access::Write, BYTES)
        );
        assert_eq!(
            handles.check(written, TENSOR, Access::Read),
            Err(Fault::NoHandle(written))
        );
        assert_eq!(handles.take(written, TENSOR), Err(Fault::NoHandle(written)));
        assert_eq!(
            handles.inherit(read, "not reborrowed"),
            Err(Fault::NoHandle(read))
        );

        assert_eq!(handles.inherit(written, "written back"), Ok("placeholder"));
        assert_eq!(
            handles.check(written, TENSOR, Access::Write),
            Ok(&"written back")
        );
    }

    #[test]
    fn a_nested_call_ends_only_what_was_lent_for_it() {
        let mut handles = Handles::new();
        let outer = lend(&mut handles, "outer", Access::Read, Term::Call);
        handles.nest();
        let inner = lend(&mut handles, "inner", Access::Read, Term::Call);
        let view = handles
            .derive(outer, "outer viewed", BYTES, Access::Read)
            .expect("a view");

        handles.unnest();
        assert_eq!(
            handles.check(inner, TENSOR, Access::Read),
            Err(Fault::Stale(inner))
        );
        assert_eq!(
            handles.check(view, TENSOR, Access::Read),
            Err(Fault::Stale(view))
        );
        assert_eq!(handles.check(outer, TENSOR, Access::Read), Ok(&"outer"));
    }

    #[test]
    fn a_full_table_names_no_new_handle() {
        let mut handles = Handles::new();
        let first = lend(&mut handles, (), Access::Read, Term::Mount);
        for _ in 1..MAX_NUMBER {
            lend(&mut handles, (), Access::Read, Term::Mount);
        }
        assert_eq!(handles.len(), MAX_NUMBER as usize);

        assert_eq!(
            handles.lend(TENSOR, (), BYTES, Access::Read, Term::Call),
            Err(Fault::Full)
        );
        assert_eq!(
            handles.derive(first, (), BYTES, Access::Read),
            Err(Fault::Full)
        );
        assert_eq!(handles.len(), MAX_NUMBER as usize);

        // A released slot makes room for one more.
        assert_eq!(handles.release(first), Some(()));
        assert!(
            handles
                .lend(TENSOR, (), BYTES, Access::Read, Term::Call)
                .is_ok()
        );
    }
}
