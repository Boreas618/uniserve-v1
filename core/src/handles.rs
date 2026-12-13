//! The handles of one module instance: the names by which its code reaches what the base lent it.
//!
//! A module instance names an object of the base (a tensor, a compiled module, a checkpoint, a
//! service such as the device) only by a handle of its own table: every instance has one
//! [`Handles`] table, and a number means something only in the table of the instance that uses
//! it, so no instance can name what another holds. A handle is the pair of the number of the slot
//! that holds its entry and the slot's generation. The entry records the byte range of the object
//! the handle names ([`Extent`]), what its holder may do with it ([`Access`]), and its term: how
//! long the name lasts ([`Lifetime`], the ledger's). The registry checks all of them before a call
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
//! - **Terms.** A handle lent for a call ([`Lifetime::Call`]) ends when the call returns
//!   ([`Handles::end_call`], [`Handles::unnest`]); one lent until the instance ends
//!   ([`Lifetime::Mount`]: what the instance made, what the base lent it when it started) ends when the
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

use core::cmp::Ordering;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use crate::fault::Fault;
use crate::ledger::{Generation, Lifetime};

mod calls;
mod lending;
pub mod refinement;
mod table;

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

    /// Whether two byte extents share at least one byte.
    pub open spec fn spec_overlaps(self, other: Extent) -> bool {
        &&& self.length > 0
        &&& other.length > 0
        &&& (self.offset as int) < (other.offset as int) + (other.length as int)
        &&& (other.offset as int) < (self.offset as int) + (self.length as int)
    }

    /// Whether two byte extents share at least one byte ([`Extent::spec_overlaps`]), computed
    /// without overflow.
    pub fn overlaps(&self, other: &Extent) -> (res: bool)
        ensures
            res == self.spec_overlaps(*other),
    {
        if self.length == 0 || other.length == 0 {
            return false;
        }
        if self.offset < other.offset {
            other.offset - self.offset < self.length
        } else {
            self.offset - other.offset < other.length
        }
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
    pub term: Lifetime,
    /// For a handle lent for a call, the nesting depth of that call in the instance
    /// ([`Handles::nest`]): the handle ends when that call returns.
    pub frame: u32,
    /// The generation of the loan whose fragment the handle names: a number the table gives
    /// each loan once.
    pub loan: Generation,
    /// Root object provenance shared across a handle and every view derived from it
    /// ([`Handles::derive`]): a fresh [`Handles::lend`] receives its initial loan generation,
    /// while derived views inherit their source's `origin` so [`Handles::borrow`] rejects
    /// overlapping writes between a parent handle and derived views.
    pub origin: Generation,
    /// Whether the object is reborrowed by another instance's call ([`Handles::reborrow`]): the
    /// handle stays named and reaches nothing until the object comes back
    /// ([`Handles::inherit`]).
    pub reborrowed: bool,
}

/// What a handle names apart from its object (Zircon's basic handle information,
/// `ZX_INFO_HANDLE_BASIC`): the attributes of its entry a base reads to lend the same bytes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandleInfo {
    pub interface: &'static str,
    pub extent: Extent,
    pub access: Access,
    pub term: Lifetime,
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
fn is_call(term: Lifetime) -> (res: bool)
    ensures
        res == (term == Lifetime::Call),
{
    matches!(term, Lifetime::Call)
}

/// Whether `term` lasts until the instance ends.
fn is_mount(term: Lifetime) -> (res: bool)
    ensures
        res == (term == Lifetime::Mount),
{
    matches!(term, Lifetime::Mount)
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
            &&& m[h].term == Lifetime::Call
            &&& m[h].frame <= self.depth
        }
        &&& forall|i: int, j: int|
            0 <= i < self.lent@.len() && 0 <= j < self.lent@.len() && i != j ==>
                self.lent@[i] != self.lent@[j]
        &&& forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Lifetime::Call ==>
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

    /// Spec-level non-aliasing predicate for a multi-handle call (same raw handle).
    pub open spec fn no_write_alias_spec(arguments: Seq<(Handle, Access)>) -> bool {
        forall|i: int, j: int|
            0 <= i < arguments.len() && 0 <= j < arguments.len() && i != j
                && arguments[i].0 == arguments[j].0
            ==> arguments[i].1 == Access::Read && arguments[j].1 == Access::Read
    }

    /// Whether two handles alias the same underlying bytes: either identical handles, or two
    /// visible handles sharing an underlying `origin` (parent/derived views) with overlapping
    /// byte extents.
    pub open spec fn handles_alias_spec(&self, h1: Handle, h2: Handle) -> bool {
        h1 == h2 || (
            self.visible(h1)
            && self.visible(h2)
            && self.view_map()[h1].origin == self.view_map()[h2].origin
            && self.view_map()[h1].extent.spec_overlaps(self.view_map()[h2].extent)
        )
    }

    /// Spec-level non-aliasing predicate across both identical handles and derived overlapping
    /// views of the same underlying object.
    pub open spec fn no_derived_write_alias_spec(&self, arguments: Seq<(Handle, Access)>) -> bool {
        forall|i: int, j: int|
            0 <= i < arguments.len() && 0 <= j < arguments.len() && i != j
                && self.handles_alias_spec(arguments[i].0, arguments[j].0)
            ==> arguments[i].1 == Access::Read && arguments[j].1 == Access::Read
    }

    /// Spec-level validity predicate for `borrow`.
    pub open spec fn borrow_spec(&self, interface: &'static str, arguments: Seq<(Handle, Access)>) -> bool {
        &&& forall|i: int| 0 <= i < arguments.len() ==>
            self.check_spec(#[trigger] arguments[i].0, interface, arguments[i].1)
        &&& Self::no_write_alias_spec(arguments)
        &&& self.no_derived_write_alias_spec(arguments)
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
                &&& m[h].term == Lifetime::Call
                &&& m[h].frame <= new.depth
            } by {
                let h = new.lent@[k];
                assert(self.lent@[k] == h);
                assert(o.dom().contains(h));
            };
            assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Lifetime::Call implies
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
            entry.term == Lifetime::Call ==> new.lent@ == self.lent@.push(handle),
            entry.term != Lifetime::Call ==> new.lent@ == self.lent@,
        ensures
            new.wf(),
    {
        let m = new.view_map();
        let o = self.view_map();
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            let h = #[trigger] new.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].term == Lifetime::Call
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
        assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Lifetime::Call implies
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
            self.view_map()[handle].term != Lifetime::Call ==> new.lent@ == self.lent@,
            self.view_map()[handle].term == Lifetime::Call ==> {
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
        let old_index = |k: int| if self.view_map()[handle].term == Lifetime::Call && k >= at { k + 1 } else { k };
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            &&& 0 <= old_index(k) < lent.len()
            &&& lent[old_index(k)] == #[trigger] new.lent@[k]
            &&& (o[handle].term == Lifetime::Call ==> old_index(k) != at)
        } by {};
        assert forall|k: int| 0 <= k < new.lent@.len() implies {
            let h = #[trigger] new.lent@[k];
            &&& m.dom().contains(h)
            &&& m[h].term == Lifetime::Call
            &&& m[h].frame <= new.depth
        } by {
            let h = new.lent@[k];
            let ok = old_index(k);
            assert(lent[ok] == h);
            assert(o.dom().contains(h));
            if h == handle {
                if o[handle].term == Lifetime::Call {
                    assert(lent[at] == handle);
                    assert(ok != at);
                } else {
                    assert(o[h].term == Lifetime::Call);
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
        assert forall|h: Handle| #[trigger] m.dom().contains(h) && m[h].term == Lifetime::Call implies
            new.lent@.contains(h)
        by {
            assert(o.dom().contains(h));
            assert(h != handle);
            let k = choose|k: int| 0 <= k < lent.len() && lent[k] == h;
            if o[handle].term == Lifetime::Call {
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
                if o[handle].term == Lifetime::Call {
                    assert(oi != at);
                } else {
                    assert(o[lent[oi]].term == Lifetime::Call);
                }
            };
            assert(lent[oj] != handle) by {
                if o[handle].term == Lifetime::Call {
                    assert(oj != at);
                } else {
                    assert(o[lent[oj]].term == Lifetime::Call);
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
mod tests;
