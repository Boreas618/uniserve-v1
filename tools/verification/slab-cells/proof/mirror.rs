// The cells of one arena (`Mirror` of `packages/allocators/slab/src/lib.rs`): runs, classes,
// counts and moves in flight. Every operation keeps the invariants S1, S3 and S4 (`wf`);
// `placeable`, `slot` and `compact` state the room S5, `compact`, `close`, `ended` and `release`
// the moves S6, and every loop's `decreases` and `compact`'s count of `slot` calls the work S7.

use vstd::prelude::*;
use vstd::set_lib::*;
use crate::span::*;
use crate::windows::*;

verus! {

global size_of usize == 8;

/// The most cells an arena the model takes has.
pub const MAX_CELLS: u64 = 16777216;

/// The most bytes the cells of an arena the model takes hold.
pub const MAX_BYTES: u64 = 72057594037927936;

/// One run of cells side by side holding slots of one size, as its first cell records it.
pub struct Run {
    /// The bytes of a slot.
    pub size: u64,
    /// The bytes of each page its slots hold: at most `size`.
    pub bytes: u64,
    /// The mirror's class of the size.
    pub class: usize,
    /// The cells of the run.
    pub span: usize,
    /// The slots the run's bytes hold.
    pub slots: u32,
    /// Whether each slot holds a page (`lib.rs` packs these into words).
    pub used: Vec<bool>,
    /// The slots that hold a page.
    pub live: u32,
    /// The moves in flight whose source lies in the run; the run is closed while any is.
    pub closing: u32,
}

pub enum Cell {
    Free,
    /// The first cell of a run.
    Head(Run),
    /// A later cell of the run that starts at cell `head`.
    Tail { head: usize },
}

/// The runs of one slot size and page size in an arena.
pub struct Class {
    pub size: u64,
    pub bytes: u64,
    /// The cells and slots of a run of the size.
    pub span: usize,
    pub slots: u32,
    /// The vacant slots of all the open runs.
    pub vacant: u64,
}

/// A move a migration chose that is in flight: one entry of `moving` and of `arriving` of
/// `lib.rs`, which record the same moves keyed by source and by destination. The ghost fields
/// name the run (by its first cell) and the slot of each end.
pub struct Flight {
    pub source: u64,
    pub destination: u64,
    pub from: Ghost<(int, int)>,
    pub to: Ghost<(int, int)>,
}

/// One arena as the allocator records it.
pub struct Mirror {
    pub cells: Vec<Cell>,
    /// The cells the arena's bytes hold.
    pub end: usize,
    /// The free cells before `end`.
    pub unused: usize,
    pub classes: Vec<Class>,
    /// The bytes of a cell (`cell_of`).
    pub unit: u64,
    /// The moves in flight (`moving` and `arriving`).
    pub flights: Vec<Flight>,
    /// The cells of the closed runs.
    pub closing: usize,
}

// ---------------------------------------------------------------------------------------------
// Sums over the cells.

pub open spec fn sum(s: Seq<Cell>, f: spec_fn(Cell) -> int) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        sum(s.drop_last(), f) + f(s.last())
    }
}

/// A free cell counts one.
pub open spec fn free_f() -> spec_fn(Cell) -> int {
    |c: Cell| if c is Free { 1int } else { 0int }
}

/// Whether each cell is free.
pub open spec fn fseq(cells: Seq<Cell>) -> Seq<bool> {
    Seq::new(cells.len(), |j: int| cells[j] is Free)
}

/// A closed run counts its cells.
pub open spec fn closed_f() -> spec_fn(Cell) -> int {
    |c: Cell|
        if c is Head && c->Head_0.closing > 0 {
            c->Head_0.span as int
        } else {
            0int
        }
}

/// An open run of `size`-byte slots holding pages of `bytes` counts its vacant slots.
pub open spec fn vac_f(size: u64, bytes: u64) -> spec_fn(Cell) -> int {
    |c: Cell|
        if c is Head && c->Head_0.size == size && c->Head_0.bytes == bytes && c->Head_0.closing
            == 0 {
            c->Head_0.slots as int - c->Head_0.live as int
        } else {
            0int
        }
}

pub proof fn lemma_sum_update(s: Seq<Cell>, i: int, x: Cell, f: spec_fn(Cell) -> int)
    requires
        0 <= i < s.len(),
    ensures
        sum(s.update(i, x), f) == sum(s, f) - f(s[i]) + f(x),
    decreases s.len(),
{
    if i == s.len() - 1 {
        assert(s.update(i, x).drop_last() =~= s.drop_last());
    } else {
        lemma_sum_update(s.drop_last(), i, x, f);
        assert(s.update(i, x).drop_last() =~= s.drop_last().update(i, x));
    }
}

/// A sum of terms within `0..=m` lies within `0..=len * m`, and holds each term.
pub proof fn lemma_sum_bound(s: Seq<Cell>, f: spec_fn(Cell) -> int, m: int)
    requires
        forall|j: int| 0 <= j < s.len() ==> 0 <= #[trigger] f(s[j]) <= m,
    ensures
        0 <= sum(s, f) <= s.len() * m,
        forall|j: int| 0 <= j < s.len() ==> #[trigger] f(s[j]) <= sum(s, f),
    decreases s.len(),
{
    if s.len() > 0 {
        let t = s.drop_last();
        assert forall|j: int| 0 <= j < t.len() implies 0 <= #[trigger] f(t[j]) <= m by {
            assert(t[j] == s[j]);
        }
        lemma_sum_bound(t, f, m);
        assert(s.len() * m == t.len() * m + m) by (nonlinear_arith)
            requires s.len() == t.len() + 1;
        assert forall|j: int| 0 <= j < s.len() implies #[trigger] f(s[j]) <= sum(s, f) by {
            if j < t.len() {
                assert(t[j] == s[j]);
            }
        }
    }
}

/// A sum of terms of at least zero that exceeds the term at `r` (none when `r` is out of
/// range) has another positive term.
pub proof fn lemma_sum_witness(s: Seq<Cell>, f: spec_fn(Cell) -> int, r: int) -> (i: int)
    requires
        forall|j: int| 0 <= j < s.len() ==> 0 <= #[trigger] f(s[j]),
        sum(s, f) > (if 0 <= r < s.len() { f(s[r]) } else { 0 }),
    ensures
        0 <= i < s.len(),
        i != r,
        f(s[i]) > 0,
    decreases s.len(),
{
    let t = s.drop_last();
    let last = s.len() - 1;
    if last != r && f(s[last]) > 0 {
        last
    } else {
        assert forall|j: int| 0 <= j < t.len() implies 0 <= #[trigger] f(t[j]) by {
            assert(t[j] == s[j]);
        }
        let i = lemma_sum_witness(t, f, r);
        assert(t[i] == s[i]);
        i
    }
}

// ---------------------------------------------------------------------------------------------
// Runs, classes and the grid.

/// The slots of `r` that hold a page.
pub open spec fn used_set(r: Run) -> Set<int> {
    set_int_range(0, r.slots as int).filter(|s: int| r.used@[s])
}

pub open spec fn run_ok(r: Run, unit: int) -> bool {
    &&& 0 < r.bytes <= r.size <= MAX_PAGE
    &&& 1 <= r.span
    &&& r.span as int * unit >= r.size
    &&& r.slots as int == (r.span as int * unit) / (r.size as int)
    &&& r.used@.len() == r.slots
    &&& r.live as int == used_set(r).len()
}

pub open spec fn class_ok(k: Class, unit: int) -> bool {
    &&& 0 < k.bytes <= k.size <= MAX_PAGE
    &&& 1 <= k.span
    &&& k.span as int * unit >= k.size
    &&& k.span == span_spec(k.size as int, unit)
    &&& k.slots as int == (k.span as int * unit) / (k.size as int)
    &&& 1 <= k.slots
}

/// `used_set` after one slot changed.
pub proof fn lemma_used_update(r: Run, r2: Run, s: int, b: bool)
    requires
        r2.slots == r.slots,
        r.used@.len() == r.slots,
        0 <= s < r.slots,
        r2.used@ == r.used@.update(s, b),
    ensures
        used_set(r).len() >= 0,
        used_set(r2) == (if b { used_set(r).insert(s) } else { used_set(r).remove(s) }),
        used_set(r2).len() == used_set(r).len() + (if b == r.used@[s] {
            0int
        } else if b {
            1int
        } else {
            -1int
        }),
{
    lemma_int_range(0, r.slots as int);
    lemma_len_subset(used_set(r), set_int_range(0, r.slots as int));
    if b {
        assert(used_set(r2) =~= used_set(r).insert(s));
    } else {
        assert(used_set(r2) =~= used_set(r).remove(s));
    }
}

/// A run whose slots are all vacant holds no page; one with fewer pages than slots has a
/// vacant slot.
pub proof fn lemma_used_count(r: Run)
    requires
        r.used@.len() == r.slots,
    ensures
        used_set(r).len() >= 0,
        used_set(r).len() <= r.slots,
        (forall|s: int| 0 <= s < r.slots ==> !r.used@[s]) ==> used_set(r).len() == 0,
        used_set(r).len() == 0 ==> (forall|s: int| 0 <= s < r.slots ==> !r.used@[s]),
        used_set(r).len() < r.slots ==> exists|s: int| 0 <= s < r.slots && !r.used@[s],
{
    lemma_int_range(0, r.slots as int);
    lemma_len_subset(used_set(r), set_int_range(0, r.slots as int));
    if forall|s: int| 0 <= s < r.slots ==> !r.used@[s] {
        assert(used_set(r) =~= Set::empty());
    }
    if used_set(r).len() == 0 {
        assert forall|s: int| 0 <= s < r.slots implies !r.used@[s] by {
            if r.used@[s] {
                assert(used_set(r).contains(s));
                vstd::set_lib::lemma_set_empty_equivalency_len(used_set(r));
            }
        }
    }
    if !exists|s: int| 0 <= s < r.slots && !r.used@[s] {
        assert(used_set(r) =~= set_int_range(0, r.slots as int));
    }
}

/// The slots of a run lie within its cells.
pub proof fn lemma_slot_within(size: int, unit: int, span: int, slots: int, s: int)
    requires
        0 < size,
        0 < unit,
        slots == (span * unit) / size,
        0 <= s < slots,
    ensures
        0 <= s * size,
        s * size + size <= span * unit,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(span * unit, size);
    vstd::arithmetic::div_mod::lemma_mod_bound(span * unit, size);
    assert(s * size + size <= slots * size) by (nonlinear_arith)
        requires s < slots, size > 0;
    assert(0 <= s * size) by (nonlinear_arith)
        requires s >= 0, size > 0;
    assert(slots * size == size * ((span * unit) / size)) by (nonlinear_arith)
        requires slots == (span * unit) / size;
}

impl Mirror {
    pub open spec fn head(self, h: int) -> bool {
        0 <= h < self.cells@.len() && self.cells@[h] is Head
    }

    pub open spec fn run_of(self, h: int) -> Run {
        self.cells@[h]->Head_0
    }

    /// Slot `s` of the run at `h` holds a page.
    pub open spec fn used(self, h: int, s: int) -> bool {
        self.head(h) && 0 <= s < self.run_of(h).slots && self.run_of(h).used@[s]
    }

    /// The first byte of slot `s` of the run at `h`.
    pub open spec fn off(self, h: int, s: int) -> int {
        h * self.unit + s * self.run_of(h).size
    }

    /// The first cell of the run cell `i` belongs to.
    pub open spec fn head_of(self, i: int) -> int {
        if self.cells@[i] is Head {
            i
        } else {
            self.cells@[i]->head as int
        }
    }

    /// The slots of the run at `h` that are the source of a move in flight.
    pub open spec fn src_set(self, h: int) -> Set<int> {
        set_int_range(0, self.run_of(h).slots as int).filter(
            |s: int| exists|k: int| 0 <= k < self.flights@.len() && #[trigger] self.flights@[k].from@ == (h, s),
        )
    }

    pub open spec fn bounds_ok(self) -> bool {
        &&& 0 < self.unit <= MAX_SPAN * SLAB
        &&& self.end == self.cells@.len()
        &&& self.cells@.len() <= MAX_CELLS
        &&& self.cells@.len() * self.unit <= MAX_BYTES
    }

    /// The grid: a run's cells are its head and the tails that name it.
    pub open spec fn layout_ok(self) -> bool {
        &&& forall|i: int| #[trigger] self.head(i) ==> i + self.run_of(i).span <= self.cells@.len()
        &&& forall|i: int, j: int| #[trigger] self.head(i) && i < j < i + self.run_of(i).span
            ==> #[trigger] self.cells@[j] == (Cell::Tail { head: i as usize })
        &&& forall|j: int| 0 <= j < self.cells@.len() && #[trigger] self.cells@[j] is Tail ==> {
            let h = self.cells@[j]->head as int;
            h < j && self.head(h) && j < h + self.run_of(h).span
        }
    }

    pub open spec fn runs_ok(self) -> bool {
        forall|h: int| #[trigger] self.head(h) ==> {
            let r = self.run_of(h);
            &&& run_ok(r, self.unit as int)
            &&& r.class < self.classes@.len()
            &&& self.classes@[r.class as int].size == r.size
            &&& self.classes@[r.class as int].bytes == r.bytes
            &&& self.classes@[r.class as int].span == r.span
            &&& self.classes@[r.class as int].slots == r.slots
        }
    }

    pub open spec fn classes_ok(self) -> bool {
        &&& forall|c: int| 0 <= c < self.classes@.len() ==> class_ok(#[trigger] self.classes@[c], self.unit as int)
        &&& forall|c: int, d: int|
            0 <= c < self.classes@.len() && 0 <= d < self.classes@.len() && c != d
                ==> (#[trigger] self.classes@[c].size != #[trigger] self.classes@[d].size || self.classes@[c].bytes != self.classes@[d].bytes)
    }

    /// S4: the counts are those of the cells.
    pub open spec fn counts_ok(self) -> bool {
        &&& self.unused as int == sum(self.cells@, free_f())
        &&& self.closing as int == sum(self.cells@, closed_f())
        &&& forall|c: int| 0 <= c < self.classes@.len() ==> (#[trigger] self.classes@[c]).vacant as int
            == sum(self.cells@, vac_f(self.classes@[c].size, self.classes@[c].bytes))
    }

    /// S4 and S6: each move in flight has a live source and a live destination at the slots it
    /// names; no two share a source or a destination; a run's `closing` counts its sources.
    pub open spec fn flights_ok(self) -> bool {
        &&& forall|k: int| 0 <= k < self.flights@.len() ==> {
            let f = #[trigger] self.flights@[k];
            &&& self.used(f.from@.0, f.from@.1)
            &&& self.used(f.to@.0, f.to@.1)
            &&& f.source as int == self.off(f.from@.0, f.from@.1)
            &&& f.destination as int == self.off(f.to@.0, f.to@.1)
        }
        &&& forall|k: int, l: int|
            0 <= k < self.flights@.len() && 0 <= l < self.flights@.len() && k != l ==> (#[trigger] self.flights@[k]).from@
                != (#[trigger] self.flights@[l]).from@ && self.flights@[k].to@ != self.flights@[l].to@
        &&& forall|h: int| #[trigger] self.head(h) ==> self.run_of(h).closing as int == self.src_set(h).len()
    }

    /// Every invariant but that every run holds a page, which a run just made breaks.
    #[verifier::opaque]
    pub open spec fn wf_core(self) -> bool {
        &&& self.bounds_ok()
        &&& self.layout_ok()
        &&& self.runs_ok()
        &&& self.classes_ok()
        &&& self.counts_ok()
        &&& self.flights_ok()
    }

    pub open spec fn live_ok(self) -> bool {
        forall|h: int| #[trigger] self.head(h) ==> self.run_of(h).live >= 1
    }

    pub open spec fn wf(self) -> bool {
        self.wf_core() && self.live_ok()
    }

    /// The sources of a run's moves are slots that hold pages, so `closing <= live`.
    pub proof fn lemma_src_sub(self, h: int)
        requires
            self.wf_core(),
            self.head(h),
        ensures
            self.src_set(h).len() >= 0,
            self.src_set(h).subset_of(used_set(self.run_of(h))),
            self.run_of(h).closing <= self.run_of(h).live,
    {
        reveal(Mirror::wf_core);
        let r = self.run_of(h);
        lemma_int_range(0, r.slots as int);
        lemma_len_subset(used_set(r), set_int_range(0, r.slots as int));
        assert forall|s: int| self.src_set(h).contains(s) implies used_set(r).contains(s) by {
            let k = choose|k: int| 0 <= k < self.flights@.len() && #[trigger] self.flights@[k].from@ == (h, s);
            assert(self.used(self.flights@[k].from@.0, self.flights@[k].from@.1));
        }
        lemma_len_subset(self.src_set(h), used_set(r));
    }

    /// S1, one slot: the bytes of a slot lie within its run's cells, and its first byte names
    /// its run and slot back.
    pub proof fn lemma_decode(self, h: int, s: int)
        requires
            self.wf_core(),
            self.head(h),
            0 <= s < self.run_of(h).slots,
        ensures
            h * self.unit <= self.off(h, s),
            self.off(h, s) + self.run_of(h).size <= (h + self.run_of(h).span) * self.unit,
            self.off(h, s) + self.run_of(h).size <= self.cells@.len() * self.unit,
            h <= self.off(h, s) / (self.unit as int) < h + self.run_of(h).span,
            self.head_of(self.off(h, s) / (self.unit as int)) == h,
            (self.off(h, s) - h * self.unit) / (self.run_of(h).size as int) == s,
    {
        reveal(Mirror::wf_core);
        let r = self.run_of(h);
        let u = self.unit as int;
        let size = r.size as int;
        let span = r.span as int;
        lemma_slot_within(size, u, span, r.slots as int, s);
        let o = self.off(h, s);
        assert((h + span) * u == h * u + span * u) by (nonlinear_arith);
        assert((h + span) * u <= self.cells@.len() * u) by (nonlinear_arith)
            requires h + span <= self.cells@.len(), u > 0;
        let i = o / u;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(o, u);
        vstd::arithmetic::div_mod::lemma_mod_bound(o, u);
        assert(h <= i < h + span) by (nonlinear_arith)
            requires
                o == u * i + o % u,
                0 <= o % u < u,
                h * u <= o,
                o < (h + span) * u,
                u > 0;
        if i > h {
            assert(self.cells@[i] == (Cell::Tail { head: h as usize }));
        }
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(s, size);
        assert(s * size == size * s) by (nonlinear_arith);
    }

    /// S1: the pages of two slots that hold pages lie apart, and within the cells.
    pub proof fn theorem_disjoint(self, h1: int, s1: int, h2: int, s2: int)
        requires
            self.wf_core(),
            self.used(h1, s1),
            self.used(h2, s2),
            (h1, s1) != (h2, s2),
        ensures
            self.off(h1, s1) + self.run_of(h1).bytes <= self.off(h2, s2)
                || self.off(h2, s2) + self.run_of(h2).bytes <= self.off(h1, s1),
            self.off(h1, s1) + self.run_of(h1).bytes <= self.cells@.len() * self.unit,
    {
        reveal(Mirror::wf_core);
        self.lemma_decode(h1, s1);
        self.lemma_decode(h2, s2);
        let size = self.run_of(h1).size as int;
        if h1 == h2 {
            if s1 < s2 {
                assert(s1 * size + size <= s2 * size) by (nonlinear_arith)
                    requires s1 < s2, size > 0;
            } else {
                assert(s2 * size + size <= s1 * size) by (nonlinear_arith)
                    requires s2 < s1, size > 0;
            }
        } else if h1 < h2 {
            // The run at `h1` ends at or before `h2`, which no tail of it is.
            if h2 < h1 + self.run_of(h1).span {
                assert(self.cells@[h2] == (Cell::Tail { head: h1 as usize }));
            }
            assert((h1 + self.run_of(h1).span) * self.unit <= h2 * self.unit) by (nonlinear_arith)
                requires h1 + self.run_of(h1).span <= h2, self.unit > 0;
        } else {
            if h1 < h2 + self.run_of(h2).span {
                assert(self.cells@[h1] == (Cell::Tail { head: h2 as usize }));
            }
            assert((h2 + self.run_of(h2).span) * self.unit <= h1 * self.unit) by (nonlinear_arith)
                requires h2 + self.run_of(h2).span <= h1, self.unit > 0;
        }
    }
}


/// A slot that holds no page leaves the run's pages fewer than its slots; one that holds a page
/// makes them at least one.
pub proof fn lemma_used_missing(r: Run, s: int)
    requires
        r.used@.len() == r.slots,
        0 <= s < r.slots,
    ensures
        !r.used@[s] ==> used_set(r).len() < r.slots,
        r.used@[s] ==> used_set(r).len() >= 1,
        used_set(r).len() <= r.slots,
{
    lemma_int_range(0, r.slots as int);
    lemma_len_subset(used_set(r), set_int_range(0, r.slots as int));
    if !r.used@[s] {
        lemma_len_subset(used_set(r), set_int_range(0, r.slots as int).remove(s));
    } else {
        assert(used_set(r).contains(s));
        if used_set(r).len() == 0 {
            lemma_set_empty_equivalency_len(used_set(r));
        }
    }
}

impl Run {
    /// A run of `span` cells of `unit` bytes holding `size`-byte slots, none of them used.
    fn new(size: u64, bytes: u64, span: usize, class: usize, unit: u64) -> (run: Run)
        requires
            0 < size,
            span as int * unit as int <= MAX_BYTES,
            (span as int * unit as int) / (size as int) <= u32::MAX,
        ensures
            run.size == size,
            run.bytes == bytes,
            run.class == class,
            run.span == span,
            run.slots as int == (span as int * unit as int) / (size as int),
            run.used@.len() == run.slots,
            forall|s: int| 0 <= s < run.slots ==> !run.used@[s],
            run.live == 0,
            run.closing == 0,
    {
        let slots = (span as u64 * unit / size) as u32;
        let mut used: Vec<bool> = Vec::new();
        let mut k: u32 = 0;
        while k < slots
            invariant
                k <= slots,
                used@.len() == k,
                forall|s: int| 0 <= s < k ==> !used@[s],
            decreases slots - k,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            used.push(false);
            k += 1;
        }

        Run { size, bytes, class, span, slots, used, live: 0, closing: 0 }
    }

    fn taken(&self, slot: u32) -> (taken: bool)
        requires
            slot < self.used@.len(),
        ensures
            taken == self.used@[slot as int],
    {
        self.used[slot as usize]
    }

    /// Marks `slot` as holding a page, or as vacant.
    fn set(&mut self, slot: u32, taken: bool)
        requires
            slot < old(self).used@.len(),
            taken ==> old(self).live < u32::MAX,
            !taken ==> old(self).live > 0,
        ensures
            final(self).used@ == old(self).used@.update(slot as int, taken),
            final(self).live == (if taken { old(self).live + 1 } else { old(self).live - 1 }),
            final(self).size == old(self).size,
            final(self).bytes == old(self).bytes,
            final(self).class == old(self).class,
            final(self).span == old(self).span,
            final(self).slots == old(self).slots,
            final(self).closing == old(self).closing,
    {
        self.used.set(slot as usize, taken);
        if taken {
            self.live = self.live + 1;
        } else {
            self.live = self.live - 1;
        }
    }

    /// The lowest slot that holds no page.
    fn vacant(&self) -> (slot: Option<u32>)
        requires
            self.used@.len() == self.slots,
        ensures
            match slot {
                Some(s) => s < self.slots && !self.used@[s as int] && forall|t: int|
                    0 <= t < s ==> self.used@[t],
                None => forall|t: int| 0 <= t < self.slots ==> self.used@[t],
            },
    {
        let mut s: u32 = 0;
        while s < self.slots
            invariant
                s <= self.slots,
                self.used@.len() == self.slots,
                forall|t: int| 0 <= t < s ==> self.used@[t],
            decreases self.slots - s,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            if !self.used[s as usize] {
                return Some(s);
            }
            s += 1;
        }
        None
    }
}

impl Mirror {
    /// The vacant slots of the open runs of one class lie within `0..=len * u32::MAX`, each
    /// run's within its class's.
    pub proof fn lemma_vac_terms(self, size: u64, bytes: u64)
        requires
            self.wf_core(),
        ensures
            forall|j: int| 0 <= j < self.cells@.len() ==> 0 <= #[trigger] vac_f(size, bytes)(self.cells@[j]) <= u32::MAX,
            forall|j: int| 0 <= j < self.cells@.len() ==> #[trigger] vac_f(size, bytes)(self.cells@[j]) <= sum(self.cells@, vac_f(size, bytes)),
            0 <= sum(self.cells@, vac_f(size, bytes)) <= MAX_BYTES,
    {
        reveal(Mirror::wf_core);
        assert forall|j: int| 0 <= j < self.cells@.len() implies 0 <= #[trigger] vac_f(size, bytes)(self.cells@[j]) <= u32::MAX by {
            if self.head(j) {
                lemma_used_count(self.run_of(j));
            }
        }
        lemma_sum_bound(self.cells@, vac_f(size, bytes), u32::MAX as int);
        assert(self.cells@.len() * (u32::MAX as int) <= MAX_BYTES) by (nonlinear_arith)
            requires self.cells@.len() <= MAX_CELLS;
    }

    /// Free cells count one each; closed runs their cells, at most the arena's.
    pub proof fn lemma_count_terms(self)
        requires
            self.wf_core(),
        ensures
            forall|j: int| 0 <= j < self.cells@.len() ==> 0 <= #[trigger] free_f()(self.cells@[j]) <= 1,
            forall|j: int| 0 <= j < self.cells@.len() ==> #[trigger] free_f()(self.cells@[j]) <= sum(self.cells@, free_f()),
            0 <= sum(self.cells@, free_f()) <= self.cells@.len(),
            forall|j: int| 0 <= j < self.cells@.len() ==> 0 <= #[trigger] closed_f()(self.cells@[j]) <= self.cells@.len(),
            forall|j: int| 0 <= j < self.cells@.len() ==> #[trigger] closed_f()(self.cells@[j]) <= sum(self.cells@, closed_f()),
            0 <= sum(self.cells@, closed_f()) <= self.cells@.len() * self.cells@.len(),
    {
        reveal(Mirror::wf_core);
        lemma_sum_bound(self.cells@, free_f(), 1);
        assert forall|j: int| 0 <= j < self.cells@.len() implies 0 <= #[trigger] closed_f()(self.cells@[j]) <= self.cells@.len() by {
            if self.head(j) {
                assert(self.head(j));
            }
        }
        lemma_sum_bound(self.cells@, closed_f(), self.cells@.len() as int);
    }

    fn run_at(&self, head: usize) -> (run: &Run)
        requires
            self.head(head as int),
        ensures
            *run == self.run_of(head as int),
    {
        match &self.cells[head] {
            Cell::Head(run) => run,
            _ => vstd::pervasive::unreached(),
        }
    }

    /// The first cell of the run cell `index` belongs to; `None` for a free cell or one past
    /// the cells.
    fn run(&self, index: usize) -> (head: Option<usize>)
        requires
            self.wf_core(),
        ensures
            index >= self.cells@.len() ==> head is None,
            index < self.cells@.len() ==> (head is None <==> self.cells@[index as int] is Free),
            head matches Some(h) ==> h == self.head_of(index as int) && self.head(h as int) && h <= index < h + self.run_of(h as int).span,
    {
        proof {
            reveal(Mirror::wf_core);
        }
        if index >= self.cells.len() {
            return None;
        }
        proof {
            self.lemma_wf_parts();
            if self.cells@[index as int] is Tail {
                assert(self.cells@[index as int] is Tail);
            }
        }
        match &self.cells[index] {
            Cell::Free => None,
            Cell::Head(_) => Some(index),
            Cell::Tail { head } => Some(*head),
        }
    }

    /// The class of `size`-byte slots holding pages of `bytes`, if the arena has held a run of
    /// it.
    fn class_of(&self, size: u64, bytes: u64) -> (class: Option<usize>)
        ensures
            class matches Some(c) ==> c < self.classes@.len() && self.classes@[c as int].size == size && self.classes@[c as int].bytes == bytes,
            class is None ==> forall|c: int| 0 <= c < self.classes@.len() ==> !(self.classes@[c].size == size && self.classes@[c].bytes == bytes),
    {
        let mut c = 0;
        while c < self.classes.len()
            invariant
                c <= self.classes@.len(),
                forall|d: int| 0 <= d < c ==> !(self.classes@[d].size == size && self.classes@[d].bytes == bytes),
            decreases self.classes@.len() - c,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            if self.classes[c].size == size && self.classes[c].bytes == bytes {
                return Some(c);
            }
            c += 1;
        }
        None
    }

    /// Sets the vacant slots of class `c`.
    fn set_vacant(&mut self, c: usize, vacant: u64)
        requires
            c < old(self).classes@.len(),
        ensures
            final(self).classes@.len() == old(self).classes@.len(),
            forall|d: int| 0 <= d < old(self).classes@.len() && d != c ==> final(self).classes@[d] == old(self).classes@[d],
            final(self).classes@[c as int].size == old(self).classes@[c as int].size,
            final(self).classes@[c as int].bytes == old(self).classes@[c as int].bytes,
            final(self).classes@[c as int].span == old(self).classes@[c as int].span,
            final(self).classes@[c as int].slots == old(self).classes@[c as int].slots,
            final(self).classes@[c as int].vacant == vacant,
            final(self).cells == old(self).cells,
            final(self).flights == old(self).flights,
            final(self).unit == old(self).unit,
            final(self).end == old(self).end,
            final(self).unused == old(self).unused,
            final(self).closing == old(self).closing,
    {
        let k = &self.classes[c];
        let class = Class { size: k.size, bytes: k.bytes, span: k.span, slots: k.slots, vacant };
        self.classes.set(c, class);
    }
}



impl Mirror {
    /// The classes keep their sizes, spans and slots, and none leaves.
    pub open spec fn classes_kept(self, old: Mirror) -> bool {
        &&& self.classes@.len() >= old.classes@.len()
        &&& forall|c: int| 0 <= c < old.classes@.len() ==> {
            &&& (#[trigger] self.classes@[c]).size == old.classes@[c].size
            &&& self.classes@[c].bytes == old.classes@[c].bytes
            &&& self.classes@[c].span == old.classes@[c].span
            &&& self.classes@[c].slots == old.classes@[c].slots
        }
    }

    /// Cells that differ only within runs that keep their shape: the same heads, each with the
    /// same span, size, bytes, class and slots, and the same other cells.
    pub open spec fn same_shape(self, other: Mirror) -> bool {
        &&& self.cells@.len() == other.cells@.len()
        &&& forall|i: int| 0 <= i < self.cells@.len() ==> ((#[trigger] self.cells@[i]) is Head <==> other.cells@[i] is Head)
        &&& forall|i: int| #[trigger] self.head(i) ==> {
            let (r, q) = (self.run_of(i), other.run_of(i));
            &&& r.span == q.span
            &&& r.size == q.size
            &&& r.bytes == q.bytes
            &&& r.class == q.class
            &&& r.slots == q.slots
        }
        &&& forall|i: int| 0 <= i < self.cells@.len() && !(self.cells@[i] is Head) ==> #[trigger] self.cells@[i] == other.cells@[i]
    }

    /// Shapes kept twice are kept.
    pub proof fn lemma_shape_trans(a: Mirror, b: Mirror, c: Mirror)
        requires
            a.same_shape(b),
            b.same_shape(c),
            b.same_shape(a),
        ensures
            a.same_shape(c),
    {
        assert forall|i: int| #[trigger] a.head(i) implies b.head(i) by {
            assert(a.cells@[i] is Head);
        }
        assert forall|i: int| 0 <= i < a.cells@.len() && !(a.cells@[i] is Head) implies #[trigger] a.cells@[i] == c.cells@[i] by {
            assert(!(b.cells@[i] is Head));
        }
    }

    /// Runs that keep their shape keep the grid.
    pub proof fn lemma_shape(self, post: Mirror)
        requires
            self.wf_core(),
            self.same_shape(post),
            post.unit == self.unit,
            post.end == self.end,
        ensures
            post.layout_ok(),
            post.bounds_ok(),
            forall|i: int| #[trigger] post.head(i) <==> self.head(i),
    {
        reveal(Mirror::wf_core);
        assert forall|i: int| #[trigger] post.head(i) <==> self.head(i) by {
            if 0 <= i < self.cells@.len() {
                assert(self.cells@[i] is Head <==> post.cells@[i] is Head);
            }
        }
        assert forall|i: int, j: int| #[trigger] post.head(i) && i < j < i + post.run_of(i).span
            implies #[trigger] post.cells@[j] == (Cell::Tail { head: i as usize }) by {
            assert(self.head(i));
            assert(self.cells@[j] == (Cell::Tail { head: i as usize }));
        }
        assert forall|j: int| 0 <= j < post.cells@.len() && #[trigger] post.cells@[j] is Tail implies ({
            let h = post.cells@[j]->head as int;
            h < j && post.head(h) && j < h + post.run_of(h).span
        }) by {
            assert(!(self.cells@[j] is Head));
            assert(self.cells@[j] == post.cells@[j]);
            let h = self.cells@[j]->head as int;
            assert(self.head(h));
        }
    }

    /// Marks slot `slot` of the run at `head` as holding a page, or as vacant, and keeps its
    /// class's vacant slots current: a closed run's slots are none of them. A slot left vacant
    /// is no end of a move in flight.
    fn mark(&mut self, head: usize, slot: u32, taken: bool)
        requires
            old(self).wf_core(),
            old(self).head(head as int),
            slot < old(self).run_of(head as int).slots,
            old(self).run_of(head as int).used@[slot as int] != taken,
            !taken ==> forall|k: int| 0 <= k < old(self).flights@.len() ==> (#[trigger] old(self).flights@[k]).from@ != (head as int, slot as int)
                && old(self).flights@[k].to@ != (head as int, slot as int),
        ensures
            final(self).wf_core(),
            final(self).same_shape(*old(self)),
            forall|i: int| 0 <= i < old(self).cells@.len() && i != head ==> final(self).cells@[i] == old(self).cells@[i],
            final(self).head(head as int),
            ({
                let (r, r2) = (old(self).run_of(head as int), final(self).run_of(head as int));
                &&& r2.closing == r.closing
                &&& r2.used@ == r.used@.update(slot as int, taken)
                &&& r2.live == (if taken { r.live + 1 } else { r.live - 1 })
            }),
            final(self).classes@.len() == old(self).classes@.len(),
            final(self).classes_kept(*old(self)),
            forall|c: int| 0 <= c < old(self).classes@.len() ==> (#[trigger] final(self).classes@[c]).vacant as int
                == old(self).classes@[c].vacant as int + (if c == old(self).run_of(head as int).class && old(self).run_of(head as int).closing == 0 {
                    if taken { -1int } else { 1int }
                } else {
                    0int
                }),
            final(self).flights@ == old(self).flights@,
            final(self).unit == old(self).unit,
            final(self).end == old(self).end,
            final(self).unused == old(self).unused,
            final(self).closing == old(self).closing,
            old(self).live_ok() && taken ==> final(self).live_ok(),
            forall|size: u64, bytes: u64| #[trigger] sum(final(self).cells@, vac_f(size, bytes)) == sum(old(self).cells@, vac_f(size, bytes))
                + (if old(self).run_of(head as int).size == size && old(self).run_of(head as int).bytes == bytes
                    && old(self).run_of(head as int).closing == 0 {
                    if taken { -1int } else { 1int }
                } else {
                    0int
                }),
            fseq(final(self).cells@) == fseq(old(self).cells@),
            Self::marked(*old(self), *final(self), head as int, slot as int, taken),
    {
        proof {
            reveal(Mirror::wf_core);
        }
        let ghost pre = *self;
        let mut cell = Cell::Free;
        self.cells.set_and_swap(head, &mut cell);
        let mut run = match cell {
            Cell::Head(run) => run,
            _ => vstd::pervasive::unreached(),
        };
        let ghost r = run;
        let ghost h = head as int;
        proof {
            lemma_used_missing(r, slot as int);
            pre.lemma_vac_terms(r.size, r.bytes);
            assert(pre.classes@[r.class as int].vacant == sum(pre.cells@, vac_f(r.size, r.bytes)));
            assert(vac_f(r.size, r.bytes)(pre.cells@[h]) == (if r.closing == 0 { r.slots - r.live } else { 0 }));
        }
        run.set(slot, taken);
        let closing = run.closing;
        let class = run.class;
        let ghost r2 = run;
        self.cells.set(head, Cell::Head(run));
        proof {
            assert(self.cells@ =~= pre.cells@.update(h, Cell::Head(r2)));
        }
        if closing == 0 {
            let vacant = self.classes[class].vacant;
            if taken {
                self.set_vacant(class, vacant - 1);
            } else {
                self.set_vacant(class, vacant + 1);
            }
        }

        proof {
            assert(Self::marked(pre, *self, h, slot as int, taken));
            Self::lemma_marked(pre, *self, h, slot as int, taken);
        }
    }

    /// `post` is `pre` with slot `slot` of the run at `h` marked `taken` (`mark`).
    pub open spec fn marked(pre: Mirror, post: Mirror, h: int, slot: int, taken: bool) -> bool {
        &&& pre.head(h)
        &&& 0 <= slot < pre.run_of(h).slots
        &&& pre.run_of(h).used@[slot] != taken
        &&& post.cells@.len() == pre.cells@.len()
        &&& forall|i: int| 0 <= i < pre.cells@.len() && i != h ==> post.cells@[i] == pre.cells@[i]
        &&& post.head(h)
        &&& ({
            let (r, r2) = (pre.run_of(h), post.run_of(h));
            &&& r2.size == r.size
            &&& r2.bytes == r.bytes
            &&& r2.class == r.class
            &&& r2.span == r.span
            &&& r2.slots == r.slots
            &&& r2.closing == r.closing
            &&& r2.used@ == r.used@.update(slot, taken)
            &&& r2.live == (if taken { r.live + 1 } else { r.live - 1 })
        })
        &&& post.classes@.len() == pre.classes@.len()
        &&& post.classes_kept(pre)
        &&& forall|c: int| 0 <= c < pre.classes@.len() ==> (#[trigger] post.classes@[c]).vacant as int
            == pre.classes@[c].vacant as int + (if c == pre.run_of(h).class && pre.run_of(h).closing == 0 {
                if taken { -1int } else { 1int }
            } else {
                0int
            })
        &&& post.flights@ == pre.flights@
        &&& post.unit == pre.unit
        &&& post.end == pre.end
        &&& post.unused == pre.unused
        &&& post.closing == pre.closing
    }

    /// The counts after `mark`, and the vacant slots of each size.
    proof fn lemma_marked_counts(pre: Mirror, post: Mirror, h: int, slot: int, taken: bool)
        requires
            pre.wf_core(),
            Self::marked(pre, post, h, slot, taken),
        ensures
            post.counts_ok(),
            forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
                + (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 0 {
                    if taken { -1int } else { 1int }
                } else {
                    0int
                }),
            fseq(post.cells@) == fseq(pre.cells@),
    {
        reveal(Mirror::wf_core);
        let r2 = post.run_of(h);
        assert(post.cells@ =~= pre.cells@.update(h, Cell::Head(r2)));
        assert(fseq(post.cells@) =~= fseq(pre.cells@));
        lemma_sum_update(pre.cells@, h, Cell::Head(r2), free_f());
        lemma_sum_update(pre.cells@, h, Cell::Head(r2), closed_f());
        assert forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
            + (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 0 {
                if taken { -1int } else { 1int }
            } else {
                0int
            }) by {
            lemma_sum_update(pre.cells@, h, Cell::Head(r2), vac_f(size, bytes));
        }
        assert forall|c: int| 0 <= c < post.classes@.len() implies (#[trigger] post.classes@[c]).vacant as int
            == sum(post.cells@, vac_f(post.classes@[c].size, post.classes@[c].bytes)) by {
            let k = pre.classes@[c];
            assert(sum(post.cells@, vac_f(k.size, k.bytes)) == sum(pre.cells@, vac_f(k.size, k.bytes))
                + (if pre.run_of(h).size == k.size && pre.run_of(h).bytes == k.bytes && pre.run_of(h).closing == 0 {
                    if taken { -1int } else { 1int }
                } else {
                    0int
                }));
        }
    }

    /// The moves in flight after `mark`.
    proof fn lemma_marked_flights(pre: Mirror, post: Mirror, h: int, slot: int, taken: bool)
        requires
            pre.wf_core(),
            Self::marked(pre, post, h, slot, taken),
            !taken ==> forall|k: int| 0 <= k < pre.flights@.len() ==> (#[trigger] pre.flights@[k]).from@ != (h, slot)
                && pre.flights@[k].to@ != (h, slot),
            forall|i: int| #[trigger] post.head(i) <==> pre.head(i),
        ensures
            post.flights_ok(),
    {
        reveal(Mirror::wf_core);
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).closing as int == post.src_set(i).len() by {
            assert(post.src_set(i) =~= pre.src_set(i));
        }
        assert forall|k: int| 0 <= k < post.flights@.len() implies ({
            let f = #[trigger] post.flights@[k];
            &&& post.used(f.from@.0, f.from@.1)
            &&& post.used(f.to@.0, f.to@.1)
            &&& f.source as int == post.off(f.from@.0, f.from@.1)
            &&& f.destination as int == post.off(f.to@.0, f.to@.1)
        }) by {
            let f = pre.flights@[k];
            assert(pre.used(f.from@.0, f.from@.1));
            assert(pre.used(f.to@.0, f.to@.1));
        }
    }

    /// The invariants after one slot of the run at `h` changed (`mark`).
    proof fn lemma_marked(pre: Mirror, post: Mirror, h: int, slot: int, taken: bool)
        requires
            pre.wf_core(),
            Self::marked(pre, post, h, slot, taken),
            !taken ==> forall|k: int| 0 <= k < pre.flights@.len() ==> (#[trigger] pre.flights@[k]).from@ != (h, slot)
                && pre.flights@[k].to@ != (h, slot),
        ensures
            post.wf_core(),
            post.same_shape(pre),
            pre.live_ok() && taken ==> post.live_ok(),
            forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
                + (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 0 {
                    if taken { -1int } else { 1int }
                } else {
                    0int
                }),
            fseq(post.cells@) == fseq(pre.cells@),
    {
        assert(post.same_shape(pre));
        assert(pre.same_shape(post));
        pre.lemma_shape(post);
        Self::lemma_marked_counts(pre, post, h, slot, taken);
        Self::lemma_marked_flights(pre, post, h, slot, taken);
        Self::lemma_marked_runs(pre, post, h, slot, taken);
        post.lemma_wf_intro();
        if pre.live_ok() && taken {
            assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).live >= 1 by {
                assert(pre.head(i));
            }
        }
    }

    /// The runs and classes after `mark`.
    proof fn lemma_marked_runs(pre: Mirror, post: Mirror, h: int, slot: int, taken: bool)
        requires
            pre.wf_core(),
            Self::marked(pre, post, h, slot, taken),
        ensures
            post.runs_ok(),
            post.classes_ok(),
    {
        pre.lemma_wf_parts();
        let r = pre.run_of(h);
        let r2 = post.run_of(h);
        lemma_used_update(r, r2, slot, taken);
        assert forall|i: int| #[trigger] post.head(i) implies pre.head(i) by {
            if i != h {
                assert(post.cells@[i] == pre.cells@[i]);
            }
        }
        assert(post.runs_ok());
        assert(post.classes_ok());
    }

    /// The grid, the runs and the moves in flight after a run was made over free cells.
    /// The parts of `wf_core`, each alone.
    pub proof fn lemma_wf_parts(self)
        requires
            self.wf_core(),
        ensures
            self.bounds_ok(),
            self.layout_ok(),
            self.runs_ok(),
            self.classes_ok(),
            self.counts_ok(),
            self.flights_ok(),
    {
        reveal(Mirror::wf_core);
    }

    pub proof fn lemma_wf_intro(self)
        requires
            self.bounds_ok(),
            self.layout_ok(),
            self.runs_ok(),
            self.classes_ok(),
            self.counts_ok(),
            self.flights_ok(),
        ensures
            self.wf_core(),
    {
        reveal(Mirror::wf_core);
    }

    /// `post` is `pre` with a run made over the free cells `head..head + span` (`make`).
    pub open spec fn made(pre: Mirror, post: Mirror, head: int, span: int) -> bool {
        &&& post.cells@.len() == pre.cells@.len()
        &&& post.unit == pre.unit
        &&& post.end == pre.end
        &&& post.flights@ == pre.flights@
        &&& post.classes_kept(pre)
        &&& 0 <= head
        &&& head + span <= pre.cells@.len()
        &&& (forall|j: int| head <= j < head + span ==> (#[trigger] pre.cells@[j]) is Free)
        &&& (forall|j: int| head < j < head + span ==> post.cells@[j] == (Cell::Tail { head: head as usize }))
        &&& (forall|j: int| 0 <= j < pre.cells@.len() && !(head <= j < head + span) ==> post.cells@[j] == pre.cells@[j])
        &&& post.head(head)
        &&& ({
            let r = post.run_of(head);
            &&& run_ok(r, post.unit as int)
            &&& r.span == span
            &&& r.closing == 0
            &&& r.class < post.classes@.len()
            &&& post.classes@[r.class as int].size == r.size
            &&& post.classes@[r.class as int].bytes == r.bytes
            &&& post.classes@[r.class as int].span == r.span
            &&& post.classes@[r.class as int].slots == r.slots
        })
    }

    proof fn lemma_made_heads(pre: Mirror, post: Mirror, head: int, span: int)
        requires
            pre.layout_ok(),
            Self::made(pre, post, head, span),
        ensures
            forall|i: int| #[trigger] pre.head(i) ==> post.head(i) && post.run_of(i) == pre.run_of(i),
            forall|i: int| #[trigger] post.head(i) ==> i == head || pre.head(i),
    {
        assert forall|i: int| #[trigger] pre.head(i) implies post.head(i) && post.run_of(i) == pre.run_of(i) by {
            assert(!(head <= i < head + span));
        }
        assert forall|i: int| #[trigger] post.head(i) implies i == head || pre.head(i) by {
            if head < i < head + span {
                assert(post.cells@[i] == (Cell::Tail { head: head as usize }));
            }
        }
    }

    proof fn lemma_made_layout(pre: Mirror, post: Mirror, head: int, span: int)
        requires
            pre.bounds_ok(),
            pre.layout_ok(),
            Self::made(pre, post, head, span),
        ensures
            post.layout_ok(),
    {
        Self::lemma_made_heads(pre, post, head, span);
        assert forall|i: int, j: int| #[trigger] post.head(i) && i < j < i + post.run_of(i).span
            implies #[trigger] post.cells@[j] == (Cell::Tail { head: i as usize }) by {
            if i != head {
                assert(pre.head(i));
                assert(pre.cells@[j] == (Cell::Tail { head: i as usize }));
                assert(!(head <= j < head + span));
            }
        }
        assert forall|j: int| 0 <= j < post.cells@.len() && #[trigger] post.cells@[j] is Tail implies ({
            let h = post.cells@[j]->head as int;
            h < j && post.head(h) && j < h + post.run_of(h).span
        }) by {
            if !(head <= j < head + span) {
                let h = pre.cells@[j]->head as int;
                assert(pre.head(h));
                assert(post.head(h));
            }
        }
    }

    proof fn lemma_made_flights(pre: Mirror, post: Mirror, head: int, span: int)
        requires
            pre.layout_ok(),
            pre.flights_ok(),
            Self::made(pre, post, head, span),
        ensures
            post.flights_ok(),
    {
        Self::lemma_made_heads(pre, post, head, span);
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).closing as int == post.src_set(i).len() by {
            if i == head {
                assert forall|k: int| 0 <= k < post.flights@.len() implies (#[trigger] post.flights@[k]).from@.0 != head by {
                    let f = pre.flights@[k];
                    assert(pre.used(f.from@.0, f.from@.1));
                }
                assert(post.src_set(i) =~= Set::empty());
            } else {
                assert(pre.head(i));
                assert(post.src_set(i) =~= pre.src_set(i));
            }
        }
        assert forall|k: int| 0 <= k < post.flights@.len() implies ({
            let f = #[trigger] post.flights@[k];
            &&& post.used(f.from@.0, f.from@.1)
            &&& post.used(f.to@.0, f.to@.1)
            &&& f.source as int == post.off(f.from@.0, f.from@.1)
            &&& f.destination as int == post.off(f.to@.0, f.to@.1)
        }) by {
            let f = pre.flights@[k];
            assert(pre.used(f.from@.0, f.from@.1));
            assert(pre.used(f.to@.0, f.to@.1));
        }
    }

    proof fn lemma_made_runs(pre: Mirror, post: Mirror, head: int, span: int)
        requires
            pre.layout_ok(),
            pre.runs_ok(),
            Self::made(pre, post, head, span),
        ensures
            post.runs_ok(),
    {
        Self::lemma_made_heads(pre, post, head, span);
        assert forall|i: int| #[trigger] post.head(i) implies ({
            let r = post.run_of(i);
            &&& run_ok(r, post.unit as int)
            &&& r.class < post.classes@.len()
            &&& post.classes@[r.class as int].size == r.size
            &&& post.classes@[r.class as int].bytes == r.bytes
            &&& post.classes@[r.class as int].span == r.span
            &&& post.classes@[r.class as int].slots == r.slots
        }) by {
            if i != head {
                assert(pre.head(i));
            }
        }
    }

    /// The grid, the runs and the moves in flight after a run was made over free cells.
    proof fn lemma_made(pre: Mirror, post: Mirror, head: int, span: int)
        requires
            pre.wf_core(),
            Self::made(pre, post, head, span),
        ensures
            post.layout_ok(),
            post.runs_ok(),
            post.flights_ok(),
            post.bounds_ok(),
            forall|i: int| #[trigger] pre.head(i) ==> post.head(i) && post.run_of(i) == pre.run_of(i),
            forall|i: int| #[trigger] post.head(i) ==> i == head || pre.head(i),
    {
        pre.lemma_wf_parts();
        Self::lemma_made_heads(pre, post, head, span);
        Self::lemma_made_layout(pre, post, head, span);
        Self::lemma_made_flights(pre, post, head, span);
        Self::lemma_made_runs(pre, post, head, span);
    }

    /// Makes a run of `size`-byte slots holding pages of `bytes` over the free cells
    /// `head..head + span`.
    fn make(&mut self, head: usize, size: u64, bytes: u64, span: usize)
        requires
            old(self).wf_core(),
            0 < bytes <= size <= MAX_PAGE,
            span == span_spec(size as int, old(self).unit as int),
            1 <= span,
            span as int * old(self).unit as int >= size,
            (span as int * old(self).unit as int) / (size as int) <= u32::MAX,
            head + span <= old(self).cells@.len(),
            forall|j: int| head <= j < head + span ==> (#[trigger] old(self).cells@[j]) is Free,
        ensures
            final(self).wf_core(),
            final(self).cells@.len() == old(self).cells@.len(),
            forall|j: int| 0 <= j < old(self).cells@.len() && !(head <= j < head + span) ==> final(self).cells@[j] == old(self).cells@[j],
            forall|j: int| head < j < head + span ==> final(self).cells@[j] == (Cell::Tail { head }),
            final(self).head(head as int),
            ({
                let r = final(self).run_of(head as int);
                &&& r.size == size
                &&& r.bytes == bytes
                &&& r.span == span
                &&& r.live == 0
                &&& r.closing == 0
                &&& forall|s: int| 0 <= s < r.slots ==> !r.used@[s]
            }),
            final(self).classes_kept(*old(self)),
            forall|c: int| 0 <= c < old(self).classes@.len() ==> (#[trigger] final(self).classes@[c]).vacant as int
                == old(self).classes@[c].vacant as int + (if final(self).run_of(head as int).class == c {
                    final(self).run_of(head as int).slots as int
                } else {
                    0int
                }),
            final(self).flights@ == old(self).flights@,
            final(self).unit == old(self).unit,
            final(self).end == old(self).end,
            final(self).unused == old(self).unused - span,
            final(self).closing == old(self).closing,
            forall|i: int| #[trigger] old(self).head(i) ==> final(self).head(i) && final(self).run_of(i) == old(self).run_of(i),
            forall|i: int| #[trigger] final(self).head(i) ==> i == head || old(self).head(i),
            forall|sz: u64, by: u64| #[trigger] sum(final(self).cells@, vac_f(sz, by)) == sum(old(self).cells@, vac_f(sz, by))
                + (if sz == size && by == bytes { final(self).run_of(head as int).slots as int } else { 0int }),
            Self::made(*old(self), *final(self), head as int, span as int),
    {
        proof {
            reveal(Mirror::wf_core);
        }
        let ghost pre = *self;
        proof {
            pre.lemma_count_terms();
            assert(span as int * pre.unit as int <= MAX_BYTES) by (nonlinear_arith)
                requires head + span <= pre.cells@.len(), pre.cells@.len() * pre.unit <= MAX_BYTES, pre.unit > 0;
            assert((span as int * pre.unit as int) / (size as int) >= 1) by (nonlinear_arith)
                requires span as int * pre.unit as int >= size, size > 0;
        }
        let class = match self.class_of(size, bytes) {
            Some(class) => class,
            None => {
                let slots = (span as u64 * self.unit / size) as u32;
                self.classes.push(Class { size, bytes, span, slots, vacant: 0 });
                proof {
                    assert forall|j: int| 0 <= j < self.cells@.len() implies #[trigger] vac_f(size, bytes)(self.cells@[j]) == 0 by {
                        if pre.head(j) {
                            let c = pre.run_of(j).class as int;
                            assert(pre.classes@[c] == self.classes@[c]);
                        }
                    }
                    lemma_sum_bound(self.cells@, vac_f(size, bytes), 0);
                }
                self.classes.len() - 1
            }
        };
        let ghost mid = *self;
        proof {
            assert(mid.classes_kept(pre));
            assert forall|c: int| 0 <= c < mid.classes@.len() implies (#[trigger] mid.classes@[c]).vacant as int
                == sum(mid.cells@, vac_f(mid.classes@[c].size, mid.classes@[c].bytes)) by {
                if c < pre.classes@.len() {
                    assert(mid.classes@[c] == pre.classes@[c]);
                }
            }
            assert(mid.classes_ok());
            pre.lemma_vac_terms(size, bytes);
        }
        let run = Run::new(size, bytes, span, class, self.unit);
        let ghost r = run;
        let vacant = self.classes[class].vacant + run.slots as u64;
        self.set_vacant(class, vacant);
        proof {
            assert(free_f()(pre.cells@[head as int]) == 1);
        }
        self.cells.set(head, Cell::Head(run));
        self.unused = self.unused - 1;
        let ghost classes = self.classes@;
        proof {
            lemma_sum_update(pre.cells@, head as int, Cell::Head(r), free_f());
            lemma_sum_update(pre.cells@, head as int, Cell::Head(r), closed_f());
            assert forall|sz: u64, by: u64| #[trigger] sum(self.cells@, vac_f(sz, by)) == sum(pre.cells@, vac_f(sz, by))
                + (if sz == size && by == bytes { r.slots as int } else { 0int }) by {
                lemma_sum_update(pre.cells@, head as int, Cell::Head(r), vac_f(sz, by));
            }
            assert forall|c: int| 0 <= c < self.classes@.len() implies (#[trigger] self.classes@[c]).vacant as int
                == sum(self.cells@, vac_f(self.classes@[c].size, self.classes@[c].bytes)) by {
                lemma_sum_update(pre.cells@, head as int, Cell::Head(r), vac_f(self.classes@[c].size, self.classes@[c].bytes));
            }
        }

        let stop = head + span;
        let mut index = head + 1;
        while index < stop
            invariant
                pre.wf_core(),
                stop == head + span,
                head + 1 <= index <= stop,
                stop <= self.cells@.len(),
                self.cells@.len() == pre.cells@.len(),
                self.cells@[head as int] == Cell::Head(r),
                forall|j: int| head < j < index ==> self.cells@[j] == (Cell::Tail { head }),
                forall|j: int| 0 <= j < pre.cells@.len() && !(head <= j < index) ==> self.cells@[j] == pre.cells@[j],
                forall|j: int| head <= j < stop ==> (#[trigger] pre.cells@[j]) is Free,
                self.unused as int == pre.unused - (index - head),
                self.unused as int == sum(self.cells@, free_f()),
                self.closing as int == sum(self.cells@, closed_f()),
                self.classes@ == classes,
                forall|c: int| 0 <= c < self.classes@.len() ==> (#[trigger] self.classes@[c]).vacant as int
                    == sum(self.cells@, vac_f(self.classes@[c].size, self.classes@[c].bytes)),
                self.flights@ == pre.flights@,
                self.unit == pre.unit,
                self.end == pre.end,
                self.closing == pre.closing,
                r.size == size,
                r.bytes == bytes,
                forall|sz: u64, by: u64| #[trigger] sum(self.cells@, vac_f(sz, by)) == sum(pre.cells@, vac_f(sz, by))
                    + (if sz == size && by == bytes { r.slots as int } else { 0int }),
            decreases stop - index,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            let ghost before = self.cells@;
            proof {
                assert(pre.cells@[index as int] is Free);
                lemma_sum_bound(before, free_f(), 1);
                assert(free_f()(before[index as int]) == 1);
            }
            self.cells.set(index, Cell::Tail { head });
            self.unused = self.unused - 1;
            proof {
                let t = Cell::Tail { head };
                lemma_sum_update(before, index as int, t, free_f());
                lemma_sum_update(before, index as int, t, closed_f());
                assert forall|sz: u64, by: u64| #[trigger] sum(self.cells@, vac_f(sz, by)) == sum(pre.cells@, vac_f(sz, by))
                    + (if sz == size && by == bytes { r.slots as int } else { 0int }) by {
                    lemma_sum_update(before, index as int, t, vac_f(sz, by));
                }
                assert forall|c: int| 0 <= c < self.classes@.len() implies (#[trigger] self.classes@[c]).vacant as int
                    == sum(self.cells@, vac_f(self.classes@[c].size, self.classes@[c].bytes)) by {
                    lemma_sum_update(before, index as int, t, vac_f(self.classes@[c].size, self.classes@[c].bytes));
                }
            }
            index += 1;
        }

        proof {
            lemma_used_count(r);
            assert(self.classes_kept(pre));
            assert forall|c: int| 0 <= c < self.classes@.len() implies class_ok(#[trigger] self.classes@[c], self.unit as int) by {
                assert(class_ok(mid.classes@[c], mid.unit as int));
            }
            assert(self.classes_ok());
            assert(Self::made(pre, *self, head as int, span as int));
            Self::lemma_made(pre, *self, head as int, span as int);
        }
    }

    /// The grid, the runs and the moves in flight after a run that held no page was freed.
    proof fn lemma_unmade(pre: Mirror, post: Mirror, head: int, span: int)
        requires
            pre.wf_core(),
            pre.head(head),
            pre.run_of(head).live == 0,
            span == pre.run_of(head).span,
            post.cells@.len() == pre.cells@.len(),
            post.unit == pre.unit,
            post.end == pre.end,
            post.flights@ == pre.flights@,
            post.classes@ == pre.classes@.update(pre.run_of(head).class as int, Class {
                vacant: post.classes@[pre.run_of(head).class as int].vacant,
                ..pre.classes@[pre.run_of(head).class as int]
            }),
            forall|j: int| head <= j < head + span ==> (#[trigger] post.cells@[j]) is Free,
            forall|j: int| 0 <= j < pre.cells@.len() && !(head <= j < head + span) ==> post.cells@[j] == pre.cells@[j],
        ensures
            post.layout_ok(),
            post.runs_ok(),
            post.classes_ok(),
            post.flights_ok(),
            post.bounds_ok(),
            post.classes_kept(pre),
            forall|i: int| #[trigger] post.head(i) ==> pre.head(i) && i != head && post.run_of(i) == pre.run_of(i),
    {
        reveal(Mirror::wf_core);
        let r = pre.run_of(head);
        lemma_used_count(r);
        assert forall|i: int| #[trigger] post.head(i) implies pre.head(i) && i != head && post.run_of(i) == pre.run_of(i) by {
            assert(!(head <= i < head + span));
        }
        // A run other than the one freed has no cell in its window.
        assert forall|i: int| #[trigger] pre.head(i) && i != head implies post.head(i) && !(head <= i < head + span) by {
            if head < i < head + span {
                assert(pre.cells@[i] == (Cell::Tail { head: head as usize }));
            }
        }
        assert forall|i: int, j: int| #[trigger] post.head(i) && i < j < i + post.run_of(i).span
            implies #[trigger] post.cells@[j] == (Cell::Tail { head: i as usize }) by {
            assert(pre.cells@[j] == (Cell::Tail { head: i as usize }));
            if head <= j < head + span {
                if j == head {
                    assert(pre.cells@[j] is Head);
                } else {
                    assert(pre.cells@[j] == (Cell::Tail { head: head as usize }));
                }
            }
        }
        assert forall|j: int| 0 <= j < post.cells@.len() && #[trigger] post.cells@[j] is Tail implies ({
            let h = post.cells@[j]->head as int;
            h < j && post.head(h) && j < h + post.run_of(h).span
        }) by {
            let h = pre.cells@[j]->head as int;
            assert(pre.head(h));
            if h == head {
                assert(head <= j < head + span);
            }
        }
        // No move in flight has an end in a run without pages.
        assert forall|k: int| 0 <= k < post.flights@.len() implies ({
            let f = #[trigger] post.flights@[k];
            &&& post.used(f.from@.0, f.from@.1)
            &&& post.used(f.to@.0, f.to@.1)
            &&& f.source as int == post.off(f.from@.0, f.from@.1)
            &&& f.destination as int == post.off(f.to@.0, f.to@.1)
        }) by {
            let f = pre.flights@[k];
            assert(pre.used(f.from@.0, f.from@.1));
            assert(pre.used(f.to@.0, f.to@.1));
        }
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).closing as int == post.src_set(i).len() by {
            assert(post.src_set(i) =~= pre.src_set(i));
        }
        assert(post.flights_ok());
        assert forall|c: int| 0 <= c < post.classes@.len() implies class_ok(#[trigger] post.classes@[c], post.unit as int) by {
            assert(class_ok(pre.classes@[c], pre.unit as int));
        }
        assert(post.classes_ok());
        assert(post.runs_ok());
    }

    /// Frees the cells of the run at `head`, whose slots hold no page.
    fn unmake(&mut self, head: usize)
        requires
            old(self).wf_core(),
            old(self).head(head as int),
            old(self).run_of(head as int).live == 0,
        ensures
            final(self).wf_core(),
            final(self).cells@.len() == old(self).cells@.len(),
            forall|j: int| 0 <= j < old(self).cells@.len() && !(head <= j < head + old(self).run_of(head as int).span) ==> final(self).cells@[j] == old(self).cells@[j],
            forall|j: int| head <= j < head + old(self).run_of(head as int).span ==> (#[trigger] final(self).cells@[j]) is Free,
            final(self).classes_kept(*old(self)),
            final(self).classes@.len() == old(self).classes@.len(),
            forall|c: int| 0 <= c < old(self).classes@.len() ==> (#[trigger] final(self).classes@[c]).vacant as int
                == old(self).classes@[c].vacant as int - (if c == old(self).run_of(head as int).class {
                    old(self).run_of(head as int).slots as int
                } else {
                    0int
                }),
            final(self).flights@ == old(self).flights@,
            final(self).unit == old(self).unit,
            final(self).end == old(self).end,
            final(self).unused == old(self).unused + old(self).run_of(head as int).span,
            final(self).closing == old(self).closing,
            forall|i: int| #[trigger] final(self).head(i) ==> old(self).head(i) && i != head && final(self).run_of(i) == old(self).run_of(i),
            old(self).live_ok() ==> final(self).live_ok(),
    {
        proof {
            reveal(Mirror::wf_core);
        }
        let ghost pre = *self;
        let ghost r = pre.run_of(head as int);
        proof {
            pre.lemma_src_sub(head as int);
            lemma_used_count(r);
            pre.lemma_count_terms();
            pre.lemma_vac_terms(r.size, r.bytes);
            assert(pre.classes@[r.class as int].vacant == sum(pre.cells@, vac_f(r.size, r.bytes)));
            assert(vac_f(r.size, r.bytes)(pre.cells@[head as int]) == r.slots);
        }
        let span = self.run_at(head).span;
        let class = self.run_at(head).class;
        let vacant = self.classes[class].vacant - self.run_at(head).slots as u64;
        self.set_vacant(class, vacant);
        let ghost classes = self.classes@;
        proof {
            assert(classes =~= pre.classes@.update(r.class as int, Class { vacant: classes[r.class as int].vacant, ..pre.classes@[r.class as int] }));
        }

        let stop = head + span;
        let mut index = head;
        while index < stop
            invariant
                pre.wf_core(),
                pre.head(head as int),
                r == pre.run_of(head as int),
                r.closing == 0,
                r.live == 0,
                class == r.class,
                stop == head + span,
                span == r.span,
                head <= index <= stop,
                stop <= self.cells@.len(),
                self.cells@.len() == pre.cells@.len(),
                forall|j: int| head <= j < index ==> (#[trigger] self.cells@[j]) is Free,
                forall|j: int| 0 <= j < pre.cells@.len() && !(head <= j < index) ==> self.cells@[j] == pre.cells@[j],
                self.unused as int == pre.unused + (index - head),
                pre.unused <= pre.cells@.len(),
                self.unused as int == sum(self.cells@, free_f()),
                self.closing as int == sum(self.cells@, closed_f()),
                self.classes@ == classes,
                classes[class as int].size == r.size,
                classes[class as int].bytes == r.bytes,
                class < classes.len(),
                forall|c: int| 0 <= c < classes.len() && c != class ==> (#[trigger] classes[c]).size != r.size || classes[c].bytes != r.bytes,
                forall|c: int| 0 <= c < self.classes@.len() ==> (#[trigger] self.classes@[c]).vacant as int
                    == sum(self.cells@, vac_f(self.classes@[c].size, self.classes@[c].bytes)) - (if c == class && index == head { r.slots as int } else { 0 }),
                self.flights@ == pre.flights@,
                self.unit == pre.unit,
                self.end == pre.end,
                self.closing == pre.closing,
            decreases stop - index,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            let ghost before = self.cells@;
            proof {
                if index > head {
                    assert(pre.layout_ok());
                    assert(pre.head(head as int) && head < index < head + pre.run_of(head as int).span);
                    assert(pre.cells@[index as int] == (Cell::Tail { head }));
                    assert(before[index as int] == (Cell::Tail { head }));
                } else {
                    assert(before[index as int] == Cell::Head(r));
                }
            }
            self.cells.set(index, Cell::Free);
            self.unused = self.unused + 1;
            proof {
                lemma_sum_update(before, index as int, Cell::Free, free_f());
                lemma_sum_update(before, index as int, Cell::Free, closed_f());
                assert forall|c: int| 0 <= c < self.classes@.len() implies (#[trigger] self.classes@[c]).vacant as int
                    == sum(self.cells@, vac_f(self.classes@[c].size, self.classes@[c].bytes)) by {
                    lemma_sum_update(before, index as int, Cell::Free, vac_f(self.classes@[c].size, self.classes@[c].bytes));
                }
            }
            index += 1;
        }
        proof {
            assert(r.class < pre.classes@.len());
            Self::lemma_unmade(pre, *self, head as int, span as int);
        }
    }
}


/// A run of `span` cells from `i` lies apart from the cells `s0..s1`.
pub open spec fn outside(i: int, span: int, s0: int, s1: int) -> bool {
    i + span <= s0 || i >= s1 || s0 >= s1
}

/// The slots of a run of `size`-byte slots in cells of `unit` bytes.
pub open spec fn slots_of(size: u64, unit: u64) -> int {
    (span_spec(size as int, unit as int) * unit) / (size as int)
}

impl Mirror {
    /// A run whose vacant slot `slot` may take: open, of the size, holding a page and a vacant
    /// slot, and its cells outside the cells `s0..s1`.
    pub open spec fn open_vacant(self, h: int, size: u64, bytes: u64, s0: int, s1: int) -> bool {
        &&& self.head(h)
        &&& self.run_of(h).size == size
        &&& self.run_of(h).bytes == bytes
        &&& self.run_of(h).closing == 0
        &&& 0 < self.run_of(h).live < self.run_of(h).slots
        &&& outside(h, self.run_of(h).span as int, s0, s1)
    }

    /// Cells `i..i + span` are free and outside the cells `s0..s1`.
    pub open spec fn free_window(self, i: int, span: int, s0: int, s1: int) -> bool {
        &&& 0 <= i
        &&& i + span <= self.cells@.len()
        &&& forall|j: int| i <= j < i + span ==> (#[trigger] self.cells@[j]) is Free && !(s0 <= j < s1)
    }

    /// The pages of `size`-byte slots holding `bytes` that `slot` places with nothing skipped:
    /// the vacant slots of the open runs of the size, and a run's slots for every window of its
    /// span that the free cells side by side hold apart from one another.
    pub open spec fn room_of(self, size: u64, bytes: u64) -> int {
        sum(self.cells@, vac_f(size, bytes)) + wins(fseq(self.cells@), 0, 0, span_spec(size as int, self.unit as int))
            * slots_of(size, self.unit)
    }

    /// `post` is `pre` with slot `s` of the run at `h` taking a page at `o`, as `slot` leaves it.
    pub open spec fn took(pre: Mirror, post: Mirror, h: int, s: int, o: int, size: u64, bytes: u64, s0: int, s1: int) -> bool {
        &&& post.used(h, s)
        &&& !pre.used(h, s)
        &&& post.run_of(h).size == size
        &&& post.run_of(h).bytes == bytes
        &&& post.run_of(h).closing == 0
        &&& o == post.off(h, s)
        &&& outside(h, post.run_of(h).span as int, s0, s1)
        &&& post.cells@.len() == pre.cells@.len()
        &&& forall|j: int| 0 <= j < post.cells@.len() && !(h <= j < h + post.run_of(h).span) ==> post.cells@[j] == pre.cells@[j]
    }

    /// Some slot took a page at `o` (`took`).
    pub open spec fn placed(pre: Mirror, post: Mirror, o: int, size: u64, bytes: u64, s0: int, s1: int) -> bool {
        exists|h: int, s: int| Self::took(pre, post, h, s, o, size, bytes, s0, s1)
    }

    /// The first cell of the fullest open run of class `class` with a vacant slot whose cells lie
    /// outside `skip_start..skip_end`, ties to the highest first cell (`Open::fullest`, which
    /// finds it from a tree of maxima).
    fn fullest(&self, class: usize, span: usize, skip_start: usize, skip_end: usize) -> (head: Option<usize>)
        requires
            self.wf_core(),
            class < self.classes@.len(),
            span == self.classes@[class as int].span,
        ensures
            head matches Some(h) ==> self.open_vacant(h as int, self.classes@[class as int].size, self.classes@[class as int].bytes, skip_start as int, skip_end as int)
                && forall|g: int| #[trigger] self.open_vacant(g, self.classes@[class as int].size, self.classes@[class as int].bytes, skip_start as int, skip_end as int)
                    ==> self.run_of(g).live < self.run_of(h as int).live || (self.run_of(g).live == self.run_of(h as int).live && g <= h),
            head is None ==> forall|g: int| !#[trigger] self.open_vacant(g, self.classes@[class as int].size, self.classes@[class as int].bytes, skip_start as int, skip_end as int),
    {
        proof {
            reveal(Mirror::wf_core);
        }
        let ghost size = self.classes@[class as int].size;
        let ghost bytes = self.classes@[class as int].bytes;
        let s0 = skip_start;
        let s1 = skip_end;
        let mut best: Option<usize> = None;
        let mut best_live: u32 = 0;
        let mut h: usize = 0;
        while h < self.cells.len()
            invariant
                self.wf_core(),
                s0 == skip_start,
                s1 == skip_end,
                class < self.classes@.len(),
                span == self.classes@[class as int].span,
                size == self.classes@[class as int].size,
                bytes == self.classes@[class as int].bytes,
                h <= self.cells@.len(),
                best matches Some(b) ==> b < h && self.open_vacant(b as int, size, bytes, s0 as int, s1 as int)
                    && best_live == self.run_of(b as int).live
                    && forall|g: int| 0 <= g < h && #[trigger] self.open_vacant(g, size, bytes, s0 as int, s1 as int)
                        ==> self.run_of(g).live < best_live || (self.run_of(g).live == best_live && g <= b),
                best is None ==> forall|g: int| 0 <= g < h ==> !#[trigger] self.open_vacant(g, size, bytes, s0 as int, s1 as int),
            decreases self.cells@.len() - h,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            let ghost hh = h as int;
            match &self.cells[h] {
                Cell::Head(run) => {
                    proof {
                        assert(self.head(hh));
                        // A run's class is the one of its size and page bytes.
                        let k = run.class as int;
                        assert(self.classes@[k].size == run.size && self.classes@[k].bytes == run.bytes);
                        if run.size == size && run.bytes == bytes && k != class {
                            assert(self.classes@[k].size != self.classes@[class as int].size
                                || self.classes@[k].bytes != self.classes@[class as int].bytes);
                        }
                    }
                    let apart = h >= s1 || s0 >= s1 || (h <= s0 && span <= s0 - h);
                    if run.class == class && run.closing == 0 && run.live > 0 && run.live < run.slots && apart {
                        if best.is_none() || run.live >= best_live {
                            best = Some(h);
                            best_live = run.live;
                        }
                    }
                }
                _ => {}
            }
            h += 1;
        }
        best
    }

    /// The lowest first cell of `span` free cells side by side outside `skip_start..skip_end`.
    fn first_free(&self, span: usize, skip_start: usize, skip_end: usize) -> (head: Option<usize>)
        requires
            self.wf_core(),
            1 <= span,
        ensures
            head matches Some(i) ==> self.free_window(i as int, span as int, skip_start as int, skip_end as int)
                && outside(i as int, span as int, skip_start as int, skip_end as int)
                && forall|g: int| 0 <= g < i ==> !#[trigger] self.free_window(g, span as int, skip_start as int, skip_end as int),
            head is None ==> forall|g: int| !#[trigger] self.free_window(g, span as int, skip_start as int, skip_end as int),
    {
        proof {
            reveal(Mirror::wf_core);
        }
        let s0 = skip_start;
        let s1 = skip_end;
        // `carried`: the cells side by side that are free and outside `skip` and end where the
        // walk is.
        let mut carried: usize = 0;
        let mut index: usize = 0;
        while index < self.cells.len()
            invariant
                self.wf_core(),
                1 <= span,
                s0 == skip_start,
                s1 == skip_end,
                index <= self.cells@.len(),
                carried <= index,
                carried < span,
                forall|j: int| index - carried <= j < index ==> (#[trigger] self.cells@[j]) is Free && !(s0 <= j < s1),
                carried == index || !(self.cells@[index - carried - 1] is Free && !(s0 <= index - carried - 1 < s1)),
                forall|g: int| 0 <= g && g + span <= index ==> !#[trigger] self.free_window(g, span as int, s0 as int, s1 as int),
            decreases self.cells@.len() - index,
        {
            proof {
                reveal(Mirror::wf_core);
            }
            let ghost before = carried as int;
            let avail = matches!(self.cells[index], Cell::Free) && !(s0 <= index && index < s1);
            if avail {
                carried += 1;
                if carried >= span {
                    let i = index + 1 - span;
                    proof {
                        assert(i == index - before);
                        assert forall|j: int| i <= j < i + span implies (#[trigger] self.cells@[j]) is Free && !(s0 <= j < s1) by {
                            if j < index {
                                assert(index - before <= j);
                            }
                        }
                        assert(self.free_window(i as int, span as int, s0 as int, s1 as int));
                        assert forall|g: int| 0 <= g < i implies !#[trigger] self.free_window(g, span as int, s0 as int, s1 as int) by {
                            assert(g + span <= index);
                        }
                        if !outside(i as int, span as int, s0 as int, s1 as int) {
                            let j = if i >= s0 { i as int } else { s0 as int };
                            assert(self.cells@[j] is Free && !(s0 <= j < s1));
                        }
                        assert(outside(i as int, span as int, s0 as int, s1 as int));
                        assert(forall|g: int| 0 <= g < i ==> !#[trigger] self.free_window(g, span as int, s0 as int, s1 as int));
                    }
                    return Some(i);
                }
            } else {
                carried = 0;
            }
            proof {
                let n = index + 1;
                assert forall|g: int| 0 <= g && g + span <= n implies !#[trigger] self.free_window(g, span as int, s0 as int, s1 as int) by {
                    if g + span == n && self.free_window(g, span as int, s0 as int, s1 as int) {
                        assert(self.cells@[index as int] is Free && !(s0 <= index < s1));
                        let k = n - carried - 1;
                        assert(g <= k);
                        assert(self.cells@[k] is Free && !(s0 <= k < s1));
                    }
                }
            }
            index += 1;
        }
        None
    }
}


impl Mirror {
    /// The bounds and the classes of a well-formed mirror.
    pub proof fn lemma_facts(self)
        requires
            self.wf_core(),
        ensures
            self.bounds_ok(),
            self.classes_ok(),
    {
        reveal(Mirror::wf_core);
    }

    /// The run at `h` is well formed and of its class's size, page bytes, span and slots.
    pub proof fn lemma_run_facts(self, h: int)
        requires
            self.wf_core(),
            self.head(h),
        ensures
            ({
                let r = self.run_of(h);
                &&& run_ok(r, self.unit as int)
                &&& r.class < self.classes@.len()
                &&& self.classes@[r.class as int].size == r.size
                &&& self.classes@[r.class as int].bytes == r.bytes
                &&& self.classes@[r.class as int].span == r.span
                &&& self.classes@[r.class as int].slots == r.slots
            }),
    {
        reveal(Mirror::wf_core);
    }

    /// No run holds pages of a size and page bytes the arena has no class of.
    proof fn lemma_no_class(self, size: u64, bytes: u64)
        requires
            self.wf_core(),
            forall|c: int| 0 <= c < self.classes@.len() ==> !(self.classes@[c].size == size && self.classes@[c].bytes == bytes),
        ensures
            forall|g: int| #[trigger] self.head(g) ==> !(self.run_of(g).size == size && self.run_of(g).bytes == bytes),
    {
        reveal(Mirror::wf_core);
        assert forall|g: int| #[trigger] self.head(g) implies !(self.run_of(g).size == size && self.run_of(g).bytes == bytes) by {
            let c = self.run_of(g).class as int;
            assert(self.classes@[c].size == self.run_of(g).size);
        }
    }

    /// With no open run of the size with a vacant slot anywhere, the size has no vacant slot.
    proof fn lemma_no_vacant(self, size: u64, bytes: u64)
        requires
            self.wf(),
            forall|g: int| !#[trigger] self.open_vacant(g, size, bytes, 0, 0),
        ensures
            sum(self.cells@, vac_f(size, bytes)) == 0,
    {
        reveal(Mirror::wf_core);
        assert forall|j: int| 0 <= j < self.cells@.len() implies 0 <= #[trigger] vac_f(size, bytes)(self.cells@[j]) <= 0 by {
            if self.head(j) {
                lemma_used_count(self.run_of(j));
                assert(!self.open_vacant(j, size, bytes, 0, 0));
            }
        }
        lemma_sum_bound(self.cells@, vac_f(size, bytes), 0);
    }

    /// Some window of free cells counts when the count is positive.
    proof fn lemma_some_window(self, span: int) -> (i: int)
        requires
            1 <= span,
            wins(fseq(self.cells@), 0, 0, span) >= 1,
        ensures
            self.free_window(i, span, 0, 0),
    {
        let s = fseq(self.cells@);
        if forall|j: int| !(#[trigger] window(s, j, span)) {
            lemma_wins_none(s, 0, 0, span);
        }
        let i = choose|j: int| #[trigger] window(s, j, span);
        assert forall|j: int| i <= j < i + span implies (#[trigger] self.cells@[j]) is Free && !(0 <= j < 0) by {
            assert(s[j]);
        }
        i
    }

    /// `slot` made a run at the lowest free window, and took a slot of it: one place fewer.
    proof fn lemma_room_made(pre: Mirror, mid: Mirror, post: Mirror, h: int, span: int, size: u64, bytes: u64, s0: int, s1: int)
        requires
            pre.wf(),
            s0 >= s1,
            0 < size,
            span == span_spec(size as int, pre.unit as int),
            1 <= span,
            slots_of(size, pre.unit) >= 1,
            pre.free_window(h, span, s0, s1),
            forall|g: int| 0 <= g < h ==> !#[trigger] pre.free_window(g, span, s0, s1),
            mid.cells@.len() == pre.cells@.len(),
            post.cells@.len() == pre.cells@.len(),
            mid.unit == pre.unit,
            post.unit == pre.unit,
            forall|j: int| 0 <= j < pre.cells@.len() && !(h <= j < h + span) ==> mid.cells@[j] == pre.cells@[j],
            forall|j: int| h < j < h + span ==> mid.cells@[j] == (Cell::Tail { head: h as usize }),
            mid.head(h),
            mid.run_of(h).slots as int == slots_of(size, pre.unit),
            fseq(post.cells@) == fseq(mid.cells@),
            sum(mid.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes)) + mid.run_of(h).slots,
            sum(post.cells@, vac_f(size, bytes)) == sum(mid.cells@, vac_f(size, bytes)) - 1,
        ensures
            post.room_of(size, bytes) == pre.room_of(size, bytes) - 1,
    {
        let slots = slots_of(size, pre.unit);
        let fs = fseq(pre.cells@);
        let ft = fseq(post.cells@);
        assert(window(fs, h, span)) by {
            assert forall|j: int| h <= j < h + span implies #[trigger] fs[j] by {
                assert(pre.cells@[j] is Free && !(s0 <= j < s1));
            }
        }
        assert forall|g: int| 0 <= g < h implies !#[trigger] window(fs, g, span) by {
            if window(fs, g, span) {
                assert forall|j: int| g <= j < g + span implies (#[trigger] pre.cells@[j]) is Free && !(s0 <= j < s1) by {
                    assert(fs[j]);
                }
                assert(pre.free_window(g, span, s0, s1));
            }
        }
        assert forall|j: int| 0 <= j < fs.len() implies #[trigger] ft[j] == (fs[j] && !(h <= j < h + span)) by {
            if h < j < h + span {
                assert(mid.cells@[j] == (Cell::Tail { head: h as usize }));
            }
            if j == h {
                assert(mid.cells@[j] is Head);
            }
        }
        lemma_wins_take(fs, ft, h, span);
        let w = wins(fs, 0, 0, span);
        assert((w - 1) * slots == w * slots - slots) by (nonlinear_arith);
    }

    /// What a `slot` that placed a page at `o` leaves: the invariants, the frames, the page's
    /// slot, and the room it took.
    pub open spec fn slot_some(pre: Mirror, post: Mirror, o: int, size: u64, bytes: u64, s0: int, s1: int) -> bool {
        &&& post.wf()
        &&& post.classes_kept(pre)
        &&& post.flights@ == pre.flights@
        &&& post.unit == pre.unit
        &&& post.end == pre.end
        &&& post.closing == pre.closing
        &&& forall|h: int, s: int| pre.used(h, s) ==> post.used(h, s)
        &&& forall|h: int| #[trigger] pre.head(h) ==> post.head(h) && post.run_of(h).closing == pre.run_of(h).closing
        &&& Self::placed(pre, post, o, size, bytes, s0, s1)
        &&& (exists|g: int| #[trigger] pre.open_vacant(g, size, bytes, s0, s1)) ==> {
            &&& post.same_shape(pre)
            &&& post.classes@.len() == pre.classes@.len()
            &&& post.unused == pre.unused
            &&& forall|sz: u64, by: u64| #[trigger] sum(post.cells@, vac_f(sz, by)) == sum(pre.cells@, vac_f(sz, by))
                - (if sz == size && by == bytes { 1int } else { 0int })
        }
        &&& s0 >= s1 && pre.room_of(size, bytes) >= 1 ==> post.room_of(size, bytes) == pre.room_of(size, bytes) - 1
    }

    /// `slot` took a vacant slot of the open run at `h`.
    proof fn lemma_slot_found(pre: Mirror, post: Mirror, h: int, s: int, o: int, size: u64, bytes: u64, s0: int, s1: int)
        requires
            pre.wf(),
            pre.open_vacant(h, size, bytes, s0, s1),
            Self::marked(pre, post, h, s, true),
            post.wf_core(),
            post.same_shape(pre),
            pre.live_ok() ==> post.live_ok(),
            forall|sz: u64, by: u64| #[trigger] sum(post.cells@, vac_f(sz, by)) == sum(pre.cells@, vac_f(sz, by))
                + (if pre.run_of(h).size == sz && pre.run_of(h).bytes == by && pre.run_of(h).closing == 0 { -1int } else { 0int }),
            fseq(post.cells@) == fseq(pre.cells@),
            o == pre.off(h, s),
        ensures
            Self::slot_some(pre, post, o, size, bytes, s0, s1),
    {
        pre.lemma_run_facts(h);
        assert(post.used(h, s));
        assert(!pre.used(h, s));
        assert(o == post.off(h, s));
        assert(outside(h, post.run_of(h).span as int, s0, s1));
        assert(forall|j: int| 0 <= j < post.cells@.len() && !(h <= j < h + post.run_of(h).span) ==> post.cells@[j] == pre.cells@[j]);
        assert(Self::took(pre, post, h, s, o, size, bytes, s0, s1));
        assert forall|g: int| #[trigger] pre.head(g) implies post.head(g) && post.run_of(g).closing == pre.run_of(g).closing by {
            assert(pre.cells@[g] is Head);
        }
    }

    /// `slot` made a run at the lowest free window `h..h + span` and took a slot of it.
    proof fn lemma_slot_made(pre: Mirror, mid: Mirror, post: Mirror, h: int, s: int, o: int, span: int, size: u64, bytes: u64, s0: int, s1: int)
        requires
            pre.wf(),
            0 < size,
            forall|g: int| !#[trigger] pre.open_vacant(g, size, bytes, s0, s1),
            span == span_spec(size as int, pre.unit as int),
            1 <= span,
            slots_of(size, pre.unit) >= 1,
            pre.free_window(h, span, s0, s1),
            outside(h, span, s0, s1),
            forall|g: int| 0 <= g < h ==> !#[trigger] pre.free_window(g, span, s0, s1),
            Self::made(pre, mid, h, span),
            mid.wf_core(),
            mid.run_of(h).size == size,
            mid.run_of(h).bytes == bytes,
            mid.run_of(h).slots as int == slots_of(size, pre.unit),
            mid.run_of(h).used@[s] == false,
            mid.classes_kept(pre),
            mid.closing == pre.closing,
            forall|i: int| #[trigger] pre.head(i) ==> mid.head(i) && mid.run_of(i) == pre.run_of(i),
            forall|i: int| #[trigger] mid.head(i) ==> i == h || pre.head(i),
            forall|sz: u64, by: u64| #[trigger] sum(mid.cells@, vac_f(sz, by)) == sum(pre.cells@, vac_f(sz, by))
                + (if sz == size && by == bytes { mid.run_of(h).slots as int } else { 0int }),
            Self::marked(mid, post, h, s, true),
            post.wf_core(),
            forall|sz: u64, by: u64| #[trigger] sum(post.cells@, vac_f(sz, by)) == sum(mid.cells@, vac_f(sz, by))
                + (if mid.run_of(h).size == sz && mid.run_of(h).bytes == by && mid.run_of(h).closing == 0 { -1int } else { 0int }),
            fseq(post.cells@) == fseq(mid.cells@),
            o == mid.off(h, s),
        ensures
            Self::slot_some(pre, post, o, size, bytes, s0, s1),
    {
        // The new run is the one that held no page; every other run holds one.
        assert forall|g: int| #[trigger] post.head(g) implies post.run_of(g).live >= 1 by {
            assert(mid.head(g)) by {
                assert(post.cells@[g] is Head);
            }
            if g != h {
                assert(pre.head(g));
            }
        }
        assert(!pre.head(h));
        assert(Self::took(pre, post, h, s, o, size, bytes, s0, s1));
        assert forall|g: int| #[trigger] pre.head(g) implies post.head(g) && post.run_of(g).closing == pre.run_of(g).closing by {
            assert(mid.head(g));
            assert(g != h);
        }
        assert forall|g: int, t: int| pre.used(g, t) implies post.used(g, t) by {
            assert(mid.head(g));
            assert(g != h);
        }
        if s0 >= s1 && pre.room_of(size, bytes) >= 1 {
            Self::lemma_room_made(pre, mid, post, h, span, size, bytes, s0, s1);
        }
    }

    /// A `size`-byte slot for a page of `bytes` in a run that lies outside the cells
    /// `skip_start..skip_end`: the fullest open run of the slot and page sizes with a vacant
    /// slot, else a new run at the lowest free cells. Returns the slot's first byte.
    ///
    /// S5: with nothing skipped, a slot is found whenever `room_of` counts one, and it counts one
    /// fewer after.
    fn slot(&mut self, size: u64, bytes: u64, skip_start: usize, skip_end: usize) -> (offset: Option<u64>)
        requires
            old(self).wf(),
            0 < bytes <= size <= MAX_PAGE,
            slots_of(size, old(self).unit) <= u32::MAX,
        ensures
            final(self).wf(),
            offset is None ==> *final(self) == *old(self),
            offset is None ==> forall|g: int| !#[trigger] old(self).open_vacant(g, size, bytes, skip_start as int, skip_end as int),
            offset matches Some(o) ==> Self::slot_some(*old(self), *final(self), o as int, size, bytes, skip_start as int, skip_end as int),
            (exists|g: int| #[trigger] old(self).open_vacant(g, size, bytes, skip_start as int, skip_end as int)) ==> offset is Some,
            skip_start >= skip_end && old(self).room_of(size, bytes) >= 1 ==> offset is Some,
    {
        let ghost pre = *self;
        let ghost s0 = skip_start as int;
        let ghost s1 = skip_end as int;
        proof {
            pre.lemma_facts();
        }
        let span = span_of(size, self.unit) as usize;
        let ghost slots = slots_of(size, pre.unit);
        proof {
            assert(slots == (span as int * pre.unit as int) / (size as int));
            assert(slots >= 1) by (nonlinear_arith)
                requires slots == (span as int * pre.unit as int) / (size as int), span as int * pre.unit as int >= size, size > 0;
        }

        let fullest = match self.class_of(size, bytes) {
            Some(class) => {
                proof {
                    assert(class_ok(pre.classes@[class as int], pre.unit as int));
                }
                self.fullest(class, span, skip_start, skip_end)
            },
            None => {
                proof {
                    pre.lemma_no_class(size, bytes);
                }
                None
            }
        };
        proof {
            if fullest is None {
                assert forall|g: int| !#[trigger] pre.open_vacant(g, size, bytes, s0, s1) by {
                    if pre.open_vacant(g, size, bytes, s0, s1) {
                        pre.lemma_run_facts(g);
                        let c = pre.run_of(g).class as int;
                        assert(pre.classes@[c].size == size && pre.classes@[c].bytes == bytes);
                    }
                }
            }
        }

        match fullest {
            Some(head) => {
                proof {
                    pre.lemma_run_facts(head as int);
                }
                let slot = match self.run_at(head).vacant() {
                    Some(slot) => slot,
                    None => {
                        proof {
                            lemma_used_count(pre.run_of(head as int));
                        }
                        return None;
                    }
                };
                self.mark(head, slot, true);
                proof {
                    let (h, s) = (head as int, slot as int);
                    self.lemma_decode(h, s);
                    assert(self.off(h, s) == pre.off(h, s));
                }
                let offset = head as u64 * self.unit + slot as u64 * size;
                proof {
                    Self::lemma_slot_found(pre, *self, head as int, slot as int, offset as int, size, bytes, s0, s1);
                }
                Some(offset)
            },
            None => {
                let head = match self.first_free(span, skip_start, skip_end) {
                    Some(head) => head,
                    None => {
                        proof {
                            if s0 >= s1 && pre.room_of(size, bytes) >= 1 {
                                assert forall|g: int| !#[trigger] pre.open_vacant(g, size, bytes, 0, 0) by {
                                    if pre.open_vacant(g, size, bytes, 0, 0) {
                                        assert(pre.open_vacant(g, size, bytes, s0, s1));
                                    }
                                }
                                pre.lemma_no_vacant(size, bytes);
                                assert(wins(fseq(pre.cells@), 0, 0, span as int) >= 1) by (nonlinear_arith)
                                    requires
                                        pre.room_of(size, bytes) == wins(fseq(pre.cells@), 0, 0, span as int) * slots,
                                        pre.room_of(size, bytes) >= 1,
                                        slots >= 1;
                                let i = pre.lemma_some_window(span as int);
                                assert(pre.free_window(i, span as int, s0, s1));
                            }
                        }
                        return None;
                    }
                };
                proof {
                    assert forall|j: int| head <= j < head + span implies (#[trigger] self.cells@[j]) is Free by {
                        assert(self.cells@[j] is Free && !(s0 <= j < s1));
                    }
                }
                self.make(head, size, bytes, span);
                let ghost mid = *self;
                proof {
                    mid.lemma_run_facts(head as int);
                }
                let slot = match self.run_at(head).vacant() {
                    Some(slot) => slot,
                    None => {
                        proof {
                            assert(mid.run_of(head as int).used@[0] == false);
                        }
                        return None;
                    }
                };
                self.mark(head, slot, true);
                proof {
                    let (h, s) = (head as int, slot as int);
                    self.lemma_decode(h, s);
                    assert(self.off(h, s) == mid.off(h, s));
                }
                let offset = head as u64 * self.unit + slot as u64 * size;
                proof {
                    Self::lemma_slot_made(pre, mid, *self, head as int, slot as int, offset as int, span as int, size, bytes, s0, s1);
                }
                Some(offset)
            },
        }
    }
}


/// What `room` answers for a size: the pages `slot` places now, and those it places once the
/// moves a compaction chooses, and those in flight, ended.
pub struct Fit {
    pub now: u64,
    pub after_moves: u64,
}

/// The one-cell runs of a class a compaction can empty (`Class::compactable`).
pub open spec fn compactable_of(k: Class) -> int {
    if k.span != 1 {
        0
    } else {
        k.vacant as int / (if k.slots >= 1 { k.slots as int } else { 1 })
    }
}

/// The one-cell runs of the classes other than `size`'s and `bytes`'s a compaction can empty.
pub open spec fn others(classes: Seq<Class>, size: u64, bytes: u64) -> int
    decreases classes.len(),
{
    if classes.len() == 0 {
        0
    } else {
        let k = classes.last();
        others(classes.drop_last(), size, bytes) + (if k.size == size && k.bytes == bytes { 0 } else { compactable_of(k) })
    }
}

pub open spec fn min(a: int, b: int) -> int {
    if a <= b { a } else { b }
}

/// `a + b`, at most `u64::MAX`.
fn saturating_add(a: u64, b: u64) -> (r: u64)
    ensures
        r == min(a + b, u64::MAX as int),
{
    if a > u64::MAX - b { u64::MAX } else { a + b }
}

/// `a * b`, at most `u64::MAX`.
fn saturating_mul(a: u64, b: u64) -> (r: u64)
    ensures
        r == min(a * b, u64::MAX as int),
{
    if b == 0 {
        proof {
            assert(a * b == 0) by (nonlinear_arith)
                requires b == 0;
        }
        0
    } else if a > u64::MAX / b {
        proof {
            assert(a * b > u64::MAX) by (nonlinear_arith)
                requires a > u64::MAX / b, b > 0;
        }
        u64::MAX
    } else {
        proof {
            assert(a * b <= u64::MAX) by (nonlinear_arith)
                requires a <= u64::MAX / b, b > 0;
        }
        a * b
    }
}

impl Class {
    /// The one-cell runs of the class a compaction can empty: each run emptied gives its live
    /// pages to vacant slots of other runs and takes its own vacant slots out of the class's, so
    /// it costs the class a run's slots whatever its live pages.
    fn compactable(&self) -> (runs: u64)
        ensures
            runs == compactable_of(*self),
    {
        if self.span != 1 {
            return 0;
        }

        let slots = if self.slots >= 1 { self.slots } else { 1 };
        self.vacant / slots as u64
    }
}

impl Mirror {
    /// The pages of `size`-byte slots holding `bytes` that `slot` would place now, at most
    /// `enough`: the vacant slots of the size's open runs, and a run's slots for every window of
    /// its span that the free cells side by side hold apart from one another.
    fn placeable(&self, size: u64, bytes: u64, enough: u64) -> (room: u64)
        requires
            self.wf(),
            0 < bytes <= size <= MAX_PAGE,
            slots_of(size, self.unit) <= u32::MAX,
        ensures
            room == min(enough as int, self.room_of(size, bytes)),
    {
        proof {
            self.lemma_facts();
            self.lemma_wf_parts();
            self.lemma_vac_terms(size, bytes);
        }
        let mut room = match self.class_of(size, bytes) {
            Some(class) => self.classes[class].vacant,
            None => {
                proof {
                    self.lemma_no_class(size, bytes);
                    assert forall|j: int| 0 <= j < self.cells@.len() implies 0 <= #[trigger] vac_f(size, bytes)(self.cells@[j]) <= 0 by {
                        if self.head(j) {
                            assert(self.head(j));
                        }
                    }
                    lemma_sum_bound(self.cells@, vac_f(size, bytes), 0);
                }
                0
            },
        };
        let span = span_of(size, self.unit) as usize;
        let ghost fs = fseq(self.cells@);
        let ghost total = self.room_of(size, bytes);
        let ghost slots = slots_of(size, self.unit);
        proof {
            assert(room == sum(self.cells@, vac_f(size, bytes)));
            lemma_wins_bound(fs, 0, 0, span as int);
            assert(slots == (span as int * self.unit as int) / (size as int));
            assert(0 <= wins(fs, 0, 0, span as int) * slots <= self.cells@.len() * (u32::MAX as int)) by (nonlinear_arith)
                requires 0 <= wins(fs, 0, 0, span as int) <= self.cells@.len(), 0 <= slots <= u32::MAX;
            assert(self.cells@.len() * (u32::MAX as int) <= MAX_BYTES) by (nonlinear_arith)
                requires self.cells@.len() <= MAX_CELLS;
        }
        if room >= enough {
            return enough;
        }
        let slots_u = span as u64 * self.unit / size;

        // `carried`: the free cells side by side that end where the walk is.
        let mut carried: usize = 0;
        let mut index: usize = 0;
        while index < self.cells.len()
            invariant
                fs == fseq(self.cells@),
                1 <= span,
                slots_u == slots,
                0 <= slots <= u32::MAX,
                index <= self.cells@.len(),
                self.cells@.len() <= MAX_CELLS,
                carried <= index,
                0 <= room <= total,
                total == self.room_of(size, bytes),
                total <= 2 * MAX_BYTES,
                room + wins(fs, index as int, carried as int, span as int) * slots == total,
                room < enough,
            decreases self.cells@.len() - index,
        {
            proof {
                lemma_wins_bound(fs, index as int + 1, 0, span as int);
                lemma_wins_bound(fs, index as int + 1, carried as int + 1, span as int);
            }
            let ghost w1 = wins(fs, index as int + 1, carried as int + 1, span as int);
            proof {
                assert(fs[index as int] == (self.cells@[index as int] is Free));
                assert(0 <= w1 * slots) by (nonlinear_arith)
                    requires w1 >= 0, slots >= 0;
            }
            if matches!(self.cells[index], Cell::Free) {
                carried += 1;
                proof {
                    assert(room + w1 * slots == total);
                }
            } else {
                proof {
                    let w = wins(fs, index as int + 1, 0, span as int);
                    assert(wins(fs, index as int, carried as int, span as int) == carried as int / span as int + w);
                    let c = carried as int / span as int;
                    assert((c + w) * slots == c * slots + w * slots) by (nonlinear_arith);
                    assert(0 <= w * slots) by (nonlinear_arith)
                        requires w >= 0, slots >= 0;
                    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(carried as int, span as int);
                }
                room += (carried / span) as u64 * slots_u;
                carried = 0;
                proof {
                    let w = wins(fs, index as int + 1, 0, span as int);
                    assert(room + w * slots == total);
                }
            }
            if room >= enough {
                return enough;
            }
            index += 1;
        }
        proof {
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(carried as int, span as int);
        }
        room += (carried / span) as u64 * slots_u;

        if room < enough { room } else { enough }
    }

    /// The room of `size`-byte slots holding `bytes`, each count at most `enough`: the pages
    /// `slot` places now (`placeable`), and those it places once the moves a compaction chooses,
    /// and those in flight, ended. A size of one-cell runs gains a run's slots for every cell the
    /// closed runs hold and for every run of another size a compaction can empty.
    fn room(&self, size: u64, bytes: u64, enough: u64) -> (fit: Fit)
        requires
            self.wf(),
            0 < bytes <= size <= MAX_PAGE,
            slots_of(size, self.unit) <= u32::MAX,
        ensures
            fit.now == min(enough as int, self.room_of(size, bytes)),
            span_spec(size as int, self.unit as int) == 1 && fit.now < enough ==> fit.after_moves == min(
                enough as int,
                fit.now + (others(self.classes@, size, bytes) + self.closing) * slots_of(size, self.unit),
            ),
            !(span_spec(size as int, self.unit as int) == 1 && fit.now < enough) ==> fit.after_moves == fit.now,
    {
        proof {
            self.lemma_facts();
        }
        let now = self.placeable(size, bytes, enough);
        if now >= enough || span_of(size, self.unit) != 1 {
            return Fit { now, after_moves: now };
        }

        let slots = self.unit / size;
        let mut total: u64 = 0;
        let mut c = 0;
        while c < self.classes.len()
            invariant
                c <= self.classes@.len(),
                total == min(others(self.classes@.subrange(0, c as int), size, bytes), u64::MAX as int),
            decreases self.classes@.len() - c,
        {
            let class = &self.classes[c];
            let runs = if class.size == size && class.bytes == bytes { 0 } else { class.compactable() };
            proof {
                let t = self.classes@.subrange(0, c as int + 1);
                assert(t.drop_last() =~= self.classes@.subrange(0, c as int));
                assert(t.last() == self.classes@[c as int]);
                vstd::arithmetic::div_mod::lemma_div_pos_is_pos(class.vacant as int, if class.slots >= 1 { class.slots as int } else { 1 });
                lemma_others_nonneg(self.classes@.subrange(0, c as int), size, bytes);
            }
            total = saturating_add(total, runs);
            c += 1;
        }
        proof {
            assert(self.classes@.subrange(0, self.classes@.len() as int) =~= self.classes@);
            assert(span_spec(size as int, self.unit as int) * self.unit == self.unit as int);
            lemma_others_nonneg(self.classes@, size, bytes);
        }
        let cells = saturating_add(total, self.closing as u64);
        let more = saturating_mul(cells, slots);
        let after = saturating_add(now, more);
        let after_moves = if after < enough { after } else { enough };
        proof {
            let x = others(self.classes@, size, bytes) + self.closing;
            let m = u64::MAX as int;
            assert(slots == slots_of(size, self.unit));
            assert(slots >= 1) by {
                vstd::arithmetic::div_mod::lemma_div_is_ordered(size as int, self.unit as int, size as int);
                vstd::arithmetic::div_mod::lemma_div_by_self(size as int);
            }
            assert(x * slots >= x) by (nonlinear_arith)
                requires slots >= 1, x >= 0;
            if x >= m {
                assert(cells == m);
                assert(cells * slots >= m) by (nonlinear_arith)
                    requires slots >= 1, cells == m;
                assert(more == m);
            } else {
                assert(cells == x);
            }
        }
        Fit { now, after_moves }
    }
}

pub proof fn lemma_others_nonneg(classes: Seq<Class>, size: u64, bytes: u64)
    ensures
        others(classes, size, bytes) >= 0,
    decreases classes.len(),
{
    if classes.len() > 0 {
        let k = classes.last();
        lemma_others_nonneg(classes.drop_last(), size, bytes);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(k.vacant as int, if k.slots >= 1 { k.slots as int } else { 1 });
    }
}


/// A page the base holds, at a slot of a run (`allocator::Page` within one arena); the ghost
/// field names the run, by its first cell, and the slot.
pub struct Page {
    pub offset: u64,
    pub bytes: u64,
    pub at: Ghost<(int, int)>,
}

/// A move a migration chose: the page at `page` goes to `to` (`allocator::Move` to a page of
/// the same arena); the ghost fields name the run and slot of each end.
pub struct Move {
    pub page: u64,
    pub bytes: u64,
    pub to: u64,
    pub from: Ghost<(int, int)>,
    pub at: Ghost<(int, int)>,
}

impl Mirror {
    /// S5 for `placeable`: `slot`, with nothing skipped, places as many pages as `placeable`
    /// counts, every one of them. A model check: `lib.rs` has no such function.
    fn theorem_placeable(&mut self, size: u64, bytes: u64, enough: u64) -> (placed: u64)
        requires
            old(self).wf(),
            0 < bytes <= size <= MAX_PAGE,
            slots_of(size, old(self).unit) <= u32::MAX,
        ensures
            final(self).wf(),
            placed == min(enough as int, old(self).room_of(size, bytes)),
            final(self).room_of(size, bytes) == old(self).room_of(size, bytes) - placed,
    {
        let count = self.placeable(size, bytes, enough);
        let ghost room = self.room_of(size, bytes);
        let ghost unit = self.unit;
        let mut placed: u64 = 0;
        while placed < count
            invariant
                self.wf(),
                0 < bytes <= size <= MAX_PAGE,
                self.unit == unit,
                slots_of(size, unit) <= u32::MAX,
                placed <= count,
                count <= room,
                self.room_of(size, bytes) == room - placed,
            decreases count - placed,
        {
            let offset = self.slot(size, bytes, 0, 0);
            proof {
                assert(offset is Some);
            }
            placed += 1;
        }
        placed
    }

    /// The pages of the runs inside the cells `start..end`, as the base holds them, each with
    /// the bytes of its slot; `None` when a run crosses the window's edge or a run of it is
    /// closed, whose pages move already.
    fn pages_in(&self, start: usize, end: usize) -> (pages: Option<Vec<(Page, u64)>>)
        requires
            self.wf_core(),
            start <= end <= self.cells@.len(),
        ensures
            pages matches Some(v) ==> {
                &&& forall|i: int| 0 <= i < v@.len() ==> {
                    let (p, size) = #[trigger] v@[i];
                    let (h, s) = p.at@;
                    &&& self.used(h, s)
                    &&& start <= h < end
                    &&& p.offset == self.off(h, s)
                    &&& p.bytes == self.run_of(h).bytes
                    &&& size == self.run_of(h).size
                }
                &&& forall|i: int, j: int| 0 <= i < v@.len() && 0 <= j < v@.len() && i != j ==> (#[trigger] v@[i]).0.at@ != (#[trigger] v@[j]).0.at@
                &&& forall|h: int, s: int| start <= h < end && #[trigger] self.used(h, s) ==> exists|i: int| 0 <= i < v@.len() && (#[trigger] v@[i]).0.at@ == (h, s)
            },
            end == start + 1 && self.head(start as int) && self.run_of(start as int).span == 1 && self.run_of(start as int).closing == 0 ==> pages is Some,
    {
        proof {
            self.lemma_wf_parts();
        }
        let mut pages: Vec<(Page, u64)> = Vec::new();
        let mut index = start;
        while index < end
            invariant
                self.wf_core(),
                self.layout_ok(),
                self.bounds_ok(),
                start <= index <= end <= self.cells@.len(),
                forall|i: int| 0 <= i < pages@.len() ==> {
                    let (p, size) = #[trigger] pages@[i];
                    let (h, s) = p.at@;
                    &&& self.used(h, s)
                    &&& start <= h < index
                    &&& p.offset == self.off(h, s)
                    &&& p.bytes == self.run_of(h).bytes
                    &&& size == self.run_of(h).size
                },
                forall|i: int, j: int| 0 <= i < pages@.len() && 0 <= j < pages@.len() && i != j ==> (#[trigger] pages@[i]).0.at@ != (#[trigger] pages@[j]).0.at@,
                forall|h: int, s: int| start <= h < index && #[trigger] self.used(h, s) ==> exists|i: int| 0 <= i < pages@.len() && (#[trigger] pages@[i]).0.at@ == (h, s),
                end == start + 1 && self.head(start as int) && self.run_of(start as int).span == 1 && self.run_of(start as int).closing == 0 ==> index == start || index == end,
            decreases end - index,
        {
            let head = match self.run(index) {
                Some(head) => head,
                None => {
                    index += 1;
                    continue;
                },
            };
            let run = self.run_at(head);
            if head < start || head + run.span > end {
                return None;
            }
            if head == index {
                if run.closing > 0 {
                    return None;
                }
                let ghost before = pages@;
                proof {
                    self.lemma_run_facts(head as int);
                }
                let mut slot: u32 = 0;
                while slot < run.slots
                    invariant
                        self.wf_core(),
                        self.bounds_ok(),
                        self.head(head as int),
                        *run == self.run_of(head as int),
                        run.used@.len() == run.slots,
                        head == index,
                        start <= index < end,
                        slot <= run.slots,
                        pages@.len() >= before.len(),
                        forall|i: int| 0 <= i < before.len() ==> pages@[i] == before[i],
                        forall|i: int| 0 <= i < before.len() ==> (#[trigger] before[i]).0.at@.0 < index,
                        forall|i: int| before.len() <= i < pages@.len() ==> {
                            let (p, size) = #[trigger] pages@[i];
                            let (h, s) = p.at@;
                            &&& h == index
                            &&& s < slot
                            &&& self.used(h, s)
                            &&& p.offset == self.off(h, s)
                            &&& p.bytes == self.run_of(h).bytes
                            &&& size == self.run_of(h).size
                        },
                        forall|i: int, j: int| 0 <= i < pages@.len() && 0 <= j < pages@.len() && i != j ==> (#[trigger] pages@[i]).0.at@ != (#[trigger] pages@[j]).0.at@,
                        forall|s: int| 0 <= s < slot && #[trigger] self.used(index as int, s) ==> exists|i: int| 0 <= i < pages@.len() && (#[trigger] pages@[i]).0.at@ == (index as int, s),
                    decreases run.slots - slot,
                {
                    let ghost covered = pages@;
                    if run.taken(slot) {
                        proof {
                            self.lemma_decode(head as int, slot as int);
                            let o = self.off(head as int, slot as int);
                            assert(o == head as int * self.unit + slot as int * run.size);
                            assert(o + run.size <= self.cells@.len() * self.unit);
                            assert(0 <= slot as int * run.size) by (nonlinear_arith)
                                requires slot >= 0, run.size >= 0;
                            assert(0 <= head as int * self.unit) by (nonlinear_arith)
                                requires head >= 0, self.unit >= 0;
                        }
                        let offset = head as u64 * self.unit + slot as u64 * run.size;
                        let page = Page { offset, bytes: run.bytes, at: Ghost((head as int, slot as int)) };
                        let ghost n = pages@.len();
                        pages.push((page, run.size));
                        proof {
                            assert(pages@[n as int].0.at@ == (index as int, slot as int));
                            assert forall|i: int, j: int| 0 <= i < pages@.len() && 0 <= j < pages@.len() && i != j
                                implies (#[trigger] pages@[i]).0.at@ != (#[trigger] pages@[j]).0.at@ by {
                                if i == n && j < before.len() {
                                    assert(before[j].0.at@.0 < index);
                                } else if j == n && i < before.len() {
                                    assert(before[i].0.at@.0 < index);
                                }
                            }
                        }
                    }
                    proof {
                        assert forall|s: int| 0 <= s < slot + 1 && #[trigger] self.used(index as int, s)
                            implies exists|i: int| 0 <= i < pages@.len() && (#[trigger] pages@[i]).0.at@ == (index as int, s) by {
                            if s < slot {
                                let i = choose|i: int| 0 <= i < covered.len() && (#[trigger] covered[i]).0.at@ == (index as int, s);
                                assert(pages@[i] == covered[i]);
                            } else {
                                assert(pages@[covered.len() as int].0.at@ == (index as int, s));
                            }
                        }
                    }
                    slot += 1;
                }
                proof {
                    assert forall|i: int| 0 <= i < pages@.len() implies ({
                        let (p, size) = #[trigger] pages@[i];
                        let (h, s) = p.at@;
                        &&& self.used(h, s)
                        &&& start <= h < index + 1
                        &&& p.offset == self.off(h, s)
                        &&& p.bytes == self.run_of(h).bytes
                        &&& size == self.run_of(h).size
                    }) by {
                        if i < before.len() {
                            assert(pages@[i] == before[i]);
                        }
                    }
                    assert forall|h: int, s: int| start <= h < index + 1 && #[trigger] self.used(h, s) implies exists|i: int| 0 <= i < pages@.len() && (#[trigger] pages@[i]).0.at@ == (h, s) by {
                        if h < index {
                            let i = choose|i: int| 0 <= i < before.len() && (#[trigger] before[i]).0.at@ == (h, s);
                            assert(pages@[i] == before[i]);
                        }
                    }
                }
            } else {
                proof {
                    assert forall|h: int, s: int| start <= h < index + 1 && #[trigger] self.used(h, s) implies exists|i: int| 0 <= i < pages@.len() && (#[trigger] pages@[i]).0.at@ == (h, s) by {
                        if h == index {
                            assert(self.cells@[index as int] is Tail);
                        }
                    }
                }
            }
            index += 1;
        }

        Some(pages)
    }
}


/// The move in flight a chosen move records.
pub open spec fn flight_of(m: Move) -> Flight {
    Flight { source: m.page, destination: m.to, from: m.from, to: m.at }
}

/// The moves of `ms` whose source lies in the run at `h`.
pub open spec fn nfrom(ms: Seq<Move>, h: int) -> int
    decreases ms.len(),
{
    if ms.len() == 0 {
        0
    } else {
        nfrom(ms.drop_last(), h) + (if ms.last().from@.0 == h { 1int } else { 0int })
    }
}

impl Mirror {
    /// `post` is `pre` with one more move in flight, `f`, whose source is slot `s` of the run at
    /// `h`: the run's `closing` counts it, and the run leaves its class's open runs on its first.
    pub open spec fn closed_one(pre: Mirror, post: Mirror, h: int, f: Flight) -> bool {
        &&& pre.head(h)
        &&& f.from@.0 == h
        &&& pre.used(f.from@.0, f.from@.1)
        &&& pre.used(f.to@.0, f.to@.1)
        &&& f.source as int == pre.off(f.from@.0, f.from@.1)
        &&& f.destination as int == pre.off(f.to@.0, f.to@.1)
        &&& forall|k: int| 0 <= k < pre.flights@.len() ==> (#[trigger] pre.flights@[k]).from@ != f.from@ && pre.flights@[k].to@ != f.to@
        &&& post.cells@.len() == pre.cells@.len()
        &&& forall|i: int| 0 <= i < pre.cells@.len() && i != h ==> post.cells@[i] == pre.cells@[i]
        &&& post.head(h)
        &&& ({
            let (r, r2) = (pre.run_of(h), post.run_of(h));
            &&& r2.size == r.size
            &&& r2.bytes == r.bytes
            &&& r2.class == r.class
            &&& r2.span == r.span
            &&& r2.slots == r.slots
            &&& r2.used == r.used
            &&& r2.live == r.live
            &&& r2.closing == r.closing + 1
        })
        &&& post.classes@.len() == pre.classes@.len()
        &&& post.classes_kept(pre)
        &&& forall|c: int| 0 <= c < pre.classes@.len() ==> (#[trigger] post.classes@[c]).vacant as int
            == pre.classes@[c].vacant as int - (if c == pre.run_of(h).class && pre.run_of(h).closing == 0 {
                pre.run_of(h).slots - pre.run_of(h).live
            } else {
                0int
            })
        &&& post.flights@ == pre.flights@.push(f)
        &&& post.unit == pre.unit
        &&& post.end == pre.end
        &&& post.unused == pre.unused
        &&& post.closing as int == pre.closing as int + (if pre.run_of(h).closing == 0 { pre.run_of(h).span as int } else { 0int })
    }

    proof fn lemma_closed_counts(pre: Mirror, post: Mirror, h: int, f: Flight)
        requires
            pre.wf_core(),
            Self::closed_one(pre, post, h, f),
        ensures
            post.counts_ok(),
            fseq(post.cells@) == fseq(pre.cells@),
            forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
                - (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 0 {
                    pre.run_of(h).slots - pre.run_of(h).live
                } else {
                    0int
                }),
    {
        pre.lemma_wf_parts();
        let r2 = post.run_of(h);
        assert(post.cells@ =~= pre.cells@.update(h, Cell::Head(r2)));
        assert(fseq(post.cells@) =~= fseq(pre.cells@));
        lemma_sum_update(pre.cells@, h, Cell::Head(r2), free_f());
        lemma_sum_update(pre.cells@, h, Cell::Head(r2), closed_f());
        assert forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
            - (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 0 {
                pre.run_of(h).slots - pre.run_of(h).live
            } else {
                0int
            }) by {
            lemma_sum_update(pre.cells@, h, Cell::Head(r2), vac_f(size, bytes));
        }
        assert forall|c: int| 0 <= c < post.classes@.len() implies (#[trigger] post.classes@[c]).vacant as int
            == sum(post.cells@, vac_f(post.classes@[c].size, post.classes@[c].bytes)) by {
            let k = pre.classes@[c];
            assert(sum(post.cells@, vac_f(k.size, k.bytes)) == sum(pre.cells@, vac_f(k.size, k.bytes))
                - (if pre.run_of(h).size == k.size && pre.run_of(h).bytes == k.bytes && pre.run_of(h).closing == 0 {
                    pre.run_of(h).slots - pre.run_of(h).live
                } else {
                    0int
                }));
        }
    }

    proof fn lemma_closed_flights(pre: Mirror, post: Mirror, h: int, f: Flight)
        requires
            pre.wf_core(),
            Self::closed_one(pre, post, h, f),
            forall|i: int| #[trigger] post.head(i) <==> pre.head(i),
        ensures
            post.flights_ok(),
    {
        pre.lemma_wf_parts();
        let n = pre.flights@.len() as int;
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).closing as int == post.src_set(i).len() by {
            if i == h {
                assert(post.src_set(i) =~= pre.src_set(i).insert(f.from@.1)) by {
                    assert(post.flights@[n] == f);
                    assert forall|s: int| #[trigger] post.src_set(i).contains(s) implies pre.src_set(i).insert(f.from@.1).contains(s) by {
                        let k = choose|k: int| 0 <= k < post.flights@.len() && #[trigger] post.flights@[k].from@ == (i, s);
                        if k < n {
                            assert(pre.flights@[k] == post.flights@[k]);
                        }
                    }
                    assert forall|s: int| #[trigger] pre.src_set(i).contains(s) implies post.src_set(i).contains(s) by {
                        let k = choose|k: int| 0 <= k < pre.flights@.len() && #[trigger] pre.flights@[k].from@ == (i, s);
                        assert(post.flights@[k] == pre.flights@[k]);
                    }
                }
                assert(!pre.src_set(i).contains(f.from@.1)) by {
                    if pre.src_set(i).contains(f.from@.1) {
                        let k = choose|k: int| 0 <= k < pre.flights@.len() && #[trigger] pre.flights@[k].from@ == (i, f.from@.1);
                    }
                }
            } else {
                assert(post.src_set(i) =~= pre.src_set(i)) by {
                    assert forall|s: int| #[trigger] post.src_set(i).contains(s) implies pre.src_set(i).contains(s) by {
                        let k = choose|k: int| 0 <= k < post.flights@.len() && #[trigger] post.flights@[k].from@ == (i, s);
                        if k < n {
                            assert(pre.flights@[k] == post.flights@[k]);
                        }
                    }
                    assert forall|s: int| #[trigger] pre.src_set(i).contains(s) implies post.src_set(i).contains(s) by {
                        let k = choose|k: int| 0 <= k < pre.flights@.len() && #[trigger] pre.flights@[k].from@ == (i, s);
                        assert(post.flights@[k] == pre.flights@[k]);
                    }
                }
            }
        }
        assert forall|k: int| 0 <= k < post.flights@.len() implies ({
            let g = #[trigger] post.flights@[k];
            &&& post.used(g.from@.0, g.from@.1)
            &&& post.used(g.to@.0, g.to@.1)
            &&& g.source as int == post.off(g.from@.0, g.from@.1)
            &&& g.destination as int == post.off(g.to@.0, g.to@.1)
        }) by {
            if k < n {
                let g = pre.flights@[k];
                assert(post.flights@[k] == g);
                assert(pre.used(g.from@.0, g.from@.1));
                assert(pre.used(g.to@.0, g.to@.1));
            }
        }
        assert forall|k: int, l: int| 0 <= k < post.flights@.len() && 0 <= l < post.flights@.len() && k != l
            implies (#[trigger] post.flights@[k]).from@ != (#[trigger] post.flights@[l]).from@ && post.flights@[k].to@ != post.flights@[l].to@ by {
            if k < n && l < n {
                assert(post.flights@[k] == pre.flights@[k]);
                assert(post.flights@[l] == pre.flights@[l]);
            } else if k < n {
                assert(post.flights@[k] == pre.flights@[k]);
            } else {
                assert(post.flights@[l] == pre.flights@[l]);
            }
        }
    }

    /// The invariants after one more move in flight.
    proof fn lemma_closed_one(pre: Mirror, post: Mirror, h: int, f: Flight)
        requires
            pre.wf(),
            Self::closed_one(pre, post, h, f),
        ensures
            post.wf(),
            post.same_shape(pre),
            fseq(post.cells@) == fseq(pre.cells@),
            forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
                - (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 0 {
                    pre.run_of(h).slots - pre.run_of(h).live
                } else {
                    0int
                }),
    {
        assert(post.same_shape(pre));
        assert(pre.same_shape(post));
        pre.lemma_shape(post);
        Self::lemma_closed_counts(pre, post, h, f);
        Self::lemma_closed_flights(pre, post, h, f);
        Self::lemma_closed_runs(pre, post, h, f);
        post.lemma_wf_intro();
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).live >= 1 by {
            assert(pre.head(i));
        }
    }

    /// The runs and classes after one more move in flight.
    proof fn lemma_closed_runs(pre: Mirror, post: Mirror, h: int, f: Flight)
        requires
            pre.wf_core(),
            Self::closed_one(pre, post, h, f),
        ensures
            post.runs_ok(),
            post.classes_ok(),
    {
        pre.lemma_wf_parts();
        assert forall|i: int| #[trigger] post.head(i) implies pre.head(i) by {
            if i != h {
                assert(post.cells@[i] == pre.cells@[i]);
            }
        }
        assert(post.runs_ok());
        assert(post.classes_ok());
    }

    /// The moves `close` may record: live ends at the pages they name, no two with one source
    /// or one destination, and none with the source or destination of a move in flight.
    pub open spec fn movable(self, ms: Seq<Move>) -> bool {
        &&& forall|i: int| 0 <= i < ms.len() ==> {
            let m = #[trigger] ms[i];
            &&& self.used(m.from@.0, m.from@.1)
            &&& self.used(m.at@.0, m.at@.1)
            &&& m.page as int == self.off(m.from@.0, m.from@.1)
            &&& m.to as int == self.off(m.at@.0, m.at@.1)
        }
        &&& forall|i: int, j: int| 0 <= i < ms.len() && 0 <= j < ms.len() && i != j ==> (#[trigger] ms[i]).from@
            != (#[trigger] ms[j]).from@ && ms[i].at@ != ms[j].at@
        &&& forall|i: int, l: int| 0 <= i < ms.len() && 0 <= l < self.flights@.len() ==> (#[trigger] ms[i]).from@
            != (#[trigger] self.flights@[l]).from@ && ms[i].at@ != self.flights@[l].to@
    }

    /// What `close` has done after recording the first `k` of `ms`.
    #[verifier::opaque]
    pub open spec fn close_inv(pre: Mirror, cur: Mirror, ms: Seq<Move>, k: int) -> bool {
        &&& 0 <= k <= ms.len()
        &&& pre.wf()
        &&& pre.movable(ms)
        &&& cur.wf()
        &&& cur.same_shape(pre)
        &&& pre.same_shape(cur)
        &&& fseq(cur.cells@) == fseq(pre.cells@)
        &&& forall|i: int| 0 <= i < pre.cells@.len() && nfrom(ms.subrange(0, k), i) == 0 ==> cur.cells@[i] == pre.cells@[i]
        &&& forall|h: int| #[trigger] pre.head(h) ==> {
            let (r, r2) = (pre.run_of(h), cur.run_of(h));
            &&& r2.used == r.used
            &&& r2.live == r.live
            &&& r2.closing == r.closing + nfrom(ms.subrange(0, k), h)
        }
        &&& cur.flights@ == pre.flights@ + ms.subrange(0, k).map_values(|m: Move| flight_of(m))
        &&& cur.classes_kept(pre)
        &&& cur.classes@.len() == pre.classes@.len()
        &&& cur.unit == pre.unit
        &&& cur.end == pre.end
        &&& cur.unused == pre.unused
    }

    proof fn lemma_close_start(pre: Mirror, ms: Seq<Move>)
        requires
            pre.wf(),
            pre.movable(ms),
        ensures
            Self::close_inv(pre, pre, ms, 0),
    {
        reveal(Mirror::close_inv);
        assert(ms.subrange(0, 0).map_values(|m: Move| flight_of(m)) =~= Seq::<Flight>::empty());
        assert(pre.flights@ + Seq::<Flight>::empty() =~= pre.flights@);
        pre.lemma_wf_parts();
        assert(pre.same_shape(pre));
    }

    /// The next move's source run, and the room its counts have.
    proof fn lemma_close_ready(pre: Mirror, cur: Mirror, ms: Seq<Move>, k: int)
        requires
            Self::close_inv(pre, cur, ms, k),
            k < ms.len(),
        ensures
            cur.wf(),
            cur.head(ms[k].from@.0),
            0 <= ms[k].page as int / (cur.unit as int) < cur.cells@.len(),
            cur.head_of(ms[k].page as int / (cur.unit as int)) == ms[k].from@.0,
            cur.run_of(ms[k].from@.0).closing < cur.run_of(ms[k].from@.0).live,
            cur.run_of(ms[k].from@.0).class < cur.classes@.len(),
            cur.run_of(ms[k].from@.0).live <= cur.run_of(ms[k].from@.0).slots,
            cur.run_of(ms[k].from@.0).closing == 0 ==> cur.classes@[cur.run_of(ms[k].from@.0).class as int].vacant
                >= cur.run_of(ms[k].from@.0).slots - cur.run_of(ms[k].from@.0).live,
            cur.closing as int + cur.run_of(ms[k].from@.0).span <= usize::MAX,
            Self::closed_ready(cur, ms[k]),
            cur.bounds_ok(),
            !(cur.cells@[ms[k].page as int / (cur.unit as int)] is Free),
    {
        reveal(Mirror::close_inv);
        let m = ms[k];
        let h = m.from@.0;
        let done = ms.subrange(0, k);
        pre.lemma_wf_parts();
        cur.lemma_wf_parts();
        assert(pre.head(h));
        assert(cur.head(h));
        assert(cur.used(m.from@.0, m.from@.1));
        assert(pre.head(m.at@.0));
        assert(cur.used(m.at@.0, m.at@.1));
        cur.lemma_decode(h, m.from@.1);
        let idx = m.page as int / (cur.unit as int);
        if idx > h {
            assert(cur.cells@[idx] == (Cell::Tail { head: h as usize }));
        }
        assert forall|l: int| 0 <= l < cur.flights@.len() implies (#[trigger] cur.flights@[l]).from@ != m.from@
            && cur.flights@[l].to@ != m.at@ by {
            if l >= pre.flights@.len() {
                let j = l - pre.flights@.len();
                assert(cur.flights@[l] == flight_of(done[j]));
                assert(done[j] == ms[j]);
            } else {
                assert(cur.flights@[l] == pre.flights@[l]);
            }
        }
        cur.lemma_src_sub(h);
        assert(!cur.src_set(h).contains(m.from@.1)) by {
            if cur.src_set(h).contains(m.from@.1) {
                let l = choose|l: int| 0 <= l < cur.flights@.len() && #[trigger] cur.flights@[l].from@ == (h, m.from@.1);
            }
        }
        lemma_len_subset(cur.src_set(h).insert(m.from@.1), used_set(cur.run_of(h)));
        cur.lemma_run_facts(h);
        lemma_used_count(cur.run_of(h));
        let r = cur.run_of(h);
        cur.lemma_vac_terms(r.size, r.bytes);
        cur.lemma_count_terms();
        assert(vac_f(r.size, r.bytes)(cur.cells@[h]) == (if r.closing == 0 { r.slots - r.live } else { 0 }));
        let n = cur.cells@.len();
        assert(n * n <= MAX_CELLS * MAX_CELLS) by (nonlinear_arith)
            requires n <= MAX_CELLS;
    }

    /// A move `closed_one` may record in `cur`.
    pub open spec fn closed_ready(cur: Mirror, m: Move) -> bool {
        &&& cur.used(m.from@.0, m.from@.1)
        &&& cur.used(m.at@.0, m.at@.1)
        &&& m.page as int == cur.off(m.from@.0, m.from@.1)
        &&& m.to as int == cur.off(m.at@.0, m.at@.1)
        &&& forall|l: int| 0 <= l < cur.flights@.len() ==> (#[trigger] cur.flights@[l]).from@ != m.from@ && cur.flights@[l].to@ != m.at@
    }

    proof fn lemma_close_step(pre: Mirror, cur: Mirror, post: Mirror, ms: Seq<Move>, k: int)
        requires
            Self::close_inv(pre, cur, ms, k),
            k < ms.len(),
            Self::closed_one(cur, post, ms[k].from@.0, flight_of(ms[k])),
        ensures
            Self::close_inv(pre, post, ms, k + 1),
    {
        reveal(Mirror::close_inv);
        let m = ms[k];
        let h = m.from@.0;
        let done = ms.subrange(0, k);
        let next = ms.subrange(0, k + 1);
        assert(next.drop_last() =~= done);
        assert(next.last() == m);
        cur.lemma_wf_parts();
        Self::lemma_closed_one(cur, post, h, flight_of(m));
        assert(post.same_shape(cur));
        assert(cur.same_shape(post)) by {
            assert forall|i: int| #[trigger] cur.head(i) implies post.head(i) by {
                assert(cur.cells@[i] is Head);
            }
        }
        Self::lemma_shape_trans(pre, cur, post);
        Self::lemma_shape_trans(post, cur, pre);
        assert forall|i: int| #[trigger] pre.head(i) implies ({
            let (r, r2) = (pre.run_of(i), post.run_of(i));
            &&& r2.used == r.used
            &&& r2.live == r.live
            &&& r2.closing == r.closing + nfrom(next, i)
        }) by {
            assert(cur.head(i));
        }
        assert(post.flights@ =~= pre.flights@ + next.map_values(|m: Move| flight_of(m)));
    }

    proof fn lemma_close_done(pre: Mirror, cur: Mirror, ms: Seq<Move>)
        requires
            Self::close_inv(pre, cur, ms, ms.len() as int),
        ensures
            cur.wf(),
            cur.same_shape(pre),
            fseq(cur.cells@) == fseq(pre.cells@),
            forall|i: int| 0 <= i < pre.cells@.len() && nfrom(ms, i) == 0 ==> cur.cells@[i] == pre.cells@[i],
            forall|h: int| #[trigger] pre.head(h) ==> {
                let (r, r2) = (pre.run_of(h), cur.run_of(h));
                &&& r2.used == r.used
                &&& r2.live == r.live
                &&& r2.closing == r.closing + nfrom(ms, h)
            },
            cur.flights@ == pre.flights@ + ms.map_values(|m: Move| flight_of(m)),
            cur.classes_kept(pre),
            cur.classes@.len() == pre.classes@.len(),
            cur.unit == pre.unit,
            cur.end == pre.end,
            cur.unused == pre.unused,
    {
        reveal(Mirror::close_inv);
        assert(ms.subrange(0, ms.len() as int) =~= ms);
    }

    /// Records `moves`, which a migration chose, as in flight: the run of each source is closed
    /// until the base gave up one end of each of them (`release`).
    fn close(&mut self, moves: &Vec<Move>)
        requires
            old(self).wf(),
            old(self).movable(moves@),
        ensures
            final(self).wf(),
            final(self).same_shape(*old(self)),
            fseq(final(self).cells@) == fseq(old(self).cells@),
            forall|i: int| 0 <= i < old(self).cells@.len() && nfrom(moves@, i) == 0 ==> final(self).cells@[i] == old(self).cells@[i],
            forall|h: int| #[trigger] old(self).head(h) ==> {
                let (r, r2) = (old(self).run_of(h), final(self).run_of(h));
                &&& r2.used == r.used
                &&& r2.live == r.live
                &&& r2.closing == r.closing + nfrom(moves@, h)
            },
            final(self).flights@ == old(self).flights@ + moves@.map_values(|m: Move| flight_of(m)),
            final(self).classes_kept(*old(self)),
            final(self).classes@.len() == old(self).classes@.len(),
            final(self).unit == old(self).unit,
            final(self).end == old(self).end,
            final(self).unused == old(self).unused,
    {
        let ghost pre = *self;
        proof {
            Self::lemma_close_start(pre, moves@);
        }
        let mut k: usize = 0;
        while k < moves.len()
            invariant
                Self::close_inv(pre, *self, moves@, k as int),
                k <= moves@.len(),
            decreases moves@.len() - k,
        {
            let ghost before = *self;
            let ghost h = moves@[k as int].from@.0;
            proof {
                Self::lemma_close_ready(pre, before, moves@, k as int);
                reveal(Mirror::close_inv);
            }
            let index = (moves[k].page / self.unit) as usize;
            let head = match self.run(index) {
                Some(head) => head,
                None => {
                    proof {
                        assert(false);
                    }
                    k += 1;
                    continue;
                },
            };
            let mut cell = Cell::Free;
            self.cells.set_and_swap(head, &mut cell);
            let mut run = match cell {
                Cell::Head(run) => run,
                _ => vstd::pervasive::unreached(),
            };
            run.closing = run.closing + 1;
            let first = run.closing == 1;
            let class = run.class;
            let vacant = run.slots - run.live;
            let span = run.span;
            self.cells.set(head, Cell::Head(run));
            if first {
                let total = self.classes[class].vacant - vacant as u64;
                self.set_vacant(class, total);
                self.closing = self.closing + span;
            }
            let flight = Flight { source: moves[k].page, destination: moves[k].to, from: moves[k].from, to: moves[k].at };
            self.flights.push(flight);
            proof {
                assert(flight == flight_of(moves@[k as int]));
                assert(self.cells@ =~= before.cells@.update(h, self.cells@[h]));
                assert(Self::closed_one(before, *self, h, flight));
                Self::lemma_close_step(pre, before, *self, moves@, k as int);
            }
            k += 1;
        }
        proof {
            Self::lemma_close_done(pre, *self, moves@);
        }
    }
}


/// A run `compact` may empty for pages of `size`-byte slots holding `bytes`: a one-cell run of
/// another size, open, holding pages.
pub open spec fn cand(m: Mirror, h: int, size: u64, bytes: u64) -> bool {
    &&& m.head(h)
    &&& m.run_of(h).span == 1
    &&& m.run_of(h).closing == 0
    &&& m.run_of(h).live > 0
    &&& !(m.run_of(h).size == size && m.run_of(h).bytes == bytes)
}

/// S6: a move `compact` chose, as `c0` was before it and `cur` is after: its source held a page
/// in a one-cell run now closed, its destination was vacant and now holds the page, in another
/// run of the same slot size and page bytes.
pub open spec fn move_ok(c0: Mirror, cur: Mirror, m: Move) -> bool {
    &&& !c0.used(m.at@.0, m.at@.1)
    &&& cur.used(m.from@.0, m.from@.1)
    &&& cur.used(m.at@.0, m.at@.1)
    &&& cur.run_of(m.from@.0).closing > 0
    &&& cur.run_of(m.from@.0).span == 1
    &&& m.at@.0 != m.from@.0
    &&& cur.run_of(m.at@.0).size == cur.run_of(m.from@.0).size
    &&& cur.run_of(m.at@.0).bytes == cur.run_of(m.from@.0).bytes
    &&& m.bytes == cur.run_of(m.from@.0).bytes
    &&& m.page as int == cur.off(m.from@.0, m.from@.1)
    &&& m.to as int == cur.off(m.at@.0, m.at@.1)
}

impl Mirror {
    /// What `compact` has done after judging the first `k` candidates.
    #[verifier::opaque]
    pub open spec fn compact_inv(
        c0: Mirror,
        cur: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    ) -> bool {
        &&& c0.wf()
        &&& cur.wf()
        &&& cur.same_shape(c0)
        &&& c0.same_shape(cur)
        &&& fseq(cur.cells@) == fseq(c0.cells@)
        &&& cur.unused == c0.unused
        &&& cur.unit == c0.unit
        &&& cur.end == c0.end
        &&& cur.classes@.len() == c0.classes@.len()
        &&& cur.classes_kept(c0)
        &&& forall|j: int| 0 <= j < cands.len() ==> cand(c0, (#[trigger] cands[j]).1 as int, size, bytes)
        &&& forall|i: int, j: int| 0 <= i < j < cands.len() ==> (#[trigger] cands[i]).1 < (#[trigger] cands[j]).1
        &&& forall|h: int| #[trigger] cand(c0, h, size, bytes) ==> exists|j: int| 0 <= j < cands.len() && (#[trigger] cands[j]).1 == h
        &&& 0 <= k <= cands.len()
        &&& 0 <= closed <= budget
        &&& forall|h: int, s: int| c0.used(h, s) ==> cur.used(h, s)
        &&& forall|h: int| #[trigger] c0.head(h) ==> cur.run_of(h).closing >= c0.run_of(h).closing
        &&& forall|h: int| #[trigger] c0.head(h) && cur.run_of(h).closing != c0.run_of(h).closing ==> exists|j: int| 0 <= j < k && (#[trigger] cands[j]).1 == h
        &&& forall|h: int| #[trigger] c0.head(h) && c0.run_of(h).closing == 0 && cur.run_of(h).closing > 0 ==> cur.run_of(h).closing == cur.run_of(h).live
        &&& forall|j: int| 0 <= j < k ==> {
            let h = (#[trigger] cands[j]).1 as int;
            cur.run_of(h).closing > 0 || cur.classes@[cur.run_of(h).class as int].vacant < cur.run_of(h).slots
        }
        &&& cur.flights@ == c0.flights@ + moves.map_values(|m: Move| flight_of(m))
        &&& forall|t: int| 0 <= t < moves.len() ==> move_ok(c0, cur, #[trigger] moves[t])
    }

    /// What the pages of the run at `r` have done after the first `i` found slots elsewhere.
    #[verifier::opaque]
    pub open spec fn fill_inv(it: Mirror, cur: Mirror, r: int, pages: Seq<(Page, u64)>, chosen: Seq<Move>, i: int) -> bool {
        let run = it.run_of(r);
        &&& it.wf()
        &&& cur.wf()
        &&& cur.same_shape(it)
        &&& it.same_shape(cur)
        &&& fseq(cur.cells@) == fseq(it.cells@)
        &&& cur.unused == it.unused
        &&& cur.unit == it.unit
        &&& cur.end == it.end
        &&& cur.flights@ == it.flights@
        &&& cur.classes@.len() == it.classes@.len()
        &&& cur.classes_kept(it)
        &&& it.head(r)
        &&& run.span == 1
        &&& run.closing == 0
        &&& cur.cells@[r] == it.cells@[r]
        &&& forall|h: int| #[trigger] it.head(h) && it.run_of(h).closing > 0 ==> cur.cells@[h] == it.cells@[h]
        &&& forall|sz: u64, by: u64| #[trigger] sum(cur.cells@, vac_f(sz, by)) == sum(it.cells@, vac_f(sz, by))
            - (if sz == run.size && by == run.bytes { i } else { 0int })
        &&& sum(it.cells@, vac_f(run.size, run.bytes)) >= run.slots
        &&& forall|h: int| #[trigger] it.head(h) ==> cur.run_of(h).closing == it.run_of(h).closing
        &&& forall|h: int, s: int| it.used(h, s) ==> cur.used(h, s)
        &&& pages.len() == run.live
        &&& forall|t: int| 0 <= t < pages.len() ==> {
            let (p, size) = #[trigger] pages[t];
            &&& p.at@.0 == r
            &&& it.used(r, p.at@.1)
            &&& p.offset == it.off(r, p.at@.1)
            &&& p.bytes == run.bytes
            &&& size == run.size
        }
        &&& forall|t: int, u: int| 0 <= t < pages.len() && 0 <= u < pages.len() && t != u ==> (#[trigger] pages[t]).0.at@ != (#[trigger] pages[u]).0.at@
        &&& 0 <= i <= pages.len()
        &&& chosen.len() == i
        &&& forall|t: int| 0 <= t < i ==> {
            let m = #[trigger] chosen[t];
            &&& m.from@ == pages[t].0.at@
            &&& m.page == pages[t].0.offset
            &&& m.bytes == pages[t].0.bytes
            &&& cur.used(m.at@.0, m.at@.1)
            &&& !it.used(m.at@.0, m.at@.1)
            &&& m.at@.0 != r
            &&& cur.run_of(m.at@.0).size == run.size
            &&& cur.run_of(m.at@.0).bytes == run.bytes
            &&& m.to as int == cur.off(m.at@.0, m.at@.1)
        }
        &&& forall|t: int, u: int| 0 <= t < i && 0 <= u < i && t != u ==> (#[trigger] chosen[t]).at@ != (#[trigger] chosen[u]).at@
    }

    /// The pages `pages_in` lists of a one-cell run are as many as its live slots.
    proof fn lemma_pages_count(m: Mirror, r: int, pages: Seq<(Page, u64)>)
        requires
            m.wf_core(),
            m.head(r),
            forall|i: int| 0 <= i < pages.len() ==> {
                let (p, size) = #[trigger] pages[i];
                let (h, s) = p.at@;
                &&& m.used(h, s)
                &&& r <= h < r + 1
            },
            forall|i: int, j: int| 0 <= i < pages.len() && 0 <= j < pages.len() && i != j ==> (#[trigger] pages[i]).0.at@ != (#[trigger] pages[j]).0.at@,
            forall|h: int, s: int| r <= h < r + 1 && #[trigger] m.used(h, s) ==> exists|i: int| 0 <= i < pages.len() && (#[trigger] pages[i]).0.at@ == (h, s),
        ensures
            pages.len() == m.run_of(r).live,
    {
        m.lemma_run_facts(r);
        let ss = pages.map_values(|e: (Page, u64)| e.0.at@.1);
        assert(ss.no_duplicates()) by {
            assert forall|i: int, j: int| 0 <= i < ss.len() && 0 <= j < ss.len() && i != j implies ss[i] != ss[j] by {
                assert(pages[i].0.at@ != pages[j].0.at@);
            }
        }
        ss.unique_seq_to_set();
        assert(ss.to_set() =~= used_set(m.run_of(r))) by {
            assert forall|s: int| ss.to_set().contains(s) implies used_set(m.run_of(r)).contains(s) by {
                let i = choose|i: int| 0 <= i < ss.len() && ss[i] == s;
                assert(m.used(pages[i].0.at@.0, pages[i].0.at@.1));
            }
            assert forall|s: int| used_set(m.run_of(r)).contains(s) implies ss.to_set().contains(s) by {
                assert(m.used(r, s));
                let i = choose|i: int| 0 <= i < pages.len() && (#[trigger] pages[i]).0.at@ == (r, s);
                assert(ss[i] == s);
            }
        }
    }
}


pub proof fn lemma_nfrom_all(ms: Seq<Move>, r: int, h: int)
    requires
        forall|t: int| 0 <= t < ms.len() ==> (#[trigger] ms[t]).from@.0 == r,
    ensures
        nfrom(ms, h) == (if h == r { ms.len() as int } else { 0int }),
    decreases ms.len(),
{
    if ms.len() > 0 {
        let t = ms.drop_last();
        assert forall|u: int| 0 <= u < t.len() implies (#[trigger] t[u]).from@.0 == r by {
            assert(t[u] == ms[u]);
        }
        lemma_nfrom_all(t, r, h);
    }
}

impl Mirror {
    proof fn lemma_compact_start(c0: Mirror, cands: Seq<(u32, usize)>, size: u64, bytes: u64, budget: int)
        requires
            c0.wf(),
            0 <= budget,
            forall|j: int| 0 <= j < cands.len() ==> cand(c0, (#[trigger] cands[j]).1 as int, size, bytes),
            forall|i: int, j: int| 0 <= i < j < cands.len() ==> (#[trigger] cands[i]).1 < (#[trigger] cands[j]).1,
            forall|h: int| #[trigger] cand(c0, h, size, bytes) ==> exists|j: int| 0 <= j < cands.len() && (#[trigger] cands[j]).1 == h,
        ensures
            Self::compact_inv(c0, c0, cands, Seq::empty(), 0, 0, size, bytes, budget),
    {
        reveal(Mirror::compact_inv);
        c0.lemma_wf_parts();
        assert(c0.same_shape(c0));
        assert(Seq::<Move>::empty().map_values(|m: Move| flight_of(m)) =~= Seq::<Flight>::empty());
        assert(c0.flights@ + Seq::<Flight>::empty() =~= c0.flights@);
    }

    /// The next candidate is still a one-cell open run holding pages, with its class's counts.
    proof fn lemma_compact_ready(
        c0: Mirror,
        cur: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::compact_inv(c0, cur, cands, moves, k, closed, size, bytes, budget),
            k < cands.len(),
        ensures
            cur.wf(),
            closed <= budget,
            cur.head(cands[k].1 as int),
            cur.run_of(cands[k].1 as int).span == 1,
            cur.run_of(cands[k].1 as int).closing == 0,
            cur.run_of(cands[k].1 as int).live > 0,
            cands[k].1 + 1 <= cur.cells@.len(),
            cur.run_of(cands[k].1 as int).class < cur.classes@.len(),
            ({
                let r = cur.run_of(cands[k].1 as int);
                cur.classes@[r.class as int].vacant as int == sum(cur.cells@, vac_f(r.size, r.bytes))
            }),
    {
        reveal(Mirror::compact_inv);
        let h = cands[k].1 as int;
        assert(cand(c0, h, size, bytes));
        assert(c0.head(h));
        assert(cur.head(h)) by {
            assert(c0.cells@[h] is Head);
        }
        if cur.run_of(h).closing != c0.run_of(h).closing {
            let j = choose|j: int| 0 <= j < k && (#[trigger] cands[j]).1 == h;
            assert(cands[j].1 < cands[k].1);
        }
        cur.lemma_run_facts(h);
        cur.lemma_wf_parts();
    }

    proof fn lemma_compact_skip(
        c0: Mirror,
        cur: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::compact_inv(c0, cur, cands, moves, k, closed, size, bytes, budget),
            k < cands.len(),
            cur.head(cands[k].1 as int),
            cur.classes@[cur.run_of(cands[k].1 as int).class as int].vacant < cur.run_of(cands[k].1 as int).slots,
        ensures
            Self::compact_inv(c0, cur, cands, moves, k + 1, closed, size, bytes, budget),
    {
        reveal(Mirror::compact_inv);
        assert forall|h: int| #[trigger] c0.head(h) && cur.run_of(h).closing != c0.run_of(h).closing implies exists|j: int| 0 <= j < k + 1 && (#[trigger] cands[j]).1 == h by {
            let j = choose|j: int| 0 <= j < k && (#[trigger] cands[j]).1 == h;
        }
    }

    proof fn lemma_fill_start(it: Mirror, r: int, pages: Seq<(Page, u64)>)
        requires
            it.wf(),
            it.head(r),
            it.run_of(r).span == 1,
            it.run_of(r).closing == 0,
            it.run_of(r).class < it.classes@.len(),
            it.classes@[it.run_of(r).class as int].vacant as int == sum(it.cells@, vac_f(it.run_of(r).size, it.run_of(r).bytes)),
            it.classes@[it.run_of(r).class as int].vacant >= it.run_of(r).slots,
            forall|i: int| 0 <= i < pages.len() ==> {
                let (p, size) = #[trigger] pages[i];
                let (h, s) = p.at@;
                &&& it.used(h, s)
                &&& r <= h < r + 1
                &&& p.offset == it.off(h, s)
                &&& p.bytes == it.run_of(h).bytes
                &&& size == it.run_of(h).size
            },
            forall|i: int, j: int| 0 <= i < pages.len() && 0 <= j < pages.len() && i != j ==> (#[trigger] pages[i]).0.at@ != (#[trigger] pages[j]).0.at@,
            forall|h: int, s: int| r <= h < r + 1 && #[trigger] it.used(h, s) ==> exists|i: int| 0 <= i < pages.len() && (#[trigger] pages[i]).0.at@ == (h, s),
        ensures
            Self::fill_inv(it, it, r, pages, Seq::empty(), 0),
    {
        reveal(Mirror::fill_inv);
        Self::lemma_pages_count(it, r, pages);
        assert(it.same_shape(it));
        assert forall|t: int| 0 <= t < pages.len() implies ({
            let (p, size) = #[trigger] pages[t];
            &&& p.at@.0 == r
            &&& it.used(r, p.at@.1)
            &&& p.offset == it.off(r, p.at@.1)
            &&& p.bytes == it.run_of(r).bytes
            &&& size == it.run_of(r).size
        }) by {
            let (p, size) = pages[t];
        }
    }

    /// Another open run of the size has a vacant slot for the next page.
    proof fn lemma_fill_ready(it: Mirror, cur: Mirror, r: int, pages: Seq<(Page, u64)>, chosen: Seq<Move>, i: int)
        requires
            Self::fill_inv(it, cur, r, pages, chosen, i),
            i < pages.len(),
        ensures
            cur.wf(),
            pages[i].1 == it.run_of(r).size,
            pages[i].0.bytes == it.run_of(r).bytes,
            0 < it.run_of(r).bytes <= it.run_of(r).size <= MAX_PAGE,
            slots_of(it.run_of(r).size, cur.unit) <= u32::MAX,
            r + 1 <= cur.cells@.len(),
            exists|g: int| #[trigger] cur.open_vacant(g, it.run_of(r).size, it.run_of(r).bytes, r, r + 1),
    {
        reveal(Mirror::fill_inv);
        let run = it.run_of(r);
        let f = vac_f(run.size, run.bytes);
        it.lemma_run_facts(r);
        it.lemma_facts();
        lemma_used_count(run);
        let c = run.class as int;
        assert(class_ok(it.classes@[c], it.unit as int));
        assert(cur.head(r)) by {
            assert(it.cells@[r] is Head);
        }
        // The vacant slots outside the run: those of its class less its own.
        assert(f(cur.cells@[r]) == run.slots - run.live);
        cur.lemma_vac_terms(run.size, run.bytes);
        let g = lemma_sum_witness(cur.cells@, f, r);
        assert(cur.head(g));
        cur.lemma_run_facts(g);
        let cg = cur.run_of(g).class as int;
        cur.lemma_facts();
        assert(cur.classes@[cg].size == run.size && cur.classes@[cg].bytes == run.bytes);
        if cg != c {
            assert(cur.classes@[c].size == run.size && cur.classes@[c].bytes == run.bytes);
        }
        lemma_used_count(cur.run_of(g));
        assert(cur.open_vacant(g, run.size, run.bytes, r, r + 1));
    }

    proof fn lemma_fill_step(
        it: Mirror,
        cur: Mirror,
        post: Mirror,
        r: int,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        i: int,
        m: Move,
        h: int,
        s: int,
    )
        requires
            Self::fill_inv(it, cur, r, pages, chosen, i),
            i < pages.len(),
            post.wf(),
            post.classes_kept(cur),
            post.classes@.len() == cur.classes@.len(),
            post.flights@ == cur.flights@,
            post.unit == cur.unit,
            post.end == cur.end,
            forall|h: int, s: int| cur.used(h, s) ==> post.used(h, s),
            forall|h: int| #[trigger] cur.head(h) ==> post.head(h) && post.run_of(h).closing == cur.run_of(h).closing,
            post.same_shape(cur),
            post.unused == cur.unused,
            forall|sz: u64, by: u64| #[trigger] sum(post.cells@, vac_f(sz, by)) == sum(cur.cells@, vac_f(sz, by))
                - (if sz == it.run_of(r).size && by == it.run_of(r).bytes { 1int } else { 0int }),
            Self::took(cur, post, h, s, m.to as int, it.run_of(r).size, it.run_of(r).bytes, r, r + 1),
            m.page == pages[i].0.offset,
            m.bytes == pages[i].0.bytes,
            m.from@ == pages[i].0.at@,
            m.at@ == (h, s),
        ensures
            Self::fill_inv(it, post, r, pages, chosen.push(m), i + 1),
    {
        reveal(Mirror::fill_inv);
        let run = it.run_of(r);
        let next = chosen.push(m);
        cur.lemma_facts();
        post.lemma_facts();
        Self::lemma_shape_trans(post, cur, it);
        assert(cur.same_shape(post)) by {
            assert forall|j: int| #[trigger] cur.head(j) implies post.head(j) by {}
        }
        Self::lemma_shape_trans(it, cur, post);
        assert(fseq(post.cells@) =~= fseq(cur.cells@)) by {
            assert forall|j: int| 0 <= j < post.cells@.len() implies fseq(post.cells@)[j] == fseq(cur.cells@)[j] by {
                assert(post.cells@[j] is Head <==> cur.cells@[j] is Head);
                if !(cur.cells@[j] is Head) {
                    assert(cur.cells@[j] == post.cells@[j]);
                }
            }
        }
        // The slot taken lies in a one-cell open run apart from `r`, so `r` and every closed run
        // are as they were.
        assert(post.head(h));
        assert(cur.head(h)) by {
            assert(post.cells@[h] is Head);
        }
        assert(post.run_of(h).span == cur.run_of(h).span);
        assert(cur.cells@[r] == it.cells@[r]);
        assert(post.cells@[r] == cur.cells@[r]) by {
            assert(!(h <= r < h + post.run_of(h).span));
        }
        post.lemma_wf_parts();
        assert forall|g: int| #[trigger] it.head(g) && it.run_of(g).closing > 0 implies post.cells@[g] == it.cells@[g] by {
            assert(cur.cells@[g] == it.cells@[g]);
            assert(cur.head(g)) by {
                assert(it.cells@[g] is Head);
            }
            assert(post.head(g));
            if g == h {
                assert(post.run_of(h).closing == cur.run_of(h).closing);
            } else if h < g < h + post.run_of(h).span {
                assert(post.cells@[g] == (Cell::Tail { head: h as usize }));
            }
        }
        assert forall|g: int| #[trigger] it.head(g) implies post.run_of(g).closing == it.run_of(g).closing by {
            assert(cur.head(g)) by {
                assert(it.cells@[g] is Head);
            }
        }
        assert forall|t: int| 0 <= t < i + 1 implies ({
            let mm = #[trigger] next[t];
            &&& mm.from@ == pages[t].0.at@
            &&& mm.page == pages[t].0.offset
            &&& mm.bytes == pages[t].0.bytes
            &&& post.used(mm.at@.0, mm.at@.1)
            &&& !it.used(mm.at@.0, mm.at@.1)
            &&& mm.at@.0 != r
            &&& post.run_of(mm.at@.0).size == run.size
            &&& post.run_of(mm.at@.0).bytes == run.bytes
            &&& mm.to as int == post.off(mm.at@.0, mm.at@.1)
        }) by {
            if t < i {
                let mm = chosen[t];
                assert(next[t] == mm);
                assert(cur.used(mm.at@.0, mm.at@.1));
                assert(cur.head(mm.at@.0));
            } else {
                assert(next[t] == m);
                if it.used(h, s) {
                    assert(cur.used(h, s));
                }
                assert(outside(h, post.run_of(h).span as int, r, r + 1));
            }
        }
        assert forall|t: int, u: int| 0 <= t < i + 1 && 0 <= u < i + 1 && t != u implies (#[trigger] next[t]).at@ != (#[trigger] next[u]).at@ by {
            if t == i {
                assert(cur.used(next[u].at@.0, next[u].at@.1));
            } else if u == i {
                assert(cur.used(next[t].at@.0, next[t].at@.1));
            }
        }
    }

    proof fn lemma_fill_done(it: Mirror, cur: Mirror, r: int, pages: Seq<(Page, u64)>, chosen: Seq<Move>)
        requires
            Self::fill_inv(it, cur, r, pages, chosen, pages.len() as int),
        ensures
            cur.wf(),
            cur.movable(chosen),
            chosen.len() == it.run_of(r).live,
            forall|t: int| 0 <= t < chosen.len() ==> (#[trigger] chosen[t]).from@.0 == r,
    {
        reveal(Mirror::fill_inv);
        cur.lemma_wf_parts();
        it.lemma_wf_parts();
        assert(cur.head(r)) by {
            assert(it.cells@[r] is Head);
        }
        // The run has no move in flight: its `closing` is zero.
        assert(cur.src_set(r) =~= Set::empty()) by {
            vstd::set_lib::lemma_set_empty_equivalency_len(cur.src_set(r));
        }
        assert forall|t: int| 0 <= t < chosen.len() implies ({
            let m = #[trigger] chosen[t];
            &&& cur.used(m.from@.0, m.from@.1)
            &&& cur.used(m.at@.0, m.at@.1)
            &&& m.page as int == cur.off(m.from@.0, m.from@.1)
            &&& m.to as int == cur.off(m.at@.0, m.at@.1)
        }) by {
            let (p, size) = pages[t];
            assert(it.used(r, p.at@.1));
        }
        assert forall|t: int, l: int| 0 <= t < chosen.len() && 0 <= l < cur.flights@.len() implies (#[trigger] chosen[t]).from@
            != (#[trigger] cur.flights@[l]).from@ && chosen[t].at@ != cur.flights@[l].to@ by {
            let f = cur.flights@[l];
            let m = chosen[t];
            assert(it.flights@[l] == f);
            assert(it.used(f.to@.0, f.to@.1));
            if f.from@ == m.from@ {
                assert(cur.src_set(r).contains(m.from@.1));
            }
        }
        assert forall|t: int, u: int| 0 <= t < chosen.len() && 0 <= u < chosen.len() && t != u implies (#[trigger] chosen[t]).from@
            != (#[trigger] chosen[u]).from@ && chosen[t].at@ != chosen[u].at@ by {
            assert(pages[t].0.at@ != pages[u].0.at@);
        }
    }
}


impl Mirror {
    /// `compact` emptied the candidate `k`: from `cur`, its pages found slots elsewhere (`mid`,
    /// as `fill_inv` states), and `close` recorded their moves (`post`).
    #[verifier::opaque]
    pub open spec fn stepped(
        c0: Mirror,
        cur: Mirror,
        mid: Mirror,
        post: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    ) -> bool {
        let r = cands[k].1 as int;
        &&& Self::compact_inv(c0, cur, cands, moves, k, closed, size, bytes, budget)
        &&& 0 <= k < cands.len()
        &&& closed < budget
        &&& cur.head(r)
        &&& cur.run_of(r).closing == 0
        &&& cur.run_of(r).live > 0
        &&& Self::fill_inv(cur, mid, r, pages, chosen, pages.len() as int)
        &&& chosen.len() == cur.run_of(r).live
        &&& forall|t: int| 0 <= t < chosen.len() ==> (#[trigger] chosen[t]).from@.0 == r
        &&& post.wf()
        &&& post.same_shape(mid)
        &&& fseq(post.cells@) == fseq(mid.cells@)
        &&& forall|i: int| 0 <= i < mid.cells@.len() && nfrom(chosen, i) == 0 ==> post.cells@[i] == mid.cells@[i]
        &&& forall|h: int| #[trigger] mid.head(h) ==> {
            let (a, b) = (mid.run_of(h), post.run_of(h));
            &&& b.used == a.used
            &&& b.live == a.live
            &&& b.closing == a.closing + nfrom(chosen, h)
        }
        &&& post.flights@ == mid.flights@ + chosen.map_values(|m: Move| flight_of(m))
        &&& post.classes_kept(mid)
        &&& post.classes@.len() == mid.classes@.len()
        &&& post.unit == mid.unit
        &&& post.end == mid.end
        &&& post.unused == mid.unused
    }

    /// The cells after the step: the candidate's run is closed with every page moving, and every
    /// other run keeps its `closing`.
    proof fn lemma_step_cells(
        c0: Mirror,
        cur: Mirror,
        mid: Mirror,
        post: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::stepped(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget),
        ensures
            ({
                let r = cands[k].1 as int;
                &&& c0.wf()
                &&& cur.wf()
                &&& mid.wf()
                &&& post.wf()
                &&& post.same_shape(c0)
                &&& c0.same_shape(post)
                &&& post.same_shape(cur)
                &&& fseq(post.cells@) == fseq(c0.cells@)
                &&& post.unused == c0.unused
                &&& post.unit == c0.unit
                &&& post.end == c0.end
                &&& post.classes@.len() == c0.classes@.len()
                &&& post.classes_kept(c0)
                &&& post.classes_kept(cur)
                &&& post.classes@.len() == cur.classes@.len()
                &&& forall|h: int, s: int| cur.used(h, s) ==> post.used(h, s)
                &&& forall|h: int, s: int| mid.used(h, s) ==> post.used(h, s)
                &&& forall|h: int| #[trigger] c0.head(h) ==> cur.head(h) && mid.head(h) && post.head(h)
                &&& post.head(r)
                &&& post.run_of(r).closing == post.run_of(r).live
                &&& post.run_of(r).live == cur.run_of(r).live
                &&& forall|h: int| #[trigger] cur.head(h) && h != r ==> post.run_of(h).closing == cur.run_of(h).closing
                &&& forall|h: int| #[trigger] cur.head(h) && cur.run_of(h).closing > 0 ==> post.cells@[h] == cur.cells@[h]
                &&& post.cells@ == mid.cells@.update(r, Cell::Head(post.run_of(r)))
                &&& mid.cells@[r] == cur.cells@[r]
            }),
    {
        reveal(Mirror::stepped);
        reveal(Mirror::compact_inv);
        reveal(Mirror::fill_inv);
        let r = cands[k].1 as int;
        assert forall|h: int| nfrom(chosen, h) == (if h == r { chosen.len() as int } else { 0int }) by {
            lemma_nfrom_all(chosen, r, h);
        }
        assert(mid.same_shape(post)) by {
            assert forall|i: int| 0 <= i < mid.cells@.len() implies ((#[trigger] mid.cells@[i]) is Head <==> post.cells@[i] is Head) by {
                assert(post.cells@[i] is Head <==> mid.cells@[i] is Head);
            }
            assert forall|i: int| #[trigger] mid.head(i) implies post.head(i) by {
                assert(mid.cells@[i] is Head);
            }
        }
        Self::lemma_shape_trans(post, mid, cur);
        Self::lemma_shape_trans(cur, mid, post);
        Self::lemma_shape_trans(post, cur, c0);
        Self::lemma_shape_trans(c0, cur, post);
        assert forall|h: int| #[trigger] c0.head(h) implies cur.head(h) && mid.head(h) && post.head(h) by {
            assert(c0.cells@[h] is Head);
            assert(cur.cells@[h] is Head);
            assert(mid.cells@[h] is Head);
        }
        assert(mid.head(r)) by {
            assert(cur.cells@[r] is Head);
        }
        assert(post.head(r)) by {
            assert(mid.cells@[r] is Head);
        }
        assert forall|h: int, s: int| mid.used(h, s) implies post.used(h, s) by {
            assert(mid.cells@[h] is Head);
        }
        assert forall|h: int| #[trigger] cur.head(h) && h != r implies post.run_of(h).closing == cur.run_of(h).closing by {
            assert(cur.cells@[h] is Head);
            assert(mid.head(h));
            assert(nfrom(chosen, h) == 0);
            assert(mid.run_of(h).closing == cur.run_of(h).closing);
        }
        assert forall|h: int| #[trigger] cur.head(h) && cur.run_of(h).closing > 0 implies post.cells@[h] == cur.cells@[h] by {
            assert(h != r);
            assert(nfrom(chosen, h) == 0);
            assert(post.cells@[h] == mid.cells@[h]);
            assert(mid.cells@[h] == cur.cells@[h]);
        }
        assert forall|i: int| 0 <= i < post.cells@.len() implies post.cells@[i] == mid.cells@.update(r, Cell::Head(post.run_of(r)))[i] by {
            if i != r {
                assert(nfrom(chosen, i) == 0);
            }
        }
        assert(post.cells@ =~= mid.cells@.update(r, Cell::Head(post.run_of(r))));
    }

    /// After the step, the runs whose `closing` changed since `c0` are the first `k + 1`
    /// candidates, each with every page moving.
    proof fn lemma_step_runs(
        c0: Mirror,
        cur: Mirror,
        mid: Mirror,
        post: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::stepped(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget),
        ensures
            forall|h: int| #[trigger] c0.head(h) ==> post.run_of(h).closing >= c0.run_of(h).closing,
            forall|h: int| #[trigger] c0.head(h) && post.run_of(h).closing != c0.run_of(h).closing ==> exists|j: int| 0 <= j < k + 1 && (#[trigger] cands[j]).1 == h,
            forall|h: int| #[trigger] c0.head(h) && c0.run_of(h).closing == 0 && post.run_of(h).closing > 0 ==> post.run_of(h).closing == post.run_of(h).live,
    {
        Self::lemma_step_cells(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        reveal(Mirror::stepped);
        reveal(Mirror::compact_inv);
        let r = cands[k].1 as int;
        assert forall|h: int| #[trigger] c0.head(h) implies post.run_of(h).closing >= c0.run_of(h).closing by {
            assert(cur.head(h));
        }
        assert forall|h: int| #[trigger] c0.head(h) && post.run_of(h).closing != c0.run_of(h).closing implies exists|j: int| 0 <= j < k + 1 && (#[trigger] cands[j]).1 == h by {
            assert(cur.head(h));
            if h != r {
                let j = choose|j: int| 0 <= j < k && (#[trigger] cands[j]).1 == h;
                assert(cands[j].1 == h);
            } else {
                assert(cands[k].1 == h);
            }
        }
        assert forall|h: int| #[trigger] c0.head(h) && c0.run_of(h).closing == 0 && post.run_of(h).closing > 0 implies post.run_of(h).closing == post.run_of(h).live by {
            assert(cur.head(h));
            if h != r {
                assert(cur.run_of(h).closing > 0);
                assert(post.cells@[h] == cur.cells@[h]);
            }
        }
    }

    /// After the step, each of the first `k + 1` candidates is closed or its class's vacant slots
    /// fill no run: vacant slots only fell.
    proof fn lemma_step_vacant(
        c0: Mirror,
        cur: Mirror,
        mid: Mirror,
        post: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::stepped(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget),
        ensures
            forall|j: int| 0 <= j < k + 1 ==> {
                let h = (#[trigger] cands[j]).1 as int;
                post.run_of(h).closing > 0 || post.classes@[post.run_of(h).class as int].vacant < post.run_of(h).slots
            },
    {
        Self::lemma_step_cells(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        reveal(Mirror::stepped);
        let r = cands[k].1 as int;
        let rr = post.run_of(r);
        assert(Self::fill_inv(cur, mid, r, pages, chosen, pages.len() as int));
        assert forall|sz: u64, by: u64| #[trigger] sum(post.cells@, vac_f(sz, by)) <= sum(cur.cells@, vac_f(sz, by)) by {
            reveal(Mirror::fill_inv);
            lemma_sum_update(mid.cells@, r, Cell::Head(rr), vac_f(sz, by));
            assert(sum(mid.cells@, vac_f(sz, by)) <= sum(cur.cells@, vac_f(sz, by)));
            assert(vac_f(sz, by)(Cell::Head(rr)) == 0);
            mid.lemma_vac_terms(sz, by);
            reveal(Mirror::wf_core);
        }
        assert(Self::compact_inv(c0, cur, cands, moves, k, closed, size, bytes, budget));
        reveal(Mirror::compact_inv);
        post.lemma_wf_parts();
        cur.lemma_wf_parts();
        assert forall|j: int| 0 <= j < k + 1 implies ({
            let h = (#[trigger] cands[j]).1 as int;
            post.run_of(h).closing > 0 || post.classes@[post.run_of(h).class as int].vacant < post.run_of(h).slots
        }) by {
            let h = cands[j].1 as int;
            assert(cand(c0, h, size, bytes));
            assert(cur.head(h) && post.head(h));
            if j < k && h != r && post.run_of(h).closing == 0 {
                cur.lemma_run_facts(h);
                let c = cur.run_of(h).class as int;
                let kc = cur.classes@[c];
                assert(post.classes@[c].size == kc.size && post.classes@[c].bytes == kc.bytes);
                assert(sum(post.cells@, vac_f(kc.size, kc.bytes)) <= sum(cur.cells@, vac_f(kc.size, kc.bytes)));
            }
        }
    }

    /// After the step, the moves recorded are `moves` and the candidate's, all legal.
    proof fn lemma_step_moves(
        c0: Mirror,
        cur: Mirror,
        mid: Mirror,
        post: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::stepped(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget),
        ensures
            post.flights@ == c0.flights@ + (moves + chosen).map_values(|m: Move| flight_of(m)),
            forall|t: int| 0 <= t < (moves + chosen).len() ==> move_ok(c0, post, #[trigger] (moves + chosen)[t]),
    {
        Self::lemma_step_cells(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        reveal(Mirror::stepped);
        reveal(Mirror::compact_inv);
        reveal(Mirror::fill_inv);
        let r = cands[k].1 as int;
        assert((moves + chosen).map_values(|m: Move| flight_of(m)) =~= moves.map_values(|m: Move| flight_of(m)) + chosen.map_values(|m: Move| flight_of(m)));
        assert(post.flights@ =~= c0.flights@ + (moves + chosen).map_values(|m: Move| flight_of(m)));
        assert forall|t: int| 0 <= t < (moves + chosen).len() implies move_ok(c0, post, #[trigger] (moves + chosen)[t]) by {
            let m = (moves + chosen)[t];
            if t < moves.len() {
                assert(m == moves[t]);
                assert(move_ok(c0, cur, m));
                assert(cur.head(m.from@.0) && cur.run_of(m.from@.0).closing > 0);
                assert(post.cells@[m.from@.0] == cur.cells@[m.from@.0]);
                assert(post.used(m.at@.0, m.at@.1));
            } else {
                let u = t - moves.len();
                assert(m == chosen[u]);
                let (p, sz) = pages[u];
                assert(cur.used(r, p.at@.1));
                assert(post.used(r, p.at@.1));
                assert(post.used(m.at@.0, m.at@.1));
                assert(post.head(m.at@.0));
                assert(m.at@.0 != r);
            }
        }
    }

    /// The state after `compact` emptied the candidate `k` (`stepped`).
    proof fn lemma_compact_step(
        c0: Mirror,
        cur: Mirror,
        mid: Mirror,
        post: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        pages: Seq<(Page, u64)>,
        chosen: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::stepped(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget),
        ensures
            Self::compact_inv(c0, post, cands, moves + chosen, k + 1, closed + 1, size, bytes, budget),
    {
        Self::lemma_step_cells(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        Self::lemma_step_runs(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        Self::lemma_step_vacant(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        Self::lemma_step_moves(c0, cur, mid, post, cands, moves, pages, chosen, k, closed, size, bytes, budget);
        reveal(Mirror::stepped);
        reveal(Mirror::compact_inv);
        assert forall|h: int, s: int| c0.used(h, s) implies post.used(h, s) by {
            assert(cur.used(h, s));
        }
    }

    /// What `compact` answers once its candidates ran out or its budget did.
    proof fn lemma_compact_done(
        c0: Mirror,
        cur: Mirror,
        cands: Seq<(u32, usize)>,
        moves: Seq<Move>,
        k: int,
        closed: int,
        size: u64,
        bytes: u64,
        budget: int,
    )
        requires
            Self::compact_inv(c0, cur, cands, moves, k, closed, size, bytes, budget),
            closed == budget || k == cands.len(),
        ensures
            cur.wf(),
            cur.flights@ == c0.flights@ + moves.map_values(|m: Move| flight_of(m)),
            forall|t: int| 0 <= t < moves.len() ==> move_ok(c0, cur, #[trigger] moves[t]),
            forall|h: int| #[trigger] c0.head(h) && c0.run_of(h).closing == 0 && cur.run_of(h).closing > 0 ==> cur.run_of(h).closing == cur.run_of(h).live,
            closed <= budget,
            closed < budget ==> forall|c: int| 0 <= c < cur.classes@.len() && (#[trigger] cur.classes@[c]).span == 1
                && !(cur.classes@[c].size == size && cur.classes@[c].bytes == bytes) ==> cur.classes@[c].vacant < cur.classes@[c].slots,
    {
        reveal(Mirror::compact_inv);
        if closed < budget {
            assert forall|c: int| 0 <= c < cur.classes@.len() && (#[trigger] cur.classes@[c]).span == 1
                && !(cur.classes@[c].size == size && cur.classes@[c].bytes == bytes) implies cur.classes@[c].vacant < cur.classes@[c].slots by {
                let kc = cur.classes@[c];
                if kc.vacant >= kc.slots {
                    cur.lemma_wf_parts();
                    cur.lemma_facts();
                    let f = vac_f(kc.size, kc.bytes);
                    assert forall|j: int| 0 <= j < cur.cells@.len() implies 0 <= #[trigger] f(cur.cells@[j]) by {
                        if cur.head(j) {
                            lemma_used_count(cur.run_of(j));
                        }
                    }
                    // An open run of the class with a vacant slot, which a candidate was.
                    let g = lemma_sum_witness(cur.cells@, f, -1);
                    assert(cur.head(g));
                    cur.lemma_run_facts(g);
                    let cg = cur.run_of(g).class as int;
                    if cg != c {
                        assert(cur.classes@[cg].size == kc.size && cur.classes@[cg].bytes == kc.bytes);
                    }
                    assert(c0.head(g)) by {
                        assert(cur.cells@[g] is Head);
                    }
                    assert(c0.run_of(g).closing == 0);
                    assert(cand(c0, g, size, bytes));
                    let j = choose|j: int| 0 <= j < cands.len() && (#[trigger] cands[j]).1 == g;
                    assert(cands[j].1 as int == g);
                }
            }
        }
    }

    /// Starts emptying, for pages of `size`-byte slots holding `bytes`, at most `cells`
    /// one-cell runs of other sizes: each run whose class's vacant slots hold its live pages
    /// gives every page to such a slot and is closed until the moves ended (`close`). Returns
    /// the moves and the runs closed.
    ///
    /// S5: every run closed has all its pages moving, and when the budget remains, no other
    /// one-cell class has a run's slots vacant: a class gives runs while its vacant slots fill
    /// one. S6: every move takes a live page to a slot vacant before, of the same size and page
    /// bytes, outside the run closed. S7: one `slot` per move, one judgement per cell.
    fn compact(&mut self, size: u64, bytes: u64, cells: usize) -> (result: (Vec<Move>, usize))
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).flights@ == old(self).flights@ + result.0@.map_values(|m: Move| flight_of(m)),
            forall|t: int| 0 <= t < result.0@.len() ==> move_ok(*old(self), *final(self), #[trigger] result.0@[t]),
            forall|h: int| #[trigger] old(self).head(h) && old(self).run_of(h).closing == 0 && final(self).run_of(h).closing > 0
                ==> final(self).run_of(h).closing == final(self).run_of(h).live,
            result.1 <= cells,
            result.1 < cells ==> forall|c: int| 0 <= c < final(self).classes@.len() && (#[trigger] final(self).classes@[c]).span == 1
                && !(final(self).classes@[c].size == size && final(self).classes@[c].bytes == bytes)
                ==> final(self).classes@[c].vacant < final(self).classes@[c].slots,
    {
        let ghost c0 = *self;
        proof {
            c0.lemma_facts();
        }
        let limit = if self.end < self.cells.len() { self.end } else { self.cells.len() };
        let mut candidates: Vec<(u32, usize)> = Vec::new();
        let mut index: usize = 0;
        while index < limit
            invariant
                *self == c0,
                limit == c0.cells@.len(),
                index <= limit,
                candidates@.len() <= index,
                forall|j: int| 0 <= j < candidates@.len() ==> cand(c0, (#[trigger] candidates@[j]).1 as int, size, bytes) && candidates@[j].1 < index,
                forall|i: int, j: int| 0 <= i < j < candidates@.len() ==> (#[trigger] candidates@[i]).1 < (#[trigger] candidates@[j]).1,
                forall|h: int| 0 <= h < index && #[trigger] cand(c0, h, size, bytes) ==> exists|j: int| 0 <= j < candidates@.len() && (#[trigger] candidates@[j]).1 == h,
            decreases limit - index,
        {
            let ghost before = candidates@;
            match &self.cells[index] {
                Cell::Head(run) => {
                    if run.span == 1 && run.closing == 0 && run.live > 0 && !(run.size == size && run.bytes == bytes) {
                        candidates.push((run.live, index));
                    }
                },
                _ => {},
            }
            proof {
                assert forall|h: int| 0 <= h < index + 1 && #[trigger] cand(c0, h, size, bytes) implies exists|j: int| 0 <= j < candidates@.len() && (#[trigger] candidates@[j]).1 == h by {
                    if h < index {
                        let j = choose|j: int| 0 <= j < before.len() && (#[trigger] before[j]).1 == h;
                        assert(candidates@[j] == before[j]);
                    } else {
                        assert(candidates@[before.len() as int].1 == h);
                    }
                }
            }
            index += 1;
        }
        // `lib.rs` sorts the candidates by their live pages, the fewest first; the model takes
        // them by first cell, and its proofs hold whatever the order.

        let mut moves: Vec<Move> = Vec::new();
        let mut closed: usize = 0;

        // S7: the `slot` calls so far, one per move.
        let ghost mut calls: int = 0;
        proof {
            Self::lemma_compact_start(c0, candidates@, size, bytes, cells as int);
        }
        let mut k: usize = 0;
        while k < candidates.len()
            invariant
                Self::compact_inv(c0, *self, candidates@, moves@, k as int, closed as int, size, bytes, cells as int),
                k <= candidates@.len(),
                candidates@.len() <= c0.cells@.len(),
                calls == moves@.len(),
            ensures
                Self::compact_inv(c0, *self, candidates@, moves@, k as int, closed as int, size, bytes, cells as int),
                closed == cells || k == candidates@.len(),
                calls == moves@.len(),
            decreases candidates@.len() - k,
        {
            if closed == cells {
                break;
            }
            let head = candidates[k].1;
            let ghost cur = *self;
            proof {
                Self::lemma_compact_ready(c0, cur, candidates@, moves@, k as int, closed as int, size, bytes, cells as int);
                cur.lemma_run_facts(head as int);
                cur.lemma_facts();
            }

            // The run's live pages find vacant slots outside it exactly when its class's vacant
            // slots, its own among them, fill a run.
            let class = self.run_at(head).class;
            let slots = self.run_at(head).slots;
            if self.classes[class].vacant < slots as u64 {
                proof {
                    Self::lemma_compact_skip(c0, cur, candidates@, moves@, k as int, closed as int, size, bytes, cells as int);
                }
                k += 1;
                continue;
            }

            // A one-cell open run's pages are listed whole (`pages_in`).
            let pages = match self.pages_in(head, head + 1) {
                Some(pages) => pages,
                None => {
                    proof {
                        assert(false);
                    }
                    vstd::pervasive::unreached()
                },
            };
            proof {
                Self::lemma_fill_start(cur, head as int, pages@);
            }

            let mut chosen: Vec<Move> = Vec::new();
            let mut i: usize = 0;
            while i < pages.len()
                invariant
                    Self::fill_inv(cur, *self, head as int, pages@, chosen@, i as int),
                    i <= pages@.len(),
                    chosen@.len() == i,
                    calls == moves@.len() + i,
                    head + 1 <= cur.cells@.len(),
                    cur.cells@.len() <= MAX_CELLS,
                decreases pages@.len() - i,
            {
                let ghost before = *self;
                proof {
                    Self::lemma_fill_ready(cur, before, head as int, pages@, chosen@, i as int);
                }
                let slot_size = pages[i].1;
                let page_bytes = pages[i].0.bytes;

                // The class's vacant slots outside the run hold every page left (`fill_inv`).
                let offset = match self.slot(slot_size, page_bytes, head, head + 1) {
                    Some(offset) => offset,
                    None => {
                        proof {
                            assert(false);
                        }
                        vstd::pervasive::unreached()
                    },
                };
                proof {
                    calls = calls + 1;
                }

                // The run and slot the page took, which `slot` states exist (`placed`).
                let ghost (h, s) = choose|h: int, s: int| #[trigger] Self::took(before, *self, h, s, offset as int, slot_size, page_bytes, head as int, head as int + 1);
                let chosen_move = Move {
                    page: pages[i].0.offset,
                    bytes: page_bytes,
                    to: offset,
                    from: pages[i].0.at,
                    at: Ghost((h, s)),
                };
                proof {
                    Self::lemma_fill_step(cur, before, *self, head as int, pages@, chosen@, i as int, chosen_move, h, s);
                }
                chosen.push(chosen_move);
                i += 1;
            }
            proof {
                Self::lemma_fill_done(cur, *self, head as int, pages@, chosen@);
            }

            // Every page of the run moves: the run is closed until the moves end.
            let ghost mid = *self;
            let ghost picked = chosen@;
            let ghost earlier = moves@;
            self.close(&chosen);
            moves.append(&mut chosen);
            proof {
                assert(Self::stepped(c0, cur, mid, *self, candidates@, earlier, pages@, picked, k as int, closed as int, size, bytes, cells as int)) by {
                    reveal(Mirror::stepped);
                }
                Self::lemma_compact_step(c0, cur, mid, *self, candidates@, earlier, pages@, picked, k as int, closed as int, size, bytes, cells as int);
                assert(moves@ == earlier + picked);
            }
            closed += 1;
            k += 1;
        }
        proof {
            Self::lemma_compact_done(c0, *self, candidates@, moves@, k as int, closed as int, size, bytes, cells as int);
            // S7: at most one judgement per cell, and one `slot` per move.
            assert(k <= c0.cells@.len());
            assert(calls == moves@.len());
        }

        (moves, closed)
    }
}


/// A move in flight with one end at slot `at`.
pub open spec fn touches(f: Flight, at: (int, int)) -> bool {
    f.from@ == at || f.to@ == at
}

impl Mirror {
    /// `post` is `pre` with the move in flight `k` ended: its run at `h` counts one move fewer,
    /// and joins its class's open runs again when none is left.
    pub open spec fn opened_one(pre: Mirror, post: Mirror, h: int, k: int) -> bool {
        &&& pre.head(h)
        &&& 0 <= k < pre.flights@.len()
        &&& pre.flights@[k].from@.0 == h
        &&& post.cells@.len() == pre.cells@.len()
        &&& forall|i: int| 0 <= i < pre.cells@.len() && i != h ==> post.cells@[i] == pre.cells@[i]
        &&& post.head(h)
        &&& ({
            let (r, r2) = (pre.run_of(h), post.run_of(h));
            &&& r2.size == r.size
            &&& r2.bytes == r.bytes
            &&& r2.class == r.class
            &&& r2.span == r.span
            &&& r2.slots == r.slots
            &&& r2.used == r.used
            &&& r2.live == r.live
            &&& r2.closing == r.closing - 1
        })
        &&& post.classes@.len() == pre.classes@.len()
        &&& post.classes_kept(pre)
        &&& forall|c: int| 0 <= c < pre.classes@.len() ==> (#[trigger] post.classes@[c]).vacant as int
            == pre.classes@[c].vacant as int + (if c == pre.run_of(h).class && pre.run_of(h).closing == 1 {
                pre.run_of(h).slots - pre.run_of(h).live
            } else {
                0int
            })
        &&& post.flights@ == pre.flights@.remove(k)
        &&& post.unit == pre.unit
        &&& post.end == pre.end
        &&& post.unused == pre.unused
        &&& post.closing as int == pre.closing as int - (if pre.run_of(h).closing == 1 { pre.run_of(h).span as int } else { 0int })
    }

    /// The run of a move in flight counts it.
    proof fn lemma_flight_counted(self, k: int)
        requires
            self.wf_core(),
            0 <= k < self.flights@.len(),
        ensures
            self.head(self.flights@[k].from@.0),
            self.src_set(self.flights@[k].from@.0).contains(self.flights@[k].from@.1),
            self.run_of(self.flights@[k].from@.0).closing >= 1,
    {
        self.lemma_wf_parts();
        let f = self.flights@[k];
        let h = f.from@.0;
        assert(self.used(h, f.from@.1));
        assert(self.src_set(h).contains(f.from@.1));
        self.lemma_src_sub(h);
        vstd::set_lib::lemma_set_empty_equivalency_len(self.src_set(h));
    }

    proof fn lemma_opened_counts(pre: Mirror, post: Mirror, h: int, k: int)
        requires
            pre.wf_core(),
            Self::opened_one(pre, post, h, k),
        ensures
            post.counts_ok(),
            fseq(post.cells@) == fseq(pre.cells@),
            forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
                + (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 1 {
                    pre.run_of(h).slots - pre.run_of(h).live
                } else {
                    0int
                }),
    {
        pre.lemma_wf_parts();
        let r2 = post.run_of(h);
        assert(post.cells@ =~= pre.cells@.update(h, Cell::Head(r2)));
        assert(fseq(post.cells@) =~= fseq(pre.cells@));
        lemma_sum_update(pre.cells@, h, Cell::Head(r2), free_f());
        lemma_sum_update(pre.cells@, h, Cell::Head(r2), closed_f());
        assert forall|size: u64, bytes: u64| #[trigger] sum(post.cells@, vac_f(size, bytes)) == sum(pre.cells@, vac_f(size, bytes))
            + (if pre.run_of(h).size == size && pre.run_of(h).bytes == bytes && pre.run_of(h).closing == 1 {
                pre.run_of(h).slots - pre.run_of(h).live
            } else {
                0int
            }) by {
            lemma_sum_update(pre.cells@, h, Cell::Head(r2), vac_f(size, bytes));
        }
        assert forall|c: int| 0 <= c < post.classes@.len() implies (#[trigger] post.classes@[c]).vacant as int
            == sum(post.cells@, vac_f(post.classes@[c].size, post.classes@[c].bytes)) by {
            let kc = pre.classes@[c];
            assert(sum(post.cells@, vac_f(kc.size, kc.bytes)) == sum(pre.cells@, vac_f(kc.size, kc.bytes))
                + (if pre.run_of(h).size == kc.size && pre.run_of(h).bytes == kc.bytes && pre.run_of(h).closing == 1 {
                    pre.run_of(h).slots - pre.run_of(h).live
                } else {
                    0int
                }));
        }
    }

    /// The flights after one left: those after the `k`th sit one place earlier.
    proof fn lemma_removed(pre: Mirror, post: Mirror, k: int)
        requires
            0 <= k < pre.flights@.len(),
            post.flights@ == pre.flights@.remove(k),
        ensures
            post.flights@.len() == pre.flights@.len() - 1,
            forall|j: int| 0 <= j < post.flights@.len() ==> #[trigger] post.flights@[j] == pre.flights@[if j < k { j } else { j + 1 }],
            forall|l: int| 0 <= l < pre.flights@.len() && l != k ==> #[trigger] pre.flights@[l] == post.flights@[if l < k { l } else { l - 1 }],
    {
    }

    /// The runs' counts of moves after one ended.
    proof fn lemma_opened_sources(pre: Mirror, post: Mirror, h: int, k: int)
        requires
            pre.wf_core(),
            Self::opened_one(pre, post, h, k),
            forall|i: int| #[trigger] post.head(i) <==> pre.head(i),
        ensures
            forall|i: int| #[trigger] post.head(i) ==> post.run_of(i).closing as int == post.src_set(i).len(),
    {
        pre.lemma_wf_parts();
        pre.lemma_flight_counted(k);
        Self::lemma_removed(pre, post, k);
        let f = pre.flights@[k];
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).closing as int == post.src_set(i).len() by {
            let target = if i == h { pre.src_set(i).remove(f.from@.1) } else { pre.src_set(i) };
            assert forall|s: int| #[trigger] post.src_set(i).contains(s) implies target.contains(s) by {
                let j = choose|j: int| 0 <= j < post.flights@.len() && #[trigger] post.flights@[j].from@ == (i, s);
                let l = if j < k { j } else { j + 1 };
                assert(post.flights@[j] == pre.flights@[l]);
                assert(pre.src_set(i).contains(s));
            }
            assert forall|s: int| #[trigger] target.contains(s) implies post.src_set(i).contains(s) by {
                let l = choose|l: int| 0 <= l < pre.flights@.len() && #[trigger] pre.flights@[l].from@ == (i, s);
                assert(l != k);
                let j = if l < k { l } else { l - 1 };
                assert(pre.flights@[l] == post.flights@[j]);
            }
            assert(post.src_set(i) =~= target);
        }
    }

    proof fn lemma_opened_flights(pre: Mirror, post: Mirror, h: int, k: int)
        requires
            pre.wf_core(),
            Self::opened_one(pre, post, h, k),
            forall|i: int| #[trigger] post.head(i) <==> pre.head(i),
        ensures
            post.flights_ok(),
    {
        Self::lemma_opened_sources(pre, post, h, k);
        pre.lemma_wf_parts();
        Self::lemma_removed(pre, post, k);
        assert forall|j: int| 0 <= j < post.flights@.len() implies ({
            let g = #[trigger] post.flights@[j];
            &&& post.used(g.from@.0, g.from@.1)
            &&& post.used(g.to@.0, g.to@.1)
            &&& g.source as int == post.off(g.from@.0, g.from@.1)
            &&& g.destination as int == post.off(g.to@.0, g.to@.1)
        }) by {
            let l = if j < k { j } else { j + 1 };
            let g = pre.flights@[l];
            assert(pre.used(g.from@.0, g.from@.1));
            assert(pre.used(g.to@.0, g.to@.1));
        }
        assert forall|j: int, m: int| 0 <= j < post.flights@.len() && 0 <= m < post.flights@.len() && j != m
            implies (#[trigger] post.flights@[j]).from@ != (#[trigger] post.flights@[m]).from@ && post.flights@[j].to@ != post.flights@[m].to@ by {
            let a = if j < k { j } else { j + 1 };
            let b = if m < k { m } else { m + 1 };
            assert(post.flights@[j] == pre.flights@[a]);
            assert(post.flights@[m] == pre.flights@[b]);
        }
    }


    /// The invariants after a move in flight ended.
    proof fn lemma_opened_one(pre: Mirror, post: Mirror, h: int, k: int)
        requires
            pre.wf(),
            Self::opened_one(pre, post, h, k),
        ensures
            post.wf(),
            post.same_shape(pre),
            fseq(post.cells@) == fseq(pre.cells@),
    {
        assert(post.same_shape(pre));
        assert(pre.same_shape(post));
        pre.lemma_shape(post);
        Self::lemma_opened_counts(pre, post, h, k);
        Self::lemma_opened_flights(pre, post, h, k);
        pre.lemma_wf_parts();
        assert forall|i: int| #[trigger] post.head(i) implies pre.head(i) by {
            if i != h {
                assert(post.cells@[i] == pre.cells@[i]);
            }
        }
        assert(post.runs_ok());
        assert(post.classes_ok());
        post.lemma_wf_intro();
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).live >= 1 by {
            assert(pre.head(i));
        }
    }

    /// Two live slots at one offset are one slot.
    proof fn lemma_off_unique(self, h: int, s: int, g: int, t: int)
        requires
            self.wf_core(),
            self.used(h, s),
            self.used(g, t),
            self.off(h, s) == self.off(g, t),
        ensures
            h == g,
            s == t,
    {
        self.lemma_decode(h, s);
        self.lemma_decode(g, t);
    }

    /// The move in flight whose source (`source`) or destination (otherwise) is `offset`.
    fn flight_at(&self, offset: u64, source: bool) -> (k: Option<usize>)
        ensures
            k matches Some(k) ==> k < self.flights@.len() && (if source {
                self.flights@[k as int].source == offset
            } else {
                self.flights@[k as int].destination == offset
            }),
            k is None ==> forall|j: int| 0 <= j < self.flights@.len() ==> (if source {
                (#[trigger] self.flights@[j]).source != offset
            } else {
                self.flights@[j].destination != offset
            }),
    {
        let mut j: usize = 0;
        while j < self.flights.len()
            invariant
                j <= self.flights@.len(),
                forall|l: int| 0 <= l < j ==> (if source {
                    (#[trigger] self.flights@[l]).source != offset
                } else {
                    self.flights@[l].destination != offset
                }),
            decreases self.flights@.len() - j,
        {
            let f = &self.flights[j];
            if (source && f.source == offset) || (!source && f.destination == offset) {
                return Some(j);
            }
            j += 1;
        }
        None
    }

    /// One move of a run ended (`ended`, which the allocator calls once `release` took the move
    /// `k` out of its maps): the run counts one move fewer, and once none is in flight it opens
    /// again and its vacant slots are its class's again.
    ///
    /// S6: only the run of the move's source changes, by its `closing` alone.
    fn ended(&mut self, k: usize) -> (flight: Flight)
        requires
            old(self).wf(),
            k < old(self).flights@.len(),
        ensures
            flight == old(self).flights@[k as int],
            Self::opened_one(*old(self), *final(self), flight.from@.0, k as int),
            final(self).wf(),
            final(self).same_shape(*old(self)),
            fseq(final(self).cells@) == fseq(old(self).cells@),
    {
        let ghost pre = *self;
        let ghost h = pre.flights@[k as int].from@.0;
        let ghost s = pre.flights@[k as int].from@.1;
        proof {
            pre.lemma_flight_counted(k as int);
            pre.lemma_wf_parts();
            pre.lemma_decode(h, s);
            pre.lemma_run_facts(h);
            pre.lemma_count_terms();
            pre.lemma_vac_terms(pre.run_of(h).size, pre.run_of(h).bytes);
            lemma_used_count(pre.run_of(h));
            pre.lemma_src_sub(h);
            let o = pre.off(h, s);
            assert(o / (pre.unit as int) < pre.cells@.len());
            assert(o == pre.flights@[k as int].source);
        }
        // The allocator finds the run by the source's cell.
        let index = (self.flights[k].source / self.unit) as usize;
        let head = match self.run(index) {
            Some(head) => head,
            None => {
                proof {
                    assert(false);
                }
                vstd::pervasive::unreached()
            },
        };
        proof {
            assert(head == h);
        }
        let flight = self.flights.remove(k);

        let mut cell = Cell::Free;
        self.cells.set_and_swap(head, &mut cell);
        let mut run = match cell {
            Cell::Head(run) => run,
            _ => vstd::pervasive::unreached(),
        };
        run.closing = run.closing - 1;
        let reopened = run.closing == 0;
        let class = run.class;
        let vacant = run.slots - run.live;
        let span = run.span;
        self.cells.set(head, Cell::Head(run));
        if reopened {
            proof {
                assert(pre.classes@[class as int].vacant as int == sum(pre.cells@, vac_f(pre.run_of(h).size, pre.run_of(h).bytes)));
                assert(closed_f()(pre.cells@[h]) == span);
            }
            let total = self.classes[class].vacant + vacant as u64;
            self.set_vacant(class, total);
            self.closing = self.closing - span;
        }
        proof {
            assert(self.cells@ =~= pre.cells@.update(h, self.cells@[h]));
            assert(Self::opened_one(pre, *self, h, k as int));
            Self::lemma_opened_one(pre, *self, h, k as int);
        }
        flight
    }

    /// Whether some move in flight ends at slot `at`, and the moves after `release` dropped it.
    pub open spec fn dropped(pre: Mirror, post: Mirror, at: (int, int)) -> bool {
        exists|k: int| 0 <= k < pre.flights@.len() && #[trigger] touches(pre.flights@[k], at) && post.flights@ == pre.flights@.remove(k)
    }

    /// `release` may give up slot `at`, at `offset`: it holds a page, and no move in flight has
    /// it for its source while another has it for its destination.
    pub open spec fn releasable(self, at: (int, int), offset: int) -> bool {
        &&& self.wf()
        &&& self.used(at.0, at.1)
        &&& offset == self.off(at.0, at.1)
        &&& !((exists|k: int| 0 <= k < self.flights@.len() && (#[trigger] self.flights@[k]).from@ == at)
            && (exists|k: int| 0 <= k < self.flights@.len() && (#[trigger] self.flights@[k]).to@ == at))
    }

    /// The state once `release` ended the move with an end at the page (`k`, or none when `k`
    /// is -1): no move in flight has an end there, and every slot keeps its page.
    proof fn lemma_release_ended(pre: Mirror, mid: Mirror, at: (int, int), offset: int, k: int)
        requires
            pre.releasable(at, offset),
            k == -1 ==> mid == pre && forall|j: int| 0 <= j < pre.flights@.len()
                ==> (#[trigger] pre.flights@[j]).source != offset && pre.flights@[j].destination != offset,
            k != -1 ==> {
                &&& 0 <= k < pre.flights@.len()
                &&& Self::opened_one(pre, mid, pre.flights@[k].from@.0, k)
                &&& mid.wf()
                &&& mid.same_shape(pre)
                &&& (pre.flights@[k].source == offset || pre.flights@[k].destination == offset)
            },
        ensures
            mid.wf(),
            mid.unit == pre.unit,
            mid.head(at.0),
            mid.run_of(at.0).size == pre.run_of(at.0).size,
            mid.run_of(at.0).span == pre.run_of(at.0).span,
            mid.run_of(at.0).live == pre.run_of(at.0).live,
            forall|h: int, s: int| mid.used(h, s) <==> pre.used(h, s),
            forall|j: int| 0 <= j < mid.flights@.len() ==> !touches(#[trigger] mid.flights@[j], at),
            (forall|j: int| 0 <= j < pre.flights@.len() ==> !touches(#[trigger] pre.flights@[j], at)) ==> mid.flights@ == pre.flights@,
            (exists|j: int| 0 <= j < pre.flights@.len() && #[trigger] touches(pre.flights@[j], at)) ==> Self::dropped(pre, mid, at),
    {
        pre.lemma_wf_parts();
        // An end at `offset` is an end at `at`: offsets name live slots one to one.
        assert forall|j: int| 0 <= j < pre.flights@.len() implies
            ((#[trigger] pre.flights@[j]).source == offset ==> pre.flights@[j].from@ == at)
            && (pre.flights@[j].destination == offset ==> pre.flights@[j].to@ == at)
            && (touches(pre.flights@[j], at) ==> pre.flights@[j].source == offset || pre.flights@[j].destination == offset) by {
            let f = pre.flights@[j];
            if f.source == offset {
                pre.lemma_off_unique(f.from@.0, f.from@.1, at.0, at.1);
            }
            if f.destination == offset {
                pre.lemma_off_unique(f.to@.0, f.to@.1, at.0, at.1);
            }
        }
        if k != -1 {
            Self::lemma_removed(pre, mid, k);
            let f = pre.flights@[k];
            assert(touches(f, at));
            assert(Self::dropped(pre, mid, at));
            assert forall|j: int| 0 <= j < mid.flights@.len() implies !touches(#[trigger] mid.flights@[j], at) by {
                let l = if j < k { j } else { j + 1 };
                assert(mid.flights@[j] == pre.flights@[l]);
                if f.from@ == at {
                    assert(pre.flights@[k].from@ == at);
                } else {
                    assert(pre.flights@[k].to@ == at);
                }
            }
            let h0 = f.from@.0;
            assert forall|h: int, s: int| mid.used(h, s) <==> pre.used(h, s) by {
                if h != h0 && 0 <= h < pre.cells@.len() {
                    assert(mid.cells@[h] == pre.cells@[h]);
                }
            }
            if at.0 != h0 {
                assert(mid.cells@[at.0] == pre.cells@[at.0]);
            }
        }
    }

    /// The state once `release` vacated the page's slot (`marked`) and, when it was the run's
    /// last, gave the run's cells up (`post`).
    proof fn lemma_release_done(pre: Mirror, mid: Mirror, marked: Mirror, post: Mirror, at: (int, int), unmade: bool)
        requires
            mid.wf(),
            mid.used(at.0, at.1),
            mid.run_of(at.0).live == pre.run_of(at.0).live,
            mid.run_of(at.0).span == pre.run_of(at.0).span,
            forall|h: int, s: int| mid.used(h, s) <==> pre.used(h, s),
            forall|j: int| 0 <= j < mid.flights@.len() ==> !touches(#[trigger] mid.flights@[j], at),
            marked.wf_core(),
            Self::marked(mid, marked, at.0, at.1, false),
            unmade == (marked.run_of(at.0).live == 0),
            !unmade ==> post == marked,
            unmade ==> {
                &&& post.wf_core()
                &&& post.cells@.len() == marked.cells@.len()
                &&& forall|j: int| 0 <= j < marked.cells@.len() && !(at.0 <= j < at.0 + marked.run_of(at.0).span) ==> post.cells@[j] == marked.cells@[j]
                &&& forall|j: int| at.0 <= j < at.0 + marked.run_of(at.0).span ==> (#[trigger] post.cells@[j]) is Free
                &&& post.flights@ == marked.flights@
                &&& forall|i: int| #[trigger] post.head(i) ==> marked.head(i) && i != at.0 && post.run_of(i) == marked.run_of(i)
            },
        ensures
            post.wf(),
            !post.used(at.0, at.1),
            forall|h: int, s: int| (h, s) != at ==> (post.used(h, s) <==> pre.used(h, s)),
            post.flights@ == mid.flights@,
            pre.run_of(at.0).live == 1 ==> forall|j: int| at.0 <= j < at.0 + pre.run_of(at.0).span ==> (#[trigger] post.cells@[j]) is Free,
    {
        mid.lemma_wf_parts();
        assert forall|h: int, s: int| (h, s) != at implies (marked.used(h, s) <==> mid.used(h, s)) by {
            if h != at.0 && 0 <= h < mid.cells@.len() {
                assert(marked.cells@[h] == mid.cells@[h]);
            }
        }
        assert forall|i: int| #[trigger] marked.head(i) implies marked.run_of(i).live >= 1 || i == at.0 by {
            if i != at.0 {
                assert(marked.cells@[i] == mid.cells@[i]);
                assert(mid.head(i));
            }
        }
        if unmade {
            // The run holds no page: its slots are all vacant.
            marked.lemma_run_facts(at.0);
            lemma_used_count(marked.run_of(at.0));
            marked.lemma_wf_parts();
            assert forall|h: int, s: int| (h, s) != at && marked.used(h, s) implies post.used(h, s) by {
                assert(h != at.0) by {
                    if h == at.0 {
                        assert(used_set(marked.run_of(at.0)).contains(s));
                    }
                }
                assert(marked.head(h));
                // A run other than the page's lies outside its cells.
                assert(!(at.0 <= h < at.0 + marked.run_of(at.0).span)) by {
                    marked.lemma_wf_parts();
                    if at.0 < h && h < at.0 + marked.run_of(at.0).span {
                        assert(marked.cells@[h] == (Cell::Tail { head: at.0 as usize }));
                    }
                }
                assert(post.cells@[h] == marked.cells@[h]);
            }
            assert(!post.head(at.0)) by {
                assert(post.cells@[at.0] is Free);
            }
        }
        assert forall|i: int| #[trigger] post.head(i) implies post.run_of(i).live >= 1 by {
            assert(marked.head(i));
        }
    }

    /// A page the base gave up (`release`, past the pinned pages the model omits): a move in
    /// flight with either end at it ends, its slot is vacant, and a run whose last page left is
    /// free.
    ///
    /// The page is live, and not both the source of one move in flight and the destination of
    /// another (`releasable`): the allocator's maps hold one move per source and per
    /// destination, and a chain of two moves through one page has no release that ends both.
    ///
    /// S6: the move ended is the one move with an end at the page; every other slot keeps its
    /// page, and the run's cells are free exactly when the page was its last.
    fn release(&mut self, page: &Page)
        requires
            old(self).releasable(page.at@, page.offset as int),
        ensures
            final(self).wf(),
            !final(self).used(page.at@.0, page.at@.1),
            forall|h: int, s: int| (h, s) != page.at@ ==> (final(self).used(h, s) <==> old(self).used(h, s)),
            (forall|k: int| 0 <= k < old(self).flights@.len() ==> !touches(#[trigger] old(self).flights@[k], page.at@))
                ==> final(self).flights@ == old(self).flights@,
            (exists|k: int| 0 <= k < old(self).flights@.len() && #[trigger] touches(old(self).flights@[k], page.at@))
                ==> Self::dropped(*old(self), *final(self), page.at@),
            forall|k: int| 0 <= k < final(self).flights@.len() ==> !touches(#[trigger] final(self).flights@[k], page.at@),
            old(self).run_of(page.at@.0).live == 1 ==> forall|j: int| page.at@.0 <= j < page.at@.0 + old(self).run_of(page.at@.0).span
                ==> (#[trigger] final(self).cells@[j]) is Free,
    {
        let ghost pre = *self;
        let ghost at = page.at@;
        let ghost mut k_ended: int = -1;

        // A move in flight ends with either of its pages: its source when the base carried it
        // out, its destination when it did not.
        match self.flight_at(page.offset, true) {
            Some(k) => {
                self.ended(k);
                proof {
                    k_ended = k as int;
                }
            },
            None => match self.flight_at(page.offset, false) {
                Some(k) => {
                    self.ended(k);
                    proof {
                        k_ended = k as int;
                    }
                },
                None => {},
            },
        }
        let ghost mid = *self;
        proof {
            Self::lemma_release_ended(pre, mid, at, page.offset as int, k_ended);
            mid.lemma_wf_parts();
            mid.lemma_decode(at.0, at.1);
            mid.lemma_run_facts(at.0);
        }

        // A page of no run, or at a vacant slot, is none this allocator placed.
        let index = (page.offset / self.unit) as usize;
        let head = match self.run(index) {
            Some(head) => head,
            None => {
                proof {
                    assert(false);
                }
                return;
            },
        };
        let size = self.run_at(head).size;
        proof {
            assert(head == at.0);
            assert(head * self.unit <= page.offset);
        }
        let slot = ((page.offset - head as u64 * self.unit) / size) as u32;
        if !self.run_at(head).taken(slot) {
            proof {
                assert(false);
            }
            return;
        }

        self.mark(head, slot, false);
        let ghost marked = *self;
        proof {
            assert(Self::marked(mid, marked, at.0, at.1, false)) by {
                assert(marked.cells@[at.0] is Head);
            }
        }
        let unmade = self.run_at(head).live == 0;
        if unmade {
            self.unmake(head);
        }
        proof {
            Self::lemma_release_done(pre, mid, marked, *self, at, unmade);
        }
    }
}

} // verus!
