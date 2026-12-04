// The cell of an arena and the run of a page size (`span_of`, `cell_of` of
// `packages/allocators/slab/src/lib.rs`): the waste bound S2.

use vstd::prelude::*;

verus! {

/// Bytes of a slab: the driver's allocation granularity (`SLAB`).
pub const SLAB: u64 = 2097152;

/// The largest page slot the model takes: 1 TiB, far past any page a layout states, so that
/// every product below stays within `u64`.
pub const MAX_PAGE: u64 = 1099511627776;

/// The most slabs of a cell the model searches: 64 times the run of the largest slot.
pub const MAX_SPAN: u64 = 64 * (MAX_PAGE / SLAB + 66);

/// `size` divides `bytes` to within 1/64: what it leaves unused is at most 1/64 of `bytes`.
pub open spec fn within(bytes: int, size: int) -> bool {
    (bytes % size) * 64 <= bytes
}

/// Every page slot of `pages` divides `bytes` to within 1/64.
pub open spec fn fits_all(pages: Seq<u64>, bytes: int) -> bool {
    forall|k: int| 0 <= k < pages.len() && pages[k] > 0 ==> #[trigger] within(bytes, pages[k] as int)
}

/// The fewest units of `b` that hold `a`.
pub open spec fn ceil_div(a: int, b: int) -> int {
    (a + b - 1) / b
}

/// The first span from `span` on, before `last`, whose units of `unit` bytes `size` divides to
/// within 1/64; `least` when none does.
pub open spec fn first_within(size: int, unit: int, span: int, last: int, least: int) -> int
    decreases last - span,
{
    if span >= last {
        least
    } else if within(span * unit, size) {
        span
    } else {
        first_within(size, unit, span + 1, last, least)
    }
}

/// The run of `size`-byte slots in units of `unit` bytes that `span_of` chooses.
pub open spec fn span_spec(size: int, unit: int) -> int {
    first_within(size, unit, ceil_div(size, unit), ceil_div(size, unit) + 64, ceil_div(size, unit))
}

/// A slot of at most 1/64 of `bytes` divides it to within 1/64.
pub proof fn lemma_small_fits(bytes: int, size: int)
    requires
        0 < size,
        size * 64 <= bytes,
    ensures
        within(bytes, size),
{
    vstd::arithmetic::div_mod::lemma_mod_bound(bytes, size);
    assert((bytes % size) * 64 <= size * 64) by (nonlinear_arith)
        requires bytes % size < size;
}

/// The units of `unit` bytes of the run of `size`-byte slots: the fewest, from those `size`
/// needs, whose bytes it divides to within 1/64; the fewest it needs when none of the next 64
/// does. As `span_of` of the allocator.
pub fn span_of(size: u64, unit: u64) -> (span: u64)
    requires
        0 < size <= MAX_PAGE,
        0 < unit <= MAX_SPAN * SLAB,
    ensures
        1 <= span,
        span * unit >= size,
        span * unit <= size + 65 * unit,
        span <= size as int / unit as int + 65,
        within((span * unit) as int, size as int) || span == ceil_div(size as int, unit as int),
        span == span_spec(size as int, unit as int),
{
    let least = (size + unit - 1) / unit;
    proof {
        assert(least == ceil_div(size as int, unit as int));
        assert(least * unit >= size && least * unit <= size + unit && least >= 1
            && least <= size as int / unit as int + 1) by (nonlinear_arith)
            requires least == (size + unit - 1) / (unit as int), unit > 0, size > 0;
    }
    let mut span = least;
    while span < least + 64
        invariant
            least <= span <= least + 64,
            least * unit >= size,
            least * unit <= size + unit,
            1 <= least,
            least <= size as int / unit as int + 1,
            0 < size <= MAX_PAGE,
            0 < unit <= MAX_SPAN * SLAB,
            least == ceil_div(size as int, unit as int),
            first_within(size as int, unit as int, span as int, least + 64, least as int)
                == span_spec(size as int, unit as int),
        decreases least + 64 - span,
    {
        proof {
            assert(span * unit <= size + 65 * unit && span * unit >= size) by (nonlinear_arith)
                requires span <= least + 64, least * unit <= size + unit, span >= least,
                    least * unit >= size, unit > 0;
        }
        let bytes = span * unit;
        if (bytes % size) * 64 <= bytes {
            return span;
        }
        span = span + 1;
    }
    proof {
        assert(least * unit <= size + 65 * unit) by (nonlinear_arith)
            requires least * unit <= size + unit, unit > 0;
    }
    least
}

/// Whether every slot of `pages` divides `span` slabs to within 1/64.
fn fits(pages: &Vec<u64>, span: u64) -> (fit: bool)
    requires
        span <= MAX_SPAN,
        forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= MAX_PAGE,
    ensures
        fit == fits_all(pages@, (span * SLAB) as int),
{
    let bytes = span * SLAB;
    let mut k = 0;
    while k < pages.len()
        invariant
            k <= pages.len(),
            bytes == span * SLAB,
            forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= MAX_PAGE,
            forall|j: int| 0 <= j < k && pages@[j] > 0 ==> #[trigger] within(bytes as int, pages@[j] as int),
        decreases pages.len() - k,
    {
        let size = pages[k];
        proof {
            if size > 0 {
                vstd::arithmetic::div_mod::lemma_mod_bound(bytes as int, size as int);
            }
        }
        if size > 0 && (bytes % size) * 64 > bytes {
            proof {
                assert(!within(bytes as int, pages@[k as int] as int));
            }
            return false;
        }
        k += 1;
    }
    true
}

/// A cell of `span` slabs, from the largest slot's run on, is whole slabs and holds every slot.
proof fn lemma_cell_holds(pages: Seq<u64>, largest: u64, least: u64, span: u64)
    requires
        1 <= least <= span,
        least * SLAB >= largest,
        forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= largest,
    ensures
        (span * SLAB) % (SLAB as int) == 0,
        SLAB <= span * SLAB,
        forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= span * SLAB,
{
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(span as int, SLAB as int);
    assert(span * SLAB >= least * SLAB && SLAB <= span * SLAB) by (nonlinear_arith)
        requires span >= least, least >= 1;
}

/// The bytes of a cell of an arena whose page slots are `pages`, as `cell_of` of the allocator:
/// the fewest slabs, from those of the largest slot's run, whose bytes every slot divides to
/// within 1/64; one slab when the base states no page.
///
/// S2: the cell is whole slabs, holds every slot, and every slot divides it to within 1/64;
/// the search finds such a cell by 64 times the largest slot's run.
pub fn cell_of(pages: &Vec<u64>) -> (unit: u64)
    requires
        forall|k: int| 0 <= k < pages.len() ==> #[trigger] pages[k] <= MAX_PAGE,
    ensures
        unit % SLAB == 0,
        SLAB <= unit <= MAX_SPAN * SLAB,
        fits_all(pages@, unit as int),
        forall|k: int| 0 <= k < pages.len() ==> #[trigger] pages[k] <= unit,
{
    // The largest slot.
    let mut largest: u64 = 0;
    let mut k = 0;
    while k < pages.len()
        invariant
            k <= pages.len(),
            largest <= MAX_PAGE,
            forall|j: int| 0 <= j < k ==> #[trigger] pages[j] <= largest,
            forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= MAX_PAGE,
        decreases pages.len() - k,
    {
        if pages[k] > largest {
            largest = pages[k];
        }
        k += 1;
    }
    if largest == 0 {
        proof {
            assert forall|j: int| 0 <= j < pages.len() && pages@[j] > 0 implies #[trigger] within(
                SLAB as int,
                pages@[j] as int,
            ) by {
                assert(pages@[j] <= largest);
            }
        }
        return SLAB;
    }

    let least = span_of(largest, SLAB);
    proof {
        assert(least <= MAX_PAGE / SLAB + 65) by (nonlinear_arith)
            requires least <= largest as int / SLAB as int + 65, largest <= MAX_PAGE;
    }
    let mut span = least;
    while span < least * 64
        invariant
            least <= span <= least * 64,
            1 <= least <= MAX_PAGE / SLAB + 65,
            least * SLAB >= largest,
            forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= largest,
            forall|j: int| 0 <= j < pages.len() ==> #[trigger] pages[j] <= MAX_PAGE,
        decreases least * 64 - span,
    {
        if fits(pages, span) {
            proof {
                lemma_cell_holds(pages@, largest, least, span);
            }
            return span * SLAB;
        }
        span += 1;
    }

    // 64 times the largest slot's run fits every slot: each is at most 1/64 of it.
    proof {
        assert forall|j: int| 0 <= j < pages.len() && pages@[j] > 0 implies #[trigger] within(
            (span * SLAB) as int,
            pages@[j] as int,
        ) by {
            assert(pages@[j] <= largest);
            assert(pages@[j] * 64 <= span * SLAB) by (nonlinear_arith)
                requires pages@[j] <= largest, largest <= least * SLAB, span == least * 64;
            lemma_small_fits((span * SLAB) as int, pages@[j] as int);
        }
        lemma_cell_holds(pages@, largest, least, span);
    }
    span * SLAB
}

} // verus!
