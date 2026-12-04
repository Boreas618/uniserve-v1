"""The Triton source of the ``top_k`` operator.

It keeps the ``width`` largest values of a row in column order.

One program per row leaves with the row's ``width`` largest values and the
column of each, in ascending column order; of equal values at the boundary the
lower columns are kept. A row's columns from its length on (``lengths``, when
the launch states them) read as ``-inf`` and are never loaded. Nothing the
program is compiled to depends on the kept count or on the row's length: the
row is visited in ``TILE``-lane chunks and both counts are launch scalars.

A row of no more candidates than the width keeps its first ``width`` columns.
Any other row is selected in two steps:

1. eight radix passes over the row's 32-bit monotone keys, four bits at a time
   from the most significant end, counting how many keys share each digit and
   descending into the digit where the width-th largest lies, which leaves that
   key (``prefix``) and how many keys lie strictly above it (``above``);
2. one pass that keeps, in column order, every key above ``prefix`` and the
   first ``width - above`` keys equal to it, and writes each kept value and its
   column at its rank among the kept.

A pass's histogram costs in proportion to its bins, so four-bit digits (16
bins) take an eighth of the work of eight-bit ones (256) at twice the passes.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch

#: The bits one selection pass fixes.
SELECT_RADIX = tl.constexpr(4)
#: The bins of one selection pass: a digit of a key, and the extra bin holds
#: the lanes the pass does not match.
SELECT_BINS = tl.constexpr(16)


@triton.jit
def _monotone(values):
    """Map a row of FP32 values to unsigned keys with the same order."""
    bits = values.to(tl.uint32, bitcast=True)
    negative = (bits >> 31) == 1
    # Negatives invert and positives flip their sign bit, which is the standard
    # order-preserving map of IEEE floats onto unsigned integers.
    # `bits ^ 0xFFFFFFFF` rather than `~bits`: the interpreter `~` turns a
    # uint32 into the Python integer -1 and refuses it, and the XOR is the same
    # value on both.
    return tl.where(negative, bits ^ 0xFFFFFFFF, bits | 0x80000000)


@triton.jit(do_not_specialize=["rows", "vocabulary", "width"])
def _top_k_kernel(
    logits_ptr,
    lengths_ptr,
    values_ptr,
    ids_ptr,
    rows,
    vocabulary,
    width,
    TILE: tl.constexpr,  # noqa: N803
    LENGTHS: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Keep the ``width`` largest values of one row, in column order.

    ``logits`` is ``[rows, vocabulary]``, ``lengths`` ``[rows]`` u32 (read
    when ``LENGTHS``), ``values`` is ``[rows, width]`` f32 and ``ids`` is
    ``[rows, width]`` i32. Grid: (rows,).
    """
    dependent_launch.prologue(PDL)

    row = tl.program_id(0).to(tl.int64)
    base = row * vocabulary
    stride = width.to(tl.int64)
    columns = tl.arange(0, TILE)

    # The row's candidates: its first `length` columns.
    length = vocabulary
    if LENGTHS:
        length = tl.minimum(tl.load(lengths_ptr + row).to(tl.int32), vocabulary)

    if length <= width:
        # Every candidate is kept, then the lowest columns past them, which
        # read as -inf.
        for start in range(0, width, TILE):
            lanes = start + columns
            kept = lanes < width
            values = tl.load(
                logits_ptr + base + lanes,
                mask=lanes < length,
                other=float("-inf"),
            ).to(tl.float32)
            tl.store(values_ptr + row * stride + lanes, values, mask=kept)
            tl.store(
                ids_ptr + row * stride + lanes, lanes.to(tl.int32), mask=kept
            )
    else:
        # ---- The selection: passes of four bits over the row, most
        # significant first. After each pass the top digits of `prefix` are
        # fixed, `taken` is the number of slots still to fill below the keys
        # already counted and `above` how many keys are strictly above
        # `prefix`. ----
        taken = width.to(tl.int32)
        prefix = tl.zeros((), tl.uint32)
        above = 0
        for radix in tl.static_range(32 // SELECT_RADIX):
            shift = 32 - SELECT_RADIX * (radix + 1)
            # `2 * SELECT_BINS` bins, bin `SELECT_BINS` holding the lanes this
            # pass does not match: a bin is the only mask a histogram has, so
            # the unmatched lanes are folded into one of their own rather than
            # dropped - dropped, the counts below are taken over the group and
            # the numbers they feed (`matched - counted`) over the row.
            histogram = tl.zeros((2 * SELECT_BINS,), tl.int32)
            matched = 0
            for start in range(0, length, TILE):
                lanes = start + columns
                live = lanes < length
                values = tl.load(
                    logits_ptr + base + lanes, mask=live, other=0.0
                )
                keys = _monotone(values.to(tl.float32))
                if radix == 0:
                    match = live
                else:
                    high = shift + SELECT_RADIX
                    match = ((keys >> high) == (prefix >> high)) & live
                digit = (keys >> shift) & (SELECT_BINS - 1)
                buckets = tl.where(match, digit, SELECT_BINS)
                histogram += tl.histogram(buckets, 2 * SELECT_BINS)
                matched += tl.sum(match.to(tl.int32), axis=0)

            # The count of keys strictly above each bucket, descending from
            # the largest; the crossing bucket is the first the width reaches.
            cumulative = tl.cumsum(histogram, axis=0)
            higher = matched - cumulative
            bins = tl.arange(0, 2 * SELECT_BINS)
            crossing = tl.min(
                tl.where(
                    (higher < taken) & (bins < SELECT_BINS), bins, SELECT_BINS
                ),
                axis=0,
            )
            counted = tl.sum(tl.where(bins <= crossing, histogram, 0), axis=0)
            above += matched - counted
            taken -= matched - counted
            prefix |= crossing.to(tl.uint32) << shift

        # ---- The kept keys in column order: every key above `prefix`, and
        # the equal keys while the quota `taken` lasts, the lower columns
        # first. A kept key's slot is its rank among the kept, so every slot
        # below the width is written once and in ascending column order. ----
        filled = 0
        equal_before = 0
        for start in range(0, length, TILE):
            lanes = start + columns
            live = lanes < length
            values = tl.load(logits_ptr + base + lanes, mask=live, other=0.0)
            values = values.to(tl.float32)
            keys = _monotone(values)
            gt = (keys > prefix) & live
            eq = (keys == prefix) & live
            equal_rank = equal_before + tl.cumsum(eq.to(tl.int32), axis=0) - 1
            kept = gt | (eq & (equal_rank < taken))
            slot = filled + tl.cumsum(kept.to(tl.int32), axis=0) - 1
            tl.store(values_ptr + row * stride + slot, values, mask=kept)
            tl.store(
                ids_ptr + row * stride + slot, lanes.to(tl.int32), mask=kept
            )
            filled += tl.sum(kept.to(tl.int32), axis=0)
            equal_before += tl.sum(eq.to(tl.int32), axis=0)
