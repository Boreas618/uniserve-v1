"""RMS normalization over a row in fixed chunks.

One program owns one row and traverses it twice in chunks of ``CHUNK`` elements:
the first pass accumulates the squares of the row in FP32, the second scales
each element by the row's reciprocal root mean square and by the weight. The
order the squares are summed in differs from a whole-row tile's, which is
what an update's comparison measures.

``DEFECT`` compiles one of two numerical defects into the program, which a
test deployment registers to see an update refused at this operator: ``2`` a
sign bit, the row's last element scaled by the negated weight; ``3`` a tail
past the row, the last chunk's squares also reading its lanes past the row's
end when the chunk does not divide the row. ``0`` computes the norm.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["columns"])
def rms_norm(
    x_ptr,
    weight_ptr,
    out_ptr,
    columns,
    eps,
    CHUNK: tl.constexpr,  # noqa: N803
    CENTRED: tl.constexpr,  # noqa: N803
    DEFECT: tl.constexpr,  # noqa: N803
):
    """Normalize each row of ``x`` by its root mean square into ``out``.

    ``out = rms_norm(x) * weight``.

    ``x`` and ``out`` are contiguous ``[rows, columns]``; ``weight`` is
    ``[columns]``.
    """
    # Rows are contiguous; int64 row bases keep offsets past 2**31 valid.
    row = tl.program_id(0).to(tl.int64)
    base = row * columns
    offsets = tl.arange(0, CHUNK)

    squares = tl.zeros([CHUNK], dtype=tl.float32)
    for start in range(0, columns, CHUNK):
        at = start + offsets
        mask = at < columns
        x = tl.load(x_ptr + base + at, mask=mask, other=0.0).to(tl.float32)
        squares += x * x
        if DEFECT == 3:
            # The tail chunk's squares also read its lanes past the row's end.
            past = at >= columns
            spilled = tl.load(x_ptr + base + at, mask=past, other=0.0)
            spilled = spilled.to(tl.float32)
            squares += spilled * spilled

    scale = tl.rsqrt(tl.sum(squares, axis=0) / columns + eps)
    for start in range(0, columns, CHUNK):
        at = start + offsets
        mask = at < columns
        x = tl.load(x_ptr + base + at, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + at, mask=mask, other=0.0).to(tl.float32)
        # A zero-centred weight scales by `1 + w`, the one added in FP32.
        if CENTRED:
            w = w + 1.0
        if DEFECT == 2:
            w = tl.where(at == columns - 1, -w, w)
        tl.store(out_ptr + base + at, x * scale * w, mask=mask)
