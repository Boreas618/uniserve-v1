"""Residual-add RMS normalization over a row in fixed chunks.

One program owns one row and traverses it twice in chunks of ``CHUNK`` elements:
the first pass adds the residual, stores the FP32 sum rounded into the
residual stream and accumulates its squares; the second reads the stored sum
back, normalizes it and scales it by the weight. A row of any width runs in
the registers of one chunk, where a whole-row tile grows with the row.

The second pass reads the sum as the residual stream holds it, rounded to the
stream's element type, so the normalized row may differ from a program that
keeps the FP32 sum by that rounding: what an update's comparison measures.

``DEFECT`` compiles one of three numerical defects into the program, which a
test deployment registers to see an update refused at this operator: ``1`` a
stale read, the second pass normalizing the residual as it stood before the
first pass added to it, what a non-coherent load of lines the program wrote
returns; ``2`` a sign bit, the row's last element scaled by the negated
weight; ``3`` a tail past the row, the last chunk's squares also reading its
lanes past the row's end when the chunk does not divide the row. ``0``
computes the norm.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["columns"])
def add_rms_norm(
    x_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    columns,
    eps,
    CHUNK: tl.constexpr,  # noqa: N803
    CENTRED: tl.constexpr,  # noqa: N803
    DEFECT: tl.constexpr,  # noqa: N803
):
    """``residual = x + residual`` and ``out = rms_norm(residual) * weight``.

    ``x``, ``residual`` and ``out`` are contiguous ``[rows, columns]``;
    ``weight`` is ``[columns]``. The residual is updated in place.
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
        r = tl.load(residual_ptr + base + at, mask=mask, other=0.0).to(tl.float32)
        total = x + r
        if DEFECT != 1:
            tl.store(residual_ptr + base + at, total, mask=mask)
        squares += total * total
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
        total = tl.load(residual_ptr + base + at, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + at, mask=mask, other=0.0).to(tl.float32)
        # A zero-centred weight scales by `1 + w`, the one added in FP32.
        if CENTRED:
            w = w + 1.0
        if DEFECT == 2:
            w = tl.where(at == columns - 1, -w, w)
        tl.store(out_ptr + base + at, total * scale * w, mask=mask)
        if DEFECT == 1:
            # The stream gains the sum only after the normalization read the
            # stale one.
            x = tl.load(x_ptr + base + at, mask=mask, other=0.0).to(tl.float32)
            tl.store(residual_ptr + base + at, x + total, mask=mask)
