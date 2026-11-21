"""One pass of the antialiased bicubic resize of 8-bit images (Triton).

The ``resize_bicubic`` operator resizes ``[channels, rows, columns]`` 8-bit
planes as torch's native ``uint8`` kernel of ``interpolate(..., mode="bicubic",
antialias=True)`` does, in two separable passes: along the columns
(``HORIZONTAL``), then along the rows of the horizontal pass's 8-bit result.

The filter of a pass is the host's (``builtin-kernels/src/pixels.rs``): for each
output position along the filtered axis, the first source position it reads
(``starts``), how many it reads (``counts``) and the reference's int16
fixed-point weights, ``taps`` words reserved per output (``weights``, held in
32-bit words). An output element is

    total = 2^(precision - 1) + Σ_k source[start + k] · weight[k]
    clamp(total >> precision, 0, 255)

with 32-bit integer accumulation and an arithmetic shift, the reference's
``basic_loop_aa_horizontal<uint8_t>`` and ``..._vertical<uint8_t>``. Integer
arithmetic leaves no rounding to the order of the sum, so the result is the
reference's to the bit.

The source is read through its three strides (an interleaved frame permuted to
its channels first), the output is contiguous ``[channels, rows, columns]`` of
the pass's extents. Extents and strides are launch values, so one module serves
every image.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch


@triton.jit
def _resize_bicubic_kernel(
    source,
    starts,
    counts,
    weights,
    out,
    channels,
    rows,
    columns,
    stride_channel,
    stride_row,
    stride_column,
    taps,
    precision,
    HORIZONTAL: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Store one block of a pass's output.

    Grid: ``ceil(channels · rows · columns / BLOCK)`` programs, ``rows`` and
    ``columns`` the pass's output extents. A horizontal pass reads the source
    row of its output row; a vertical pass reads the source column of its output
    column.
    """
    dependent_launch.prologue(PDL)

    program = tl.program_id(0)
    # The extents and strides arrive as 64-bit scalars, so the index is widened
    # to match them once.
    index = (program * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    live = index < channels * rows * columns

    column = index % columns
    row = (index // columns) % rows
    channel = index // (columns * rows)

    # The output position along the filtered axis selects the filter row.
    if HORIZONTAL:
        filtered = column
    else:
        filtered = row
    start = tl.load(starts + filtered, mask=live, other=0).to(tl.int64)
    count = tl.load(counts + filtered, mask=live, other=0)

    # The half-unit bias, then the taps in order; masked taps add nothing.
    total = tl.full([BLOCK], 1, tl.int32) << (precision - 1)
    for tap in range(0, taps):
        reads = live & (tap < count)
        weight = tl.load(weights + filtered * taps + tap, mask=reads, other=0)
        if HORIZONTAL:
            at = (
                channel * stride_channel
                + row * stride_row
                + (start + tap) * stride_column
            )
        else:
            at = (
                channel * stride_channel
                + (start + tap) * stride_row
                + column * stride_column
            )
        sample = tl.load(source + at, mask=reads, other=0).to(tl.int32)
        total += sample * weight

    value = tl.minimum(tl.maximum(total >> precision, 0), 255)
    tl.store(out + index, value.to(tl.uint8), mask=live)
