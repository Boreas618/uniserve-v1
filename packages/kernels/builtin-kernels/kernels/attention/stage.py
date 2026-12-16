"""The staging of a verification's queries for the generation kernels.

A step of one stride lays row `r` of its batch over the span of tokens
`r · span .. (r + 1) · span`, its `queries[r]` queries first and the span's
other tokens no row's. trtllm-gen's generation kernels read `span` queries of
every row at that stride and place query `i` of a row at key position
`length − span + i`: the last query of a span at the row's last key. So that a
row of fewer queries attends with its real length, its queries are staged at
the end of the span: staged slot `(r, i)` holds token `r · span + i − shift`,
`shift = span − queries[r]`, for `i ≥ shift`, and zero before it. Query `j`
then sits at `length − queries[r] + j`, its own position, and the slots before
it at earlier positions of the row, so no query reads past the row's keys.

`GATHER` moves tokens into the staged layout. Its inverse moves the staged
outputs back: token `r · span + j` takes staged slot `(r, shift + j)` for
`j < queries[r]`, and every other token of the span is written as zero, so a
token no row owns holds no stale bytes for a later layer to read.

One program writes `BLOCK` elements of one row of the target, `[rows · span,
width]` with row stride `target_row_stride`; each row of the source has
`width` contiguous elements at stride `source_row_stride`.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch


@triton.jit(
    do_not_specialize=[
        "source_row_stride",
        "target_row_stride",
        "span",
        "width",
    ]
)
def _stage_kernel(
    source_ptr,
    target_ptr,
    queries_ptr,
    source_row_stride,
    target_row_stride,
    span,
    width,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,  # noqa: N803
):
    dependent_launch.prologue(PDL)
    slot = tl.program_id(0)
    row = slot // span
    place = slot - row * span

    # A row states at most its span of queries; a larger count is read as the
    # whole span.
    count = tl.minimum(tl.load(queries_ptr + row).to(tl.int32), span)
    shift = span - count
    if GATHER:
        source_place = place - shift
        valid = place >= shift
    else:
        source_place = place + shift
        valid = place < count

    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = columns < width
    source = (row * span + source_place).to(tl.int64)
    value = tl.load(
        source_ptr + source * source_row_stride + columns,
        mask=inside & valid,
        other=0.0,
    )
    tl.store(
        target_ptr + slot.to(tl.int64) * target_row_stride + columns,
        value,
        mask=inside,
    )
