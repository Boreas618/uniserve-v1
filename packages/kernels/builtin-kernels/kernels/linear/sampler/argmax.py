"""Largest value of a row: the Triton source of the ``argmax`` operator.

One program reads one row and stores the index of its largest value, the lowest
index among equals. A row without a positive temperature selects this way.

A vocabulary (151936) is not a power of two, and ``tl.arange`` builds
power-of-two ranges only. The row is traversed in tiles of ``BLOCK``, with the
running result kept across tiles -- a later tile replaces it only when its
largest value is strictly greater, which keeps the lowest index among equals.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch


@triton.jit(do_not_specialize=["rows", "width"])
def _argmax_kernel(
    values_ptr,
    out_ptr,
    rows,
    width,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Store the index of one row's largest value.

    ``values`` is ``[rows, width]`` and ``out`` ``[rows]`` i32. Grid: (rows,).
    """
    dependent_launch.prologue(PDL)

    row = tl.program_id(0).to(tl.int64)
    base = row * width
    best_value = tl.full([1], float("-inf"), tl.float32)
    best_index = tl.full([1], 0, tl.int32) + width
    for tile in range(tl.cdiv(width, BLOCK)):
        columns = tile * BLOCK + tl.arange(0, BLOCK)
        inside = columns < width
        values = tl.load(
            values_ptr + base + columns, mask=inside, other=float("-inf")
        )
        largest = tl.max(values, axis=0).to(tl.float32)
        index = tl.min(
            tl.where(values == largest, columns, width).to(tl.int32), axis=0
        )
        take = largest > best_value
        best_value = tl.where(take, largest, best_value)
        best_index = tl.where(take, index, best_index)
    tl.store(
        out_ptr + row + tl.arange(0, 1), best_index.to(out_ptr.dtype.element_ty)
    )
