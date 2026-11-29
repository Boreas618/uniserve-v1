"""A strided source moved into a row-major window: ``copy_strided``'s source.

```text
destination[i] = source[i]
```

One program moves one block of the shape's row-major elements. Both sides
are addressed through their strides (``strided.offsets``): the source may be
any view, and the destination is a contiguous tensor or a block of a larger
one, read with the larger one's strides. The element type and the number of
axes are compiled in; the shape and both stride vectors are words of the
launch.

No element is converted, so the destination receives the source's bits. The
operator holds the destination to a layout in which no two elements share an
address, so the programs of one launch never write the same element.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch, strided


@triton.jit
def _copy_strided_kernel(
    source,
    destination,
    elements,
    d1,
    d2,
    d3,
    d4,
    d5,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    RANK: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Move one block of the source to where the destination holds it.

    Grid: ``ceil(elements / BLOCK)`` programs. ``d1..d5`` are the shape's
    extents; ``s0..s5`` and ``t0..t5`` are the strides of the source and of
    the destination, right-aligned.
    """
    dependent_launch.prologue(PDL)

    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = index < elements
    read_at = strided.offsets(
        index, d1, d2, d3, d4, d5, s0, s1, s2, s3, s4, s5, RANK
    )
    write_at = strided.offsets(
        index, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5, RANK
    )

    moved = tl.load(source + read_at, mask=live, other=0)
    tl.store(destination + write_at, moved, mask=live)


@triton.jit
def _copy_rows_kernel(
    source,
    destination,
    inner,
    chunks,
    d1,
    d2,
    d3,
    d4,
    d5,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    RANK: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Move one block of one row of the source to where the destination holds it.

    The copy of a view whose innermost axis is contiguous on both sides: ``inner`` elements a
    row, each row's first element addressed through the outer axes' strides. ``d1..d5``,
    ``s0..s5`` and ``t0..t5`` are the outer axes' extents and the two sides' strides of them,
    right-aligned over ``RANK`` axes as ``strided.offsets`` reads them, and ``chunks`` the
    blocks of ``BLOCK`` elements a row takes.

    Grid: ``rows * chunks`` programs, the blocks of each row one after another. A program takes
    its row apart once, so the elements of a block move with no index arithmetic of their own,
    which the element-wise copy above spends a division and a modulus per axis on.
    """
    dependent_launch.prologue(PDL)

    program = tl.program_id(0).to(tl.int64)
    row = program // chunks
    columns = (program % chunks) * BLOCK + tl.arange(0, BLOCK)
    live = columns < inner
    read_at = strided.offsets(row, d1, d2, d3, d4, d5, s0, s1, s2, s3, s4, s5, RANK)
    write_at = strided.offsets(row, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5, RANK)

    moved = tl.load(source + read_at + columns, mask=live, other=0)
    tl.store(destination + write_at + columns, moved, mask=live)
