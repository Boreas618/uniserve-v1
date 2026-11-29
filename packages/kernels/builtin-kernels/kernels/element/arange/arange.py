"""Each element of a window set to its position: the ``arange`` source.

```text
destination[i] = i
```

One program stores one block of the destination's row-major elements. The
destination is addressed through its strides (``strided.offsets``): a
contiguous tensor, or a block of a larger one read with the larger one's
strides. The element type and the number of axes are compiled in; the shape
and the strides are words of the launch.

The position is the element's ``i64`` row-major index, converted to the
destination's integer type: a position wider than the type wraps, as an
integer conversion does.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch, strided


@triton.jit
def _arange_kernel(
    destination,
    elements,
    d1,
    d2,
    d3,
    d4,
    d5,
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
    """Store each element's position over one block of the destination.

    Grid: ``ceil(elements / BLOCK)`` programs. ``d1..d5`` are the
    destination's extents and ``t0..t5`` its strides, right-aligned.
    """
    dependent_launch.prologue(PDL)

    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = index < elements
    write_at = strided.offsets(
        index, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5, RANK
    )

    tl.store(
        destination + write_at,
        index.to(destination.dtype.element_ty),
        mask=live,
    )
