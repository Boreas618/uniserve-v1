"""The difference of two tensors of one shape: the ``difference`` operator's source.

```text
out[0] = max |candidate[i] - reference[i]|   where they disagree
out[1] = max |reference[i]|                  over the reference's finite elements
```

One program reads one block of both inputs, each through its strides
(``strided.offsets``), and folds its block into ``out`` with an atomic maximum.
Both results are non-negative FP32 numbers or NaN, whose bit patterns order as
32-bit integers do (a NaN's above infinity's above every finite number's), so
the maximum is taken over the bits: a NaN difference survives every fold. The
caller zeroes ``out`` before the launch.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch, strided


@triton.jit
def _difference_kernel(
    reference,
    candidate,
    out,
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
    """Fold one block of the pair into ``out``.

    Grid: ``ceil(elements / BLOCK)`` programs. ``d1..d5`` are the inputs'
    extents, ``s0..s5`` the reference's strides and ``t0..t5`` the
    candidate's, right-aligned. ``out`` is FP32 ``[2]``, zero before the
    launch.
    """
    dependent_launch.prologue(PDL)

    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = index < elements
    reference_at = strided.offsets(
        index, d1, d2, d3, d4, d5, s0, s1, s2, s3, s4, s5, RANK
    )
    candidate_at = strided.offsets(
        index, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5, RANK
    )
    # The lanes past the end read nothing and count as zero once in FP32: a
    # fill value of the element type would cast a constant into it, which
    # Triton refuses for FP8.
    real = tl.load(reference + reference_at, mask=live).to(tl.float32)
    shadow = tl.load(candidate + candidate_at, mask=live).to(tl.float32)
    real = tl.where(live, real, 0.0)
    shadow = tl.where(live, shadow, 0.0)

    # Two NaN agree as two equal numbers do; any other pair differs by the
    # magnitude of its difference, NaN where exactly one of them is NaN.
    agree = (real == shadow) | ((real != real) & (shadow != shadow))
    gap = tl.where(agree, 0.0, tl.abs(shadow - real))
    magnitude = tl.abs(real)
    peak = tl.where(magnitude < float("inf"), magnitude, 0.0)

    bits = out.to(tl.pointer_type(tl.int32))
    tl.atomic_max(bits, tl.max(gap.to(tl.int32, bitcast=True), axis=0))
    tl.atomic_max(bits + 1, tl.max(peak.to(tl.int32, bitcast=True), axis=0))
