"""A tensor's measured scale: the Triton source of ``dynamic_scale``.

```text
scale[0] = max(max_i |x_i|, 1e-12) / range
```

The measurement is a reduction over the whole tensor in two launches: every
program of ``_absmax_kernel`` folds a strided share of the elements into one
partial magnitude, and the single program of ``_dynamic_scale_kernel`` folds
the partials and writes the scale. Every magnitude widens to FP32 exactly, the
fold is a maximum (exact in any order) and the one division is ``div_rn``, so
the scale is the IEEE result of the formula whatever the grid.

The kernel bodies import nothing but Triton.
"""

import triton
import triton.language as tl

#: The floor of the largest magnitude: a tensor of zeros keeps a positive
#: scale, under which its codes are zeros.
FLOOR = tl.constexpr(1e-12)


@triton.jit
def _absmax_kernel(
    x_ptr,
    partials_ptr,
    elements,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Fold every ``P``-th block of ``BLOCK`` elements; grid ``(P,)``.

    ``x`` is ``elements`` contiguous elements; program ``p`` writes the largest
    magnitude of the blocks ``p, p + P, ...`` into ``partials[p]`` (zero for a
    program past the last block, the fold's neutral value).
    """
    program = tl.program_id(0)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK
    lanes = tl.arange(0, BLOCK).to(tl.int64)

    best = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(program.to(tl.int64) * BLOCK, elements, stride):
        index = start + lanes
        values = tl.load(x_ptr + index, mask=index < elements, other=0.0)
        best = tl.maximum(best, tl.abs(values.to(tl.float32)))

    tl.store(partials_ptr + program, tl.max(best, axis=0))


@triton.jit
def _dynamic_scale_kernel(
    partials_ptr,
    scale_ptr,
    count,
    range_,
    TILE: tl.constexpr,  # noqa: N803
):
    """Fold ``count`` partials and write the scale; grid ``(1,)``.

    ``partials`` is ``[count]`` F32; ``scale`` is one F32 word.
    """
    best = tl.zeros([TILE], tl.float32)
    for start in range(0, count, TILE):
        index = start + tl.arange(0, TILE)
        values = tl.load(partials_ptr + index, mask=index < count, other=0.0)
        best = tl.maximum(best, values)

    amax = tl.maximum(tl.max(best, axis=0), FLOOR)
    tl.store(scale_ptr, tl.math.div_rn(amax, range_))
