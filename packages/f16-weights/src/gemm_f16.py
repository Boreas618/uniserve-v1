"""The product over FP16 weights: the Triton source of the package's ``gemm/f16`` kernel.

One program computes a ``BLOCK_M x BLOCK_N`` tile of ``out = x · wᵀ``: ``x`` is ``[m, k]`` rows
of BF16 or FP16, contiguous, ``w`` the ``[n, k]`` FP16 weight, contiguous, and ``out`` ``[m, n]``
in ``x``'s type. The rows are read in FP16 (an FP16 model's activations are FP16 already), the
tensor-core product accumulates in FP32, and the accumulator rounds once into the output. The
programs are ordered in groups of ``GROUP`` row tiles so that consecutive programs share the
weight's column tiles in cache.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["m"])
def _gemm_f16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    m,
    n,
    k,
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    GROUP: tl.constexpr,  # noqa: N803
):
    """One output tile; grid ``(cdiv(m, BLOCK_M) · cdiv(n, BLOCK_N),)``."""
    program = tl.program_id(0)
    row_tiles = tl.cdiv(m, BLOCK_M)
    column_tiles = tl.cdiv(n, BLOCK_N)
    in_group = GROUP * column_tiles
    first_row_tile = (program // in_group) * GROUP
    group_rows = tl.minimum(row_tiles - first_row_tile, GROUP)
    row_tile = first_row_tile + (program % in_group) % group_rows
    column_tile = (program % in_group) // group_rows

    rows = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = column_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)
    row_mask = rows < m
    column_mask = columns < n

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, k, BLOCK_K):
        reach = start + depth
        depth_mask = reach < k
        x = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * k + reach[None, :],
            mask=row_mask[:, None] & depth_mask[None, :],
            other=0.0,
        ).to(tl.float16)
        w = tl.load(
            w_ptr + columns[None, :].to(tl.int64) * k + reach[:, None],
            mask=column_mask[None, :] & depth_mask[:, None],
            other=0.0,
        )
        accumulator = tl.dot(x, w, accumulator, out_dtype=tl.float32)

    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * n + columns[None, :],
        accumulator,
        mask=row_mask[:, None] & column_mask[None, :],
    )
