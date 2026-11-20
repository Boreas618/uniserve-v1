"""Weight-only product: the Triton source of the ``dequant_gemm`` operator.

```text
out = x · decode(W)ᵀ + bias
```

One program computes a ``BLOCK_M x BLOCK_N`` tile of the product, decoding
the weight tile by tile in registers (``dequant_tile.py``, which states the
two encodings) and accumulating in FP32; an NVFP4 weight's tensor scale
multiplies the accumulator once, the bias is added in FP32, and the tile is
rounded once into the output.

The kernel body imports nothing but Triton and its sibling helpers.
"""

import triton
import triton.language as tl
from dequant_tile import product


@triton.jit
def _dequant_gemm_kernel(
    x_ptr,
    values_ptr,
    scales_ptr,
    scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    k,
    x_row_stride,
    out_row_stride,
    PACKING: tl.constexpr,  # noqa: N803
    BIAS: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    BLOCK_ROWS: tl.constexpr,  # noqa: N803
):
    """One output tile; grid ``(cdiv(m, BLOCK_M), cdiv(n, BLOCK_N))``.

    ``x`` is ``[m, k]`` and ``out`` ``[m, n]``, both of one 16-bit type with
    unit column stride, their rows ``x_row_stride`` and ``out_row_stride``
    apart; ``scale`` holds an NVFP4 matrix's FP32 tensor scale (unread for FP8
    blocks); ``bias`` is ``[n]`` in the output type when ``BIAS``.
    """
    dtype = out_ptr.dtype.element_ty

    x_rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    x_mask = x_rows < m
    row_mask = rows < n

    accumulator = product(
        x_ptr,
        x_rows,
        x_mask,
        x_row_stride,
        values_ptr,
        scales_ptr,
        rows,
        row_mask,
        k,
        dtype,
        PACKING,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        BLOCK_ROWS,
    )
    if PACKING == "nvfp4":
        accumulator = accumulator * tl.load(scale_ptr)
    if BIAS:
        bias = tl.load(bias_ptr + rows, mask=row_mask, other=0.0)
        accumulator = accumulator + bias.to(tl.float32)[None, :]

    tl.store(
        out_ptr + x_rows[:, None].to(tl.int64) * out_row_stride + rows[None, :],
        accumulator.to(dtype),
        mask=x_mask[:, None] & row_mask[None, :],
    )
