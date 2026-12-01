"""The MXFP8 encoding of activation rows, a Triton source of `mxfp4_fused_moe`.

Each block of 32 elements of a row is encoded under one UE8M0 scale, as
FlashInfer encodes the activations of its MXFP4 products
(``cvt_warp_fp16_to_mxfp8``):

```text
s      = max_{i in block} |x_i| · (1 / 448)     FP32, rounded to nearest
scale  = 2^ceil(log2 s)                         the UE8M0 code of s rounded up
code_i = e4m3(clamp(x_i / scale, -448, 448))    rounded to nearest even
```

``1 / 448`` is the FP32 constant rounded to nearest, which is also what the
device's approximate reciprocal FlashInfer multiplies by returns. The UE8M0
codes range over ``2^-127 .. 2^127``: an ``s`` at or below ``2^-127`` (a block
of zeros, or of magnitudes below ``448 · 2^-127``) takes code 0, whose block
FlashInfer encodes as zeros, as this encoder does.

``codes`` is ``[rows, columns]`` U8 (E4M3 bytes) and ``scales`` ``[rows,
columns / 32]`` U8 (UE8M0 exponents, biased by 127), row-major: the routed first
product gathers each permuted row's token, codes and scales alike. One program
encodes ``BLOCKS`` blocks of one row.

The kernel body imports nothing but Triton.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch


@triton.jit
def _mxfp8_rows_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    rows,
    columns,
    x_stride,
    BLOCKS: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """Encode ``BLOCKS`` blocks of 32 elements of row ``program_id(0)``."""
    dependent_launch.prologue(PDL)
    row = tl.program_id(0)
    first = tl.program_id(1) * BLOCKS
    if row >= rows:
        return

    blocks = first + tl.arange(0, BLOCKS)
    lanes = tl.arange(0, 32)
    columns_of = blocks[:, None] * 32 + lanes[None, :]
    inside = columns_of < columns
    x = tl.load(
        x_ptr + row.to(tl.int64) * x_stride + columns_of, mask=inside, other=0.0
    ).to(tl.float32)

    # The block's scale rounded up to a power of two (UE8M0's round toward
    # +inf): a normal `s`'s biased exponent, one more when it has a mantissa;
    # a subnormal `s` rounds up to 2^-127 (code 0) or 2^-126 (code 1).
    largest = tl.max(tl.abs(x), axis=1)
    s = largest * (1.0 / 448.0)
    bits = s.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent = tl.where(
        exponent > 0,
        exponent + (mantissa != 0).to(tl.int32),
        (mantissa > 0x400000).to(tl.int32),
    )
    exponent = tl.minimum(exponent, 254)

    # The scale's reciprocal 2^(127 - exponent), built from its bits so it is
    # exact (a finite input's `s` is below 2^120, so its field is positive);
    # code 0 encodes its block as zeros, FlashInfer's sentinel.
    inverse = tl.where(
        exponent > 0, ((254 - exponent) << 23).to(tl.float32, bitcast=True), 0.0
    )

    scaled = tl.clamp(x * inverse[:, None], -448.0, 448.0)
    codes = scaled.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(
        codes_ptr + row.to(tl.int64) * columns + columns_of,
        codes.to(tl.uint8, bitcast=True),
        mask=inside,
    )
    tl.store(
        scales_ptr + row.to(tl.int64) * (columns // 32) + blocks,
        exponent.to(tl.uint8),
        mask=blocks * 32 < columns,
    )
