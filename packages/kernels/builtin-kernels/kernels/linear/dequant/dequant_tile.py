"""The weight-only products' decoding: encoded weight tiles in registers.

A product's tile of an encoded weight is decoded in registers and multiplied
with a 16-bit activation.

A weight-only encoding keeps the activations in 16 bits and only the weight
encoded; a product loads a tile of the stored weight, decodes it in registers
into the activation's type and multiplies it there with a tensor-core product
accumulated in FP32, so the decoded matrix never exists in memory. Two
encodings are read, a compile-time parameter (``PACKING``) of every program:

* ``"nvfp4"`` (ModelOpt ``W4A16_NVFP4``): ``values`` is ``[n, k / 2]`` bytes,
  two E2M1 codes a byte along the contraction, the even element in the low
  nibble; ``scales`` is ``[n, k / 16]`` E4M3, one per sixteen elements; one
  FP32 tensor scale multiplies the matrix. ``code · block scale`` is exact in
  BF16 and in FP16 (a two-bit by a three-bit mantissa), so the decoded tile is
  the stored weight up to the tensor scale, which the caller applies once to
  the FP32 sum.
* ``"fp8_blocks"`` (ModelOpt ``FP8_PB_WO``): ``values`` is ``[n, k]`` E4M3 and
  ``scales`` ``[cdiv(n, BLOCK_ROWS), cdiv(k, BLOCK_K)]`` FP32, one factor per
  block of the matrix. An E4M3 code is exact in BF16 and FP16, so the product
  multiplies codes and applies each block's factor to that block's partial sum
  in FP32: ``BLOCK_K`` is a block's columns.

These are ``@triton.jit`` helpers a product's kernel calls; they import
nothing but Triton.
"""

import triton
import triton.language as tl


@triton.jit
def e2m1(codes):
    """The FP32 value of each E2M1 code in the low four bits of ``codes``.

    Bit 3 is the sign; the three magnitude bits are an exponent ``e`` of two
    bits and a mantissa ``m`` of one: ``2^(e - 1) · (1 + m / 2)`` for
    ``e > 0``, the subnormal ``m / 2`` for ``e = 0`` (0, 0.5, 1, 1.5, 2, 3, 4,
    6). As FP32 bits a normal code is the biased exponent ``e + 126`` and the
    mantissa's top bit ``m``; the subnormal 0.5 is the exponent 126 alone.
    """
    codes = codes.to(tl.uint32)
    exponent = (codes >> 1) & 3
    mantissa = codes & 1
    normal = ((exponent + 126) << 23) | (mantissa << 22)
    magnitude = tl.where(exponent == 0, mantissa * (126 << 23), normal)
    return (magnitude | ((codes & 8) << 28)).to(tl.float32, bitcast=True)


@triton.jit
def nvfp4_tile(
    values_ptr,
    scales_ptr,
    rows,
    row_mask,
    start,
    k,
    DTYPE: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
):
    """The decoded ``[BLOCK_K, BLOCK_N]`` tile of an NVFP4 matrix's ``rows``
    at the contraction elements ``start .. start + BLOCK_K``, in ``DTYPE``,
    block scales applied, tensor scale not.

    ``values_ptr`` and ``scales_ptr`` point at the matrix's first row; a row
    is ``k / 2`` bytes and ``k / 16`` scales. Byte ``j`` of a row holds
    element ``2j`` in its low nibble and ``2j + 1`` in its high one.
    """  # noqa: D205
    pairs = start // 2 + tl.arange(0, BLOCK_K // 2)
    packed = tl.load(
        values_ptr + rows[:, None].to(tl.int64) * (k // 2) + pairs[None, :],
        mask=row_mask[:, None] & (pairs < k // 2)[None, :],
        other=0,
    )
    # [BLOCK_N, BLOCK_K / 2, 2] -> [BLOCK_N, BLOCK_K]: element 2j is the low
    # nibble of byte j.
    decoded = tl.reshape(
        tl.join(e2m1(packed & 15), e2m1(packed >> 4)), (BLOCK_N, BLOCK_K)
    )

    groups = start // 16 + tl.arange(0, BLOCK_K // 16)
    scale = tl.load(
        scales_ptr + rows[:, None].to(tl.int64) * (k // 16) + groups[None, :],
        mask=row_mask[:, None] & (groups < k // 16)[None, :],
        other=0.0,
    ).to(tl.float32)
    decoded = (
        tl.reshape(decoded, (BLOCK_N, BLOCK_K // 16, 16)) * scale[:, :, None]
    )

    # Elements past the contraction decode from masked bytes and scales, which
    # are zero.
    return tl.trans(tl.reshape(decoded, (BLOCK_N, BLOCK_K)).to(DTYPE))


@triton.jit
def product(
    x_ptr,
    x_rows,
    x_mask,
    x_row_stride,
    values_ptr,
    scales_ptr,
    rows,
    row_mask,
    k,
    DTYPE: tl.constexpr,  # noqa: N803
    PACKING: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    BLOCK_ROWS: tl.constexpr,  # noqa: N803
):
    """The FP32 ``[BLOCK_M, BLOCK_N]`` sum ``x[x_rows] · decode(w[rows])ᵀ``
    over the whole contraction, every scale of the packing applied but an
    NVFP4 matrix's tensor scale.

    ``x_rows`` are row indices of ``x`` (rows ``x_row_stride`` elements apart)
    and ``rows`` the weight's output rows, of the matrix whose first row
    ``values_ptr`` and ``scales_ptr`` point at.
    """  # noqa: D205
    depth = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_base = x_ptr + x_rows[:, None].to(tl.int64) * x_row_stride

    for start in range(0, k, BLOCK_K):
        reach = start + depth
        depth_mask = reach < k
        x = tl.load(
            x_base + reach[None, :],
            mask=x_mask[:, None] & depth_mask[None, :],
            other=0.0,
        ).to(DTYPE)
        if PACKING == "nvfp4":
            w = nvfp4_tile(
                values_ptr,
                scales_ptr,
                rows,
                row_mask,
                start,
                k,
                DTYPE,
                BLOCK_N,
                BLOCK_K,
            )
            accumulator = tl.dot(x, w, accumulator, out_dtype=tl.float32)
        else:
            codes = tl.load(
                values_ptr + rows[None, :].to(tl.int64) * k + reach[:, None],
                mask=row_mask[None, :] & depth_mask[:, None],
                other=0.0,
            )
            partial = tl.dot(x, codes.to(DTYPE), out_dtype=tl.float32)
            # One block of the matrix spans the step's columns (BLOCK_K is its
            # width), and each output column reads its own block's factor.
            blocks_per_row = tl.cdiv(k, BLOCK_K)
            scale = tl.load(
                scales_ptr
                + (rows // BLOCK_ROWS).to(tl.int64) * blocks_per_row
                + start // BLOCK_K,
                mask=row_mask,
                other=0.0,
            )
            accumulator += partial * scale[None, :]

    return accumulator
