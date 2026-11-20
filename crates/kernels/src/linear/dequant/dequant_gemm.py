"""Weight-only products: the Triton source of ``dequant_gemm``, ``gather_dequant_gemm`` and
``route_dequant_gemm``.

A weight-only export keeps the activations in 16 bits and stores only the weight encoded. Every
program here loads a tile of the stored weight, decodes it in registers into the activation's
type and multiplies it there with a tensor-core product accumulated in FP32; the decoded matrix
never exists in memory. Two packings are read, a compile-time parameter of each program:

* ``PACKING == "nvfp4"`` (ModelOpt ``W4A16_NVFP4``): ``values`` is ``[n, k / 2]`` bytes, two E2M1
  codes a byte along the contraction, the even element in the low nibble; ``scales`` is
  ``[n, k / 16]`` E4M3, one scale per sixteen elements; one FP32 tensor scale per matrix
  multiplies the accumulator. ``code · block scale`` is exact in BF16 and in FP16 (a two-bit by
  a three-bit mantissa), so the decoded tile is the stored weight up to the tensor scale, which
  is applied once to the FP32 sum.
* ``PACKING == "fp8_blocks"`` (ModelOpt ``FP8_PB_WO``): ``values`` is ``[n, k]`` E4M3 and
  ``scales`` ``[cdiv(n, BLOCK_ROWS), cdiv(k, BLOCK_COLUMNS)]`` FP32, one scale per block of the
  matrix. An E4M3 code is exact in BF16 and FP16, so the program multiplies codes and applies
  each block's scale to that block's partial sum in FP32: ``BLOCK_K`` is the block's columns and
  ``BLOCK_N`` divides its rows.

The grouped forms read the expert sort's maps: tiles of ``TILE`` permuted rows, each owned by one
expert of the stack (``tile_to_expert``), its live rows ending at ``tile_to_limit``. A program
covers ``BLOCK_M`` rows of one tile; a program past the live tiles or past its tile's rows
returns at once, so the grid is the bucket's worst case and every replay launches the same
programs. The gathered form reads token rows through ``permuted_to_token`` and computes the
gated product ``act(gate) · up`` of an ``[up; gate]`` stack (each expert ``2 · width`` rows, the
up rows first); the routed form reads the permuted rows themselves.

The kernel bodies import nothing but Triton: operand checks and launch constants stay with the
operators' Rust side.
"""

import triton
import triton.language as tl


@triton.jit
def _e2m1(codes):
    """The FP32 value of each E2M1 code in the low four bits of ``codes``, by its bits.

    Bit 3 is the sign; the three magnitude bits are an exponent ``e`` of two bits and a mantissa
    ``m`` of one: ``2^(e − 1) · (1 + m / 2)`` for ``e > 0``, the subnormal ``m / 2`` for ``e = 0``
    (0, 0.5, 1, 1.5, 2, 3, 4, 6). As FP32 bits a normal code is the biased exponent ``e + 126``
    and the mantissa's top bit ``m``; the subnormal 0.5 is the exponent 126 alone.
    """
    codes = codes.to(tl.uint32)
    exponent = (codes >> 1) & 3
    mantissa = codes & 1
    normal = ((exponent + 126) << 23) | (mantissa << 22)
    magnitude = tl.where(exponent == 0, mantissa * (126 << 23), normal)
    return (magnitude | ((codes & 8) << 28)).to(tl.float32, bitcast=True)


@triton.jit
def _activate(gate, ACTIVATION: tl.constexpr):  # noqa: N803
    """The gated product's activation of an FP32 tile: SiLU or tanh-approximated GELU."""
    if ACTIVATION == "silu":
        return gate / (1.0 + tl.exp(-gate))
    else:
        # 0.5 · x · (1 + tanh(u)) is x · sigmoid(2u), u = sqrt(2 / pi) · (x + 0.044715 x³).
        inner = 1.5957691216057308 * (gate + 0.044715 * gate * gate * gate)
        return gate / (1.0 + tl.exp(-inner))


@triton.jit
def _nvfp4_tile(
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
    """The decoded ``[BLOCK_K, BLOCK_N]`` tile of an NVFP4 matrix's ``rows`` at the contraction
    elements ``start .. start + BLOCK_K``, in ``DTYPE``, block scales applied, tensor scale not.

    ``values_ptr`` and ``scales_ptr`` point at the matrix's first row; a row is ``k / 2`` bytes
    and ``k / 16`` scales. Byte ``j`` of a row holds element ``2j`` in its low nibble and
    ``2j + 1`` in its high one.
    """
    pairs = start // 2 + tl.arange(0, BLOCK_K // 2)
    packed = tl.load(
        values_ptr + rows[:, None].to(tl.int64) * (k // 2) + pairs[None, :],
        mask=row_mask[:, None] & (pairs < k // 2)[None, :],
        other=0,
    )
    # [BLOCK_N, BLOCK_K / 2, 2] → [BLOCK_N, BLOCK_K]: element 2j is the low nibble of byte j.
    decoded = tl.reshape(
        tl.join(_e2m1(packed & 15), _e2m1(packed >> 4)), (BLOCK_N, BLOCK_K)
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

    # Elements past the contraction decode from masked bytes and scales, which are zero.
    return tl.trans(tl.reshape(decoded, (BLOCK_N, BLOCK_K)).to(DTYPE))


@triton.jit
def _product(
    x_ptr,
    x_rows,
    x_mask,
    x_row_stride,
    values_ptr,
    scales_ptr,
    rows,
    row_mask,
    n,
    k,
    DTYPE: tl.constexpr,  # noqa: N803
    PACKING: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    BLOCK_ROWS: tl.constexpr,  # noqa: N803
):
    """The FP32 ``[BLOCK_M, BLOCK_N]`` sum ``x[x_rows] · w[rows]ᵀ`` over the whole contraction,
    every scale of the packing applied but an NVFP4 matrix's tensor scale.

    ``x_rows`` are row indices of ``x`` (rows ``x_row_stride`` elements apart) and ``rows`` the
    weight's output rows, ``n`` of them in the matrix whose first row ``values_ptr`` and
    ``scales_ptr`` point at.
    """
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
            w = _nvfp4_tile(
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
            # One block of the matrix spans the tile's columns: BLOCK_K is its width, and each
            # output column reads its own block's scale.
            blocks_per_row = tl.cdiv(k, BLOCK_K)
            scale = tl.load(
                scales_ptr
                + (rows // BLOCK_ROWS) * blocks_per_row
                + start // BLOCK_K,
                mask=row_mask,
                other=0.0,
            )
            accumulator += partial * scale[None, :]

    return accumulator


@triton.jit(do_not_specialize=["m"])
def _dequant_gemm_kernel(
    x_ptr,
    values_ptr,
    scales_ptr,
    tensor_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    k,
    x_row_stride,
    PACKING: tl.constexpr,  # noqa: N803
    BIAS: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    BLOCK_ROWS: tl.constexpr,  # noqa: N803
):
    """One output tile of ``out = x · decode(w)ᵀ (+ bias)``; grid
    ``(cdiv(m, BLOCK_M), cdiv(n, BLOCK_N))``.

    ``x`` is ``[m, k]`` with rows ``x_row_stride`` apart and ``out`` ``[m, n]`` contiguous, both
    of one 16-bit type; ``tensor_scale_ptr`` holds an NVFP4 matrix's FP32 tensor scale (unread
    for FP8 blocks); ``bias`` is ``[n]`` in the output type when ``BIAS``.
    """
    dtype = out_ptr.dtype.element_ty

    x_rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    x_mask = x_rows < m
    row_mask = rows < n

    accumulator = _product(
        x_ptr,
        x_rows,
        x_mask,
        x_row_stride,
        values_ptr,
        scales_ptr,
        rows,
        row_mask,
        n,
        k,
        dtype,
        PACKING,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        BLOCK_ROWS,
    )
    if PACKING == "nvfp4":
        accumulator = accumulator * tl.load(tensor_scale_ptr)
    if BIAS:
        bias = tl.load(bias_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        accumulator = accumulator + bias[None, :]

    tl.store(
        out_ptr + x_rows[:, None].to(tl.int64) * n + rows[None, :],
        accumulator,
        mask=x_mask[:, None] & row_mask[None, :],
    )


@triton.jit
def _grouped_dequant_gemm_kernel(
    x_ptr,
    values_ptr,
    scales_ptr,
    tensor_scales_ptr,
    tile_to_expert_ptr,
    tile_to_limit_ptr,
    permuted_to_token_ptr,
    live_tiles_ptr,
    out_ptr,
    width,
    k,
    x_row_stride,
    experts,
    PACKING: tl.constexpr,  # noqa: N803
    GATHER: tl.constexpr,  # noqa: N803
    GATED: tl.constexpr,  # noqa: N803
    ACTIVATION: tl.constexpr,  # noqa: N803
    TILE: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    BLOCK_ROWS: tl.constexpr,  # noqa: N803
):
    """``BLOCK_M`` rows of one sorted tile by ``BLOCK_N`` output columns of a grouped product;
    grid ``(tiles · TILE / BLOCK_M, cdiv(width, BLOCK_N))``.

    Each expert's matrix has ``2 · width`` rows when ``GATED`` (its up rows, then its gate rows)
    and ``width`` otherwise, over ``k`` elements. ``out`` is ``[permuted rows, width]``
    contiguous in the rows' type; only live rows are written. With ``GATHER``, permuted row
    ``p`` reads token row ``permuted_to_token[p]`` of ``x``, otherwise row ``p``.
    ``tensor_scales`` is an NVFP4 stack's FP32 tensor scales, ``[2, experts]`` (up, then gate)
    when ``GATED`` and ``[1, experts]`` otherwise; FP8 blocks read none.
    """
    dtype = out_ptr.dtype.element_ty
    per_tile: tl.constexpr = TILE // BLOCK_M

    program = tl.program_id(0)
    tile = program // per_tile
    if tile >= tl.load(live_tiles_ptr):
        return
    first = tile * TILE + (program % per_tile) * BLOCK_M
    limit = tl.load(tile_to_limit_ptr + tile)
    if first >= limit:
        return
    expert = tl.load(tile_to_expert_ptr + tile).to(tl.int64)

    permuted = first + tl.arange(0, BLOCK_M)
    live = permuted < limit
    if GATHER:
        x_rows = tl.load(permuted_to_token_ptr + permuted, mask=live, other=0)
    else:
        x_rows = permuted

    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < width
    stack_rows = 2 * width if GATED else width
    if PACKING == "nvfp4":
        values = values_ptr + expert * stack_rows * (k // 2)
        scales = scales_ptr + expert * stack_rows * (k // 16)
    else:
        values = values_ptr + expert * stack_rows * k
        scales = scales_ptr + expert * tl.cdiv(
            stack_rows, BLOCK_ROWS
        ) * tl.cdiv(k, BLOCK_K)

    accumulator = _product(
        x_ptr,
        x_rows,
        live,
        x_row_stride,
        values,
        scales,
        rows,
        row_mask,
        stack_rows,
        k,
        dtype,
        PACKING,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        BLOCK_ROWS,
    )
    if PACKING == "nvfp4":
        accumulator = accumulator * tl.load(tensor_scales_ptr + expert)

    if GATED:
        gate = _product(
            x_ptr,
            x_rows,
            live,
            x_row_stride,
            values,
            scales,
            width + rows,
            row_mask,
            stack_rows,
            k,
            dtype,
            PACKING,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            BLOCK_ROWS,
        )
        if PACKING == "nvfp4":
            gate = gate * tl.load(tensor_scales_ptr + experts + expert)
        accumulator = _activate(gate, ACTIVATION) * accumulator

    tl.store(
        out_ptr + permuted[:, None].to(tl.int64) * width + rows[None, :],
        accumulator,
        mask=live[:, None] & row_mask[None, :],
    )
