"""The routed experts' weight-only products, a Triton source.

``dequant_fused_moe`` computes its two products over the sort's tiles: the
sort (``moe/sort*``) puts each route of a held expert at a permuted row, the
routes of one expert in tiles of ``BLOCK_M`` rows (``tile_to_expert``,
``tile_to_limit``). One program computes ``BLOCK_M`` rows of one tile by
``BLOCK_N`` output columns, decoding its expert's weight tile by tile in
registers as ``dequant_gemm`` does (``linear/dequant/dequant_tile.py``, which
states the two encodings) and accumulating in FP32:

* the first product (``GATED``) gathers each permuted row's token row of the
  hidden states and writes ``act(decode(gate_e) · x) ⊙ (decode(up_e) · x)``,
  the expert's matrix holding its up rows then its gate rows;
* the second product reads the permuted rows in place and writes
  ``decode(down_e) · gated``, one unweighted row a route, which the combine
  (``moe/combine*``) sums.

An NVFP4 stack's per-expert tensor scales multiply the FP32 sums once, and
each output is rounded once into the activations' type. Tiles past the ones
that hold routes, and a tile's rows past its live ones, write nothing.

The kernel body imports nothing but Triton and its sibling helpers.
"""

import triton
import triton.language as tl
from act_and_mul import activate
from dequant_tile import product


@triton.jit
def _dequant_experts_kernel(
    x_ptr,
    values_ptr,
    scales_ptr,
    tensor_scales_ptr,
    tile_to_expert_ptr,
    tile_to_limit_ptr,
    permuted_to_token_ptr,
    working_ptr,
    out_ptr,
    width,
    k,
    held,
    x_row_stride,
    PACKING: tl.constexpr,  # noqa: N803
    GATED: tl.constexpr,  # noqa: N803
    ACTIVATION: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    BLOCK_ROWS: tl.constexpr,  # noqa: N803
):
    """One tile's rows by ``BLOCK_N`` output columns; grid
    ``(tiles, cdiv(width, BLOCK_N))``.

    Each held expert's matrix has ``2 · width`` rows when ``GATED`` (its up
    rows, then its gate rows) and ``width`` otherwise, over ``k`` elements, in
    the packing's layout (``values`` and ``scales`` the stacks of ``held``
    matrices). ``x`` holds the rows the product reads, ``x_row_stride``
    elements apart: the tokens' hidden states, gathered through
    ``permuted_to_token`` when ``GATED``, or the gated permuted rows. ``out`` is
    ``[tiles · BLOCK_M, width]`` contiguous in ``x``'s type. ``tensor_scales``
    is an NVFP4 stack's FP32 tensor scales, ``[2, held]`` (up, then gate) when
    ``GATED`` and ``[held]`` otherwise; FP8 blocks read none.
    """  # noqa: D205
    dtype = out_ptr.dtype.element_ty

    tile = tl.program_id(0)
    if tile >= tl.load(working_ptr):
        return
    limit = tl.load(tile_to_limit_ptr + tile)
    permuted = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    live = permuted < limit
    expert = tl.load(tile_to_expert_ptr + tile).to(tl.int64)

    if GATED:
        x_rows = tl.load(permuted_to_token_ptr + permuted, mask=live, other=0)
    else:
        x_rows = permuted

    # The expert's matrix within the stacks: its values and its block scales.
    stack_rows = 2 * width if GATED else width
    if PACKING == "nvfp4":
        values = values_ptr + expert * stack_rows * (k // 2)
        scales = scales_ptr + expert * stack_rows * (k // 16)
    else:
        values = values_ptr + expert * stack_rows * k
        blocks = tl.cdiv(stack_rows, BLOCK_ROWS) * tl.cdiv(k, BLOCK_K)
        scales = scales_ptr + expert * blocks

    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < width
    accumulator = product(
        x_ptr,
        x_rows,
        live,
        x_row_stride,
        values,
        scales,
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
        accumulator = accumulator * tl.load(tensor_scales_ptr + expert)

    if GATED:
        gate = product(
            x_ptr,
            x_rows,
            live,
            x_row_stride,
            values,
            scales,
            width + rows,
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
            gate = gate * tl.load(tensor_scales_ptr + held + expert)
        accumulator = activate(gate, ACTIVATION) * accumulator

    tl.store(
        out_ptr + permuted[:, None].to(tl.int64) * width + rows[None, :],
        accumulator.to(dtype),
        mask=live[:, None] & row_mask[None, :],
    )
