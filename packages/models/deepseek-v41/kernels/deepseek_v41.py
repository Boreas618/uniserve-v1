"""The Triton programs of DeepSeek-V4.1.

The Triton programs of DeepSeek-V4.1: its block-scaled products, routed
experts, engram lookups, hyper-connections and its attention over a request's
rows of the appended context.

Every tensor is contiguous unless a stride argument states its rows' pitch.
A request's attention state is one row of ``width`` BF16 elements a position
of a plane of the base's paged context, a field of its pages in the device
arena: ``[pages, PAGE, width]`` whose pages lie ``page_stride`` elements apart
(the stride of their alignment; a page holds every plane of its block) and
whose rows of a page are contiguous. Position ``p`` of the request whose page
table row is ``tables[request]`` lies in row ``h = tables[request, p // PAGE]
· PAGE + p % PAGE`` (its handle), at element ``(h // PAGE) · page_stride + (h
% PAGE) · width`` of the plane (its offset), and each layer's and each source's
values lie at their own elements of it. Integer arguments are
``i64``; a block-scaled weight stores one E8M0 exponent byte per block (``2 **
(e - 127)``), an FP4 weight two E2M1 codes a byte, the element of the even
column in the low nibble.

A product of quantized operands is a block-scaled product of the tensor cores
(``tl.dot_scaled``): E4M3 activations with an E8M0 scale per 32 against E4M3 or
E2M1 weights with theirs, each product of two codes exact and the sums FP32, so
it is the reference's block-scaled product up to the order of its sums. The
weight is the product's first operand, so a decode's few rows are its narrow
side.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch

# The largest finite E4M3 value, the bound an activation is quantized against.
FP8_MAX = tl.constexpr(448.0)
# The largest E2M1 value.
FP4_MAX = tl.constexpr(6.0)

#: The page-table entry that names no page: `u32::MAX`, the device arena's
#: `NO_PAGE`, as the tables' u32 read of it.
NO_PAGE = tl.constexpr(0xFFFFFFFF)


@triton.jit
def _pow2_ceil(x):
    """The power of two at or above a positive FP32 value.

    ``2 ** ceil(log2(x))`` of a positive FP32 value, by its exponent bits:
    the UE8M0 scale the checkpoint's activations were trained with.
    """
    bits = x.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF).to(tl.int32)
    exponent += ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return (exponent << 23).to(tl.float32, bitcast=True)


@triton.jit
def _e8m0(code):
    """The FP32 value ``2 ** (code - 127)`` of E8M0 exponent bytes."""
    return (code.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fp4_round(x):
    """FP32 values rounded to E2M1, ties to the even code, saturating at 6."""
    m = tl.abs(x)
    r = tl.where(m <= 0.25, 0.0, 0.5)
    r = tl.where(m >= 0.75, 1.0, r)
    r = tl.where(m > 1.25, 1.5, r)
    r = tl.where(m >= 1.75, 2.0, r)
    r = tl.where(m > 2.5, 3.0, r)
    r = tl.where(m >= 3.5, 4.0, r)
    r = tl.where(m > 5.0, 6.0, r)
    return tl.where(x < 0, -r, r)


@triton.jit
def _fp8_dequant(x, GROUP: tl.constexpr):  # noqa: N803
    """A tile rounded to E4M3 per run of channels and decoded.

    A tile ``x`` ``[rows, n]`` FP32 quantized to E4M3 per ``GROUP``
    channels at a power-of-two scale and decoded back, FP32: the reference's
    ``act_quant(x, GROUP, "ue8m0")``.
    """
    rows: tl.constexpr = x.shape[0]
    n: tl.constexpr = x.shape[1]
    blocks = tl.reshape(x, (rows, n // GROUP, GROUP))
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=2), 1e-4)
    scale = _pow2_ceil(amax * (1.0 / FP8_MAX))
    codes = tl.clamp(blocks / scale[:, :, None], -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    return tl.reshape(codes.to(tl.float32) * scale[:, :, None], (rows, n))


@triton.jit
def _fp4_dequant(x, GROUP: tl.constexpr, E4M3: tl.constexpr):  # noqa: N803
    """A tile rounded to E2M1 per run of channels and decoded.

    A tile ``x`` ``[rows, n]`` FP32 quantized to E2M1 per ``GROUP`` channels
    and decoded back, FP32: with ``E4M3`` the scale is the run's magnitude over
    6 rounded to E4M3 (the compressed entries'), else its power of two at or
    above (the indexer's): the reference's ``fp4_act_quant``.
    """
    rows: tl.constexpr = x.shape[0]
    n: tl.constexpr = x.shape[1]
    blocks = tl.reshape(x, (rows, n // GROUP, GROUP))
    amax = tl.max(tl.abs(blocks), axis=2)
    if E4M3:
        amax = tl.maximum(amax, 6.0 * 0.001953125)
        scale = (amax / FP4_MAX).to(tl.float8e4nv).to(tl.float32)
    else:
        amax = tl.maximum(amax, 6.0 * 1.1754943508222875e-38)
        scale = _pow2_ceil(amax * (1.0 / FP4_MAX))
    codes = _fp4_round(tl.clamp(blocks / scale[:, :, None], -FP4_MAX, FP4_MAX))
    return tl.reshape(codes * scale[:, :, None], (rows, n))


@triton.jit
def _e2m1_nibbles(v):
    """Encode clamped FP32 values in [-6, 6] to 4-bit E2M1 codes (0..15)."""
    sign = (v < 0.0).to(tl.int32) << 3
    m = tl.abs(v)
    code = tl.where(m <= 0.25, 0, 1)
    code = tl.where(m >= 0.75, 2, code)
    code = tl.where(m > 1.25, 3, code)
    code = tl.where(m >= 1.75, 4, code)
    code = tl.where(m > 2.5, 5, code)
    code = tl.where(m >= 3.5, 6, code)
    code = tl.where(m > 5.0, 7, code)
    return sign | code


@triton.jit
def _unpack_e2m1(nibble):
    """Decode 4-bit OCP/IEEE E2M1 codes (int32 in 0..15) to FP32 values."""
    sign = tl.where((nibble & 8) != 0, -1.0, 1.0)
    mag = nibble & 7
    val = tl.where(mag == 0, 0.0, 0.5)
    val = tl.where(mag == 2, 1.0, val)
    val = tl.where(mag == 3, 1.5, val)
    val = tl.where(mag == 4, 2.0, val)
    val = tl.where(mag == 5, 3.0, val)
    val = tl.where(mag == 6, 4.0, val)
    val = tl.where(mag == 7, 6.0, val)
    return sign * val


@triton.jit
def _pack_fp4(x, GROUP: tl.constexpr, E4M3: tl.constexpr):  # noqa: N803
    """Pack FP32 ``x`` ``[rows, n]`` into E2M1 nibbles + per-GROUP scales.

    Returns ``(packed_u8 [rows, n // 2], scales [rows, n // GROUP])`` where
    ``scales`` is ``fp8e4nv`` when ``E4M3=True`` (NVFP4 compressed entries)
    and ``uint8`` UE8M0 exponents when ``E4M3=False`` (MXFP4 index keys).
    Even channels sit in low nibbles.
    """
    rows: tl.constexpr = x.shape[0]
    n: tl.constexpr = x.shape[1]
    blocks = tl.reshape(x, (rows, n // GROUP, GROUP))
    amax = tl.max(tl.abs(blocks), axis=2)
    if E4M3:
        amax = tl.maximum(amax, 6.0 * 0.001953125)
        scale_f8 = (amax / FP4_MAX).to(tl.float8e4nv)
        scale = scale_f8.to(tl.float32)
        out_scales = scale_f8
    else:
        amax = tl.maximum(amax, 6.0 * 1.1754943508222875e-38)
        scale = _pow2_ceil(amax * (1.0 / FP4_MAX))
        out_scales = ((scale.to(tl.uint32, bitcast=True) >> 23) & 0xFF).to(
            tl.uint8
        )
    scaled = tl.clamp(blocks / scale[:, :, None], -FP4_MAX, FP4_MAX)
    nibs = tl.reshape(_e2m1_nibbles(scaled), (rows, n // 2, 2))
    lo, hi = tl.split(nibs)
    packed = (lo | (hi << 4)).to(tl.uint8)
    return packed, out_scales


@triton.jit
def _e2m1_as_e4m3(x, GROUP: tl.constexpr):  # noqa: N803
    """Quantize FP32 ``x`` ``[rows, n]`` to E2M1 in E4M3 + UE8M0 scales.

    Every E2M1 value (±{0, 0.5, 1, 1.5, 2, 3, 4, 6}) is exact in E4M3, so this
    produces an exact MXFP4 query operand for
    ``tl.dot_scaled(..., 'e2m1', ..., 'e4m3')``.
    """
    rows: tl.constexpr = x.shape[0]
    n: tl.constexpr = x.shape[1]
    blocks = tl.reshape(x, (rows, n // GROUP, GROUP))
    amax = tl.maximum(
        tl.max(tl.abs(blocks), axis=2), 6.0 * 1.1754943508222875e-38
    )
    scale = _pow2_ceil(amax * (1.0 / FP4_MAX))
    codes = _fp4_round(
        tl.clamp(blocks / scale[:, :, None], -FP4_MAX, FP4_MAX)
    ).to(tl.float8e4nv)
    exponent = ((scale.to(tl.uint32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)
    return tl.reshape(codes, (rows, n)), exponent


@triton.jit
def _e4m3_codes(x, GROUP: tl.constexpr):  # noqa: N803
    """A tile's E4M3 codes and E8M0 scales per run of channels.

    A tile ``x`` ``[rows, n]`` FP32 quantized to E4M3 per ``GROUP``
    channels at a power-of-two scale, as ``_fp8_dequant`` rounds it: the
    codes ``[rows, n]`` FP8 and each run's scale as its E8M0 exponent byte
    ``[rows, n / GROUP]`` U8, the operands of a scaled product.
    """
    rows: tl.constexpr = x.shape[0]
    n: tl.constexpr = x.shape[1]
    blocks = tl.reshape(x, (rows, n // GROUP, GROUP))
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=2), 1e-4)
    scale = _pow2_ceil(amax * (1.0 / FP8_MAX))
    codes = tl.clamp(blocks / scale[:, :, None], -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    exponent = ((scale.to(tl.uint32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)
    return tl.reshape(codes, (rows, n)), exponent


@triton.jit
def block_linear(
    codes_ptr,
    a_scale_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    rows,
    columns,
    depth,
    a_pitch,
    s_pitch,
    out_pitch,
    chunk,
    groups,
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    SPLIT: tl.constexpr,  # noqa: N803
):
    """A block-scaled MXFP8 product of each group of columns over a depth run.

    ``out[:, g] = codes[:, g] · w[g]ᵀ`` for each group ``g``: ``codes`` is
    ``[rows, groups · depth]`` E4M3 with rows ``a_pitch`` apart and per-32
    E8M0 scales ``a_scale`` ``[rows, groups · depth / 32]`` (pitch
    ``s_pitch``), ``w`` ``[groups · columns, depth]`` E4M3 with one E8M0
    scale per 32 × 32 block (``s`` ``[groups · columns / 32, depth / 32]``),
    ``out`` ``[rows, groups · columns]`` with rows ``out_pitch`` apart. The
    third grid axis is ``groups`` times the runs of ``chunk`` channels each
    program sums; with ``SPLIT`` each run writes an FP32 plane of ``out``
    that ``linear_sum`` adds in order.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2) // groups
    group = tl.program_id(2) % groups

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_ks = tl.arange(0, BLOCK_K // 32)
    m_mask = offs_m < rows
    n_mask = offs_n < columns
    w_index = tl.minimum(group * columns + offs_n, groups * columns - 1)

    a_rows = codes_ptr + offs_m[:, None].to(tl.int64) * a_pitch + group * depth
    as_rows = (
        a_scale_ptr
        + offs_m[:, None].to(tl.int64) * s_pitch
        + group * (depth // 32)
    )
    w_rows = w_ptr + w_index[:, None].to(tl.int64) * depth
    ws_rows = s_ptr + (w_index // 32 * (depth // 32))[:, None]

    start = split * chunk
    end_k = tl.minimum(start + chunk, depth)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(start, end_k, BLOCK_K):
        k_mask = (k + offs_k) < depth
        ks_mask = (k // 32 + offs_ks) < (depth // 32)
        a = tl.load(
            a_rows + k + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        a_scale = tl.load(
            as_rows + k // 32 + offs_ks[None, :],
            mask=m_mask[:, None] & ks_mask[None, :],
            other=127,
        )
        w = tl.load(
            w_rows + k + offs_k[None, :],
            mask=k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        w_scale = tl.load(
            ws_rows + k // 32 + offs_ks[None, :],
            mask=ks_mask[None, :],
            other=127,
            eviction_policy="evict_first",
        )
        acc = tl.dot_scaled(
            w, w_scale, "e4m3", tl.trans(a), a_scale, "e4m3", acc
        )

    acc = tl.trans(acc)
    if SPLIT:
        plane = out_ptr + split.to(tl.int64) * rows * groups * columns
        out = (
            plane
            + offs_m[:, None].to(tl.int64) * groups * columns
            + group * columns
            + offs_n[None, :]
        )
    else:
        out = (
            out_ptr
            + offs_m[:, None].to(tl.int64) * out_pitch
            + group * columns
            + offs_n[None, :]
        )
    tl.store(out, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def bf16_linear(
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    columns,
    depth,
    chunk,
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    SPLIT: tl.constexpr,  # noqa: N803
):
    """A dense BF16 product accumulated and written in FP32.

    ``out = x · wᵀ`` for BF16 ``x`` ``[rows, depth]`` and BF16 ``w``
    ``[columns, depth]``, writing FP32 directly without intermediate BF16
    rounding (used for router logits and compressor projections).
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < rows
    n_mask = offs_n < columns

    a_rows = x_ptr + offs_m[:, None].to(tl.int64) * depth
    w_rows = w_ptr + offs_n[:, None].to(tl.int64) * depth

    start = split * chunk
    end_k = tl.minimum(start + chunk, depth)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(start, end_k, BLOCK_K):
        k_mask = (k + offs_k) < depth
        a = tl.load(
            a_rows + k + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_rows + k + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(w, tl.trans(a), acc)

    acc = tl.trans(acc)
    if SPLIT:
        plane = out_ptr + split.to(tl.int64) * rows * columns
        out = plane + offs_m[:, None].to(tl.int64) * columns + offs_n[None, :]
    else:
        out = out_ptr + offs_m[:, None].to(tl.int64) * columns + offs_n[None, :]
    tl.store(out, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def linear_sum(
    partial_ptr,
    out_ptr,
    count,
    splits,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """``out = Σ_s partial[s]`` in order, rounded once into ``out``'s type.

    ``partial`` ``[splits, count]`` FP32, ``block_linear``'s planes; ``out``
    ``[count]`` contiguous.
    """
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = at < count
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for split in range(0, splits):
        acc += tl.load(partial_ptr + split * count + at, mask=mask, other=0.0)
    tl.store(out_ptr + at, acc, mask=mask)


@triton.jit
def swiglu_quant(
    x_ptr,
    codes_ptr,
    scales_ptr,
    width,
    limit,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Bounded SwiGLU fused with per-32 E4M3 quantization.

    Computes ``h = bf16(silu(min(gate, limit)) · clamp(up, ±limit))`` of each
    row of ``x`` ``[rows, 2 · width]`` (its gate half, then its up half) and
    quantizes directly into ``codes`` ``[rows, width]`` E4M3 and ``scales``
    ``[rows, width / 32]`` U8, avoiding the BF16 round-trip and separate
    ``quantize`` launch.
    """
    row = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = at < width

    gate = tl.load(x_ptr + row * 2 * width + at, mask=mask, other=0.0).to(
        tl.float32
    )
    up = tl.load(x_ptr + row * 2 * width + width + at, mask=mask, other=0.0).to(
        tl.float32
    )
    up = tl.clamp(up, -limit, limit)
    gate = tl.minimum(gate, limit)
    h = (gate / (1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    h = tl.where(mask, h, 0.0)

    codes, exponent = _e4m3_codes(tl.reshape(h, (1, BLOCK)), 32)
    tl.store(
        codes_ptr + row * width + at, tl.reshape(codes, (BLOCK,)), mask=mask
    )
    runs = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(
        scales_ptr + row * (width // 32) + runs,
        tl.reshape(exponent, (BLOCK // 32,)),
        mask=runs < width // 32,
    )


@triton.jit
def route(
    logits_ptr,
    bias_ptr,
    out_ptr,
    scale,
    EXPERTS: tl.constexpr,  # noqa: N803
    PADDED: tl.constexpr,  # noqa: N803
    TOP: tl.constexpr,  # noqa: N803
    LANES: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """One token's routes: its experts and their weights.

    The score of an expert is ``sqrt(softplus(logit))``; the ``TOP`` largest
    scores plus the expert bias choose the experts, and each route's weight
    is its expert's score over the sum of the chosen scores, times
    ``scale``. ``out`` ``[tokens, 2 · TOP]`` I32: a token's experts, then
    its weights' FP32 bits. ``PADDED`` is ``EXPERTS`` rounded up to a power
    of two.
    """
    # The router logits come from the grid before this one.
    dependent_launch.prologue(PDL)
    token = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, PADDED)
    real = experts < EXPERTS

    logit = tl.load(
        logits_ptr + token * EXPERTS + experts, mask=real, other=0.0
    )
    # PyTorch's softplus is linear above 20.
    softplus = tl.where(
        logit > 20.0, logit, tl.log(1.0 + tl.exp(tl.minimum(logit, 20.0)))
    )
    score = tl.where(real, tl.sqrt(softplus), 0.0)

    # The routes of a token, padded to a power of two lanes.
    slots = tl.arange(0, LANES)
    used = slots < TOP
    chosen = tl.full([LANES], PADDED, dtype=tl.int32)
    biased = tl.where(
        real,
        score + tl.load(bias_ptr + experts, mask=real, other=0.0),
        -float("inf"),
    )
    for slot in tl.static_range(TOP):
        best = tl.max(biased, axis=0)
        # The lowest index among equal scores, as `torch.topk` takes it.
        index = tl.min(tl.where(biased == best, experts, PADDED), axis=0)
        chosen = tl.where(slots == slot, index, chosen)
        biased = tl.where(experts == index, -float("inf"), biased)

    weights = tl.sum(
        tl.where(experts[None, :] == chosen[:, None], score[None, :], 0.0),
        axis=1,
    )
    weights = weights / (tl.sum(weights, axis=0) + 1e-20) * scale

    tl.store(out_ptr + token * 2 * TOP + slots, chosen, mask=used)
    tl.store(
        out_ptr + token * 2 * TOP + TOP + slots,
        weights.to(tl.int32, bitcast=True),
        mask=used,
    )


@triton.jit
def align(
    routes_ptr,
    out_ptr,
    routes,
    capacity,
    block_count,
    first,
    held,
    HELD: tl.constexpr,  # noqa: N803
    TOP: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
):
    """The routes to this rank's experts grouped in tiles.

    The routes to this rank's experts (``first`` onwards, ``held`` of
    them, ``HELD`` that count rounded up to a power of two) grouped by expert,
    each expert's run padded to whole tiles of ``BLOCK_M``, into ``out`` I32:
    ``held`` of the program's scratch, then ``order`` ``[capacity]``, each
    slot's route (``t · TOP + j``, ``-1`` for padding), then ``blocks``
    ``[block_count]``, each tile's held expert (``-1`` past the last).
    ``routes`` is ``route``'s output. One program.
    """
    cursor_ptr = out_ptr
    order_ptr = out_ptr + held
    blocks_ptr = out_ptr + held + capacity
    # Each held expert's routes counted into the scratch, then read back.
    lanes = tl.arange(0, HELD)
    mine = lanes < held
    tl.store(cursor_ptr + lanes, tl.zeros([HELD], dtype=tl.int32), mask=mine)
    tl.debug_barrier()
    for start in range(0, routes, CHUNK):
        at = start + tl.arange(0, CHUNK)
        expert = (
            tl.load(
                routes_ptr + at // TOP * 2 * TOP + at % TOP,
                mask=at < routes,
                other=-1,
            )
            - first
        )
        local = (at < routes) & (expert >= 0) & (expert < held)
        tl.atomic_add(cursor_ptr + tl.where(local, expert, 0), 1, mask=local)
    tl.debug_barrier()
    counts = tl.load(cursor_ptr + lanes, mask=mine, other=0)
    tl.debug_barrier()

    padded = (counts + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    total_slots = tl.max(ends, axis=0)
    tl.store(cursor_ptr + lanes, starts, mask=mine)

    # Initialize only live padded slots; blocks past `total_slots` are marked
    # -1 in `blocks_ptr` and skipped by every downstream expert kernel.
    for start in range(0, total_slots, CHUNK):
        at = start + tl.arange(0, CHUNK)
        tl.store(
            order_ptr + at,
            tl.full([CHUNK], -1, tl.int32),
            mask=at < total_slots,
        )
    for start in range(0, block_count, 64):
        block = start + tl.arange(0, 64)
        row = block * BLOCK_M
        inside = (
            (row[:, None] >= starts[None, :])
            & (row[:, None] < ends[None, :])
            & mine[None, :]
        )
        owner = tl.sum(tl.where(inside, lanes[None, :] + 1, 0), axis=1) - 1
        tl.store(blocks_ptr + block, owner, mask=block < block_count)
    tl.debug_barrier()

    for start in range(0, routes, CHUNK):
        at = start + tl.arange(0, CHUNK)
        expert = (
            tl.load(
                routes_ptr + at // TOP * 2 * TOP + at % TOP,
                mask=at < routes,
                other=-1,
            )
            - first
        )
        local = (at < routes) & (expert >= 0) & (expert < held)
        slot = tl.atomic_add(
            cursor_ptr + tl.where(local, expert, 0), 1, mask=local
        )
        tl.store(order_ptr + slot, at.to(tl.int32), mask=local)


@triton.jit
def quantize(
    x_ptr,
    codes_ptr,
    scales_ptr,
    rows,
    width,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Rows rounded to E4M3 per 32 channels at power-of-two scales.

    ``x`` ``[rows, width]`` BF16 as ``codes`` ``[rows, width]`` E4M3 and the
    E8M0 exponent of each run of 32, ``scales`` ``[rows, width / 32]`` U8:
    the reference's ``act_quant(x, 32, "ue8m0")`` as a scaled product's
    operand. One program a run of ``BLOCK`` channels of a row.
    """
    row = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = at < width
    x = tl.load(x_ptr + row * width + at, mask=mask, other=0.0).to(tl.float32)
    codes, exponent = _e4m3_codes(tl.reshape(x, (1, BLOCK)), 32)
    tl.store(
        codes_ptr + row * width + at, tl.reshape(codes, (BLOCK,)), mask=mask
    )
    runs = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(
        scales_ptr + row * (width // 32) + runs,
        tl.reshape(exponent, (BLOCK // 32,)),
        mask=runs < width // 32,
    )


@triton.jit
def expert_gemm(
    codes_ptr,
    scales_ptr,
    aligned_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    width,
    depth,
    held,
    capacity,
    TOP: tl.constexpr,  # noqa: N803
    BY_TOKEN: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    SWAP_GRID: tl.constexpr,  # noqa: N803
):
    """One tile of routes times its expert's FP4 rows, as an MXFP4 product.

    For each slot of tile ``block`` (``aligned``, ``align``'s output), the
    product of its activations by its expert's rows ``pid_n · BLOCK_N ..``:
    ``w`` the held experts' E2M1 stacks ``[held, width, depth / 2]`` (two
    codes a byte, the even column's in the low nibble) with one E8M0 scale
    per 32 (``s`` ``[held, width, depth / 32]``), the activations ``codes``
    E4M3 with ``scales`` E8M0 per 32 at the slot's token (``BY_TOKEN``) or
    at the slot itself. Weight loads stream with ``evict_first`` so shared
    activations stay resident in L2.
    """
    order_ptr = aligned_ptr + held
    blocks_ptr = aligned_ptr + held + capacity
    if SWAP_GRID:
        block = tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid_n = tl.program_id(0)
        block = tl.program_id(1)
    expert = tl.load(blocks_ptr + block)
    if expert < 0:
        return

    slots = block * BLOCK_M + tl.arange(0, BLOCK_M)
    routes = tl.load(order_ptr + slots)
    live = routes >= 0
    if BY_TOKEN:
        a_rows = tl.where(live, routes // TOP, 0).to(tl.int64)
    else:
        a_rows = slots.to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    w_rows = expert.to(tl.int64) * width + offs_n
    offs_k = tl.arange(0, BLOCK_K)
    pairs = tl.arange(0, BLOCK_K // 2)
    runs = tl.arange(0, BLOCK_K // 32)

    a_base = codes_ptr + a_rows[:, None] * depth
    as_base = scales_ptr + a_rows[:, None] * (depth // 32)
    w_base = w_ptr + w_rows[:, None] * (depth // 2)
    ws_base = s_ptr + w_rows[:, None] * (depth // 32)

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(0, depth, BLOCK_K):
        a = tl.load(a_base + k + offs_k[None, :])
        a_scale = tl.load(as_base + k // 32 + runs[None, :])
        w = tl.load(
            w_base + k // 2 + pairs[None, :], eviction_policy="evict_first"
        )
        w_scale = tl.load(
            ws_base + k // 32 + runs[None, :], eviction_policy="evict_first"
        )
        acc = tl.dot_scaled(
            w, w_scale, "e2m1", tl.trans(a), a_scale, "e4m3", acc
        )

    acc = tl.trans(acc).to(out_ptr.dtype.element_ty)
    if BY_TOKEN:
        out = out_ptr + slots[:, None].to(tl.int64) * width + offs_n[None, :]
        tl.store(out, acc)
    else:
        out = (
            out_ptr
            + tl.where(live, routes, 0)[:, None].to(tl.int64) * width
            + offs_n[None, :]
        )
        tl.store(out, acc, mask=live[:, None])


@triton.jit
def expert_act_quant(
    x_ptr,
    aligned_ptr,
    routes_ptr,
    codes_ptr,
    scales_ptr,
    width,
    limit,
    held,
    capacity,
    TOP: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """The experts' gated activation fused with E4M3 per-32 quantization."""
    blocks_ptr = aligned_ptr + held + capacity
    block = tl.program_id(1)
    if tl.load(blocks_ptr + block) < 0:
        return

    slots = block * BLOCK_M + tl.arange(0, BLOCK_M)
    routes = tl.load(aligned_ptr + held + slots)
    live = routes >= 0
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = at < width
    rows = slots[:, None].to(tl.int64) * 2 * width

    gate = tl.load(x_ptr + rows + at[None, :], mask=mask[None, :], other=0.0)
    up = tl.load(
        x_ptr + rows + width + at[None, :], mask=mask[None, :], other=0.0
    )
    gate = tl.minimum(gate.to(tl.float32), limit)
    up = tl.clamp(up.to(tl.float32), -limit, limit)
    route = tl.where(live, routes, 0)
    bits = tl.load(
        routes_ptr + route // TOP * 2 * TOP + TOP + route % TOP,
        mask=live,
        other=0,
    )
    weight = bits.to(tl.float32, bitcast=True)
    h = (
        (gate / (1.0 + tl.exp(-gate)) * up * weight[:, None])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    h = tl.where(mask[None, :], h, 0.0)
    codes, exponent = _e4m3_codes(h, 32)
    tl.store(
        codes_ptr + slots[:, None].to(tl.int64) * width + at[None, :],
        codes,
        mask=mask[None, :],
    )
    runs = tl.program_id(0) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(
        scales_ptr
        + slots[:, None].to(tl.int64) * (width // 32)
        + runs[None, :],
        exponent,
        mask=runs[None, :] < width // 32,
    )


@triton.jit
def combine(
    products_ptr,
    routes_ptr,
    shared_ptr,
    out_ptr,
    width,
    first,
    held,
    TOP: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """A token's routed sum plus its shared-expert partial on this rank.

    ``out[t] = (Σ_j products[t · TOP + j]) + shared[t]`` over the token's
    routes to the held experts, rounded once into ``out``'s element type
    (FP32 before TP all-reduce, BF16 when unreduced).
    """
    token = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = at < width

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(TOP):
        expert = tl.load(routes_ptr + token * 2 * TOP + j) - first
        if (expert >= 0) & (expert < held):
            acc += tl.load(
                products_ptr + (token * TOP + j) * width + at,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
    acc += tl.load(shared_ptr + token * width + at, mask=mask, other=0.0).to(
        tl.float32
    )
    tl.store(out_ptr + token * width + at, acc, mask=mask)


@triton.jit
def hc_mix(
    x_ptr,
    fn_ptr,
    partial_ptr,
    tokens,
    width,
    chunk,
    MIXES: tl.constexpr,  # noqa: N803
    PADDED: tl.constexpr,  # noqa: N803
    BLOCK_T: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
):
    """A run of the depth of a hyper-connection's mixes.

    The products ``x[t] · fnᵀ`` and the squares ``Σ x[t]²`` over the run of
    ``chunk`` channels ``program_id(1) · chunk ..`` of each token's streams
    flattened, ``x`` ``[tokens, width]`` BF16, ``fn`` ``[MIXES, width]`` FP32,
    in FP32: ``partial`` ``[runs, tokens, PADDED + 1]``, a token's mixes then
    its squares, which ``hc_mix_sum`` adds. The products run on the tensor
    cores as two TF32 products, of the weight's TF32 head and of its rest.
    """
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    run = tl.program_id(1)
    t_mask = offs_t < tokens
    offs_m = tl.arange(0, PADDED)
    m_mask = offs_m < MIXES
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_T, PADDED), dtype=tl.float32)
    squares = tl.zeros([BLOCK_T], dtype=tl.float32)
    start = run * chunk
    for k in range(start, tl.minimum(start + chunk, width), BLOCK_K):
        x = tl.load(
            x_ptr + offs_t[:, None].to(tl.int64) * width + k + offs_k[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        fn = tl.load(
            fn_ptr + offs_m[None, :] * width + k + offs_k[:, None],
            mask=m_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        squares += tl.sum(x * x, axis=1)
        # A BF16 row is exact in TF32; the weight is its TF32 head plus
        # the FP32 rest, each product exact in FP32 but for the rest's
        # last bits (2^-21 of the weight).
        head = (fn.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(
            tl.float32, bitcast=True
        )
        acc = tl.dot(x, head, acc, input_precision="tf32")
        acc = tl.dot(x, fn - head, acc, input_precision="tf32")

    row = (PADDED + 1) * (run.to(tl.int64) * tokens + offs_t)
    tl.store(
        partial_ptr + row[:, None] + offs_m[None, :], acc, mask=t_mask[:, None]
    )
    tl.store(partial_ptr + row + PADDED, squares, mask=t_mask)


@triton.jit
def hc_mix_weights(
    partial_ptr,
    scale_ptr,
    base_ptr,
    out_ptr,
    tokens,
    width,
    runs,
    iterations,
    norm_eps,
    eps,
    HC: tl.constexpr,  # noqa: N803
    MIXES: tl.constexpr,  # noqa: N803
    PADDED: tl.constexpr,  # noqa: N803
):
    """Fused hyper-connection reduction and Sinkhorn weights from ``hc_mix``.

    Sums ``hc_mix``'s runs in order, scales by ``rsqrt(Σ squares / width +
    norm_eps)``, and computes ``pre = sigmoid(·) + eps``, ``post = 2 ·
    sigmoid(·)`` and ``comb`` (Sinkhorn normalization of its softmax) into
    ``out`` ``[tokens, MIXES]`` FP32 in one pass.
    """
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, PADDED)
    acc = tl.zeros([PADDED], dtype=tl.float32)
    squares = tl.zeros([1], dtype=tl.float32)
    for run in range(0, runs):
        row = partial_ptr + (PADDED + 1) * (run * tokens + token)
        acc += tl.load(row + lanes)
        squares += tl.load(row + PADDED + tl.arange(0, 1))
    rsqrt = 1.0 / tl.sqrt(squares / width + norm_eps)
    mix = acc * rsqrt

    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    hc_l = tl.arange(0, HC)
    cells = hc_l[:, None] * HC + hc_l[None, :]

    pre_m = tl.sum(
        tl.where(lanes[None, :] == hc_l[:, None], mix[None, :], 0.0), axis=1
    )
    post_m = tl.sum(
        tl.where(lanes[None, :] == (HC + hc_l)[:, None], mix[None, :], 0.0),
        axis=1,
    )
    comb_m = tl.sum(
        tl.where(
            lanes[None, None, :] == (2 * HC + cells)[:, :, None],
            mix[None, None, :],
            0.0,
        ),
        axis=2,
    )

    pre = tl.sigmoid(pre_m * s0 + tl.load(base_ptr + hc_l)) + eps
    post = 2.0 * tl.sigmoid(post_m * s1 + tl.load(base_ptr + HC + hc_l))
    comb = comb_m * s2 + tl.load(base_ptr + 2 * HC + cells)

    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)
    for _ in range(iterations - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)

    out = out_ptr + token * MIXES
    tl.store(out + hc_l, pre)
    tl.store(out + HC + hc_l, post)
    tl.store(out + 2 * HC + cells, comb)


@triton.jit
def hc_reduce(
    weights_ptr,
    x_ptr,
    out_ptr,
    dim,
    HC: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    FIRST: tl.constexpr,  # noqa: N803
):
    """A sublayer's input from a token's streams.

    A sublayer's input from a token's streams, ``out = Σ_i pre_i · x_i``:
    ``x`` ``[tokens, HC, dim]`` BF16, ``pre`` the first ``HC`` of each row of
    ``hc_weights``'s output, ``out`` ``[tokens, dim]`` BF16. With ``FIRST``
    the weights are the one-hot of the first stream (the model's first
    sublayer's) and ``weights`` is not read.
    """
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, HC)
    if FIRST:
        pre = (lanes == 0).to(tl.float32)
    else:
        pre = tl.load(weights_ptr + token * (2 + HC) * HC + lanes)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(
        x_ptr + token * HC * dim + lanes[:, None] * dim + at[None, :]
    ).to(tl.float32)
    tl.store(out_ptr + token * dim + at, tl.sum(pre[:, None] * x, axis=0))


@triton.jit
def hc_post(
    f_ptr,
    residual_ptr,
    weights_ptr,
    out_ptr,
    dim,
    HC: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """A sublayer's output spread over a token's streams.

    ``out_j = post_j · f + Σ_i comb[i, j] · residual_i``: a sublayer's output
    ``f`` ``[tokens, dim]`` spread over the token's ``HC`` streams, BF16
    ``[tokens, HC, dim]``; ``post`` and ``comb`` from ``hc_weights``'s
    output.
    """
    token = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lanes = tl.arange(0, HC)

    weights = weights_ptr + token * (2 + HC) * HC
    f = tl.load(f_ptr + token * dim + at).to(tl.float32)
    post = tl.load(weights + HC + lanes)
    acc = post[:, None] * f[None, :]
    for i in tl.static_range(HC):
        residual = tl.load(residual_ptr + token * HC * dim + i * dim + at).to(
            tl.float32
        )
        comb = tl.load(weights + 2 * HC + i * HC + lanes)
        acc += comb[:, None] * residual[None, :]

    tl.store(
        out_ptr + token * HC * dim + lanes[:, None] * dim + at[None, :], acc
    )


@triton.jit
def hc_embed(
    ids_ptr,
    table_ptr,
    out_ptr,
    dim,
    rows,
    HC: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """``out[t, i] = table[ids[t]]`` for each of the ``HC`` streams.

    An id outside ``[0, rows)`` writes a zero row, as the shared embedding
    gather does.
    """
    token = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = at < dim
    row = tl.load(ids_ptr + token).to(tl.int64)
    found = (row >= 0) & (row < rows)
    x = tl.load(table_ptr + row * dim + at, mask=inside & found, other=0.0)
    for i in tl.static_range(HC):
        tl.store(out_ptr + token * HC * dim + i * dim + at, x, mask=inside)


@triton.jit
def _rotate(x0, x1, cos, sin, INVERSE: tl.constexpr):  # noqa: N803
    """Pairs turned by an angle, or back by it.

    The pairs ``(x0, x1)`` turned by the angle of ``(cos, sin)``, or back
    by it with ``INVERSE``: the complex product of the reference's
    ``apply_rotary_emb``, whose pairs are adjacent channels.
    """
    if INVERSE:
        sin = -sin
    return x0 * cos - x1 * sin, x0 * sin + x1 * cos


@triton.jit
def _frequencies(freq_ptr, pairs, factor, low, high, YARN: tl.constexpr):  # noqa: N803
    """The inverse frequencies of a rotation.

    The inverse frequencies of ``pairs``: the plain ones ``freq``, or with
    ``YARN`` interpolated as the reference's ``precompute_freqs_cis`` does,
    ``freq / factor · (1 - smooth) + freq · smooth`` with ``smooth = 1 -
    clamp((pair - low) / (high - low), 0, 1)``.
    """
    freq = tl.load(freq_ptr + pairs)
    if YARN:
        ramp = tl.clamp((pairs.to(tl.float32) - low) / (high - low), 0.0, 1.0)
        smooth = 1.0 - ramp
        freq = freq / factor * (1.0 - smooth) + freq * smooth
    return freq


@triton.jit
def _turned(
    x,
    position,
    freq_ptr,
    factor,
    low,
    high,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
    INVERSE: tl.constexpr,  # noqa: N803
):  # noqa: N803, E501
    """A row ``x`` ``[DIM]`` FP32 with its trailing ``ROPE`` channels turned.

    Each pair turned at ``position`` (FP32), the turned channels rounded to
    BF16 as the reference's in-place rotation of a BF16 tensor stores them.
    """
    pairs = tl.reshape(x, (DIM // 2, 2))
    x0, x1 = tl.split(pairs)
    index = tl.arange(0, DIM // 2)
    first_pair: tl.constexpr = (DIM - ROPE) // 2
    rotated = index >= first_pair
    angle = position * _frequencies(
        freq_ptr, tl.maximum(index - first_pair, 0), factor, low, high, YARN
    )
    y0, y1 = _rotate(x0, x1, tl.cos(angle), tl.sin(angle), INVERSE)
    y0 = tl.where(rotated, y0.to(tl.bfloat16).to(tl.float32), x0)
    y1 = tl.where(rotated, y1.to(tl.bfloat16).to(tl.float32), x1)
    return tl.reshape(tl.join(y0, y1), (DIM,))


@triton.jit
def rope_heads(
    x_ptr,
    positions_ptr,
    freq_ptr,
    heads,
    factor,
    low,
    high,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    QUANT: tl.constexpr,  # noqa: N803
    INVERSE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """Each head turned, in place.

    Each head of ``x`` ``[tokens, heads, DIM]`` BF16 in place: its trailing
    ``ROPE`` channels turned by the token's angles (each pair's ``position ·
    freq`` in FP32, ``freq`` ``[ROPE / 2]``), or back by them with
    ``INVERSE``; with ``QUANT`` the head is then rounded to E2M1 per 32 at a
    power-of-two scale (the indexer's queries). One program a head of a
    token.
    """
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = x_ptr + (token * heads + head) * DIM
    position = tl.load(positions_ptr + token).to(tl.float32)
    channels = tl.arange(0, DIM)

    x = tl.load(row + channels).to(tl.float32)
    x = _turned(
        x, position, freq_ptr, factor, low, high, DIM, ROPE, YARN, INVERSE
    )
    if QUANT:
        x = tl.reshape(_fp4_dequant(tl.reshape(x, (1, DIM)), 32, False), (DIM,))
    tl.store(row + channels, x.to(tl.bfloat16))


@triton.jit
def rope_heads_index(
    x_ptr,
    positions_ptr,
    freq_ptr,
    q_codes_ptr,
    q_scales_ptr,
    heads,
    factor,
    low,
    high,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """Rotate indexer queries and quantize per 32 to E2M1 in E4M3 + UE8M0."""
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = x_ptr + (token * heads + head) * DIM
    position = tl.load(positions_ptr + token).to(tl.float32)
    channels = tl.arange(0, DIM)

    x = tl.load(row + channels).to(tl.float32)
    x = _turned(
        x, position, freq_ptr, factor, low, high, DIM, ROPE, YARN, False
    )
    codes, scales = _e2m1_as_e4m3(tl.reshape(x, (1, DIM)), 32)
    tl.store(
        q_codes_ptr + (token * heads + head) * DIM + channels,
        tl.reshape(codes, (DIM,)),
    )
    runs = tl.arange(0, DIM // 32)
    tl.store(
        q_scales_ptr + (token * heads + head) * (DIM // 32) + runs,
        tl.reshape(scales, (DIM // 32,)),
    )


@triton.jit
def split_q_kv_norm(
    q_kv_ptr,
    q_norm_ptr,
    kv_norm_ptr,
    positions_ptr,
    freq_ptr,
    qr_codes_ptr,
    qr_scales_ptr,
    key_codes_ptr,
    key_scales_ptr,
    eps,
    factor,
    low,
    high,
    Q_DIM: tl.constexpr,  # noqa: N803
    Q_PADDED: tl.constexpr,  # noqa: N803
    KV_DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """Fused split, RMSNorm, ``qr`` MXFP8 quant, and window key prep."""
    token = tl.program_id(0).to(tl.int64)
    pitch: tl.constexpr = Q_DIM + KV_DIM
    row = q_kv_ptr + token * pitch

    if tl.program_id(1) == 0:
        at = tl.arange(0, Q_PADDED)
        mask = at < Q_DIM
        q = tl.load(row + at, mask=mask, other=0.0).to(tl.float32)
        q_rms = 1.0 / tl.sqrt(tl.sum(q * q, axis=0) / Q_DIM + eps)
        qw = tl.load(q_norm_ptr + at, mask=mask, other=0.0).to(tl.float32)
        q = (q * q_rms * qw).to(tl.bfloat16).to(tl.float32)
        q = tl.where(mask, q, 0.0)
        q_codes, q_exp = _e4m3_codes(tl.reshape(q, (1, Q_PADDED)), 32)
        tl.store(
            qr_codes_ptr + token * Q_DIM + at,
            tl.reshape(q_codes, (Q_PADDED,)),
            mask=mask,
        )
        q_runs = tl.arange(0, Q_PADDED // 32)
        tl.store(
            qr_scales_ptr + token * (Q_DIM // 32) + q_runs,
            tl.reshape(q_exp, (Q_PADDED // 32,)),
            mask=q_runs < Q_DIM // 32,
        )
    else:
        channels = tl.arange(0, KV_DIM)
        x = tl.load(row + Q_DIM + channels).to(tl.float32)
        kv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / KV_DIM + eps)
        kvw = tl.load(kv_norm_ptr + channels).to(tl.float32)
        x = (x * kv_rms * kvw).to(tl.bfloat16).to(tl.float32)
        position = tl.load(positions_ptr + token).to(tl.float32)
        x = _turned(
            x, position, freq_ptr, factor, low, high, KV_DIM, ROPE, YARN, False
        )
        k_codes, k_exp = _e4m3_codes(tl.reshape(x, (1, KV_DIM)), 32)
        tl.store(
            key_codes_ptr + token * KV_DIM + channels,
            tl.reshape(k_codes, (KV_DIM,)),
        )
        k_runs = tl.arange(0, KV_DIM // 32)
        tl.store(
            key_scales_ptr + token * (KV_DIM // 32) + k_runs,
            tl.reshape(k_exp, (KV_DIM // 32,)),
        )


@triton.jit
def _request(offsets_ptr, requests, token, REQUESTS: tl.constexpr):  # noqa: N803
    """The request whose tokens hold a token."""
    index = tl.arange(0, REQUESTS)
    starts = tl.load(
        offsets_ptr + index, mask=index < requests, other=2**31 - 1
    ).to(tl.int32)
    return tl.maximum(tl.sum((starts <= token).to(tl.int32), axis=0) - 1, 0)


@triton.jit
def _place(
    token,
    positions_ptr,
    offsets_ptr,
    slots_ptr,
    requests,
    tokens,
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """A token's place in the step with O(1) decode/verify fast path."""
    tok_i32 = token.to(tl.int32)
    max_tok = (tokens - 1).to(tl.int32)
    if requests == tokens:
        off_t = tl.load(offsets_ptr + tok_i32).to(tl.int32)
        if off_t == tok_i32:
            request = tok_i32
            start = tok_i32
        else:
            request = _request(offsets_ptr, requests, tok_i32, REQUESTS).to(
                tl.int32
            )
            start = tl.minimum(
                tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0),
                max_tok,
            ).to(tl.int32)
    else:
        request = _request(offsets_ptr, requests, tok_i32, REQUESTS).to(
            tl.int32
        )
        start = tl.minimum(
            tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0),
            max_tok,
        ).to(tl.int32)
    position = tl.maximum(tl.load(positions_ptr + tok_i32).to(tl.int32), 0)
    first = tl.load(positions_ptr + start).to(tl.int32)
    writes = tl.load(slots_ptr + tok_i32).to(tl.int64) >= 0
    return request, position, first, writes


@triton.jit
def _held(at, pitch, PAGE: tl.constexpr):  # noqa: N803
    """Whether position ``at`` lies within its request's table row.

    The row is ``pitch`` pages wide: the entry a position past it reads is
    the block number of another request's row.
    """
    return (at >= 0) & (at // PAGE < pitch)


@triton.jit
def _offset(row, page_stride, width, PAGE: tl.constexpr):  # noqa: N803
    """The element of a plane at which row handle ``row`` begins.

    A handle is a page's index times ``PAGE`` plus a position in the page;
    the plane's pages lie ``page_stride`` elements apart and a page's rows
    ``width`` apart.
    """
    row = row.to(tl.int64)
    return (row // PAGE) * page_stride + (row % PAGE) * width


@triton.jit
def _named(
    tables_ptr,
    request,
    at,
    valid,
    pitch,
    PAGE: tl.constexpr,  # noqa: N803
):
    """Which ``valid`` positions lie on a page their request's row names.

    An entry that names no page (``NO_PAGE``) holds no key: the arena has no
    element there, and the entry times the page stride would address past the
    arena. A row's positions can run past its named pages (a padding row
    names none), so a reader that attends a position reads it only where
    this holds.
    """
    valid = valid & _held(at, pitch, PAGE)
    entry = tl.load(
        tables_ptr
        + request.to(tl.int64) * pitch
        + tl.where(valid, at, 0) // PAGE,
        mask=valid,
        other=NO_PAGE,
    )
    # The entry's bits as u32, whatever integer type the table is lent as.
    return valid & (entry.to(tl.uint32, bitcast=True) != NO_PAGE)


@triton.jit
def _rows(
    tables_ptr,
    request,
    at,
    valid,
    pitch,
    page_stride,
    width,
    PAGE: tl.constexpr,  # noqa: N803
):
    """The offsets in a plane (``_offset``) of a request's positions.

    A position that is not ``valid``, or that lies past the request's table
    row (``_held``), reads no entry and names the first row of the arena's
    first page, whose value no program uses; a program that writes skips such
    a position itself.
    """
    valid = valid & _held(at, pitch, PAGE)
    at = tl.where(valid, at, 0)
    page = tl.load(
        tables_ptr + request.to(tl.int64) * pitch + at // PAGE,
        mask=valid,
        other=0,
    ).to(tl.int64)
    return page * page_stride + (at % PAGE).to(tl.int64) * width


@triton.jit
def commit(
    key_codes_ptr,
    key_scales_ptr,
    proj_ptr,
    win_plane_ptr,
    pool_kv_plane_ptr,
    pool_sc_plane_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    requests,
    tokens,
    width,
    pitch,
    page_stride,
    window,
    RATIO: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Write packed MXFP8 window key (528 B) and optional ratio-2 pool.

    A token writes its row of each plane at its cache slot, the base's slot
    of its own position (``_offset``), which the base computed from the row's
    table where the block is writable; a token without one writes nothing.
    No row is derived from the tables here, so no write reaches a block the
    base did not give the token.
    """
    token = tl.program_id(0)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row_idx = _offset(slot, page_stride, width, PAGE)
    win_base = (win_plane_ptr + row_idx + window).to(
        tl.pointer_type(tl.float8e4nv)
    )
    channels = tl.arange(0, DIM)
    tl.store(
        win_base + channels,
        tl.load(key_codes_ptr + token.to(tl.int64) * DIM + channels),
    )
    win_sc = (win_base + DIM).to(tl.pointer_type(tl.uint8))
    runs = tl.arange(0, DIM // 32)
    tl.store(
        win_sc + runs,
        tl.load(key_scales_ptr + token.to(tl.int64) * (DIM // 32) + runs),
    )

    if RATIO > 1:
        kv_dst = (pool_kv_plane_ptr + row_idx).to(tl.pointer_type(tl.float32))
        sc_dst = (pool_sc_plane_ptr + row_idx).to(tl.pointer_type(tl.float32))
        tl.store(
            kv_dst + channels,
            tl.load(proj_ptr + token.to(tl.int64) * 2 * DIM + channels),
        )
        tl.store(
            sc_dst + channels,
            tl.load(proj_ptr + token.to(tl.int64) * 2 * DIM + DIM + channels),
        )


@triton.jit
def compress(
    proj_ptr,
    norm_ptr,
    wk_ptr,
    k_norm_ptr,
    freq_ptr,
    src_plane_ptr,
    pool_kv_plane_ptr,
    pool_sc_plane_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    requests,
    tokens,
    width,
    pitch,
    page_stride,
    entry,
    key,
    eps,
    factor,
    low,
    high,
    RATIO: tl.constexpr,  # noqa: N803
    PROJ: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    INDEX: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    BLOCK_C: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """Pool completed groups into NVFP4 entry (288 B) + MXFP4 key (68 B)."""
    token = tl.program_id(0)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    # A group whose last position lies past the request's table row writes
    # nothing; its members lie at or before that position, so within the row
    # when it does. The group's entry is written at the last position's cache
    # slot, the base's slot of that position where its block is writable: no
    # row of the write is derived from the tables here.
    if (
        ((position + 1) % RATIO != 0)
        | (not writes)
        | (not _held(position, pitch, PAGE))
    ):
        return
    group = position // RATIO
    own_idx = _offset(
        tl.load(slots_ptr + token).to(tl.int64), page_stride, width, PAGE
    )
    own = src_plane_ptr + own_idx
    channels = tl.arange(0, DIM)

    if RATIO == 1:
        latent = tl.load(proj_ptr + token.to(tl.int64) * PROJ + channels)
    else:
        j = tl.arange(0, RATIO)
        members = _rows(
            tables_ptr,
            request,
            group * RATIO + j,
            j >= 0,
            pitch,
            page_stride,
            width,
            PAGE,
        )
        kv_ptr = (pool_kv_plane_ptr + members).to(tl.pointer_type(tl.float32))
        sc_ptr = (pool_sc_plane_ptr + members).to(tl.pointer_type(tl.float32))
        kv = tl.load(kv_ptr[:, None] + channels[None, :])
        score = tl.load(sc_ptr[:, None] + channels[None, :])
        weights = tl.exp(score - tl.max(score, axis=0)[None, :])
        weights = weights / tl.sum(weights, axis=0)[None, :]
        latent = tl.sum(weights * kv, axis=0)

    latent = latent.to(tl.bfloat16).to(tl.float32)
    latent = latent / tl.sqrt(tl.sum(latent * latent, axis=0) / DIM + eps)
    latent = (latent * tl.load(norm_ptr + channels).to(tl.float32)).to(
        tl.bfloat16
    )
    start = (group * RATIO).to(tl.float32)

    # Compute index key `k_norm(wk · latent)` directly in registers without
    # scratch memory (offset 0..1024 on `own` may hold another source's pool).
    # Reshape `latent_f32` [512] to [8, 64] and accumulate across 8 slices.
    rows = tl.arange(0, INDEX)
    latent_f32 = latent.to(tl.float32)
    index_key = tl.zeros([INDEX], dtype=tl.float32)
    latent_chunks = tl.reshape(latent_f32, (DIM // BLOCK_C, BLOCK_C))
    chunk_ids = tl.arange(0, DIM // BLOCK_C)
    part_offs = tl.arange(0, BLOCK_C)
    for ci in tl.static_range(DIM // BLOCK_C):
        piece = tl.sum(
            tl.where((chunk_ids == ci)[:, None], latent_chunks, 0.0), axis=0
        )
        w = tl.load(
            wk_ptr + rows[:, None] * DIM + (ci * BLOCK_C + part_offs)[None, :]
        ).to(tl.float32)
        index_key += tl.sum(w * piece[None, :], axis=1)

    index_key = index_key.to(tl.bfloat16).to(tl.float32)
    index_key = index_key / tl.sqrt(
        tl.sum(index_key * index_key, axis=0) / INDEX + eps
    )
    index_key = (index_key * tl.load(k_norm_ptr + rows).to(tl.float32)).to(
        tl.bfloat16
    )
    index_key = _turned(
        index_key.to(tl.float32),
        start,
        freq_ptr,
        factor,
        low,
        high,
        INDEX,
        ROPE,
        YARN,
        False,
    )
    k_packed, k_scales = _pack_fp4(tl.reshape(index_key, (1, INDEX)), 32, False)
    key_u8 = (own + key).to(tl.pointer_type(tl.uint8))
    tl.store(
        key_u8 + tl.arange(0, INDEX // 2), tl.reshape(k_packed, (INDEX // 2,))
    )
    tl.store(
        key_u8 + (INDEX // 2) + tl.arange(0, INDEX // 32),
        tl.reshape(k_scales, (INDEX // 32,)),
    )

    # Packed NVFP4 entry: 256 U8 E2M1 pairs + 32 E4M3 scales = 288 B.
    value = _turned(
        latent.to(tl.float32),
        start,
        freq_ptr,
        factor,
        low,
        high,
        DIM,
        ROPE,
        YARN,
        False,
    )
    v_packed, v_scales = _pack_fp4(tl.reshape(value, (1, DIM)), 16, True)
    ent_u8 = (own + entry).to(tl.pointer_type(tl.uint8))
    tl.store(ent_u8 + tl.arange(0, DIM // 2), tl.reshape(v_packed, (DIM // 2,)))
    ent_sc = (ent_u8 + (DIM // 2)).to(tl.pointer_type(tl.float8e4nv))
    tl.store(
        ent_sc + tl.arange(0, DIM // 16), tl.reshape(v_scales, (DIM // 16,))
    )


@triton.jit
def index_score_full(
    q_codes_ptr,
    q_scales_ptr,
    w_ptr,
    src_plane_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    scores_ptr,
    q_offset,
    requests,
    tokens,
    width,
    pitch,
    page_stride,
    key,
    capacity,
    scale,
    splits,
    RATIO: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    INDEX: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Score visible MXFP4 index keys using MXFP4×MXFP8 ``dot_scaled``."""
    local_q = tl.program_id(0)
    split = tl.program_id(1)
    token = q_offset + local_q
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    visible = tl.where(writes, tl.minimum((position + 1) // RATIO, capacity), 0)
    if visible <= TOPK:
        return

    per_split = ((visible + splits - 1) // splits + BLOCK - 1) // BLOCK * BLOCK
    s_start = split * per_split
    s_end = tl.minimum(s_start + per_split, visible)
    if s_start >= s_end:
        return

    heads = tl.arange(0, HEADS)
    dims = tl.arange(0, INDEX)
    s_runs = tl.arange(0, INDEX // 32)
    pairs = tl.arange(0, INDEX // 2)

    q_codes = tl.load(
        q_codes_ptr
        + token.to(tl.int64) * HEADS * INDEX
        + heads[:, None] * INDEX
        + dims[None, :]
    )
    q_sc = tl.load(
        q_scales_ptr
        + token.to(tl.int64) * HEADS * (INDEX // 32)
        + heads[:, None] * (INDEX // 32)
        + s_runs[None, :]
    )
    w = tl.load(w_ptr + token.to(tl.int64) * HEADS + heads).to(tl.float32)
    w = (w * scale).to(tl.bfloat16).to(tl.float32)

    row_out = scores_ptr + local_q.to(tl.int64) * capacity
    lanes = tl.arange(0, BLOCK)
    for start in range(s_start, s_end, BLOCK):
        at = start + lanes
        valid = at < visible
        held = _rows(
            tables_ptr,
            request,
            at * RATIO + RATIO - 1,
            valid,
            pitch,
            page_stride,
            width,
            PAGE,
        )
        k_base = (src_plane_ptr + held + key).to(tl.pointer_type(tl.uint8))
        k_u8 = tl.load(
            k_base[:, None] + pairs[None, :],
            mask=valid[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        k_sc = tl.load(
            k_base[:, None] + (INDEX // 2) + s_runs[None, :],
            mask=valid[:, None],
            other=127,
            eviction_policy="evict_first",
        )
        s = tl.maximum(
            tl.dot_scaled(q_codes, q_sc, "e4m3", tl.trans(k_u8), k_sc, "e2m1"),
            0.0,
        )
        score = tl.sum(s * w[:, None], axis=0)
        bits = score.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        tl.store(row_out + at, ordered, mask=valid)


@triton.jit
def select_topk_full(
    scores_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    out_ptr,
    q_offset,
    requests,
    tokens,
    capacity,
    RATIO: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    RBLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Exact 8-pass 4-bit radix top-k over order-preserving U32 scores."""
    local_q = tl.program_id(0)
    token = q_offset + local_q
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    visible = tl.where(writes, tl.minimum((position + 1) // RATIO, capacity), 0)
    out = out_ptr + token.to(tl.int64) * TOPK
    rlanes = tl.arange(0, RBLOCK)
    if visible <= TOPK:
        for start in range(0, TOPK, RBLOCK):
            at = start + rlanes
            tl.store(out + at, tl.where(at < visible, at, -1), mask=at < TOPK)
        return

    row = scores_ptr + local_q.to(tl.int64) * capacity
    bins = tl.arange(0, 16)
    ge_mask = bins[:, None] <= bins[None, :]
    prefix = tl.zeros([1], dtype=tl.uint32)
    need = tl.full([1], TOPK, dtype=tl.int32)
    for nibble in tl.static_range(8):
        shift = 28 - 4 * nibble
        mask_hi = (
            0 if nibble == 0 else (0xFFFFFFFF ^ ((1 << (32 - 4 * nibble)) - 1))
        )
        hist = tl.zeros([16], dtype=tl.int32)
        for start in range(0, visible, RBLOCK):
            at = start + rlanes
            valid = at < visible
            ordered = tl.load(row + at, mask=valid, other=0)
            in_prefix = valid & ((ordered & mask_hi) == prefix)
            digit = ((ordered >> shift) & 0xF).to(tl.int32)
            match = in_prefix[:, None] & (digit[:, None] == bins[None, :])
            hist += tl.sum(match.to(tl.int32), axis=0)
        suffix = tl.sum(tl.where(ge_mask, hist[None, :], 0), axis=1)
        chosen_d = tl.max(tl.where(suffix >= need, bins, 0), axis=0)
        above_d = tl.sum(tl.where(bins > chosen_d, hist, 0), axis=0)
        need = need - above_d
        prefix = prefix | (chosen_d.to(tl.uint32) << shift)

    threshold = prefix
    ties = need
    taken = tl.zeros([1], dtype=tl.int32)
    tied = tl.zeros([1], dtype=tl.int32)
    for start in range(0, visible, RBLOCK):
        at = start + rlanes
        valid = at < visible
        ordered = tl.load(row + at, mask=valid, other=0)
        tie = (ordered == threshold) & valid
        tie_rank = tl.cumsum(tie.to(tl.int32), axis=0) + tied
        chosen = ((ordered > threshold) & valid) | (tie & (tie_rank <= ties))
        rank = tl.cumsum(chosen.to(tl.int32), axis=0) + taken
        tl.store(out + rank - 1, at, mask=chosen)
        taken += tl.sum(chosen.to(tl.int32), axis=0)
        tied += tl.sum(tie.to(tl.int32), axis=0)


@triton.jit
def select_candidate_blocks(
    scores_ptr,
    block_scores_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    out_ptr,
    q_offset,
    requests,
    tokens,
    capacity,
    max_blocks,
    RATIO: tl.constexpr,  # noqa: N803
    CBLOCK: tl.constexpr,  # noqa: N803
    TOPK_BLOCKS: tl.constexpr,  # noqa: N803
    RBLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Level-1 candidate blocks: block-max of CBLOCK, pin last block, top-K."""
    local_q = tl.program_id(0)
    token = q_offset + local_q
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    visible = tl.where(writes, tl.minimum((position + 1) // RATIO, capacity), 0)
    num_blocks = (visible + CBLOCK - 1) // CBLOCK
    out = out_ptr + token.to(tl.int64) * TOPK_BLOCKS
    rlanes = tl.arange(0, RBLOCK)
    if num_blocks <= TOPK_BLOCKS:
        for start in range(0, TOPK_BLOCKS, RBLOCK):
            at = start + rlanes
            tl.store(
                out + at,
                tl.where(at < num_blocks, at, -1),
                mask=at < TOPK_BLOCKS,
            )
        return

    row = scores_ptr + local_q.to(tl.int64) * capacity
    brow = block_scores_ptr + local_q.to(tl.int64) * max_blocks
    last_blk = num_blocks - 1
    sub = tl.arange(0, CBLOCK)
    # Reduce max per block of CBLOCK (order-preserving uint32 == float32 max).
    for start in range(0, num_blocks, RBLOCK // CBLOCK):
        b_idx = start + tl.arange(0, RBLOCK // CBLOCK)
        e_idx = b_idx[:, None] * CBLOCK + sub[None, :]
        valid = e_idx < visible
        vals = tl.load(row + e_idx, mask=valid, other=0)
        bmax = tl.max(vals, axis=1)
        bmax = tl.where(b_idx == last_blk, 0xFFFFFFFF, bmax)
        tl.store(brow + b_idx, bmax, mask=b_idx < num_blocks)
    tl.debug_barrier()

    bins = tl.arange(0, 16)
    ge_mask = bins[:, None] <= bins[None, :]
    prefix = tl.zeros([1], dtype=tl.uint32)
    need = tl.full([1], TOPK_BLOCKS, dtype=tl.int32)
    for nibble in tl.static_range(8):
        shift = 28 - 4 * nibble
        mask_hi = (
            0 if nibble == 0 else (0xFFFFFFFF ^ ((1 << (32 - 4 * nibble)) - 1))
        )
        hist = tl.zeros([16], dtype=tl.int32)
        for start in range(0, num_blocks, RBLOCK):
            at = start + rlanes
            valid = at < num_blocks
            ordered = tl.load(brow + at, mask=valid, other=0)
            in_prefix = valid & ((ordered & mask_hi) == prefix)
            digit = ((ordered >> shift) & 0xF).to(tl.int32)
            match = in_prefix[:, None] & (digit[:, None] == bins[None, :])
            hist += tl.sum(match.to(tl.int32), axis=0)
        suffix = tl.sum(tl.where(ge_mask, hist[None, :], 0), axis=1)
        chosen_d = tl.max(tl.where(suffix >= need, bins, 0), axis=0)
        above_d = tl.sum(tl.where(bins > chosen_d, hist, 0), axis=0)
        need = need - above_d
        prefix = prefix | (chosen_d.to(tl.uint32) << shift)

    threshold = prefix
    ties = need
    taken = tl.zeros([1], dtype=tl.int32)
    tied = tl.zeros([1], dtype=tl.int32)
    for start in range(0, num_blocks, RBLOCK):
        at = start + rlanes
        valid = at < num_blocks
        ordered = tl.load(brow + at, mask=valid, other=0)
        tie = (ordered == threshold) & valid
        tie_rank = tl.cumsum(tie.to(tl.int32), axis=0) + tied
        chosen = ((ordered > threshold) & valid) | (tie & (tie_rank <= ties))
        rank = tl.cumsum(chosen.to(tl.int32), axis=0) + taken
        tl.store(out + rank - 1, at, mask=chosen)
        taken += tl.sum(chosen.to(tl.int32), axis=0)
        tied += tl.sum(tie.to(tl.int32), axis=0)


@triton.jit
def index_score_candidates(
    q_codes_ptr,
    q_scales_ptr,
    w_ptr,
    candidates_ptr,
    src_plane_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    scores_ptr,
    requests,
    tokens,
    width,
    pitch,
    page_stride,
    key,
    capacity,
    scale,
    splits,
    RATIO: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    INDEX: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    CBLOCK: tl.constexpr,  # noqa: N803
    TOPK_BLOCKS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Level-2 indexer: score only entries in layer-20 candidate blocks."""
    token = tl.program_id(0)
    split = tl.program_id(1)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    visible = tl.where(writes, tl.minimum((position + 1) // RATIO, capacity), 0)
    if visible <= TOPK:
        return

    cand_cap: tl.constexpr = TOPK_BLOCKS * CBLOCK
    per_split = ((cand_cap + splits - 1) // splits + BLOCK - 1) // BLOCK * BLOCK
    s_start = split * per_split
    s_end = tl.minimum(s_start + per_split, cand_cap)
    if s_start >= s_end:
        return

    heads = tl.arange(0, HEADS)
    dims = tl.arange(0, INDEX)
    s_runs = tl.arange(0, INDEX // 32)
    pairs = tl.arange(0, INDEX // 2)

    q_codes = tl.load(
        q_codes_ptr
        + token.to(tl.int64) * HEADS * INDEX
        + heads[:, None] * INDEX
        + dims[None, :]
    )
    q_sc = tl.load(
        q_scales_ptr
        + token.to(tl.int64) * HEADS * (INDEX // 32)
        + heads[:, None] * (INDEX // 32)
        + s_runs[None, :]
    )
    w = tl.load(w_ptr + token.to(tl.int64) * HEADS + heads).to(tl.float32)
    w = (w * scale).to(tl.bfloat16).to(tl.float32)

    cand_row = candidates_ptr + token.to(tl.int64) * TOPK_BLOCKS
    row_out = scores_ptr + token.to(tl.int64) * cand_cap
    lanes = tl.arange(0, BLOCK)
    for start in range(s_start, s_end, BLOCK):
        c = start + lanes
        in_cap = c < cand_cap
        blk = tl.load(cand_row + (c // CBLOCK), mask=in_cap, other=-1)
        entry_idx = blk * CBLOCK + (c % CBLOCK)
        valid = in_cap & (blk >= 0) & (entry_idx < visible)
        held = _rows(
            tables_ptr,
            request,
            entry_idx * RATIO + RATIO - 1,
            valid,
            pitch,
            page_stride,
            width,
            PAGE,
        )
        k_base = (src_plane_ptr + held + key).to(tl.pointer_type(tl.uint8))
        k_u8 = tl.load(
            k_base[:, None] + pairs[None, :],
            mask=valid[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        k_sc = tl.load(
            k_base[:, None] + (INDEX // 2) + s_runs[None, :],
            mask=valid[:, None],
            other=127,
            eviction_policy="evict_first",
        )
        s = tl.maximum(
            tl.dot_scaled(q_codes, q_sc, "e4m3", tl.trans(k_u8), k_sc, "e2m1"),
            0.0,
        )
        score = tl.sum(s * w[:, None], axis=0)
        bits = score.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        ordered = tl.where(valid, ordered, 0)
        tl.store(row_out + c, ordered, mask=in_cap)


@triton.jit
def select_topk_candidates(
    scores_ptr,
    candidates_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    out_ptr,
    requests,
    tokens,
    capacity,
    RATIO: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    CBLOCK: tl.constexpr,  # noqa: N803
    TOPK_BLOCKS: tl.constexpr,  # noqa: N803
    RBLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Select top-TOPK from compact candidate scores and restore indices."""
    token = tl.program_id(0)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    visible = tl.where(writes, tl.minimum((position + 1) // RATIO, capacity), 0)
    out = out_ptr + token.to(tl.int64) * TOPK
    rlanes = tl.arange(0, RBLOCK)
    if visible <= TOPK:
        for start in range(0, TOPK, RBLOCK):
            at = start + rlanes
            tl.store(out + at, tl.where(at < visible, at, -1), mask=at < TOPK)
        return

    cand_cap: tl.constexpr = TOPK_BLOCKS * CBLOCK
    row = scores_ptr + token.to(tl.int64) * cand_cap
    cand_row = candidates_ptr + token.to(tl.int64) * TOPK_BLOCKS
    bins = tl.arange(0, 16)
    ge_mask = bins[:, None] <= bins[None, :]
    prefix = tl.zeros([1], dtype=tl.uint32)
    need = tl.full([1], TOPK, dtype=tl.int32)
    for nibble in tl.static_range(8):
        shift = 28 - 4 * nibble
        mask_hi = (
            0 if nibble == 0 else (0xFFFFFFFF ^ ((1 << (32 - 4 * nibble)) - 1))
        )
        hist = tl.zeros([16], dtype=tl.int32)
        for start in range(0, cand_cap, RBLOCK):
            c = start + rlanes
            ordered = tl.load(row + c)
            valid = ordered != 0
            in_prefix = valid & ((ordered & mask_hi) == prefix)
            digit = ((ordered >> shift) & 0xF).to(tl.int32)
            match = in_prefix[:, None] & (digit[:, None] == bins[None, :])
            hist += tl.sum(match.to(tl.int32), axis=0)
        suffix = tl.sum(tl.where(ge_mask, hist[None, :], 0), axis=1)
        chosen_d = tl.max(tl.where(suffix >= need, bins, 0), axis=0)
        above_d = tl.sum(tl.where(bins > chosen_d, hist, 0), axis=0)
        need = need - above_d
        prefix = prefix | (chosen_d.to(tl.uint32) << shift)

    threshold = prefix
    ties = need
    taken = tl.zeros([1], dtype=tl.int32)
    tied = tl.zeros([1], dtype=tl.int32)
    for start in range(0, cand_cap, RBLOCK):
        c = start + rlanes
        ordered = tl.load(row + c)
        valid = ordered != 0
        tie = (ordered == threshold) & valid
        tie_rank = tl.cumsum(tie.to(tl.int32), axis=0) + tied
        chosen = ((ordered > threshold) & valid) | (tie & (tie_rank <= ties))
        rank = tl.cumsum(chosen.to(tl.int32), axis=0) + taken
        blk = tl.load(cand_row + (c // CBLOCK), mask=chosen, other=-1)
        restored = blk * CBLOCK + (c % CBLOCK)
        tl.store(out + rank - 1, restored, mask=chosen)
        taken += tl.sum(chosen.to(tl.int32), axis=0)
        tied += tl.sum(tie.to(tl.int32), axis=0)


@triton.jit
def _attend_block(q, k, valid, m, total, acc, scale):
    """One block of keys folded into an online softmax."""
    scores = tl.dot(q, tl.trans(k)) * scale
    scores = tl.where(valid[None, :], scores, -float("inf"))
    top = tl.maximum(m, tl.max(scores, axis=1))
    alpha = tl.exp(m - top)
    p = tl.exp(scores - top[:, None])
    total = total * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
    return top, total, acc


@triton.jit
def _load_mxfp8_kv(
    plane_ptr,
    held,
    off,
    valid,
    BLOCK: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
):
    """Load packed MXFP8 keys (512 E4M3 + 16 UE8M0) as [BLOCK, DIM] BF16.

    ``held`` is each key's offset in the plane (``_rows``), ``off`` the key's
    elements within its row.
    """
    base = (plane_ptr + held + off).to(tl.pointer_type(tl.float8e4nv))
    channels = tl.arange(0, DIM)
    codes = tl.load(
        base[:, None] + channels[None, :],
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    sc_ptr = (base + DIM).to(tl.pointer_type(tl.uint8))
    runs = tl.arange(0, DIM // 32)
    scales = _e8m0(
        tl.load(
            sc_ptr[:, None] + runs[None, :],
            mask=valid[:, None],
            other=127,
            eviction_policy="evict_first",
        )
    )
    vals = tl.reshape(
        tl.reshape(codes, (BLOCK, DIM // 32, 32)) * scales[:, :, None],
        (BLOCK, DIM),
    )
    return vals.to(tl.bfloat16)


@triton.jit
def _load_nvfp4_kv(
    plane_ptr,
    held,
    off,
    valid,
    BLOCK: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
):
    """Load packed NVFP4 entries (256 pairs + 32 E4M3) as [BLOCK, DIM] BF16.

    ``held`` is each entry's offset in the plane (``_rows``), ``off`` the
    entry's elements within its row.
    """
    base = (plane_ptr + held + off).to(tl.pointer_type(tl.uint8))
    pairs = tl.arange(0, DIM // 2)
    packed = tl.load(
        base[:, None] + pairs[None, :],
        mask=valid[:, None],
        other=0,
        eviction_policy="evict_first",
    )
    lo = _unpack_e2m1((packed & 0xF).to(tl.int32))
    hi = _unpack_e2m1(((packed >> 4) & 0xF).to(tl.int32))
    vals = tl.reshape(tl.join(lo, hi), (BLOCK, DIM // 16, 16))
    sc_ptr = (base + (DIM // 2)).to(tl.pointer_type(tl.float8e4nv))
    runs = tl.arange(0, DIM // 16)
    scales = tl.load(
        sc_ptr[:, None] + runs[None, :],
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    return tl.reshape(vals * scales[:, :, None], (BLOCK, DIM)).to(tl.bfloat16)


@triton.jit
def attend(
    q_ptr,
    list_ptr,
    win_plane_ptr,
    src_plane_ptr,
    tables_ptr,
    slots_ptr,
    sink_ptr,
    positions_ptr,
    offsets_ptr,
    out_ptr,
    partial_ptr,
    requests,
    tokens,
    width,
    pitch,
    page_stride,
    window,
    entry,
    scale,
    HEADS: tl.constexpr,  # noqa: N803
    GROUP: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    WINDOW: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    RATIO: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PARTS: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Attend packed MXFP8 window + packed NVFP4 compressed entries."""
    token = tl.program_id(0)
    part = tl.program_id(2)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    position = tl.where(writes, position, 0)

    heads = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    channels = tl.arange(0, DIM)
    q = tl.load(
        q_ptr
        + token.to(tl.int64) * HEADS * DIM
        + heads[:, None] * DIM
        + channels[None, :]
    )
    m = tl.full([GROUP], -1e30, dtype=tl.float32)
    total = tl.zeros([GROUP], dtype=tl.float32)
    acc = tl.zeros([GROUP, DIM], dtype=tl.float32)
    lanes = tl.arange(0, BLOCK)

    win_len = tl.minimum(position + 1, WINDOW)
    win_start = position + 1 - win_len
    win_blocks = (win_len + BLOCK - 1) // BLOCK
    if TOPK > 0:
        n_entries = tl.where(
            writes, tl.minimum((position + 1) // RATIO, TOPK), 0
        )
        entry_blocks = (n_entries + BLOCK - 1) // BLOCK
    else:
        n_entries = 0
        entry_blocks = 0
    total_blocks = win_blocks + entry_blocks
    per_part = (total_blocks + PARTS - 1) // PARTS
    b_start = part * per_part
    b_end = tl.minimum(b_start + per_part, total_blocks)
    listed = list_ptr + token.to(tl.int64) * TOPK

    for block in range(b_start, b_end):
        if block < win_blocks:
            off = block * BLOCK + lanes
            source = win_start + off
            valid = _named(
                tables_ptr, request, source, off < win_len, pitch, PAGE
            )
            held = _rows(
                tables_ptr,
                request,
                source,
                valid,
                pitch,
                page_stride,
                width,
                PAGE,
            )
            k = _load_mxfp8_kv(win_plane_ptr, held, window, valid, BLOCK, DIM)
        elif TOPK > 0:
            off = (block - win_blocks) * BLOCK + lanes
            in_bounds = off < n_entries
            group = tl.load(listed + off, mask=in_bounds, other=-1)
            valid = _named(
                tables_ptr,
                request,
                group * RATIO + RATIO - 1,
                in_bounds & (group >= 0) & writes,
                pitch,
                PAGE,
            )
            held = _rows(
                tables_ptr,
                request,
                group * RATIO + RATIO - 1,
                valid,
                pitch,
                page_stride,
                width,
                PAGE,
            )
            k = _load_nvfp4_kv(src_plane_ptr, held, entry, valid, BLOCK, DIM)
        else:
            valid = lanes < 0
            k = tl.zeros([BLOCK, DIM], dtype=tl.bfloat16)
        m, total, acc = _attend_block(q, k, valid, m, total, acc, scale)

    if PARTS == 1:
        total += tl.exp(tl.load(sink_ptr + heads) - m)
        out = (
            out_ptr
            + token.to(tl.int64) * HEADS * DIM
            + heads[:, None] * DIM
            + channels[None, :]
        )
        tl.store(out, acc / total[:, None])
    else:
        row = partial_ptr + (
            (token.to(tl.int64) * HEADS + heads) * PARTS + part
        ) * (DIM + 2)
        tl.store(row[:, None] + channels[None, :], acc)
        tl.store(row + DIM, m)
        tl.store(row + DIM + 1, total)


@triton.jit
def attend_sum(
    partial_ptr,
    sink_ptr,
    out_ptr,
    HEADS: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    PARTS: tl.constexpr,  # noqa: N803
    LANES: tl.constexpr,  # noqa: N803
):
    """A head's attention from ``attend``'s runs.

    The runs' online softmaxes of one head of one token (``partial``
    ``[tokens, HEADS, PARTS, DIM + 2]``, ``LANES`` the parts rounded up to a
    power of two) merged with the head's sink of logit ``sink[h]``: ``out``
    ``[tokens, HEADS, DIM]`` BF16. One program a head of a token.
    """
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    parts = tl.arange(0, LANES)
    used = parts < PARTS
    channels = tl.arange(0, DIM)
    rows = partial_ptr + ((token * HEADS + head) * PARTS + parts) * (DIM + 2)

    m = tl.load(rows + DIM, mask=used, other=-1e30)
    total = tl.load(rows + DIM + 1, mask=used, other=0.0)
    top = tl.maximum(tl.max(m, axis=0), tl.load(sink_ptr + head))
    alpha = tl.where(used, tl.exp(m - top), 0.0)
    acc = tl.load(
        rows[:, None] + channels[None, :], mask=used[:, None], other=0.0
    )
    acc = tl.sum(acc * alpha[:, None], axis=0)
    total = tl.sum(total * alpha, axis=0) + tl.exp(
        tl.load(sink_ptr + head) - top
    )
    tl.store(out_ptr + (token * HEADS + head) * DIM + channels, acc / total)


@triton.jit
def engram_hash(
    ids_ptr,
    positions_ptr,
    offsets_ptr,
    history_ptr,
    map_ptr,
    multipliers_ptr,
    primes_ptr,
    starts_ptr,
    out_ptr,
    requests,
    tokens,
    vocabulary,
    LAYERS: tl.constexpr,  # noqa: N803
    NGRAM: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    PER_TOKEN_HISTORY: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Each token's engram table rows: the hashes of the n-grams ending at it.

    The token and the ``NGRAM - 1`` before it, each as its normalized id
    (``map`` ``[vocabulary]`` I32), multiplied by the layer's multipliers
    (``multipliers`` ``[LAYERS, NGRAM, 2]`` U32, the I64's low and high words)
    and folded by XOR one look-back at a time: after look-back ``n`` the
    running value is the ``n + 1``-gram's hash, taken modulo each head's
    prime (``primes`` ``[LAYERS, NGRAM - 1, HEADS]``) and offset to its range
    of the table (``starts`` ``[LAYERS, (NGRAM - 1) · HEADS]``). ``out``
    ``[tokens, LAYERS, (NGRAM - 1) · HEADS]`` I32. When ``PER_TOKEN_HISTORY``
    is true (decode and speculative verification), ``history`` is
    ``[tokens, NGRAM - 1]`` U32 giving the exact preceding ids for each token;
    otherwise it is ``[requests, NGRAM - 1]`` U32 before each request's first
    position of the step (oldest first, pad before the sequence).
    """
    token = tl.program_id(0).to(tl.int32)
    max_tok = (tokens - 1).to(tl.int32)
    if PER_TOKEN_HISTORY:
        history = history_ptr + token.to(tl.int64) * (NGRAM - 1)
        position = 0
        first = 0
    else:
        if requests == tokens:
            off_t = tl.load(offsets_ptr + token).to(tl.int32)
            if off_t == token:
                request = token
                start = token
            else:
                request = _request(offsets_ptr, requests, token, REQUESTS).to(
                    tl.int32
                )
                start = tl.minimum(
                    tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0),
                    max_tok,
                ).to(tl.int32)
        else:
            request = _request(offsets_ptr, requests, token, REQUESTS).to(
                tl.int32
            )
            start = tl.minimum(
                tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0),
                max_tok,
            ).to(tl.int32)
        position = tl.maximum(tl.load(positions_ptr + token).to(tl.int32), 0)
        first = tl.load(positions_ptr + start).to(tl.int32)
        history = history_ptr + request.to(tl.int64) * (NGRAM - 1)
    cols: tl.constexpr = (NGRAM - 1) * HEADS
    heads = tl.arange(0, HEADS)

    for layer in tl.static_range(LAYERS):
        rolling = _normalized(
            ids_ptr,
            map_ptr,
            history,
            token,
            position,
            first,
            0,
            vocabulary,
            NGRAM,
            PER_TOKEN_HISTORY,
        ) * _multiplier(multipliers_ptr, layer * NGRAM)
        for shift in tl.static_range(1, NGRAM):
            normalized = _normalized(
                ids_ptr,
                map_ptr,
                history,
                token,
                position,
                first,
                shift,
                vocabulary,
                NGRAM,
                PER_TOKEN_HISTORY,
            )
            rolling = rolling ^ (
                normalized * _multiplier(multipliers_ptr, layer * NGRAM + shift)
            )
            at = (shift - 1) * HEADS + heads
            primes = tl.load(primes_ptr + layer * cols + at).to(tl.int64)
            starts = tl.load(starts_ptr + layer * cols + at).to(tl.int64)
            tl.store(
                out_ptr
                + token.to(tl.int64) * LAYERS * cols
                + layer * cols
                + at,
                (rolling % primes + starts).to(tl.int32),
            )


@triton.jit
def _normalized(
    ids_ptr,
    map_ptr,
    history,
    token,
    position,
    first,
    shift,
    vocabulary,
    NGRAM: tl.constexpr,  # noqa: N803
    PER_TOKEN_HISTORY: tl.constexpr,  # noqa: N803
):  # noqa: N803, E501
    """The normalized id ``shift`` positions before a token's.

    When ``PER_TOKEN_HISTORY`` is true, ``shift == 0`` reads ``ids[token]``
    and ``shift >= 1`` reads ``history[NGRAM - 1 - shift]`` directly.
    Otherwise, reads from the step's ids at or after the request's first
    position of the step, else from the request's history row.
    """
    if PER_TOKEN_HISTORY:
        if shift == 0:
            id = tl.load(ids_ptr + token).to(tl.int64)
        else:
            id = tl.load(history + (NGRAM - 1) - shift).to(tl.int64)
    else:
        source = position - shift
        in_step = source >= first
        back = tl.minimum(tl.maximum(first - source, 1), NGRAM - 1)
        stepped = tl.load(ids_ptr + tl.maximum(token - shift, 0)).to(tl.int64)
        earlier = tl.load(history + (NGRAM - 1) - back).to(tl.int64)
        id = tl.where(in_step, stepped, earlier)
    return tl.load(map_ptr + tl.where((id >= 0) & (id < vocabulary), id, 0)).to(
        tl.int64
    )


@triton.jit
def _multiplier(words_ptr, index):
    """The I64 multiplier ``index`` of a ``[.., 2]`` U32 table of its words."""
    low = tl.load(words_ptr + index * 2).to(tl.int64) & 0xFFFFFFFF
    high = tl.load(words_ptr + index * 2 + 1).to(tl.int64)
    return low | (high << 32)


@triton.jit
def engram_lookup(
    hashes_ptr,
    table_ptr,
    scale_ptr,
    out_ptr,
    layer,
    first,
    rows,
    LAYERS: tl.constexpr,  # noqa: N803
    COLS: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
):
    """A token's engram rows held on this rank, decoded.

    For each of a token's ``COLS`` hashes of engram layer ``layer``
    (``hashes`` ``[tokens, LAYERS, COLS]`` I32), its table row if this rank
    holds it (rows ``first .. first + rows`` of the table, ``table`` ``[rows,
    DIM]`` E4M3 with one E8M0 ``scale`` per 32), decoded to BF16, else zero:
    ``out`` ``[tokens, COLS · DIM]`` BF16, which the group adds.
    """
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1)
    row = (
        tl.load(hashes_ptr + (token * LAYERS + layer) * COLS + col).to(tl.int64)
        - first
    )
    mine = (row >= 0) & (row < rows)
    row = tl.where(mine, row, 0)
    channels = tl.arange(0, DIM)
    codes = tl.load(table_ptr + row * DIM + channels, mask=mine, other=0.0).to(
        tl.float32
    )
    scales = _e8m0(
        tl.load(
            scale_ptr + row * (DIM // 32) + tl.arange(0, DIM // 32),
            mask=mine,
            other=127,
        )
    )
    values = tl.reshape(
        tl.reshape(codes, (DIM // 32, 32)) * scales[:, None], (DIM,)
    )
    tl.store(
        out_ptr + (token * COLS + col) * DIM + channels,
        tl.where(mine, values, 0.0).to(tl.bfloat16),
    )


@triton.jit
def engram_gate(
    h_ptr,
    kv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    out_ptr,
    eps,
    HC: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """A token's streams with its engram value written in through their gates.

    For stream ``c`` of a token: ``dot = Σ h_c · q_c · k_c · key_c ·
    rsqrt(mean(h_c²) + eps) · rsqrt(mean(key_c²) + eps) / √DIM`` and ``gate =
    sigmoid(sign(dot) · sqrt(max(|dot|, 1e-6)))``, then ``out_c = h_c + gate ·
    value``: ``h`` ``[tokens, HC, DIM]`` BF16, ``kv`` ``[tokens, (HC + 1) ·
    DIM]`` BF16 (each stream's key, then the value), ``q_weight`` and
    ``k_weight`` ``[HC, DIM]`` BF16. One program a stream of a token.
    """
    token = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    hs = tl.zeros([BLOCK], dtype=tl.float32)
    ks = tl.zeros([BLOCK], dtype=tl.float32)
    dot = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, DIM, BLOCK):
        at = start + tl.arange(0, BLOCK)
        h = tl.load(h_ptr + (token * HC + stream) * DIM + at).to(tl.float32)
        key = tl.load(kv_ptr + token * (HC + 1) * DIM + stream * DIM + at).to(
            tl.float32
        )
        w = tl.load(q_weight_ptr + stream * DIM + at).to(tl.float32) * tl.load(
            k_weight_ptr + stream * DIM + at
        ).to(tl.float32)
        hs += h * h
        ks += key * key
        dot += h * w * key
    rstd = (1.0 / tl.sqrt(tl.sum(hs, axis=0) / DIM + eps)) * (
        1.0 / tl.sqrt(tl.sum(ks, axis=0) / DIM + eps)
    )
    dot = tl.sum(dot, axis=0) * rstd / tl.sqrt(DIM * 1.0)
    root = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    gate = tl.sigmoid(tl.where(dot < 0, -root, root))
    for start in range(0, DIM, BLOCK):
        at = start + tl.arange(0, BLOCK)
        h = tl.load(h_ptr + (token * HC + stream) * DIM + at).to(tl.float32)
        value = tl.load(kv_ptr + token * (HC + 1) * DIM + HC * DIM + at).to(
            tl.float32
        )
        tl.store(out_ptr + (token * HC + stream) * DIM + at, h + gate * value)


@triton.jit
def stream_mean_cat(
    h0_ptr,
    h1_ptr,
    h2_ptr,
    out_ptr,
    dim,
    HC: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Concatenate mean-across-HC streams of three layers into BF16."""
    token = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lanes = tl.arange(0, HC)
    inv_hc: tl.constexpr = 1.0 / HC

    x0 = (
        tl.sum(
            tl.load(
                h0_ptr + token * HC * dim + lanes[:, None] * dim + at[None, :]
            ).to(tl.float32),
            axis=0,
        )
        * inv_hc
    )
    x1 = (
        tl.sum(
            tl.load(
                h1_ptr + token * HC * dim + lanes[:, None] * dim + at[None, :]
            ).to(tl.float32),
            axis=0,
        )
        * inv_hc
    )
    x2 = (
        tl.sum(
            tl.load(
                h2_ptr + token * HC * dim + lanes[:, None] * dim + at[None, :]
            ).to(tl.float32),
            axis=0,
        )
        * inv_hc
    )
    dst = out_ptr + token * (3 * dim)
    tl.store(dst + at, x0.to(tl.bfloat16))
    tl.store(dst + dim + at, x1.to(tl.bfloat16))
    tl.store(dst + 2 * dim + at, x2.to(tl.bfloat16))


@triton.jit
def dspark_write_context(
    kv_ptr,
    kv_norm_ptr,
    positions_ptr,
    freq_ptr,
    slots_ptr,
    plane_ptr,
    width,
    page_stride,
    stage_off,
    eps,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
):
    """Norm, RoPE, and MXFP8-quantize DSpark context KV into draft plane.

    A token's slot is its row handle in the draft plane (``_offset``).
    """
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot < 0:
        return
    channels = tl.arange(0, DIM)
    x = tl.load(kv_ptr + token * DIM + channels).to(tl.float32)
    rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / DIM + eps)
    w = tl.load(kv_norm_ptr + channels).to(tl.float32)
    x = (x * rms * w).to(tl.bfloat16).to(tl.float32)
    pos = tl.load(positions_ptr + token).to(tl.float32)
    x = _turned(x, pos, freq_ptr, 1.0, 0.0, 1.0, DIM, ROPE, False, False)
    codes, exponent = _e4m3_codes(tl.reshape(x, (1, DIM)), 32)
    dst = (plane_ptr + _offset(slot, page_stride, width, PAGE) + stage_off).to(
        tl.pointer_type(tl.float8e4nv)
    )
    tl.store(dst + channels, tl.reshape(codes, (DIM,)))
    dst_sc = (dst + DIM).to(tl.pointer_type(tl.uint8))
    runs = tl.arange(0, DIM // 32)
    tl.store(dst_sc + runs, tl.reshape(exponent, (DIM // 32,)))


@triton.jit
def dspark_build_block(
    ids_ptr,
    positions_ptr,
    last_ptr,
    anchor_ids_ptr,
    anchor_pos_ptr,
    block_ids_ptr,
    block_pos_ptr,
    rows,
    noise_id,
    D: tl.constexpr,  # noqa: N803
):
    """Build DSpark block inputs [anchor, noise, ...] and positions."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    idx = tl.load(last_ptr + row).to(tl.int64)
    anchor = tl.load(ids_ptr + idx).to(tl.uint32)
    pos0 = tl.load(positions_ptr + idx).to(tl.int32) + 1
    tl.store(anchor_ids_ptr + row, anchor)
    tl.store(anchor_pos_ptr + row, pos0)
    for j in tl.static_range(D):
        tid = anchor if j == 0 else noise_id.to(tl.uint32)
        tl.store(block_ids_ptr + row * D + j, tid)
        tl.store(block_pos_ptr + row * D + j, pos0 + j)


@triton.jit
def dspark_attend(
    q_ptr,
    block_k_codes_ptr,
    block_k_scales_ptr,
    draft_plane_ptr,
    tables_ptr,
    anchor_pos_ptr,
    sink_ptr,
    out_ptr,
    width,
    pitch,
    page_stride,
    stage_off,
    scale,
    D: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    GROUP: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    WINDOW: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
):
    """DSpark non-causal block attention over WINDOW context + D block keys."""
    tok = tl.program_id(0)
    req = tok // D
    heads = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    channels = tl.arange(0, DIM)
    q = tl.load(
        q_ptr
        + tok.to(tl.int64) * HEADS * DIM
        + heads[:, None] * DIM
        + channels[None, :]
    )
    anchor_pos = tl.maximum(tl.load(anchor_pos_ptr + req).to(tl.int32), 0)
    win_len = tl.minimum(anchor_pos, WINDOW)
    win_start = anchor_pos - win_len
    win_blocks = (win_len + BLOCK - 1) // BLOCK

    m = tl.full([GROUP], -1e30, dtype=tl.float32)
    total = tl.zeros([GROUP], dtype=tl.float32)
    acc = tl.zeros([GROUP, DIM], dtype=tl.float32)
    lanes = tl.arange(0, BLOCK)

    # 1. Context sliding-window keys from draft_plane
    #    (positions anchor_pos - win_len .. anchor_pos).
    for block in range(0, win_blocks):
        off = block * BLOCK + lanes
        valid = _named(
            tables_ptr, req, win_start + off, off < win_len, pitch, PAGE
        )
        held = _rows(
            tables_ptr,
            req,
            win_start + off,
            valid,
            pitch,
            page_stride,
            width,
            PAGE,
        )
        k = _load_mxfp8_kv(draft_plane_ptr, held, stage_off, valid, BLOCK, DIM)
        m, total, acc = _attend_block(q, k, valid, m, total, acc, scale)

    # 2. Non-causal D block keys (all D request tokens attend each other).
    b_lanes = tl.arange(0, 16)
    b_valid = b_lanes < D
    b_idx = req.to(tl.int64) * D + tl.where(b_valid, b_lanes, 0)
    bc = tl.load(
        block_k_codes_ptr + b_idx[:, None] * DIM + channels[None, :],
        mask=b_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    runs = tl.arange(0, DIM // 32)
    bs = _e8m0(
        tl.load(
            block_k_scales_ptr + b_idx[:, None] * (DIM // 32) + runs[None, :],
            mask=b_valid[:, None],
            other=127,
        )
    )
    bk = tl.reshape(
        tl.reshape(bc, (16, DIM // 32, 32)) * bs[:, :, None], (16, DIM)
    ).to(tl.bfloat16)
    m, total, acc = _attend_block(q, bk, b_valid, m, total, acc, scale)

    total += tl.exp(tl.load(sink_ptr + heads) - m)
    out = (
        out_ptr
        + tok.to(tl.int64) * HEADS * DIM
        + heads[:, None] * DIM
        + channels[None, :]
    )
    tl.store(out, acc / total[:, None])


@triton.jit
def dspark_markov_argmax(
    base_logits_ptr,
    markov_logits_ptr,
    out_ptr,
    vocab,
    step,
    D: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Fused argmax_v(base_logits[row, step, v] + markov_logits[row, v])."""
    row = tl.program_id(0).to(tl.int64)
    base_row = base_logits_ptr + (row * D + step) * vocab
    mk_row = markov_logits_ptr + row * vocab
    best_val = tl.full([BLOCK], -float("inf"), dtype=tl.float32)
    best_idx = tl.zeros([BLOCK], dtype=tl.int32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, vocab, BLOCK):
        at = start + offs
        mask = at < vocab
        v = tl.load(base_row + at, mask=mask, other=-float("inf")) + tl.load(
            mk_row + at, mask=mask, other=0.0
        )
        better = mask & (v > best_val)
        best_val = tl.where(better, v, best_val)
        best_idx = tl.where(better, at.to(tl.int32), best_idx)
    top_val = tl.max(best_val, axis=0)
    chosen = tl.min(tl.where(best_val == top_val, best_idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr + row, chosen.to(tl.uint32))


@triton.jit
def dspark_pack_drafts(
    d1_ptr,
    d2_ptr,
    last_ptr,
    carry_ptr,
    rows,
    hidden_bf16,
):
    """Pack remaining drafts (d1, d2) as U32 words into ``carry[last[r]]``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    dst_idx = tl.load(last_ptr + row).to(tl.int64)
    dst_u32 = (carry_ptr + dst_idx * hidden_bf16).to(tl.pointer_type(tl.uint32))
    tl.store(dst_u32 + 0, tl.load(d1_ptr + row))
    tl.store(dst_u32 + 1, tl.load(d2_ptr + row))


@triton.jit
def dspark_pop_draft(
    carry_in_ptr,
    out_token_ptr,
    carry_out_ptr,
    rows,
    hidden_bf16,
):
    """Pop packed draft from ``carry_in[r, 0]`` and shift ``[r, 1]`` down."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    src_u32 = (carry_in_ptr + row * hidden_bf16).to(tl.pointer_type(tl.uint32))
    dst_u32 = (carry_out_ptr + row * hidden_bf16).to(tl.pointer_type(tl.uint32))
    tl.store(out_token_ptr + row, tl.load(src_u32 + 0))
    tl.store(dst_u32 + 0, tl.load(src_u32 + 1))
