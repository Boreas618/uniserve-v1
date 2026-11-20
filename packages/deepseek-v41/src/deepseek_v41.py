"""The Triton programs of DeepSeek-V4.1.

The Triton programs of DeepSeek-V4.1: its block-scaled products, routed
experts, engram lookups, hyper-connections and its attention over a request's
rows of the appended context.

Every tensor is contiguous unless a stride argument states its rows' pitch.
A request's attention state is one row of ``width`` BF16 elements a position
of the base's paged context, ``rows`` ``[pages · PAGE, width]``: position
``p`` of the request whose page table row is ``tables[request]`` lies in row
``tables[request, p // PAGE] · PAGE + p % PAGE``, and each layer's and each
source's values lie at their own elements of it. Integer arguments are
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

# The largest finite E4M3 value, the bound an activation is quantized against.
FP8_MAX = tl.constexpr(448.0)
# The largest E2M1 value.
FP4_MAX = tl.constexpr(6.0)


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
            w_rows + k + offs_k[None, :], mask=k_mask[None, :], other=0.0
        )
        w_scale = tl.load(
            ws_rows + k // 32 + offs_ks[None, :],
            mask=ks_mask[None, :],
            other=127,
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
def swiglu(
    x_ptr,
    out_ptr,
    width,
    limit,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """The bounded SwiGLU of each row.

    ``out = silu(min(gate, limit)) · clamp(up, ±limit)`` of each row of
    ``x`` ``[rows, 2 · width]`` (its gate half, then its up half), each half
    read as the BF16 its product rounded to, computed in FP32 and rounded
    once: ``out`` ``[rows, width]``.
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

    tl.store(
        out_ptr + row * width + at, gate / (1.0 + tl.exp(-gate)) * up, mask=mask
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
):
    """One token's routes: its experts and their weights.

    The score of an expert is ``sqrt(softplus(logit))``; the ``TOP`` largest
    scores plus the expert bias choose the experts, and each route's weight
    is its expert's score over the sum of the chosen scores, times
    ``scale``. ``out`` ``[tokens, 2 · TOP]`` I32: a token's experts, then
    its weights' FP32 bits. ``PADDED`` is ``EXPERTS`` rounded up to a power
    of two.
    """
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
    tl.store(cursor_ptr + lanes, starts, mask=mine)

    for start in range(0, capacity, CHUNK):
        at = start + tl.arange(0, CHUNK)
        tl.store(
            order_ptr + at, tl.full([CHUNK], -1, tl.int32), mask=at < capacity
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

    acc = tl.trans(acc).to(tl.bfloat16)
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
    """The experts' gated activation fused with E4M3 per-32 quantization.

    Computes ``h[slot] = bf16(weight · silu(min(g, limit)) · clamp(u, ±limit))``
    for each live tile and quantizes directly into ``codes`` ``[capacity,
    width]`` E4M3 and ``scales`` ``[capacity, width / 32]`` U8, skipping
    empty tiles and avoiding any BF16 round-trip to HBM.
    """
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
    out_ptr,
    width,
    first,
    held,
    TOP: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """A token's routed sum on this rank.

    ``out[t] = Σ_j products[t · TOP + j]`` over the token's routes to the
    held experts, FP32 ``[tokens, width]``: this rank's share of the routed
    sum, which the group adds.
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
    tl.store(out_ptr + token * width + at, acc, mask=mask)


@triton.jit
def add_round(
    sum_ptr,
    x_ptr,
    out_ptr,
    count,
    BLOCK: tl.constexpr,  # noqa: N803
):
    """``out = sum + x`` in ``out``'s element type, ``sum`` FP32."""
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = at < count
    total = tl.load(sum_ptr + at, mask=mask, other=0.0) + tl.load(
        x_ptr + at, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(out_ptr + at, total, mask=mask)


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
        )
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
def hc_expand(
    x_ptr,
    out_ptr,
    dim,
    HC: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """``out[t, i] = x[t]`` for each of the ``HC`` streams."""
    token = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + token * dim + at)
    for i in tl.static_range(HC):
        tl.store(out_ptr + token * HC * dim + i * dim + at, x)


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
def split_q_kv_norm(
    q_kv_ptr,
    q_norm_ptr,
    kv_norm_ptr,
    positions_ptr,
    freq_ptr,
    qr_codes_ptr,
    qr_scales_ptr,
    keys_ptr,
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
    """Fused split, RMSNorm, ``qr`` quantization and key preparation.

    Reads ``q_kv`` ``[tokens, Q_DIM + KV_DIM]`` BF16:
    - ``program_id(1) == 0``: RMS-normalizes the leading ``Q_DIM`` channels
      with ``q_norm``, rounds to BF16, and quantizes per 32 channels to
      ``qr_codes`` (E4M3) and ``qr_scales`` (E8M0).
    - ``program_id(1) == 1``: RMS-normalizes the trailing ``KV_DIM`` channels
      with ``kv_norm``, rounds to BF16, rotates its trailing ``ROPE``
      channels at ``positions[token]``, rounds to E4M3 per 32 channels and
      writes ``keys`` (BF16).
    """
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
        codes, exponent = _e4m3_codes(tl.reshape(q, (1, Q_PADDED)), 32)
        tl.store(
            qr_codes_ptr + token * Q_DIM + at,
            tl.reshape(codes, (Q_PADDED,)),
            mask=mask,
        )
        runs = tl.arange(0, Q_PADDED // 32)
        tl.store(
            qr_scales_ptr + token * (Q_DIM // 32) + runs,
            tl.reshape(exponent, (Q_PADDED // 32,)),
            mask=runs < Q_DIM // 32,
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
        x = tl.reshape(_fp8_dequant(tl.reshape(x, (1, KV_DIM)), 32), (KV_DIM,))
        tl.store(keys_ptr + token * KV_DIM + channels, x.to(tl.bfloat16))


@triton.jit
def _request(offsets_ptr, requests, token, REQUESTS: tl.constexpr):  # noqa: N803
    """The request whose tokens hold a token.

    The index of the request whose tokens hold ``token``: the last ``i``
    with ``offsets[i] <= token`` (``offsets`` ``[requests + 1]``).
    """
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
    """A token's place in the step.

    The token's request (its row of the page tables), its position, the
    request's first position of the step and whether the step writes the
    token's row (``slots`` I32, negative for a padding token, which writes
    none and whose reads nothing uses).
    """
    request = _request(offsets_ptr, requests, token, REQUESTS)
    start = tl.minimum(
        tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0), tokens - 1
    )
    position = tl.maximum(tl.load(positions_ptr + token).to(tl.int32), 0)
    first = tl.load(positions_ptr + start).to(tl.int32)
    writes = tl.load(slots_ptr + token).to(tl.int32) >= 0
    return request, position, first, writes


@triton.jit
def _rows(tables_ptr, request, at, valid, pitch, PAGE: tl.constexpr):  # noqa: N803
    """The cache rows of a request's positions.

    Position ``at`` of request ``request`` lies on its page ``tables[request,
    at // PAGE]`` (``tables`` ``[requests, pitch]`` U32), in row ``at %
    PAGE`` of it: the row ``page · PAGE + at % PAGE`` of the context's rows.
    A position that is not ``valid`` names row 0, the padding page's.
    """
    at = tl.where(valid, at, 0)
    page = tl.load(
        tables_ptr + request.to(tl.int64) * pitch + at // PAGE,
        mask=valid,
        other=0,
    ).to(tl.int64)
    return page * PAGE + (at % PAGE).to(tl.int64)


@triton.jit
def commit(
    keys_ptr,
    proj_ptr,
    rows_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    requests,
    tokens,
    width,
    pitch,
    window,
    pool,
    RATIO: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """The step's tokens' rows of a layer.

    Each token's window key of ``keys`` ``[tokens, DIM]`` BF16 into its row
    of the context ``rows`` (``width`` BF16 elements a row) at element
    ``window`` and, in a source that pools ``RATIO`` > 1 positions an entry,
    its projections ``proj`` ``[tokens, 2 · DIM]`` FP32 (keys, then scores)
    at element ``pool``, as ``2 · DIM`` FP32.
    """
    token = tl.program_id(0)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    if not writes:
        return
    row = (
        rows_ptr
        + _rows(tables_ptr, request, position, True, pitch, PAGE) * width
    )
    channels = tl.arange(0, DIM)
    tl.store(
        row + window + channels,
        tl.load(keys_ptr + token.to(tl.int64) * DIM + channels),
    )

    if RATIO > 1:
        pooled = (row + pool).to(tl.pointer_type(tl.float32))
        for c in range(0, 2 * DIM, BLOCK):
            at = c + tl.arange(0, BLOCK)
            tl.store(
                pooled + at,
                tl.load(proj_ptr + token.to(tl.int64) * 2 * DIM + at),
            )


@triton.jit
def compress(
    proj_ptr,
    norm_ptr,
    wk_ptr,
    k_norm_ptr,
    freq_ptr,
    rows_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    requests,
    tokens,
    width,
    pitch,
    entry,
    key,
    pool,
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
    """The entries and index keys the step completes, written to its rows.

    For each token that ends a group of ``RATIO`` positions: the group's
    latent, the softmax-weighted pool of its keys per channel (``RATIO`` 1:
    the token's key), rounded to BF16 and RMS-normalized with ``norm``. Its
    index key ``k_norm(wk · latent)`` (``wk`` ``[INDEX, DIM]`` BF16), turned
    at the group's first position and rounded to E2M1 per 32 at a
    power-of-two scale, is written at element ``key`` of the token's row;
    the latent, turned there and rounded to E2M1 per 16 at an E4M3 scale, at
    element ``entry``. ``proj`` ``[tokens, PROJ]`` FP32 holds the step's
    keys (``RATIO`` 1); a pooling source reads every position's keys and
    scores from its rows (``pool``, written by ``commit`` first).
    """
    token = tl.program_id(0)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    if ((position + 1) % RATIO != 0) | (not writes):
        return
    group = position // RATIO
    own = (
        rows_ptr
        + _rows(tables_ptr, request, position, True, pitch, PAGE) * width
    )
    channels = tl.arange(0, DIM)
    entry_row = own + entry

    if RATIO == 1:
        latent = tl.load(proj_ptr + token.to(tl.int64) * PROJ + channels)
    else:
        j = tl.arange(0, RATIO)
        members = _rows(
            tables_ptr, request, group * RATIO + j, j >= 0, pitch, PAGE
        )
        pooled = (rows_ptr + members * width + pool).to(
            tl.pointer_type(tl.float32)
        )
        kv = tl.load(pooled[:, None] + channels[None, :])
        score = tl.load(pooled[:, None] + DIM + channels[None, :])
        weights = tl.exp(score - tl.max(score, axis=0)[None, :])
        weights = weights / tl.sum(weights, axis=0)[None, :]
        latent = tl.sum(weights * kv, axis=0)

    # The latent's norm, in BF16 before and after as the reference rounds it.
    latent = latent.to(tl.bfloat16).to(tl.float32)
    latent = latent / tl.sqrt(tl.sum(latent * latent, axis=0) / DIM + eps)
    latent = (latent * tl.load(norm_ptr + channels).to(tl.float32)).to(
        tl.bfloat16
    )
    start = (group * RATIO).to(tl.float32)

    # The index key: k_norm(wk · latent), turned and rounded to E2M1 per 32;
    # the product reads the latent from the entry's place, which the entry
    # itself overwrites after.
    tl.store(entry_row + channels, latent)
    tl.debug_barrier()
    rows = tl.arange(0, INDEX)
    index_key = tl.zeros([INDEX], dtype=tl.float32)
    for c in range(0, DIM, BLOCK_C):
        part = c + tl.arange(0, BLOCK_C)
        w = tl.load(wk_ptr + rows[:, None] * DIM + part[None, :]).to(tl.float32)
        piece = tl.load(entry_row + part).to(tl.float32)
        index_key += tl.sum(w * piece[None, :], axis=1)
    tl.debug_barrier()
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
    index_key = tl.reshape(
        _fp4_dequant(tl.reshape(index_key, (1, INDEX)), 32, False), (INDEX,)
    )
    tl.store(own + key + rows, index_key.to(tl.bfloat16))

    # The entry: the latent turned and rounded to E2M1 per 16 at E4M3 scales.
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
    value = tl.reshape(
        _fp4_dequant(tl.reshape(value, (1, DIM)), 16, True), (DIM,)
    )
    tl.store(entry_row + channels, value.to(tl.bfloat16))


@triton.jit
def select_entries(
    q_ptr,
    w_ptr,
    rows_ptr,
    tables_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    scores_ptr,
    out_ptr,
    requests,
    tokens,
    width,
    pitch,
    key,
    capacity,
    scale,
    RATIO: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    INDEX: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    RBLOCK: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """The entries a token's attention reads: the indexer's top ``TOPK``.

    Scores each visible entry and finds the exact ``TOPK`` threshold by an
    8-pass 4-bit radix selection over order-preserving unsigned keys (4x
    fewer global passes than bit-by-bit selection), then scatters the top
    ``TOPK`` entry indices in ascending order into ``out``.
    """
    token = tl.program_id(0)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    visible = tl.where(writes, tl.minimum((position + 1) // RATIO, capacity), 0)
    lanes = tl.arange(0, BLOCK)
    out = out_ptr + token.to(tl.int64) * TOPK
    if visible <= TOPK:
        for start in range(0, TOPK, BLOCK):
            at = start + lanes
            tl.store(out + at, tl.where(at < visible, at, -1), mask=at < TOPK)
        return

    heads = tl.arange(0, HEADS)
    dims = tl.arange(0, INDEX)
    q = tl.load(
        q_ptr
        + token.to(tl.int64) * HEADS * INDEX
        + heads[:, None] * INDEX
        + dims[None, :]
    )
    w = tl.load(w_ptr + token.to(tl.int64) * HEADS + heads).to(tl.float32)
    w = (w * scale).to(tl.bfloat16).to(tl.float32)
    row = scores_ptr + token.to(tl.int64) * capacity

    for start in range(0, visible, BLOCK):
        at = start + lanes
        valid = at < visible
        held = _rows(
            tables_ptr, request, at * RATIO + RATIO - 1, valid, pitch, PAGE
        )
        k = tl.load(
            rows_ptr + held[:, None] * width + key + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        s = tl.maximum(tl.dot(q, tl.trans(k)), 0.0)
        score = tl.sum(s * w[:, None], axis=0)
        bits = score.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        tl.store(row + at, ordered.to(tl.float32, bitcast=True), mask=valid)
    tl.debug_barrier()

    # Exact 4-bit radix selection: 8 passes instead of 32.
    rlanes = tl.arange(0, RBLOCK)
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
            ordered = tl.load(row + at, mask=valid, other=0.0).to(
                tl.uint32, bitcast=True
            )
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
        ordered = tl.load(row + at, mask=valid, other=0.0).to(
            tl.uint32, bitcast=True
        )
        tie = (ordered == threshold) & valid
        tie_rank = tl.cumsum(tie.to(tl.int32), axis=0) + tied
        chosen = ((ordered > threshold) & valid) | (tie & (tie_rank <= ties))
        rank = tl.cumsum(chosen.to(tl.int32), axis=0) + taken
        tl.store(out + rank - 1, at, mask=chosen)
        taken += tl.sum(chosen.to(tl.int32), axis=0)
        tied += tl.sum(tie.to(tl.int32), axis=0)


@triton.jit
def _attend_block(q, k, valid, m, total, acc, scale):
    """One block of keys folded into an online softmax.

    One block of keys ``k`` ``[BLOCK, DIM]`` (their rows the values too)
    folded into the online softmax ``(m, total, acc)`` of the heads ``q``.
    """
    scores = tl.dot(q, tl.trans(k)) * scale
    scores = tl.where(valid[None, :], scores, -float("inf"))
    top = tl.maximum(m, tl.max(scores, axis=1))
    alpha = tl.exp(m - top)
    p = tl.exp(scores - top[:, None])
    total = total * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
    return top, total, acc


@triton.jit
def attend(
    q_ptr,
    list_ptr,
    rows_ptr,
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
    """A token's heads over its window and its listed entries.

    A token's ``GROUP`` heads from ``program_id(1) · GROUP`` of ``q``
    ``[tokens, HEADS, DIM]`` attending its keys: its window's (element
    ``window`` of the rows of its last ``WINDOW`` positions, its own included)
    then, with ``TOPK``, the entries ``list`` ``[tokens, TOPK]`` I32 names
    (``-1`` none; element ``entry`` of each group's last position's row), the
    keys' rows their values too. The ``WINDOW + TOPK`` keys are cut into
    ``PARTS`` runs of whole blocks of ``BLOCK``, one a program
    (``program_id(2)``). With one part the program folds in the sink of logit
    ``sink[h]`` and writes ``out`` ``[tokens, HEADS, DIM]`` BF16; with more,
    each writes its run's online softmax, FP32 ``partial`` ``[tokens, HEADS,
    PARTS, DIM + 2]`` (the weighted sum, its largest score and its total),
    which ``attend_sum`` merges.
    """
    token = tl.program_id(0)
    part = tl.program_id(2)
    request, position, first, writes = _place(
        token, positions_ptr, offsets_ptr, slots_ptr, requests, tokens, REQUESTS
    )
    # A padding token reads its request's first row alone.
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

    # Fold only the live window and entry blocks for this token's position,
    # partitioned evenly across PARTS.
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
            valid = off < win_len
            held = _rows(tables_ptr, request, source, valid, pitch, PAGE)
            k = tl.load(
                rows_ptr + held[:, None] * width + window + channels[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        elif TOPK > 0:
            off = (block - win_blocks) * BLOCK + lanes
            in_bounds = off < n_entries
            group = tl.load(listed + off, mask=in_bounds, other=-1)
            valid = in_bounds & (group >= 0) & writes
            held = _rows(
                tables_ptr,
                request,
                group * RATIO + RATIO - 1,
                valid,
                pitch,
                PAGE,
            )
            k = tl.load(
                rows_ptr + held[:, None] * width + entry + channels[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        else:
            valid = lanes < 0
            k = tl.zeros([BLOCK, DIM], dtype=rows_ptr.dtype.element_ty)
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
    ``[tokens, LAYERS, (NGRAM - 1) · HEADS]`` I32. The ids before the
    request's first position of the step are its ``history`` row
    (``[requests, NGRAM - 1]`` U32, oldest first, the pad token's before the
    sequence).
    """
    token = tl.program_id(0)
    request = _request(offsets_ptr, requests, token, REQUESTS)
    start = tl.minimum(
        tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0), tokens - 1
    )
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
):  # noqa: N803, E501
    """The normalized id ``shift`` positions before a token's.

    From the step's ids at or after the request's first position of the
    step, else from the request's history row, whose last id is the one
    before that first position.
    """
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
