"""The Triton programs of DeepSeek-V4.1.

The Triton programs of DeepSeek-V4.1: its block-scaled products, routed
experts, engram lookups, hyper-connections and its attention over a request's
overwritten state.

Every tensor is contiguous unless a stride argument states its rows' pitch.
A request's state is its block ``slots[request]`` of the base's frames ``state``
``[frames, state_bytes]``: the bytes from ``slots[request] · state_bytes`` on,
``state_bytes`` being the frames' stride, read and written in place. Integer arguments are
``i64``; a block-scaled weight stores one E8M0 exponent byte per block (``2 **
(e - 127)``), an FP4 weight two E2M1 codes a byte, the element of the even
column in the low nibble.

Quantized operands are decoded to BF16 before a product: an E4M3 code times a
power of two, and an E2M1 code times one, are exact in BF16, so a product of
decoded operands accumulated in FP32 is the reference's block-scaled product
up to the order of its sums.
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
def _fp4(code):
    """The FP32 values of E2M1 codes.

    The FP32 value of E2M1 codes (four bits each): sign, two exponent
    bits and one mantissa bit, ``0.5`` the one subnormal step.
    """
    magnitude = code & 0x7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    normal = (1.0 + 0.5 * mantissa) * (1 << tl.maximum(exponent - 1, 0)).to(
        tl.float32
    )
    value = tl.where(exponent == 0, 0.5 * mantissa, normal)
    return tl.where((code & 0x8) != 0, -value, value)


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
def block_linear(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    rows,
    columns,
    depth,
    x_pitch,
    out_pitch,
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    WEIGHT: tl.constexpr,  # noqa: N803
    QUANT: tl.constexpr,  # noqa: N803
):
    """A block-scaled product of each group of columns.

    ``out[:, g] = x[:, g] · w[g]ᵀ`` for each group ``g`` of the third grid
    axis: ``x`` is ``[rows, groups · depth]`` with rows ``x_pitch`` apart,
    ``w`` ``[groups · columns, depth]``, ``out`` ``[rows, groups · columns]``
    with rows ``out_pitch`` apart, in its own element type.

    ``WEIGHT`` 0 reads a 16-bit weight; 1 an E4M3 weight with one scale a
    32 × 32 block (``s`` ``[groups · columns / 32, depth / 32]``). With
    ``QUANT`` each row's activations are quantized to E4M3 per 32 at a
    power-of-two scale. Both operands are decoded to BF16 and the products
    accumulate in FP32.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    group = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 128)
    m_mask = offs_m < rows
    n_mask = offs_n < columns

    x_rows = x_ptr + offs_m[:, None].to(tl.int64) * x_pitch + group * depth
    w_rows = w_ptr + (group * columns + offs_n[:, None]).to(tl.int64) * depth
    s_rows = s_ptr + ((group * columns + offs_n) // 32 * (depth // 32))[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, depth, 128):
        a = tl.load(
            x_rows + k + offs_k[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.float32)
        if QUANT:
            a = _fp8_dequant(a, 32)
        w = tl.load(
            w_rows + k + offs_k[None, :], mask=n_mask[:, None], other=0.0
        )
        if WEIGHT == 1:
            scale = _e8m0(
                tl.load(
                    s_rows + k // 32 + tl.arange(0, 4)[None, :],
                    mask=n_mask[:, None],
                    other=127,
                )
            )
            w = tl.reshape(
                tl.reshape(w.to(tl.float32), (BLOCK_N, 4, 32))
                * scale[:, :, None],
                (BLOCK_N, 128),
            )
        acc = tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)

    out = (
        out_ptr
        + offs_m[:, None].to(tl.int64) * out_pitch
        + group * columns
        + offs_n[None, :]
    )
    tl.store(out, acc, mask=m_mask[:, None] & n_mask[None, :])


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
def _fp4_tile(w_ptr, s_ptr, rows, k, depth, n_mask):
    """A BF16 tile of an FP4 weight.

    The BF16 tile ``[BLOCK_N, 128]`` of an FP4 weight ``[n, depth]``
    (``depth / 2`` bytes a row, one E8M0 scale per 32 elements) at
    columns ``k .. k + 128``: every value exact in BF16.
    """
    half = tl.arange(0, 64)
    codes = tl.load(
        w_ptr + rows[:, None] * (depth // 2) + k // 2 + half[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.uint8)
    low = _fp4(codes & 0xF)
    high = _fp4(codes >> 4)
    scales = _e8m0(
        tl.load(
            s_ptr
            + rows[:, None] * (depth // 32)
            + k // 32
            + tl.arange(0, 4)[None, :],
            mask=n_mask[:, None],
            other=127,
        )
    )
    # Element 2j is pair j's low code and 2j + 1 its high one; pair j lies in
    # scale block j // 16.
    pairs = tl.reshape(tl.join(low, high), (low.shape[0], 128))
    pair_scale = tl.reshape(
        tl.broadcast_to(scales[:, :, None], (scales.shape[0], 4, 32)),
        (scales.shape[0], 128),
    )
    return (pairs * pair_scale).to(tl.bfloat16)


@triton.jit
def expert_up(
    x_ptr,
    aligned_ptr,
    routes_ptr,
    w13_ptr,
    s13_ptr,
    out_ptr,
    width,
    depth,
    limit,
    held,
    capacity,
    TOP: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
):
    """The experts' first product and its activation.

    The first product of one tile of routes and its activation: for each
    slot of tile ``program_id(1)``, ``out[slot] = weight · silu(min(g, limit))
    · clamp(u, ±limit)`` with ``g`` and ``u`` the expert's gate and up
    products of the route's token, each rounded to BF16. ``x`` ``[tokens,
    depth]`` BF16, quantized to E4M3 per 32; ``w13`` the held experts' FP4
    stacks ``[held, 2 · width, depth / 2]`` (gate rows, then up rows),
    ``s13`` their scales; ``out`` ``[capacity, width]`` BF16. ``aligned`` is
    ``align``'s output, ``routes`` ``route``'s.
    """
    order_ptr = aligned_ptr + held
    blocks_ptr = aligned_ptr + held + capacity
    pid_n = tl.program_id(0)
    block = tl.program_id(1)
    expert = tl.load(blocks_ptr + block)
    if expert < 0:
        return

    slots = block * BLOCK_M + tl.arange(0, BLOCK_M)
    routes = tl.load(order_ptr + slots)
    live = routes >= 0
    tokens = tl.where(live, routes // TOP, 0).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < width
    gate_rows = expert.to(tl.int64) * 2 * width + offs_n
    up_rows = gate_rows + width
    offs_k = tl.arange(0, 128)

    gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, depth, 128):
        a = tl.load(
            x_ptr + tokens[:, None] * depth + k + offs_k[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        a16 = _fp8_dequant(a, 32).to(tl.bfloat16)
        gate = tl.dot(
            a16,
            tl.trans(_fp4_tile(w13_ptr, s13_ptr, gate_rows, k, depth, n_mask)),
            gate,
        )
        up = tl.dot(
            a16,
            tl.trans(_fp4_tile(w13_ptr, s13_ptr, up_rows, k, depth, n_mask)),
            up,
        )

    gate = tl.minimum(gate.to(tl.bfloat16).to(tl.float32), limit)
    up = tl.clamp(up.to(tl.bfloat16).to(tl.float32), -limit, limit)
    route = tl.where(live, routes, 0)
    bits = tl.load(
        routes_ptr + route // TOP * 2 * TOP + TOP + route % TOP,
        mask=live,
        other=0,
    )
    weight = bits.to(tl.float32, bitcast=True)
    h = gate / (1.0 + tl.exp(-gate)) * up * weight[:, None]

    out = out_ptr + slots[:, None].to(tl.int64) * width + offs_n[None, :]
    tl.store(out, h, mask=n_mask[None, :])


@triton.jit
def expert_down(
    h_ptr,
    aligned_ptr,
    w2_ptr,
    s2_ptr,
    out_ptr,
    width,
    depth,
    held,
    capacity,
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
):
    """The experts' second product.

    The second product of one tile of routes: ``out[route] = h[slot] ·
    w2ᵀ``, ``h`` ``[capacity, depth]`` BF16 quantized to E4M3 per 32, ``w2``
    the held experts' FP4 stacks ``[held, width, depth / 2]``, ``out``
    ``[routes, width]`` BF16 at each slot's route.
    """
    order_ptr = aligned_ptr + held
    blocks_ptr = aligned_ptr + held + capacity
    pid_n = tl.program_id(0)
    block = tl.program_id(1)
    expert = tl.load(blocks_ptr + block)
    if expert < 0:
        return

    slots = block * BLOCK_M + tl.arange(0, BLOCK_M)
    routes = tl.load(order_ptr + slots)
    live = routes >= 0

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < width
    rows = expert.to(tl.int64) * width + offs_n
    offs_k = tl.arange(0, 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, depth, 128):
        a = tl.load(
            h_ptr + slots[:, None].to(tl.int64) * depth + k + offs_k[None, :]
        ).to(tl.float32)
        acc = tl.dot(
            _fp8_dequant(a, 32).to(tl.bfloat16),
            tl.trans(_fp4_tile(w2_ptr, s2_ptr, rows, k, depth, n_mask)),
            acc,
        )

    out = (
        out_ptr
        + tl.where(live, routes, 0)[:, None].to(tl.int64) * width
        + offs_n[None, :]
    )
    tl.store(out, acc, mask=live[:, None] & n_mask[None, :])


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
    out_ptr,
    tokens,
    width,
    eps,
    MIXES: tl.constexpr,  # noqa: N803
    PADDED: tl.constexpr,  # noqa: N803
    BLOCK_T: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
):
    """The mixes of a hyper-connection.

    The mixes of a hyper-connection: ``out[t] = (x[t] · fnᵀ) ·
    rsqrt(mean(x[t]²) + eps)`` over each token's streams flattened, ``x``
    ``[tokens, width]`` BF16, ``fn`` ``[MIXES, width]`` FP32, ``out``
    ``[tokens, MIXES]`` FP32; the product is FP32's.
    """
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < tokens
    offs_m = tl.arange(0, PADDED)
    m_mask = offs_m < MIXES
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_T, PADDED), dtype=tl.float32)
    squares = tl.zeros([BLOCK_T], dtype=tl.float32)
    for k in range(0, width, BLOCK_K):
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
        acc = tl.dot(x, fn, acc, input_precision="ieee")

    rsqrt = 1.0 / tl.sqrt(squares / width + eps)
    out = out_ptr + offs_t[:, None] * MIXES + offs_m[None, :]
    tl.store(out, acc * rsqrt[:, None], mask=t_mask[:, None] & m_mask[None, :])


@triton.jit
def hc_weights(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    out_ptr,
    iterations,
    eps,
    HC: tl.constexpr,  # noqa: N803
):
    """A hyper-connection's weights from its mixes.

    A hyper-connection's weights from its mixes ``[tokens, (2 + HC) ·
    HC]``: ``pre = sigmoid(·) + eps``, ``post = 2 · sigmoid(·)`` and ``comb``
    the Sinkhorn normalization of the softmax of its logits, FP32 ``out``
    ``[tokens, (2 + HC) · HC]`` in that order, ``comb`` indexed ``[i, j]``.
    """
    token = tl.program_id(0).to(tl.int64)
    width: tl.constexpr = (2 + HC) * HC
    mixes = mixes_ptr + token * width
    out = out_ptr + token * width
    lanes = tl.arange(0, HC)

    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    pre = (
        tl.sigmoid(tl.load(mixes + lanes) * s0 + tl.load(base_ptr + lanes))
        + eps
    )
    post = 2.0 * tl.sigmoid(
        tl.load(mixes + HC + lanes) * s1 + tl.load(base_ptr + HC + lanes)
    )
    cells = lanes[:, None] * HC + lanes[None, :]
    comb = tl.load(mixes + 2 * HC + cells) * s2 + tl.load(
        base_ptr + 2 * HC + cells
    )

    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)
    for _ in range(iterations - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)

    tl.store(out + lanes, pre)
    tl.store(out + HC + lanes, post)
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
def key_prepare(
    kv_ptr,
    positions_ptr,
    freq_ptr,
    factor,
    low,
    high,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """A token's window key, turned and rounded in place.

    A token's key in place, ``kv`` ``[tokens, DIM]`` BF16 already
    normalized: its trailing ``ROPE`` channels turned at its position, then
    the whole row rounded to E4M3 per 32 channels at a power-of-two scale.
    """
    token = tl.program_id(0).to(tl.int64)
    row = kv_ptr + token * DIM
    channels = tl.arange(0, DIM)
    x = tl.load(row + channels).to(tl.float32)
    position = tl.load(positions_ptr + token).to(tl.float32)
    x = _turned(
        x, position, freq_ptr, factor, low, high, DIM, ROPE, YARN, False
    )
    x = tl.reshape(_fp8_dequant(tl.reshape(x, (1, DIM)), 32), (DIM,))
    tl.store(row + channels, x.to(tl.bfloat16))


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
    pool_rows,
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """A token's place in its request and the state pool.

    A token's position, its request's first and last positions of the step
    and the request's row of the state pool, and whether that row is one of
    the pool's: an idle batch's rows (a rehearsal's) may name none.
    """
    request = _request(offsets_ptr, requests, token, REQUESTS)
    start = tl.minimum(
        tl.maximum(tl.load(offsets_ptr + request).to(tl.int32), 0), tokens - 1
    )
    end = tl.minimum(
        tl.maximum(tl.load(offsets_ptr + request + 1).to(tl.int32), start + 1),
        tokens,
    )
    position = tl.load(positions_ptr + token).to(tl.int32)
    first = tl.load(positions_ptr + start).to(tl.int32)
    last = tl.load(positions_ptr + end - 1).to(tl.int32)
    slot = tl.load(slots_ptr + request).to(tl.int64)
    held = (slot >= 0) & (slot < pool_rows)
    return position, first, last, tl.where(held, slot, 0), held


@triton.jit
def compress(
    proj_ptr,
    norm_ptr,
    wk_ptr,
    k_norm_ptr,
    freq_ptr,
    state_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    pool_kv,
    pool_score,
    stored,
    keys,
    capacity,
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
    REQUESTS: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """The entries and index keys the step completes, written to the state.

    For each token that ends a group of ``RATIO`` positions: the group's
    latent, the softmax-weighted pool of its keys per channel (``RATIO`` 1:
    the token's key), rounded to BF16 and RMS-normalized with ``norm``. Its
    index key ``k_norm(wk · latent)`` (``wk`` ``[INDEX, DIM]`` BF16), turned
    at the group's first position and rounded to E2M1 per 32 at a
    power-of-two scale, is written to the state's ``keys``; the latent,
    turned there and rounded to E2M1 per 16 at an E4M3 scale, to its
    ``stored`` entries (one row a group, ``capacity`` of them). ``proj``
    ``[tokens, PROJ]`` FP32 (``2 · DIM`` with ``RATIO`` > 1, else ``DIM``)
    holds the step's keys then scores; positions before the request's first
    of the step are read from the state's pool ring (``pool_kv``,
    ``pool_score`` byte offsets, one row of ``DIM`` FP32 a position, ``RATIO``
    rows).
    """
    token = tl.program_id(0)
    position, first, last, slot, held = _place(
        token,
        positions_ptr,
        offsets_ptr,
        slots_ptr,
        requests,
        tokens,
        pool_rows,
        REQUESTS,
    )
    group = position // RATIO
    if (
        ((position + 1) % RATIO != 0)
        | (position < 0)
        | (not held)
        | (group >= capacity)
    ):
        return
    state = state_ptr + slot * state_bytes
    width: tl.constexpr = PROJ
    channels = tl.arange(0, DIM)
    entries = (state + stored).to(tl.pointer_type(tl.bfloat16))
    entry_row = entries + group.to(tl.int64) * DIM

    if RATIO == 1:
        latent = tl.load(proj_ptr + token.to(tl.int64) * width + channels)
    else:
        ring_kv = (state + pool_kv).to(tl.pointer_type(tl.float32))
        ring_score = (state + pool_score).to(tl.pointer_type(tl.float32))
        j = tl.arange(0, RATIO)
        source = group * RATIO + j
        step_row = token - position + source
        in_step = (source >= first) & (step_row >= 0) & (step_row < tokens)
        in_state = source < first
        step_rows = step_row.to(tl.int64) * width
        ring_rows = (source % RATIO).to(tl.int64) * DIM
        kv = tl.load(
            proj_ptr + step_rows[:, None] + channels[None, :],
            mask=in_step[:, None],
            other=0.0,
        )
        kv += tl.load(
            ring_kv + ring_rows[:, None] + channels[None, :],
            mask=in_state[:, None],
            other=0.0,
        )
        score = tl.load(
            proj_ptr + step_rows[:, None] + DIM + channels[None, :],
            mask=in_step[:, None],
            other=0.0,
        )
        score += tl.load(
            ring_score + ring_rows[:, None] + channels[None, :],
            mask=in_state[:, None],
            other=0.0,
        )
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
    # the product reads the latent from the entry's row, which the entry
    # itself overwrites after.
    tl.store(entry_row + channels, latent)
    tl.debug_barrier()
    rows = tl.arange(0, INDEX)
    key = tl.zeros([INDEX], dtype=tl.float32)
    for c in range(0, DIM, BLOCK_C):
        part = c + tl.arange(0, BLOCK_C)
        w = tl.load(wk_ptr + rows[:, None] * DIM + part[None, :]).to(tl.float32)
        piece = tl.load(entry_row + part).to(tl.float32)
        key += tl.sum(w * piece[None, :], axis=1)
    tl.debug_barrier()
    key = key.to(tl.bfloat16).to(tl.float32)
    key = key / tl.sqrt(tl.sum(key * key, axis=0) / INDEX + eps)
    key = (key * tl.load(k_norm_ptr + rows).to(tl.float32)).to(tl.bfloat16)
    key = _turned(
        key.to(tl.float32),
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
    key = tl.reshape(
        _fp4_dequant(tl.reshape(key, (1, INDEX)), 32, False), (INDEX,)
    )
    index_keys = (state + keys).to(tl.pointer_type(tl.bfloat16))
    tl.store(
        index_keys + group.to(tl.int64) * INDEX + rows, key.to(tl.bfloat16)
    )

    # The entry: the latent turned and rounded to E2M1 per 16 at E4M3 scales.
    entry = _turned(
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
    entry = tl.reshape(
        _fp4_dequant(tl.reshape(entry, (1, DIM)), 16, True), (DIM,)
    )
    tl.store(entry_row + channels, entry.to(tl.bfloat16))


@triton.jit
def select_entries(
    q_ptr,
    w_ptr,
    state_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    scores_ptr,
    out_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    keys,
    capacity,
    scale,
    RATIO: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    INDEX: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """The entries a token's attention reads: the indexer's top ``TOPK``.

    A token's score of each entry its position sees (the groups ended at
    or before it), ``Σ_h relu(q_h · k) · w_h · scale`` over its ``HEADS``
    index queries ``q`` ``[tokens, HEADS, INDEX]`` BF16 and weights ``w``
    ``[tokens, HEADS]`` BF16 (rounded to BF16 after ``scale``) against the
    state's index keys, in FP32 into the scratch row ``scores`` ``[tokens,
    capacity]``. ``out`` ``[tokens, TOPK]`` I32 lists the ``TOPK`` highest
    in increasing order, every visible entry while they number no more, the
    lowest indices first among equal scores; ``-1`` fills the rest.
    """
    token = tl.program_id(0)
    position, first, last, slot, held = _place(
        token,
        positions_ptr,
        offsets_ptr,
        slots_ptr,
        requests,
        tokens,
        pool_rows,
        REQUESTS,
    )
    visible = tl.where(
        held, tl.minimum(tl.maximum(position + 1, 0) // RATIO, capacity), 0
    )
    lanes = tl.arange(0, BLOCK)
    out = out_ptr + token.to(tl.int64) * TOPK
    for start in range(0, TOPK, BLOCK):
        at = start + lanes
        tl.store(out + at, tl.where(at < visible, at, -1), mask=at < TOPK)
    if visible <= TOPK:
        return

    state = state_ptr + slot * state_bytes
    index_keys = (state + keys).to(tl.pointer_type(tl.bfloat16))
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
        k = tl.load(
            index_keys + at.to(tl.int64)[:, None] * INDEX + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        s = tl.maximum(tl.dot(q, tl.trans(k)), 0.0)
        score = tl.sum(s * w[:, None], axis=0)
        tl.store(row + at, score, mask=valid)
    tl.debug_barrier()

    # The TOPK-th highest score's key, a bit at a time from the top, over
    # each score's order-preserving unsigned key.
    threshold = tl.zeros([1], dtype=tl.uint32)
    for step in range(32):
        candidate = threshold | (tl.full([1], 1, tl.uint32) << (31 - step))
        count = tl.zeros([1], dtype=tl.int32)
        for start in range(0, visible, BLOCK):
            at = start + lanes
            bits = tl.load(row + at, mask=at < visible, other=0.0).to(
                tl.uint32, bitcast=True
            )
            ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
            count += tl.sum(
                ((ordered >= candidate) & (at < visible)).to(tl.int32), axis=0
            )
        threshold = tl.where(count >= TOPK, candidate, threshold)

    above = tl.zeros([1], dtype=tl.int32)
    for start in range(0, visible, BLOCK):
        at = start + lanes
        bits = tl.load(row + at, mask=at < visible, other=0.0).to(
            tl.uint32, bitcast=True
        )
        ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        above += tl.sum(
            ((ordered > threshold) & (at < visible)).to(tl.int32), axis=0
        )
    ties = TOPK - above

    taken = tl.zeros([1], dtype=tl.int32)
    tied = tl.zeros([1], dtype=tl.int32)
    for start in range(0, visible, BLOCK):
        at = start + lanes
        valid = at < visible
        bits = tl.load(row + at, mask=valid, other=0.0).to(
            tl.uint32, bitcast=True
        )
        ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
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
    keys_ptr,
    list_ptr,
    state_ptr,
    slots_ptr,
    sink_ptr,
    positions_ptr,
    offsets_ptr,
    out_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    ring,
    stored,
    scale,
    HEADS: tl.constexpr,  # noqa: N803
    GROUP: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    WINDOW: tl.constexpr,  # noqa: N803
    TOPK: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """A token's heads over its window and its listed entries.

    A token's ``GROUP`` heads from ``program_id(1) · GROUP`` of ``q``
    ``[tokens, HEADS, DIM]`` attending its window's keys and, with ``TOPK``,
    the entries ``list`` ``[tokens, TOPK]`` I32 names (``-1`` none) of the
    state's ``stored`` entries, with a sink of logit ``sink[h]`` in each
    head's softmax: ``out`` ``[tokens, HEADS, DIM]`` BF16. The request's
    window positions before its first of the step are read from the state's
    ``ring`` (one key a position modulo ``WINDOW``), its step's from ``keys``
    ``[tokens, DIM]``.
    """
    token = tl.program_id(0)
    position, first, last, slot, held = _place(
        token,
        positions_ptr,
        offsets_ptr,
        slots_ptr,
        requests,
        tokens,
        pool_rows,
        REQUESTS,
    )
    # A row of no request (an idle batch's) attends its own key alone.
    position = tl.where(held, tl.maximum(position, 0), 0)
    first = tl.where(held, first, 0)
    state = state_ptr + slot * state_bytes
    ring_keys = (state + ring).to(tl.pointer_type(tl.bfloat16))
    stored_entries = (state + stored).to(tl.pointer_type(tl.bfloat16))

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

    # The window: the last WINDOW positions, this one included.
    for start in range(
        tl.maximum(position - WINDOW + 1, 0), position + 1, BLOCK
    ):
        source = start + lanes
        step_row = token - position + source
        valid = source <= position
        in_step = (
            valid & (source >= first) & (step_row >= 0) & (step_row < tokens)
        )
        in_state = valid & (source < first)
        step_rows = step_row.to(tl.int64) * DIM
        ring_rows = (source % WINDOW).to(tl.int64) * DIM
        k = tl.load(
            keys_ptr + step_rows[:, None] + channels[None, :],
            mask=in_step[:, None],
            other=0.0,
        )
        k += tl.load(
            ring_keys + ring_rows[:, None] + channels[None, :],
            mask=in_state[:, None],
            other=0.0,
        )
        m, total, acc = _attend_block(q, k, valid, m, total, acc, scale)

    # The listed entries, every one already in the state.
    if TOPK > 0:
        listed = list_ptr + token.to(tl.int64) * TOPK
        for start in range(0, TOPK, BLOCK):
            at = start + lanes
            group = tl.load(listed + at, mask=at < TOPK, other=-1)
            valid = (group >= 0) & held
            k = tl.load(
                stored_entries
                + tl.maximum(group, 0).to(tl.int64)[:, None] * DIM
                + channels[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            m, total, acc = _attend_block(q, k, valid, m, total, acc, scale)

    total += tl.exp(tl.load(sink_ptr + heads) - m)
    out = (
        out_ptr
        + token.to(tl.int64) * HEADS * DIM
        + heads[:, None] * DIM
        + channels[None, :]
    )
    tl.store(out, acc / total[:, None])


@triton.jit
def commit(
    keys_ptr,
    proj_ptr,
    positions_ptr,
    offsets_ptr,
    state_ptr,
    slots_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    ring,
    pool_kv,
    pool_score,
    RATIO: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    WINDOW: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """The step's tokens written into their requests' state.

    A token's rows written into its request's state: its key into the
    ring at its position modulo ``WINDOW`` and, in a layer that pools
    ``RATIO`` > 1 positions an entry, its projections into the pool ring; a
    ring slot a later token of the same step takes is left to it.
    """
    token = tl.program_id(0)
    position, first, last, slot, held = _place(
        token,
        positions_ptr,
        offsets_ptr,
        slots_ptr,
        requests,
        tokens,
        pool_rows,
        REQUESTS,
    )
    if (not held) | (position < 0):
        return
    state = state_ptr + slot * state_bytes
    row = token.to(tl.int64)

    if position + WINDOW > last:
        channels = tl.arange(0, DIM)
        ring_keys = (state + ring).to(tl.pointer_type(tl.bfloat16))
        key = tl.load(keys_ptr + row * DIM + channels)
        tl.store(
            ring_keys + (position % WINDOW).to(tl.int64) * DIM + channels, key
        )

    if RATIO > 1:
        if position + RATIO > last:
            at_row = (position % RATIO).to(tl.int64) * DIM
            ring_kv = (state + pool_kv).to(tl.pointer_type(tl.float32))
            ring_score = (state + pool_score).to(tl.pointer_type(tl.float32))
            for c in range(0, DIM, BLOCK):
                at = c + tl.arange(0, BLOCK)
                tl.store(
                    ring_kv + at_row + at,
                    tl.load(proj_ptr + row * 2 * DIM + at),
                )
                tl.store(
                    ring_score + at_row + at,
                    tl.load(proj_ptr + row * 2 * DIM + DIM + at),
                )


@triton.jit
def engram_hash(
    ids_ptr,
    positions_ptr,
    offsets_ptr,
    slots_ptr,
    state_ptr,
    map_ptr,
    multipliers_ptr,
    primes_ptr,
    starts_ptr,
    out_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    history,
    vocabulary,
    pad,
    LAYERS: tl.constexpr,  # noqa: N803
    NGRAM: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """Each token's engram table rows: the hashes of the n-grams ending at it.

    The token and the ``NGRAM - 1`` before it, each as its normalized id
    (``map`` ``[vocabulary]`` I32; a position before the sequence's start as
    the token ``pad``'s), multiplied by the layer's multipliers
    (``multipliers`` ``[LAYERS, NGRAM, 2]`` U32, the I64's low and high words)
    and folded by XOR one
    look-back at a time: after look-back ``n`` the running value is the
    ``n + 1``-gram's hash, taken modulo each head's prime (``primes``
    ``[LAYERS, NGRAM - 1, HEADS]``) and offset to its range of the table
    (``starts`` ``[LAYERS, (NGRAM - 1) · HEADS]``). ``out`` ``[tokens, LAYERS,
    (NGRAM - 1) · HEADS]`` I32. The request's ids before its first position
    of the step are its state's ``history`` (one normalized id a position
    modulo ``NGRAM``).
    """
    token = tl.program_id(0)
    position, first, last, slot, held = _place(
        token,
        positions_ptr,
        offsets_ptr,
        slots_ptr,
        requests,
        tokens,
        pool_rows,
        REQUESTS,
    )
    position = tl.where(held, tl.maximum(position, 0), 0)
    first = tl.where(held, first, 0)
    ring = (state_ptr + slot * state_bytes + history).to(
        tl.pointer_type(tl.int32)
    )
    cols: tl.constexpr = (NGRAM - 1) * HEADS
    heads = tl.arange(0, HEADS)

    for layer in tl.static_range(LAYERS):
        rolling = _normalized(
            ids_ptr,
            map_ptr,
            ring,
            token,
            position,
            first,
            0,
            vocabulary,
            pad,
            NGRAM,
        ) * _multiplier(multipliers_ptr, layer * NGRAM)
        for shift in tl.static_range(1, NGRAM):
            normalized = _normalized(
                ids_ptr,
                map_ptr,
                ring,
                token,
                position,
                first,
                shift,
                vocabulary,
                pad,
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
    ring,
    token,
    position,
    first,
    shift,
    vocabulary,
    pad,
    NGRAM: tl.constexpr,  # noqa: N803
):  # noqa: N803, E501
    """The normalized id ``shift`` positions before a token's.

    From the step's ids at or after the request's first position of the
    step, else from the state's history; ``pad`` before the sequence.
    """
    source = position - shift
    id = tl.load(ids_ptr + tl.maximum(token - shift, 0)).to(tl.int64)
    stepped = tl.load(map_ptr + tl.where(id < vocabulary, id, 0)).to(tl.int64)
    kept = tl.load(ring + tl.maximum(source, 0) % NGRAM).to(tl.int64)
    normalized = tl.where(source >= first, stepped, kept)
    padded = tl.load(map_ptr + pad).to(tl.int64)
    return tl.where(source < 0, padded, normalized)


@triton.jit
def _multiplier(words_ptr, index):
    """The I64 multiplier ``index`` of a ``[.., 2]`` U32 table of its words."""
    low = tl.load(words_ptr + index * 2).to(tl.int64) & 0xFFFFFFFF
    high = tl.load(words_ptr + index * 2 + 1).to(tl.int64)
    return low | (high << 32)


@triton.jit
def engram_record(
    ids_ptr,
    positions_ptr,
    offsets_ptr,
    slots_ptr,
    state_ptr,
    map_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    history,
    vocabulary,
    NGRAM: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """A step's last ``NGRAM`` normalized ids of a request, into its history."""
    token = tl.program_id(0)
    position, first, last, slot, held = _place(
        token,
        positions_ptr,
        offsets_ptr,
        slots_ptr,
        requests,
        tokens,
        pool_rows,
        REQUESTS,
    )
    if (not held) | (position < 0) | (position + NGRAM <= last):
        return
    ring = (state_ptr + slot * state_bytes + history).to(
        tl.pointer_type(tl.int32)
    )
    id = tl.load(ids_ptr + token).to(tl.int64)
    normalized = tl.load(map_ptr + tl.where(id < vocabulary, id, 0))
    tl.store(ring + position % NGRAM, normalized)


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
