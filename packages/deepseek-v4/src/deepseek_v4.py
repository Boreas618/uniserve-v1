"""The Triton programs of DeepSeek-V4.

The Triton programs of DeepSeek-V4: its block-scaled products, routed experts,
hyper-connections and its attention over a request's overwritten state.

Every tensor is contiguous unless a stride argument states its rows' pitch.
A request's state is the row ``slots[request]`` of the state pool ``state``
``[rows, state_bytes]``, read and written in place.
Integer arguments are ``i64``; a block-scaled weight stores one E8M0 exponent
byte per block (``2 ** (e - 127)``), an FP4 weight two E2M1 codes a byte, the
element of the even column in the low nibble.
"""

import triton
import triton.language as tl

# The largest finite E4M3 value, the bound an activation is quantized against.
FP8_MAX = tl.constexpr(448.0)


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
def _quantized(a):
    """An activation tile quantized to E4M3 per row.

    An activation tile ``[rows, 128]`` as its FP8 codes and each row's
    power-of-two scale: ``a ≈ codes · scale``.
    """
    a = a.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(a), axis=1), 1e-4)
    scale = _pow2_ceil(amax * (1.0 / FP8_MAX))
    codes = tl.clamp(a / scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    return codes, scale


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
    128 × 128 block (``s`` ``[groups · columns / 128, depth / 128]``). With
    ``QUANT`` each row's 128 activations of a block are quantized to E4M3 at
    a power-of-two scale and multiplied as codes; without it an E4M3 weight is
    decoded to BF16 and the product is BF16's. Products accumulate in FP32.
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
    s_rows = s_ptr + (group * columns + offs_n) // 128 * (depth // 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, depth, 128):
        a = tl.load(
            x_rows + k + offs_k[None, :], mask=m_mask[:, None], other=0.0
        )
        w = tl.load(
            w_rows + k + offs_k[None, :], mask=n_mask[:, None], other=0.0
        )

        if WEIGHT == 1:
            w_scale = _e8m0(tl.load(s_rows + k // 128, mask=n_mask, other=127))
            if QUANT:
                codes, a_scale = _quantized(a)
                product = tl.dot(codes, tl.trans(w))
                acc += product * a_scale[:, None] * w_scale[None, :]
            else:
                decoded = (w.to(tl.float32) * w_scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a.to(tl.bfloat16), tl.trans(decoded), acc)
        else:
            acc = tl.dot(a, tl.trans(w), acc)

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
    table_ptr,
    ids_ptr,
    out_ptr,
    scale,
    vocabulary,
    EXPERTS: tl.constexpr,  # noqa: N803
    TOP: tl.constexpr,  # noqa: N803
    LANES: tl.constexpr,  # noqa: N803
    HASHED: tl.constexpr,  # noqa: N803
):
    """One token's routes: its experts and their weights.

    The score of an expert is ``sqrt(softplus(logit))``. A hashed layer takes
    the experts its table names for the token's id (``table`` ``[vocabulary,
    TOP]`` I64); another takes the ``TOP`` largest scores plus the expert
    bias. Each route's weight is its expert's score over the sum of the
    chosen scores, times ``scale``. ``out`` ``[tokens, 2 · TOP]`` I32: a
    token's experts, then its weights' FP32 bits.
    """
    token = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, EXPERTS)

    logit = tl.load(logits_ptr + token * EXPERTS + experts)
    # PyTorch's softplus is linear above 20.
    softplus = tl.where(
        logit > 20.0, logit, tl.log(1.0 + tl.exp(tl.minimum(logit, 20.0)))
    )
    score = tl.sqrt(softplus)

    # The routes of a token, padded to a power of two lanes.
    slots = tl.arange(0, LANES)
    used = slots < TOP
    chosen = tl.full([LANES], EXPERTS, dtype=tl.int32)
    if HASHED:
        # An id the table does not hold (an idle row's) takes the first row.
        id = tl.load(ids_ptr + token).to(tl.int64)
        id = tl.where(id < vocabulary, id, 0)
        chosen = tl.load(
            table_ptr + id * TOP + slots, mask=used, other=EXPERTS
        ).to(tl.int32)
    else:
        biased = score + tl.load(bias_ptr + experts)
        for slot in tl.static_range(TOP):
            best = tl.max(biased, axis=0)
            # The lowest index among equal scores, as `torch.topk` takes it.
            index = tl.min(tl.where(biased == best, experts, EXPERTS), axis=0)
            chosen = tl.where(slots == slot, index, chosen)
            biased = tl.where(experts == index, -float("inf"), biased)

    weights = tl.sum(
        tl.where(experts[None, :] == chosen[:, None], score[None, :], 0.0),
        axis=1,
    )
    weights = weights / tl.sum(weights, axis=0) * scale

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
    HELD: tl.constexpr,  # noqa: N803
    TOP: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
):
    """The routes to this rank's experts grouped in tiles.

    The routes to this rank's experts (``first`` onwards, ``HELD`` of
    them) grouped by expert, each expert's run padded to whole tiles of
    ``BLOCK_M``, into ``out`` I32: ``HELD`` of the program's scratch, then
    ``order`` ``[capacity]``, each slot's route (``t · TOP + j``, ``-1`` for
    padding), then ``blocks`` ``[block_count]``, each tile's held expert
    (``-1`` past the last). ``routes`` is ``route``'s output. One program.
    """
    cursor_ptr = out_ptr
    order_ptr = out_ptr + HELD
    blocks_ptr = out_ptr + HELD + capacity
    # Each held expert's routes counted into the scratch, then read back.
    held = tl.arange(0, HELD)
    tl.store(cursor_ptr + held, tl.zeros([HELD], dtype=tl.int32))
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
        local = (at < routes) & (expert >= 0) & (expert < HELD)
        tl.atomic_add(cursor_ptr + tl.where(local, expert, 0), 1, mask=local)
    tl.debug_barrier()
    counts = tl.load(cursor_ptr + held)
    tl.debug_barrier()

    padded = (counts + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    tl.store(cursor_ptr + held, starts)

    for start in range(0, capacity, CHUNK):
        at = start + tl.arange(0, CHUNK)
        tl.store(
            order_ptr + at, tl.full([CHUNK], -1, tl.int32), mask=at < capacity
        )
    for start in range(0, block_count, 64):
        block = start + tl.arange(0, 64)
        row = block * BLOCK_M
        inside = (row[:, None] >= starts[None, :]) & (
            row[:, None] < ends[None, :]
        )
        owner = tl.sum(tl.where(inside, held[None, :] + 1, 0), axis=1) - 1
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
        local = (at < routes) & (expert >= 0) & (expert < HELD)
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
    depth]`` BF16, quantized to E4M3 per 128; ``w13`` the held experts'
    FP4 stacks ``[held, 2 · width, depth / 2]`` (gate rows, then up rows),
    ``s13`` their scales; ``out`` ``[capacity, width]`` BF16. ``aligned``
    is ``align``'s output, ``routes`` ``route``'s.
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
        )
        codes, a_scale = _quantized(a)
        a16 = codes.to(tl.bfloat16)
        g = tl.dot(
            a16,
            tl.trans(_fp4_tile(w13_ptr, s13_ptr, gate_rows, k, depth, n_mask)),
        )
        u = tl.dot(
            a16,
            tl.trans(_fp4_tile(w13_ptr, s13_ptr, up_rows, k, depth, n_mask)),
        )
        gate += g * a_scale[:, None]
        up += u * a_scale[:, None]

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
    w2ᵀ``, ``h`` ``[capacity, depth]`` BF16 quantized to E4M3 per 128, ``w2``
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
        )
        codes, a_scale = _quantized(a)
        product = tl.dot(
            codes.to(tl.bfloat16),
            tl.trans(_fp4_tile(w2_ptr, s2_ptr, rows, k, depth, n_mask)),
        )
        acc += product * a_scale[:, None]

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
):
    """A block's input from a token's streams.

    A block's input from a token's streams, ``out = Σ_i pre_i · x_i``:
    ``x`` ``[tokens, HC, dim]`` BF16, ``pre`` the first ``HC`` of each row of
    ``hc_weights``'s output, ``out`` ``[tokens, dim]`` BF16.
    """
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, HC)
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
    """A block's output spread over a token's streams.

    ``out_j = post_j · f + Σ_i comb[i, j] · residual_i``: a block's output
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
def hc_head(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    x_ptr,
    out_ptr,
    dim,
    eps,
    HC: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """The head's reduction of a token's streams.

    The head's reduction of a token's streams: ``out = Σ_i pre_i · x_i``
    with ``pre = sigmoid(mixes · scale + base) + eps``; ``x`` ``[tokens, HC,
    dim]`` BF16, ``out`` ``[tokens, dim]`` BF16.
    """
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, HC)
    pre = (
        tl.sigmoid(
            tl.load(mixes_ptr + token * HC + lanes) * tl.load(scale_ptr)
            + tl.load(base_ptr + lanes)
        )
        + eps
    )

    for start in range(0, dim, BLOCK):
        at = start + tl.arange(0, BLOCK)
        x = tl.load(
            x_ptr + token * HC * dim + lanes[:, None] * dim + at[None, :]
        ).to(tl.float32)
        tl.store(out_ptr + token * dim + at, tl.sum(pre[:, None] * x, axis=0))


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
def rope_heads(
    x_ptr,
    positions_ptr,
    freq_ptr,
    heads,
    eps,
    factor,
    low,
    high,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    NORM: tl.constexpr,  # noqa: N803
    INVERSE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """Each head normalized and turned, in place.

    Each head of ``x`` ``[tokens, heads, DIM]`` BF16 in place: with
    ``NORM`` divided by its RMS (rounded to BF16, as the reference's in-place
    product is), then its trailing ``ROPE`` channels turned by the token's
    angles (each pair's ``position · freq`` in FP32, ``freq`` ``[ROPE / 2]``),
    or back by them with ``INVERSE``. One program a head of a token.
    """
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = x_ptr + (token * heads + head) * DIM
    position = tl.load(positions_ptr + token).to(tl.float32)

    if NORM:
        channels = tl.arange(0, DIM)
        x = tl.load(row + channels).to(tl.float32)
        rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / DIM + eps)
        tl.store(row + channels, (x * rms).to(tl.bfloat16))
        tl.debug_barrier()

    pairs = tl.arange(0, ROPE // 2)
    first = row + DIM - ROPE + 2 * pairs
    x0 = tl.load(first).to(tl.float32)
    x1 = tl.load(first + 1).to(tl.float32)
    angle = position * _frequencies(freq_ptr, pairs, factor, low, high, YARN)
    y0, y1 = _rotate(x0, x1, tl.cos(angle), tl.sin(angle), INVERSE)
    tl.store(first, y0.to(tl.bfloat16))
    tl.store(first + 1, y1.to(tl.bfloat16))


@triton.jit
def _fp8_round(x, DIM: tl.constexpr, ROPE: tl.constexpr):  # noqa: N803
    """A row rounded to E4M3 outside its rotated channels.

    A row ``x`` ``[DIM]`` FP32 whose channels before the trailing ``ROPE``
    are quantized to E4M3 per 64 at a power-of-two scale and decoded back: the
    reference's simulation of an E4M3 cache (``act_quant(..., 64, inplace=
    True)``); the rotated channels are kept.
    """
    blocks = tl.reshape(x, (DIM // 64, 64))
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=1), 1e-4)
    scale = _pow2_ceil(amax * (1.0 / FP8_MAX))
    codes = tl.clamp(blocks / scale[:, None], -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    rounded = codes.to(tl.float32) * scale[:, None]
    plain = (tl.arange(0, DIM // 64) < (DIM - ROPE) // 64)[:, None]
    return tl.reshape(tl.where(plain, rounded, blocks), (DIM,))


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
    ape_ptr,
    norm_ptr,
    freq_ptr,
    state_ptr,
    slots_ptr,
    positions_ptr,
    offsets_ptr,
    entries_ptr,
    requests,
    tokens,
    pool_rows,
    state_bytes,
    pool_kv,
    pool_score,
    eps,
    factor,
    low,
    high,
    RATIO: tl.constexpr,  # noqa: N803
    COFF: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    BLOCK_C: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """The entries the step completes.

    The entry each token that ends a group of ``RATIO`` writes: the
    softmax-weighted pool of the group's keys per channel (with ``COFF`` 2,
    the previous group's through the projections' first half and its own
    through the second), rounded to BF16, RMS-normalized with ``norm``,
    turned at the group's first position and rounded to E4M3 per 64 channels
    outside the rotated ones. ``proj`` ``[tokens, 2 · COFF · DIM]`` FP32 holds
    the step's keys then scores (``ape`` ``[RATIO, COFF · DIM]`` not yet
    added); positions before the request's first of the step are read from
    the state's pool ring (``pool_kv``, ``pool_score`` byte offsets, one row
    of ``COFF · DIM`` FP32 a position, ``COFF · RATIO`` rows). ``entries``
    ``[tokens, DIM]`` BF16 receives each ending token's entry.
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
    if ((position + 1) % RATIO != 0) | (position < 0) | (not held):
        return
    state = state_ptr + slot * state_bytes
    ring_kv = (state + pool_kv).to(tl.pointer_type(tl.float32))
    ring_score = (state + pool_score).to(tl.pointer_type(tl.float32))
    width: tl.constexpr = COFF * DIM
    pool: tl.constexpr = COFF * RATIO
    group = position // RATIO

    # Entry j of the pool: with an overlap the previous group's j-th token
    # through the first half of the projections, then the group's own through
    # the second.
    j = tl.arange(0, pool)
    if COFF == 2:
        source = tl.where(
            j < RATIO, (group - 1) * RATIO + j, group * RATIO + j - RATIO
        )
        half = tl.where(j < RATIO, 0, DIM)
    else:
        source = group * RATIO + j
        half = tl.zeros([pool], dtype=tl.int32)
    step_row = token - position + source
    valid = source >= 0
    in_step = valid & (source >= first) & (step_row >= 0) & (step_row < tokens)
    in_state = valid & (source < first)
    step_rows = step_row.to(tl.int64) * (2 * width)
    ring_rows = (source % pool).to(tl.int64) * width
    out = entries_ptr + token.to(tl.int64) * DIM

    for c in range(0, DIM, BLOCK_C):
        channels = c + tl.arange(0, BLOCK_C)
        columns = half[:, None] + channels[None, :]
        kv = tl.load(
            proj_ptr + step_rows[:, None] + columns,
            mask=in_step[:, None],
            other=0.0,
        )
        kv += tl.load(
            ring_kv + ring_rows[:, None] + columns,
            mask=in_state[:, None],
            other=0.0,
        )
        score = tl.load(
            proj_ptr + step_rows[:, None] + width + columns,
            mask=in_step[:, None],
            other=0.0,
        )
        score += tl.load(
            ape_ptr + (source % RATIO)[:, None] * width + columns,
            mask=in_step[:, None],
            other=0.0,
        )
        score += tl.load(
            ring_score + ring_rows[:, None] + columns,
            mask=in_state[:, None],
            other=0.0,
        )
        score = tl.where(valid[:, None], score, -float("inf"))

        weights = tl.exp(score - tl.max(score, axis=0)[None, :])
        weights = weights / tl.sum(weights, axis=0)[None, :]
        tl.store(out + channels, tl.sum(weights * kv, axis=0).to(tl.bfloat16))
    tl.debug_barrier()

    # The entry's norm, rotation and E4M3 rounding over its whole row.
    channels = tl.arange(0, DIM)
    x = tl.load(out + channels).to(tl.float32)
    x = (
        x
        / tl.sqrt(tl.sum(x * x, axis=0) / DIM + eps)
        * tl.load(norm_ptr + channels).to(tl.float32)
    )
    x = x.to(tl.bfloat16).to(tl.float32)
    tl.store(out + channels, x.to(tl.bfloat16))
    tl.debug_barrier()

    tl.store(out + channels, _fp8_round(x, DIM, ROPE).to(tl.bfloat16))
    tl.debug_barrier()
    _rope_row(
        out,
        (group * RATIO).to(tl.float32),
        freq_ptr,
        factor,
        low,
        high,
        DIM,
        ROPE,
        YARN,
    )


@triton.jit
def _rope_row(
    row,
    position,
    freq_ptr,
    factor,
    low,
    high,
    DIM: tl.constexpr,  # noqa: N803
    ROPE: tl.constexpr,  # noqa: N803
    YARN: tl.constexpr,  # noqa: N803
):
    """A row turned at a position, in place.

    The trailing ``ROPE`` channels of the BF16 ``row`` turned at
    ``position``, in place.
    """
    pairs = tl.arange(0, ROPE // 2)
    rotated = row + DIM - ROPE + 2 * pairs
    angle = position * _frequencies(freq_ptr, pairs, factor, low, high, YARN)
    x0 = tl.load(rotated).to(tl.float32)
    x1 = tl.load(rotated + 1).to(tl.float32)
    y0, y1 = _rotate(x0, x1, tl.cos(angle), tl.sin(angle), False)
    tl.store(rotated, y0.to(tl.bfloat16))
    tl.store(rotated + 1, y1.to(tl.bfloat16))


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
    """A token's key, turned and rounded in place.

    A token's key in place, ``kv`` ``[tokens, DIM]`` BF16 already
    normalized: its trailing ``ROPE`` channels turned at its position, the
    rest rounded to E4M3 per 64 channels.
    """
    token = tl.program_id(0).to(tl.int64)
    row = kv_ptr + token * DIM
    channels = tl.arange(0, DIM)
    x = tl.load(row + channels).to(tl.float32)
    tl.store(row + channels, _fp8_round(x, DIM, ROPE).to(tl.bfloat16))
    tl.debug_barrier()
    _rope_row(
        row,
        tl.load(positions_ptr + token).to(tl.float32),
        freq_ptr,
        factor,
        low,
        high,
        DIM,
        ROPE,
        YARN,
    )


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
    entries_ptr,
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
    capacity,
    scale,
    RATIO: tl.constexpr,  # noqa: N803
    HEADS: tl.constexpr,  # noqa: N803
    GROUP: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    WINDOW: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """A token's heads over its window and entries.

    A token's ``GROUP`` heads from ``program_id(1) · GROUP`` of ``q``
    ``[tokens, HEADS, DIM]`` attending its window's
    keys and, with ``RATIO``, the entries its position sees, with a sink of
    logit ``sink[h]`` in each head's softmax: ``out`` ``[tokens, HEADS,
    DIM]`` BF16. The request's positions before its first of the step are
    read from the state (``ring``: one key a position modulo ``WINDOW``;
    ``stored``: one entry a group, ``capacity`` of them), its step's from
    ``keys`` and ``entries`` ``[tokens, DIM]``.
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
    m = tl.full([GROUP], -float("inf"), dtype=tl.float32)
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

    # The entries of the groups that ended at or before this position.
    if RATIO > 0:
        visible = tl.minimum((position + 1) // RATIO, capacity)
        for start in range(0, visible, BLOCK):
            group = start + lanes
            valid = group < visible
            end = group * RATIO + RATIO - 1
            step_row = token - position + end
            in_step = (
                valid & (end >= first) & (step_row >= 0) & (step_row < tokens)
            )
            in_state = valid & (end < first)
            step_rows = step_row.to(tl.int64) * DIM
            k = tl.load(
                entries_ptr + step_rows[:, None] + channels[None, :],
                mask=in_step[:, None],
                other=0.0,
            )
            k += tl.load(
                stored_entries
                + group.to(tl.int64)[:, None] * DIM
                + channels[None, :],
                mask=in_state[:, None],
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
    entries_ptr,
    ape_ptr,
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
    stored,
    capacity,
    RATIO: tl.constexpr,  # noqa: N803
    COFF: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    WINDOW: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    REQUESTS: tl.constexpr,  # noqa: N803
):
    """The step's tokens written into their requests' state.

    A token's rows written into its request's state: its key into the
    ring at its position modulo ``WINDOW``, its projections (the score with
    ``ape`` added) into the pool ring, and the entry it ends a group with;
    a ring slot a later token of the same step takes is left to it.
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

    if RATIO > 0:
        width: tl.constexpr = COFF * DIM
        pool: tl.constexpr = COFF * RATIO
        if position + pool > last:
            slot = (position % pool).to(tl.int64) * width
            ring_kv = (state + pool_kv).to(tl.pointer_type(tl.float32))
            ring_score = (state + pool_score).to(tl.pointer_type(tl.float32))
            for c in range(0, width, BLOCK):
                at = c + tl.arange(0, BLOCK)
                tl.store(
                    ring_kv + slot + at,
                    tl.load(proj_ptr + row * 2 * width + at),
                )
                score = tl.load(proj_ptr + row * 2 * width + width + at)
                score += tl.load(ape_ptr + (position % RATIO) * width + at)
                tl.store(ring_score + slot + at, score)
        group = position // RATIO
        if ((position + 1) % RATIO == 0) & (group < capacity):
            channels = tl.arange(0, DIM)
            stored_entries = (state + stored).to(tl.pointer_type(tl.bfloat16))
            entry = tl.load(entries_ptr + row * DIM + channels)
            tl.store(
                stored_entries + group.to(tl.int64) * DIM + channels, entry
            )
