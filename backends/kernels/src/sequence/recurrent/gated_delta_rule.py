"""The gated delta rule over rows that keep a recurrent state: the Triton source of the
``gated_delta_rule`` operator.

Per value head ``h`` (reading key head ``h // (value_heads / key_heads)``) and token ``t``:

    g = −exp(A_log[h]) · softplus(a[t, h] + dt_bias[h]),   β = sigmoid(b[t, h])
    q̂ = q · rsqrt(Σq² + 1e-6) · scale,   k̂ = k · rsqrt(Σk² + 1e-6)
    S ← exp(g) · S;   S ← S + k̂ ⊗ β (v − k̂ᵀS);   o = q̂ᵀS

with ``S`` the head's ``[key_dim, value_dim]`` state, stored as it is
(``VALUE_ROWS`` cleared) or transposed, ``[value_dim, key_dim]`` (``VALUE_ROWS``
set). A block's state is ``[value_heads, …]`` at element ``block · block_stride``
of ``state``, the field's view of the cache's pool. Row ``r``'s new tokens are
``offsets[r] .. offsets[r + 1]`` at absolute positions ``start .. end`` with
``end = seq_lens[r]``; a row starting at position zero begins from a zero state,
any other from the state of block ``blocks[r]``, and that block keeps the state
after the row's last token. When ``start < checkpoints[r] ≤ end`` names a
position the traversal stops at, the state after the token at ``checkpoints[r] −
1`` also goes into block ``checkpoint_blocks[r]``. A negative block is a padding
row: zero output, no state.

The recurrent form may also keep the state after each token: when ``per_token`` is set, the state
after every token ``t`` of the batch goes into block ``token_blocks[t]`` (none for a negative entry), so a
caller that learns afterwards how many of a row's tokens stand (a speculative verification) can
take the state after any of them. The chunked form keeps none.

One program owns ``BLOCK`` value columns of one value head of one row, so the
state it carries is ``key_dim × BLOCK`` FP32 and it never shares a state column
with another program. Two forms:

- ``CHUNK == 1`` traverses the tokens one at a time (the decode step);
- ``CHUNK > 1`` traverses chunks aligned to absolute multiples of ``CHUNK`` (the
  first one partial) and solves each in its WY representation, as FLA's
  ``chunk_gated_delta_rule`` and transformers' ``torch_chunk_gated_delta_rule``
  do: with ``Γ`` the chunk's cumulative log decay,

      A = strictly_lower(β k̂ k̂ᵀ ⊙ exp(Γᵢ − Γⱼ)),   T = (I + A)⁻¹   (block doubling)
      V' = T (β ⊙ V − (β exp(Γ) ⊙ K̂) S)            (the WY form's U − W S)
      O = (exp(Γ) ⊙ Q̂) S + lower(Q̂ K̂ᵀ ⊙ exp(Γᵢ − Γⱼ)) V'
      S ← exp(Γ_last) S + (exp(Γ_last − Γ) ⊙ K̂)ᵀ V'

  so a checkpoint is taken at a chunk's end: a multiple of ``CHUNK`` or the row's
  end, and no other position. A chunk of ``CHUNK`` tokens over ``BLOCK`` value
  columns holds ``2·CHUNK + 4·BLOCK`` tensor-memory columns on sm_100, which
  ``derive`` checks against the 512 a multiprocessor has.

Every intermediate and every sum is FP32, and the output rounds once. The
recurrent form multiplies in FP32; the chunked form multiplies on the tensor
cores in three TF32 passes into one accumulator (``_product``), each product
within ``3·2⁻²⁰`` of exact rather than FP32's ``2⁻²⁴``, which the operator's
tolerance counts.

The kernel body imports nothing but Triton: the operand checks and the launch
stay with the operator's Rust side.
"""

import triton
import triton.language as tl

#: The l2 normalization's floor under the square root, as transformers and FLA state it.
_L2_EPSILON = tl.constexpr(1e-6)

#: Above this argument the softplus is the identity, as `torch.nn.functional.softplus` has it.
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)

#: The bits a TF32 operand keeps of an FP32 one: the sign, the exponent and ten mantissa bits.
_TF32_BITS = tl.constexpr(0xFFFFE000)


@triton.jit
def _product(left, right):
    """``left @ right`` of FP32 tiles on the tensor cores, within ``3·2⁻²⁰``.

    Each operand ``a`` is split into its head, ``a`` truncated to TF32
    (``|a − head| < 2⁻¹⁰|a|``), and the rest ``a − head``, exact in FP32, which
    the tensor cores read truncated to TF32 (within ``2⁻²⁰|a|``). The head·head,
    rest·head and head·rest products are exact in FP32 and the dropped
    rest·rest one is below ``2⁻²⁰|ab|``, so a product is within ``3·2⁻²⁰|ab|``
    of exact (``chunked_roundings`` in ``ops::recurrent`` counts this and the
    passes' additions). The passes of rests go first, so they sum below ``2⁻⁹``
    of the result and the head·head pass adds to a small accumulator rather
    than they to a full one.

    The three passes run through one ``tl.dot`` site, because every site holds
    its own tensor-memory accumulator on sm_100 and a chunk's products would
    otherwise outgrow it. Triton's own modes do not serve: on sm_100 ``ieee``
    lowers a product of an operand computed from a 16-bit load to a single
    TF32 pass (``tcgen05.mma kind::tf32``), and ``tf32x3`` holds two
    accumulators per site.
    """
    left_head = (left.to(tl.uint32, bitcast=True) & _TF32_BITS).to(tl.float32, bitcast=True)
    right_head = (right.to(tl.uint32, bitcast=True) & _TF32_BITS).to(tl.float32, bitcast=True)
    total = tl.zeros((left.shape[0], right.shape[1]), dtype=tl.float32)
    # Parts 0 and 1 are rest·head and head·rest, part 2 head·head.
    for part in range(3):
        a = tl.where(part == 0, left - left_head, left_head)
        b = tl.where(part == 1, right - right_head, right_head)
        total = tl.dot(a, b, total, input_precision="tf32")
    return total


@triton.jit
def _dot(left, right, FAST_TF32: tl.constexpr):  # noqa: N803
    """Matrix product: single-pass TF32 for 16-bit inputs, 3-pass split TF32 for FP32."""
    if FAST_TF32:
        return tl.dot(left, right, input_precision="tf32")
    return _product(left, right)


@triton.jit
def _dot_tc(left, right, DOT_MODE: tl.constexpr):  # noqa: N803
    """Tensor-core matmul with FP32 accumulator: BF16 (1), FP16 (2), or 3-pass split TF32 (0).

    Matches FLA / vLLM ``chunk_gated_delta_rule`` on 16-bit activations for 2x Blackwell MMA
    throughput while preserving FP32 accumulation and exact 3-pass TF32 for FP32 inputs.
    """
    if DOT_MODE == 1:
        return tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16), out_dtype=tl.float32)
    if DOT_MODE == 2:
        return tl.dot(left.to(tl.float16), right.to(tl.float16), out_dtype=tl.float32)
    return _product(left, right)


@triton.jit
def _decay_and_step(a, b, a_log, dt_bias):
    """``(g, β)`` of FP32 projections ``a`` and ``b`` for one head's FP32 ``A_log``, ``dt_bias``."""
    x = a + dt_bias
    # `log(1 + exp(x))` without overflow; above the threshold torch returns `x` itself.
    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    softplus = tl.where(x > _SOFTPLUS_THRESHOLD, x, softplus)
    g = -tl.exp(a_log) * softplus
    beta = 1.0 / (1.0 + tl.exp(-b))
    return g, beta


@triton.jit
def _normalized(rows, axis: tl.constexpr):  # noqa: N803
    """``rows`` divided by their l2 norms along ``axis``, with the floor under the root."""
    return rows * tl.rsqrt(tl.sum(rows * rows, axis=axis, keep_dims=True) + _L2_EPSILON)


@triton.jit
def _recurrent(
    query_ptr,
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    out_ptr,
    head_ptr,
    kept_block_ptr,
    token_blocks_ptr,
    per_token,
    state,
    first,
    count,
    start,
    checkpoint,
    head,
    key_head,
    columns,
    tile,
    block_stride,
    a_log,
    dt_bias,
    row_stride,
    gate_stride,
    scale,
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
):
    """Traverse ``count`` tokens one at a time from ``state``; return the state after the last.

    ``tile`` is the offset of each element of the program's ``[key_dim, BLOCK]`` tile in its
    head's matrix, ``head_ptr`` where that matrix starts in block zero, and ``kept_block_ptr``
    the row's entry of ``checkpoint_blocks``.

    The tile's offsets stay 32-bit and every block is a scalar offset from ``head_ptr``, applied
    where a store needs it: a `[key_dim, BLOCK]` tile of 64-bit offsets or pointers kept live
    across the loop beside the state (a block's, hoisted out of the loop as invariant) exceeds the
    register file, and the compiler then keeps the state in local memory: 32 registers and 3416
    bytes of stack a thread on sm100 with Triton 3.7.1, about ten times the device time of the
    form below, 255 registers and 104 bytes (``artifacts/stages/7/perf-regression/gdn``).
    """
    keys = tl.arange(0, KEY_DIM)
    for index in range(0, count):
        token = (first + index).to(tl.int64)
        q = tl.load(query_ptr + token * row_stride + key_head * KEY_DIM + keys).to(tl.float32)
        k = tl.load(key_ptr + token * row_stride + key_head * KEY_DIM + keys).to(tl.float32)
        v = tl.load(value_ptr + token * row_stride + head * VALUE_DIM + columns).to(tl.float32)
        a = tl.load(a_ptr + token * gate_stride + head).to(tl.float32)
        b = tl.load(b_ptr + token * gate_stride + head).to(tl.float32)
        g, beta = _decay_and_step(a, b, a_log, dt_bias)

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + _L2_EPSILON) * scale
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + _L2_EPSILON)
        state = state * tl.exp(g)
        recalled = tl.sum(k[:, None] * state, axis=0)
        delta = (v - recalled) * beta
        state = state + k[:, None] * delta[None, :]
        out = tl.sum(q[:, None] * state, axis=0)
        tl.store(out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns, out)

        if checkpoint == start + index + 1:
            kept = tl.load(kept_block_ptr).to(tl.int64)
            tl.store(head_ptr + kept * block_stride + tile, state)
        if per_token != 0:
            step = tl.load(token_blocks_ptr + token)
            if step >= 0:
                tl.store(head_ptr + step.to(tl.int64) * block_stride + tile, state)
    return state


@triton.jit
def _chunked(
    query_ptr,
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    out_ptr,
    head_ptr,
    kept_block_ptr,
    block_stride,
    state,
    first,
    start,
    end,
    checkpoint,
    head,
    key_head,
    columns,
    tile,
    a_log,
    dt_bias,
    row_stride,
    gate_stride,
    scale,
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    LEVELS: tl.constexpr,  # noqa: N803
):
    """Traverse the row's chunks from ``state``; return the state after the last token."""
    keys = tl.arange(0, KEY_DIM)
    lanes = tl.arange(0, CHUNK)
    lower = lanes[:, None] >= lanes[None, :]
    strictly_lower = lanes[:, None] > lanes[None, :]
    identity = tl.where(lanes[:, None] == lanes[None, :], 1.0, 0.0)

    aligned = start // CHUNK * CHUNK
    for base in range(aligned, end, CHUNK):
        position = base + lanes
        valid = (position >= start) & (position < end)
        token = (first + position - start).to(tl.int64)

        q = tl.load(
            query_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            key_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            value_ptr + token[:, None] * row_stride + head * VALUE_DIM + columns[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        a = tl.load(a_ptr + token * gate_stride + head, mask=valid, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + token * gate_stride + head, mask=valid, other=0.0).to(tl.float32)
        g, beta = _decay_and_step(a, b, a_log, dt_bias)
        # A position outside the row neither decays nor writes: it is the identity step.
        g = tl.where(valid, g, 0.0)
        beta = tl.where(valid, beta, 0.0)

        q = _normalized(q, 1) * scale
        k = _normalized(k, 1)
        gamma = tl.cumsum(g, axis=0)
        last = tl.sum(tl.where(lanes == CHUNK - 1, gamma, 0.0), axis=0)
        # exp(Γᵢ − Γⱼ) on and below the diagonal, where Γᵢ ≤ Γⱼ; zero above it, never overflowing.
        gap = tl.where(lower, gamma[:, None] - gamma[None, :], 0.0)
        decay = tl.where(lower, tl.exp(gap), 0.0)

        # Every `tl.dot` site holds its own tensor-memory accumulator on sm_100, so products of one
        # shape share a site through a loop of two: `K̂K̂ᵀ` and `Q̂K̂ᵀ`; `(βe^Γ K̂) S` and `(e^Γ Q̂) S`.
        keys_t = tl.trans(k)
        kk = tl.zeros((CHUNK, CHUNK), dtype=tl.float32)
        scores = tl.zeros((CHUNK, CHUNK), dtype=tl.float32)
        for which in range(2):
            rows = tl.where(which == 0, k, q)
            product = _product(rows, keys_t)
            kk = tl.where(which == 0, product, kk)
            scores = tl.where(which == 1, product, scores)
        scores = scores * decay
        recalled = tl.zeros((CHUNK, BLOCK), dtype=tl.float32)
        out = tl.zeros((CHUNK, BLOCK), dtype=tl.float32)
        for which in range(2):
            rows = tl.where(which == 0, k * (beta * tl.exp(gamma))[:, None], q * tl.exp(gamma)[:, None])
            product = _product(rows, state)
            recalled = tl.where(which == 0, product, recalled)
            out = tl.where(which == 1, product, out)

        # T = (I + A)⁻¹ by doubling: with D the inverse of the diagonal blocks of width w and O the
        # coupling of each pair of them in A, the inverse of the blocks of width 2w is D − D O D,
        # exactly, since O D O vanishes. Six levels from the identity reach the whole chunk.
        coupling = tl.where(strictly_lower, beta[:, None] * kk * decay, 0.0)
        inverse = identity
        partial = identity
        for step in range(2 * LEVELS):
            width = 1 << (step // 2)
            within = (lanes[:, None] // (2 * width)) == (lanes[None, :] // (2 * width))
            pair = within & ((lanes[:, None] // width) % 2 == 1) & ((lanes[None, :] // width) % 2 == 0)
            even = step % 2 == 0
            left = tl.where(even, inverse, partial)
            right = tl.where(even, tl.where(pair, coupling, 0.0), inverse)
            product = _product(left, right)
            partial = tl.where(even, product, partial)
            inverse = tl.where(even, inverse, inverse - product)

        # V' = T (βV − (βe^Γ K̂) S): the new values with what the carried state already predicts
        # taken out, which is `U − W S` of the WY form with `T` applied once.
        fresh = _product(inverse, v * beta[:, None] - recalled)
        out += _product(scores, fresh)
        tl.store(
            out_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :],
            out,
            mask=valid[:, None],
        )

        carried = k * tl.exp(last - gamma)[:, None]
        state = state * tl.exp(last) + _product(tl.trans(carried), fresh)
        if checkpoint == tl.minimum(base + CHUNK, end):
            # The checkpoint block is read where it is stored, as the recurrent form reads it.
            kept = tl.load(kept_block_ptr).to(tl.int64)
            tl.store(head_ptr + kept * block_stride + tile, state)
    return state


@triton.jit(do_not_specialize=["row_stride", "gate_stride"])
def _gdn_chunk_prepare_kernel(
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    offsets_ptr,
    seq_lens_ptr,
    blocks_ptr,
    w_ptr,
    u_ptr,
    gamma_ptr,
    row_stride,
    gate_stride,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    LEVELS: tl.constexpr,  # noqa: N803
    FAST_TF32: tl.constexpr,  # noqa: N803
    DOT_MODE: tl.constexpr,  # noqa: N803
):
    """Stage 1 of parallel chunked GDN prefill: computes WY factors (W, U, gamma) per chunk in parallel.

    Grid: ``(max_chunks, VALUE_HEADS, rows)``.
    """
    chunk_idx = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)

    block_id = tl.load(blocks_ptr + row)
    if block_id < 0:
        return

    first = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - first
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    aligned = (start // CHUNK) * CHUNK
    base = aligned + chunk_idx * CHUNK
    if base >= end:
        return

    key_head = head // (VALUE_HEADS // KEY_HEADS)
    lanes = tl.arange(0, CHUNK)
    keys = tl.arange(0, KEY_DIM)
    vals = tl.arange(0, VALUE_DIM)
    position = base + lanes
    valid = (position >= start) & (position < end)
    token = (first + position - start).to(tl.int64)

    k = tl.load(
        key_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        value_ptr + token[:, None] * row_stride + head * VALUE_DIM + vals[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    a = tl.load(a_ptr + token * gate_stride + head, mask=valid, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + token * gate_stride + head, mask=valid, other=0.0).to(tl.float32)
    a_log = tl.load(a_log_ptr + head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)

    g, beta = _decay_and_step(a, b, a_log, dt_bias)
    g = tl.where(valid, g, 0.0)
    beta = tl.where(valid, beta, 0.0)
    k = _normalized(k, 1)
    gamma = tl.cumsum(g, axis=0)

    lower = lanes[:, None] >= lanes[None, :]
    strictly_lower = lanes[:, None] > lanes[None, :]
    identity = tl.where(lanes[:, None] == lanes[None, :], 1.0, 0.0)
    gap = tl.where(lower, gamma[:, None] - gamma[None, :], 0.0)
    decay = tl.where(lower, tl.exp(gap), 0.0)

    kk = _dot_tc(k, tl.trans(k), DOT_MODE)
    coupling = tl.where(strictly_lower, beta[:, None] * kk * decay, 0.0)

    # Level 0 (2x2 diagonal blocks) needs zero matmuls: (I + O_1)^-1 = I - O_1.
    pair0 = ((lanes[:, None] // 2) == (lanes[None, :] // 2)) & ((lanes[:, None] % 2) == 1) & ((lanes[None, :] % 2) == 0)
    inverse = identity - tl.where(pair0, coupling, 0.0)
    for level in tl.static_range(1, LEVELS):
        width = 1 << level
        within = (lanes[:, None] // (2 * width)) == (lanes[None, :] // (2 * width))
        pair = within & ((lanes[:, None] // width) % 2 == 1) & ((lanes[None, :] // width) % 2 == 0)
        partial = _dot(inverse, tl.where(pair, coupling, 0.0), FAST_TF32)
        inverse = inverse - _dot(partial, inverse, FAST_TF32)

    w = _dot_tc(inverse, k * (beta * tl.exp(gamma))[:, None], DOT_MODE)
    u = _dot_tc(inverse, v * beta[:, None], DOT_MODE)

    tl.store(
        w_ptr + (token[:, None] * VALUE_HEADS + head) * KEY_DIM + keys[None, :],
        w,
        mask=valid[:, None],
    )
    tl.store(
        u_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + vals[None, :],
        u,
        mask=valid[:, None],
    )
    tl.store(gamma_ptr + token * VALUE_HEADS + head, gamma, mask=valid)


@triton.jit(do_not_specialize=["row_stride", "block_stride"])
def _gdn_chunk_recurrence_kernel(
    query_ptr,
    key_ptr,
    w_ptr,
    u_ptr,
    gamma_ptr,
    offsets_ptr,
    seq_lens_ptr,
    blocks_ptr,
    checkpoints_ptr,
    checkpoint_blocks_ptr,
    state_ptr,
    out_ptr,
    row_stride,
    block_stride,
    scale,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    VALUE_ROWS: tl.constexpr,  # noqa: N803
    DOT_MODE: tl.constexpr,  # noqa: N803
):
    """Stage 2 of parallel chunked GDN prefill: lightweight 5-matmul state scan using precomputed W, U, gamma.

    Grid: ``(VALUE_DIM / BLOCK, VALUE_HEADS, rows)``.
    """
    block = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    key_head = head // (VALUE_HEADS // KEY_HEADS)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    keys = tl.arange(0, KEY_DIM)

    first = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - first
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    block_id = tl.load(blocks_ptr + row)
    checkpoint = tl.load(checkpoints_ptr + row)

    if block_id < 0:
        for index in range(0, count):
            token = (first + index).to(tl.int64)
            tl.store(
                out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
                tl.zeros((BLOCK,), dtype=tl.float32),
            )
        return

    if VALUE_ROWS:
        tile = keys[:, None] + columns[None, :] * KEY_DIM
    else:
        tile = keys[:, None] * VALUE_DIM + columns[None, :]
    head_ptr = state_ptr + head.to(tl.int64) * (KEY_DIM * VALUE_DIM)
    held_ptr = head_ptr + block_id.to(tl.int64) * block_stride
    if start > 0:
        state = tl.load(held_ptr + tile)
    else:
        state = tl.zeros((KEY_DIM, BLOCK), dtype=tl.float32)

    lanes = tl.arange(0, CHUNK)
    lower = lanes[:, None] >= lanes[None, :]
    aligned = (start // CHUNK) * CHUNK
    for base in range(aligned, end, CHUNK):
        position = base + lanes
        valid = (position >= start) & (position < end)
        token = (first + position - start).to(tl.int64)

        q = tl.load(
            query_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            key_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + (token[:, None] * VALUE_HEADS + head) * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        u = tl.load(
            u_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        gamma = tl.load(gamma_ptr + token * VALUE_HEADS + head, mask=valid, other=0.0).to(tl.float32)

        q = _normalized(q, 1) * scale
        k = _normalized(k, 1)
        chunk_end = tl.minimum(base + CHUNK, end)
        last_lane = (chunk_end - 1) - base
        last = tl.sum(tl.where(lanes == last_lane, gamma, 0.0), axis=0)

        pair_valid = lower & valid[:, None] & valid[None, :]
        gap = tl.where(pair_valid, gamma[:, None] - gamma[None, :], 0.0)
        decay = tl.where(pair_valid, tl.exp(gap), 0.0)

        scores = _dot_tc(q, tl.trans(k), DOT_MODE) * decay
        fresh = u - _dot_tc(w, state, DOT_MODE)
        q_decayed = q * tl.exp(tl.where(valid, gamma, 0.0))[:, None]
        out = _dot_tc(q_decayed, state, DOT_MODE) + _dot_tc(scores, fresh, DOT_MODE)
        tl.store(
            out_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :],
            out,
            mask=valid[:, None],
        )

        carried = k * tl.exp(tl.where(valid, last - gamma, 0.0))[:, None]
        state = state * tl.exp(last) + _dot_tc(tl.trans(carried), fresh, DOT_MODE)
        if checkpoint == chunk_end:
            kept = tl.load(checkpoint_blocks_ptr + row).to(tl.int64)
            tl.store(head_ptr + kept * block_stride + tile, state)

    tl.store(held_ptr + tile, state)


@triton.jit(do_not_specialize=["row_stride", "block_stride"])
def _gdn_chunk_state_kernel(
    key_ptr,
    w_ptr,
    u_ptr,
    gamma_ptr,
    offsets_ptr,
    seq_lens_ptr,
    blocks_ptr,
    checkpoints_ptr,
    checkpoint_blocks_ptr,
    state_ptr,
    chunk_states_ptr,
    row_stride,
    block_stride,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    VALUE_ROWS: tl.constexpr,  # noqa: N803
    DOT_MODE: tl.constexpr,  # noqa: N803
):
    """Stage 2 of 3-stage FLA parallel chunked GDN prefill: state-only scan (2 matmuls/chunk).

    Stores each chunk's pre-state ``S_before`` into ``chunk_states`` at packed slot
    ``(offsets[row] // CHUNK) + 2 * row + chunk_idx`` and overwrites ``u_ptr`` in-place with
    ``v_new = u - W @ S_before`` so Stage 3 computes all chunks' outputs in parallel.

    Grid: ``(VALUE_DIM / BLOCK, VALUE_HEADS, rows)`` with ``BLOCK = 32`` for 4x higher SM parallelism.
    """
    block = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    block_id = tl.load(blocks_ptr + row)
    if block_id < 0:
        return

    key_head = head // (VALUE_HEADS // KEY_HEADS)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    keys = tl.arange(0, KEY_DIM)

    first = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - first
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    checkpoint = tl.load(checkpoints_ptr + row)

    if VALUE_ROWS:
        tile = keys[:, None] + columns[None, :] * KEY_DIM
    else:
        tile = keys[:, None] * VALUE_DIM + columns[None, :]
    head_ptr = state_ptr + head.to(tl.int64) * (KEY_DIM * VALUE_DIM)
    held_ptr = head_ptr + block_id.to(tl.int64) * block_stride
    if start > 0:
        state = tl.load(held_ptr + tile)
    else:
        state = tl.zeros((KEY_DIM, BLOCK), dtype=tl.float32)

    lanes = tl.arange(0, CHUNK)
    aligned = (start // CHUNK) * CHUNK
    base_slot = (first // CHUNK).to(tl.int64) + 2 * row.to(tl.int64)
    state_tile = keys[:, None] * VALUE_DIM + columns[None, :]
    head_stride = KEY_DIM * VALUE_DIM

    chunk_idx = 0
    for base in range(aligned, end, CHUNK):
        slot = base_slot + chunk_idx
        tl.store(
            chunk_states_ptr + (slot * VALUE_HEADS + head.to(tl.int64)) * head_stride + state_tile,
            state,
        )

        position = base + lanes
        valid = (position >= start) & (position < end)
        token = (first + position - start).to(tl.int64)

        k = tl.load(
            key_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + (token[:, None] * VALUE_HEADS + head) * KEY_DIM + keys[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        u_ptrs = u_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :]
        u = tl.load(u_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        gamma = tl.load(gamma_ptr + token * VALUE_HEADS + head, mask=valid, other=0.0).to(tl.float32)

        k = _normalized(k, 1)
        fresh = u - _dot_tc(w, state, DOT_MODE)
        tl.store(u_ptrs, fresh, mask=valid[:, None])

        chunk_end = tl.minimum(base + CHUNK, end)
        last_lane = (chunk_end - 1) - base
        last = tl.sum(tl.where(lanes == last_lane, gamma, 0.0), axis=0)
        carried = k * tl.exp(tl.where(valid, last - gamma, 0.0))[:, None]
        state = state * tl.exp(last) + _dot_tc(tl.trans(carried), fresh, DOT_MODE)

        if checkpoint == chunk_end:
            kept = tl.load(checkpoint_blocks_ptr + row).to(tl.int64)
            tl.store(head_ptr + kept * block_stride + tile, state)
        chunk_idx += 1

    tl.store(held_ptr + tile, state)


@triton.jit(do_not_specialize=["row_stride"])
def _gdn_chunk_output_kernel(
    query_ptr,
    key_ptr,
    v_new_ptr,
    gamma_ptr,
    chunk_states_ptr,
    offsets_ptr,
    seq_lens_ptr,
    blocks_ptr,
    out_ptr,
    row_stride,
    scale,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    DOT_MODE: tl.constexpr,  # noqa: N803
):
    """Stage 3 of 3-stage FLA parallel chunked GDN prefill: fully chunk-parallel output.

    Grid: ``(max_chunks * (VALUE_DIM / BLOCK), VALUE_HEADS, rows)``.
    """
    n_vblocks: tl.constexpr = VALUE_DIM // BLOCK
    pid0 = tl.program_id(0)
    chunk_idx = pid0 // n_vblocks
    vblock = pid0 % n_vblocks
    head = tl.program_id(1)
    row = tl.program_id(2)

    first = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - first
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    aligned = (start // CHUNK) * CHUNK
    base = aligned + chunk_idx * CHUNK
    if base >= end:
        return

    lanes = tl.arange(0, CHUNK)
    columns = vblock * BLOCK + tl.arange(0, BLOCK)
    position = base + lanes
    valid = (position >= start) & (position < end)
    token = (first + position - start).to(tl.int64)

    block_id = tl.load(blocks_ptr + row)
    out_ptrs = out_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :]
    if block_id < 0:
        tl.store(out_ptrs, tl.zeros((CHUNK, BLOCK), dtype=tl.float32), mask=valid[:, None])
        return

    key_head = head // (VALUE_HEADS // KEY_HEADS)
    keys = tl.arange(0, KEY_DIM)
    q = tl.load(
        query_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        key_ptr + token[:, None] * row_stride + key_head * KEY_DIM + keys[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    fresh = tl.load(
        v_new_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    gamma = tl.load(gamma_ptr + token * VALUE_HEADS + head, mask=valid, other=0.0).to(tl.float32)

    slot = (first // CHUNK).to(tl.int64) + 2 * row.to(tl.int64) + chunk_idx.to(tl.int64)
    state_tile = keys[:, None] * VALUE_DIM + columns[None, :]
    state = tl.load(
        chunk_states_ptr + (slot * VALUE_HEADS + head.to(tl.int64)) * (KEY_DIM * VALUE_DIM) + state_tile
    ).to(tl.float32)

    q = _normalized(q, 1) * scale
    k = _normalized(k, 1)
    lower = lanes[:, None] >= lanes[None, :]
    pair_valid = lower & valid[:, None] & valid[None, :]
    gap = tl.where(pair_valid, gamma[:, None] - gamma[None, :], 0.0)
    decay = tl.where(pair_valid, tl.exp(gap), 0.0)

    scores = _dot_tc(q, tl.trans(k), DOT_MODE) * decay
    q_decayed = q * tl.exp(tl.where(valid, gamma, 0.0))[:, None]
    out = _dot_tc(q_decayed, state, DOT_MODE) + _dot_tc(scores, fresh, DOT_MODE)
    tl.store(out_ptrs, out, mask=valid[:, None])


@triton.jit(do_not_specialize=["row_stride", "gate_stride", "block_stride", "per_token"])
def _gated_delta_rule_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    offsets_ptr,
    seq_lens_ptr,
    blocks_ptr,
    checkpoints_ptr,
    checkpoint_blocks_ptr,
    token_blocks_ptr,
    state_ptr,
    out_ptr,
    row_stride,
    gate_stride,
    block_stride,
    scale,
    per_token,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    LEVELS: tl.constexpr,  # noqa: N803
    VALUE_ROWS: tl.constexpr,  # noqa: N803
):
    """Advance ``BLOCK`` value columns of one value head of one row.

    Grid: ``(VALUE_DIM / BLOCK, VALUE_HEADS, rows)``.
    """
    block = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    key_head = head // (VALUE_HEADS // KEY_HEADS)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    keys = tl.arange(0, KEY_DIM)

    first = tl.load(offsets_ptr + row)
    count = tl.load(offsets_ptr + row + 1) - first
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    block_id = tl.load(blocks_ptr + row)
    checkpoint = tl.load(checkpoints_ptr + row)

    if block_id < 0:
        # A padding row: finite zeros in its output, and no state read or written.
        for index in range(0, count):
            token = (first + index).to(tl.int64)
            tl.store(
                out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
                tl.zeros((BLOCK,), dtype=tl.float32),
            )
    else:
        # This program's `[key_dim, BLOCK]` tile of one head's matrix: element `(k, v)` lies at
        # `k · value_dim + v` of a matrix of key rows and at `v · key_dim + k` of one of value rows.
        # A block's state starts `block · block_stride` elements into the field's view, and the
        # head's matrix `head · key_dim · value_dim` elements into it: the row's blocks are scalar
        # pointers to the head's matrix, and the tile's 32-bit offsets address it.
        if VALUE_ROWS:
            tile = keys[:, None] + columns[None, :] * KEY_DIM
        else:
            tile = keys[:, None] * VALUE_DIM + columns[None, :]
        head_ptr = state_ptr + head.to(tl.int64) * (KEY_DIM * VALUE_DIM)
        held_ptr = head_ptr + block_id.to(tl.int64) * block_stride
        if start > 0:
            state = tl.load(held_ptr + tile)
        else:
            state = tl.zeros((KEY_DIM, BLOCK), dtype=tl.float32)
        a_log = tl.load(a_log_ptr + head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)

        if CHUNK == 1:
            state = _recurrent(
                query_ptr,
                key_ptr,
                value_ptr,
                a_ptr,
                b_ptr,
                out_ptr,
                head_ptr,
                checkpoint_blocks_ptr + row,
                token_blocks_ptr,
                per_token,
                state,
                first,
                count,
                start,
                checkpoint,
                head,
                key_head,
                columns,
                tile,
                block_stride,
                a_log,
                dt_bias,
                row_stride,
                gate_stride,
                scale,
                VALUE_HEADS,
                KEY_DIM,
                VALUE_DIM,
            )
        else:
            state = _chunked(
                query_ptr,
                key_ptr,
                value_ptr,
                a_ptr,
                b_ptr,
                out_ptr,
                head_ptr,
                checkpoint_blocks_ptr + row,
                block_stride,
                state,
                first,
                start,
                end,
                checkpoint,
                head,
                key_head,
                columns,
                tile,
                a_log,
                dt_bias,
                row_stride,
                gate_stride,
                scale,
                VALUE_HEADS,
                KEY_DIM,
                VALUE_DIM,
                BLOCK,
                CHUNK,
                LEVELS,
            )
        # The thread that stores a state element need not be the one that loaded it: every load of
        # the block's state lands before any store of the new one.
        tl.debug_barrier()
        tl.store(held_ptr + tile, state)

