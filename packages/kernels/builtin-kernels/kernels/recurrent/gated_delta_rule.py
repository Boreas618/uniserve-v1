"""The gated delta rule over rows that keep a recurrent state: the Triton source of the
``gated_delta_rule`` operator.

Per value head ``h`` (reading key head ``h // (value_heads / key_heads)``) and token ``t``:

    g = −exp(A_log[h]) · softplus(a[t, h] + dt_bias[h]),   β = sigmoid(b[t, h])
    q̂ = q · rsqrt(Σq² + 1e-6) · scale,   k̂ = k · rsqrt(Σk² + 1e-6)
    S ← exp(g) · S;   S ← S + k̂ ⊗ β (v − k̂ᵀS);   o = q̂ᵀS

with ``S`` the head's ``[key_dim, value_dim]`` state, stored as it is
(``VALUE_ROWS`` cleared) or transposed, ``[value_dim, key_dim]`` (``VALUE_ROWS``
set). ``state`` is the field's element-type view of the whole device arena, and
a page column (``pages``, ``checkpoint_pages``, ``token_pages``) holds 64-bit
byte offsets into it, read as ``int64``: the page at offset ``p`` holds a state
``[value_heads, …]`` from element ``p / element_size`` of ``state``, and a
negative offset (``u64::MAX``) names no page. Row ``r``'s new tokens are
the first ``queries[r]`` of its span ``offsets[r] .. offsets[r + 1]``, at absolute
positions ``start .. end`` with ``end = seq_lens[r]`` and ``start = end − queries[r]``;
a row starting at position zero begins from a zero state,
any other from the state of page ``pages[r]``, and that page keeps the state
after the row's last token. When ``start < checkpoints[r] ≤ end`` names a
position the traversal stops at, the state after the token at ``checkpoints[r] −
1`` also goes into page ``checkpoint_pages[r]``. A row of no page is a padding
row: zero output, no state.

Two algorithms compute the rule, and a row takes the one its own advance calls for, whatever
else its step holds, so a request's numbers never depend on its batch. Every kernel takes
``recurrent_tokens``: a row of at most that many new tokens is the recurrence's and any longer
row the chunked rule's, and each kernel returns at once for a row that is not its own. The
operator launches both families over a step that can hold a row of more than one token and
the recurrence alone over any other (``recurrent_tokens`` then unbounded).

- The recurrence (``_gated_delta_rule_kernel``, and the CUDA ``gdn_recurrent_kernel`` of the
  same contract) traverses a row's tokens one at a time in FP32: a decode, and every row of a
  step that keeps the state after each token. When ``per_token`` is set, the state after every
  token ``t`` of the batch goes into page ``token_pages[t]`` (none for a negative entry), so a
  caller that learns afterwards how many of a row's tokens stand (a speculative verification)
  can take the state after any of them.
- The chunked rule traverses chunks aligned to absolute multiples of ``CHUNK`` (the first one
  partial) and solves each in its WY representation, as FLA's ``chunk_gated_delta_rule`` and
  FlashInfer's SM100 ``chunk_gated_delta_rule`` do: with ``Γ`` the chunk's cumulative log decay,

      A = strictly_lower(β k̂ k̂ᵀ ⊙ exp(Γᵢ − Γⱼ)),   T = (I + A)⁻¹   (block doubling)
      V' = T (β ⊙ V − (β exp(Γ) ⊙ K̂) S)            (the WY form's U − W S)
      O = (exp(Γ) ⊙ Q̂) S + lower(Q̂ K̂ᵀ ⊙ exp(Γᵢ − Γⱼ)) V'
      S ← exp(Γ_last) S + (exp(Γ_last − Γ) ⊙ K̂)ᵀ V'

  Stage one (``_gdn_chunk_prepare_kernel``) solves every chunk's ``T`` and its WY factors in
  parallel; stage two scans the chunks in order, and stage three computes every chunk's output
  in parallel from the chunk states stage two stored (``_gdn_chunk_state_kernel``,
  ``_gdn_chunk_output_kernel``), or, when the step's chunk-state table does not fit, the scan
  computes the outputs itself (``_gdn_chunk_recurrence_kernel``). A checkpoint is taken at a
  chunk's end: a multiple of ``CHUNK`` or the row's end, and no other position.

Precision. The recurrence multiplies and sums in FP32. The chunked rule multiplies on the tensor
cores as FlashInfer's SM100 kernel does, which vLLM runs there: operands in the activation type
(BF16 or F16) with FP32 accumulation for K̂K̂ᵀ, W, U, Q̂K̂ᵀ, the products with S and with V′; the
block doubling of ``T`` in single-pass TF32; FP32 activations in three TF32 passes
(``_product``). The carried state and every sum are FP32. Both stage-two forms round S and V′
to the activation type at exactly the operands the three-stage form stores, so the two forms
compute the same values and a step's memory never changes a row's numbers.

One program owns ``BLOCK`` value columns of one value head of one row (of one chunk, in the
chunk-parallel stages), so the state it carries is ``key_dim × BLOCK`` FP32 and it never shares
a state column with another program.

The kernel body imports nothing but Triton: the operand checks and the launch stay with the
operator's Rust side.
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
    of exact. The passes of rests go first, so they sum below ``2⁻⁹``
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
def _elements(page, state_ptr):
    """The element of the arena view ``state_ptr`` at which the page at byte offset ``page``
    starts. ``page`` is a non-negative ``int64``; the base aligns every page to 256 bytes, so
    the element size divides it exactly."""
    element_bytes: tl.constexpr = state_ptr.dtype.element_ty.primitive_bitwidth // 8
    return page // element_bytes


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
    kept_page_ptr,
    token_pages_ptr,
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
    head's matrix, ``head_ptr`` where that matrix would start in a page at arena offset zero, and
    ``kept_page_ptr`` the row's entry of ``checkpoint_pages``.

    The tile's offsets stay 32-bit and every page is a scalar element offset from ``head_ptr``,
    applied where a store needs it: a `[key_dim, BLOCK]` tile of 64-bit offsets or pointers kept
    live across the loop beside the state (a page's, hoisted out of the loop as invariant) exceeds
    the register file, and the compiler then keeps the state in local memory: 32 registers and
    3416 bytes of stack a thread on sm100 with Triton 3.7.1, about ten times the device time of
    the form below, 255 registers and 104 bytes (``artifacts/stages/7/perf-regression/gdn``).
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
        # Match single-token HBM state rounding between tokens so multi-token verification
        # matches single-token decoding bit-for-bit when the state pool is stored in BF16.
        state_stored = state.to(head_ptr.dtype.element_ty)
        state = state_stored.to(tl.float32)

        if checkpoint == start + index + 1:
            kept = tl.load(kept_page_ptr)
            tl.store(head_ptr + _elements(kept, head_ptr) + tile, state_stored)
        if per_token != 0:
            step = tl.load(token_pages_ptr + token)
            if step >= 0:
                tl.store(head_ptr + _elements(step, head_ptr) + tile, state_stored)
    return state


@triton.jit(do_not_specialize=["row_stride", "gate_stride", "recurrent_tokens"])
def _gdn_chunk_prepare_kernel(
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    offsets_ptr,
    queries_ptr,
    seq_lens_ptr,
    pages_ptr,
    w_ptr,
    u_ptr,
    gamma_ptr,
    row_stride,
    gate_stride,
    recurrent_tokens,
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

    page = tl.load(pages_ptr + row)
    if page < 0:
        return

    first = tl.load(offsets_ptr + row)
    count = tl.load(queries_ptr + row)
    # A row of no more new tokens than the recurrence takes is the recurrence's.
    if count <= recurrent_tokens:
        return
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


@triton.jit(do_not_specialize=["row_stride", "recurrent_tokens"])
def _gdn_chunk_recurrence_kernel(
    query_ptr,
    key_ptr,
    w_ptr,
    u_ptr,
    gamma_ptr,
    offsets_ptr,
    queries_ptr,
    seq_lens_ptr,
    pages_ptr,
    checkpoints_ptr,
    checkpoint_pages_ptr,
    state_ptr,
    out_ptr,
    row_stride,
    scale,
    recurrent_tokens,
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
    count = tl.load(queries_ptr + row)
    # A row of no more new tokens than the recurrence takes is the recurrence's.
    if count <= recurrent_tokens:
        return
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    page = tl.load(pages_ptr + row)
    checkpoint = tl.load(checkpoints_ptr + row)

    if page < 0:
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
    held_ptr = head_ptr + _elements(page, state_ptr)
    if start > 0:
        state = tl.load(held_ptr + tile).to(tl.float32)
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
            kept = tl.load(checkpoint_pages_ptr + row)
            tl.store(head_ptr + _elements(kept, state_ptr) + tile, state.to(state_ptr.dtype.element_ty))

    tl.store(held_ptr + tile, state.to(state_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["row_stride", "recurrent_tokens"])
def _gdn_chunk_state_kernel(
    key_ptr,
    w_ptr,
    u_ptr,
    gamma_ptr,
    offsets_ptr,
    queries_ptr,
    seq_lens_ptr,
    pages_ptr,
    checkpoints_ptr,
    checkpoint_pages_ptr,
    state_ptr,
    chunk_states_ptr,
    row_stride,
    recurrent_tokens,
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
    page = tl.load(pages_ptr + row)
    if page < 0:
        return

    key_head = head // (VALUE_HEADS // KEY_HEADS)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    keys = tl.arange(0, KEY_DIM)

    first = tl.load(offsets_ptr + row)
    count = tl.load(queries_ptr + row)
    # A row of no more new tokens than the recurrence takes is the recurrence's.
    if count <= recurrent_tokens:
        return
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    checkpoint = tl.load(checkpoints_ptr + row)

    if VALUE_ROWS:
        tile = keys[:, None] + columns[None, :] * KEY_DIM
    else:
        tile = keys[:, None] * VALUE_DIM + columns[None, :]
    head_ptr = state_ptr + head.to(tl.int64) * (KEY_DIM * VALUE_DIM)
    held_ptr = head_ptr + _elements(page, state_ptr)
    if start > 0:
        state = tl.load(held_ptr + tile).to(tl.float32)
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
            kept = tl.load(checkpoint_pages_ptr + row)
            tl.store(head_ptr + _elements(kept, state_ptr) + tile, state.to(state_ptr.dtype.element_ty))
        chunk_idx += 1

    tl.store(held_ptr + tile, state.to(state_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["row_stride", "recurrent_tokens"])
def _gdn_chunk_output_kernel(
    query_ptr,
    key_ptr,
    v_new_ptr,
    gamma_ptr,
    chunk_states_ptr,
    offsets_ptr,
    queries_ptr,
    seq_lens_ptr,
    pages_ptr,
    out_ptr,
    row_stride,
    scale,
    recurrent_tokens,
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
    count = tl.load(queries_ptr + row)
    # A row of no more new tokens than the recurrence takes is the recurrence's.
    if count <= recurrent_tokens:
        return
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

    page = tl.load(pages_ptr + row)
    out_ptrs = out_ptr + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM + columns[None, :]
    if page < 0:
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


@triton.jit(
    do_not_specialize=[
        "row_stride",
        "gate_stride",
        "per_token",
        "recurrent_tokens",
        "tokens",
    ]
)
def _gated_delta_rule_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    offsets_ptr,
    queries_ptr,
    seq_lens_ptr,
    pages_ptr,
    checkpoints_ptr,
    checkpoint_pages_ptr,
    token_pages_ptr,
    state_ptr,
    out_ptr,
    row_stride,
    gate_stride,
    scale,
    per_token,
    recurrent_tokens,
    tokens,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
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

    # Zero tail padding tokens past `offsets_ptr[rows]` in packed prefill buckets.
    rows = tl.num_programs(2)
    active = tl.load(offsets_ptr + rows)
    for token_i in range(active + row, tokens, rows):
        token = token_i.to(tl.int64)
        tl.store(
            out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
            tl.zeros((BLOCK,), dtype=tl.float32),
        )

    first = tl.load(offsets_ptr + row)
    count = tl.load(queries_ptr + row)
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    # A row of more new tokens than the recurrence takes is the chunked rule's.
    if count > recurrent_tokens:
        return
    # A step of one stride lays each row's span out whole; the span's tokens past the row's
    # queries are no row's, and their outputs are finite zeros.
    for index in range(count, tl.load(offsets_ptr + row + 1) - first):
        token = (first + index).to(tl.int64)
        tl.store(
            out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
            tl.zeros((BLOCK,), dtype=tl.float32),
        )
    page = tl.load(pages_ptr + row)
    checkpoint = tl.load(checkpoints_ptr + row)

    if page < 0:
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
        # A page's state starts `page / element_size` elements into the arena view, and the head's
        # matrix `head · key_dim · value_dim` elements into it: the row's pages are scalar
        # pointers to the head's matrix, and the tile's 32-bit offsets address it.
        if VALUE_ROWS:
            tile = keys[:, None] + columns[None, :] * KEY_DIM
        else:
            tile = keys[:, None] * VALUE_DIM + columns[None, :]
        head_ptr = state_ptr + head.to(tl.int64) * (KEY_DIM * VALUE_DIM)
        held_ptr = head_ptr + _elements(page, state_ptr)
        if start > 0:
            state = tl.load(held_ptr + tile).to(tl.float32)
        else:
            state = tl.zeros((KEY_DIM, BLOCK), dtype=tl.float32)
        a_log = tl.load(a_log_ptr + head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)

        state = _recurrent(
            query_ptr,
            key_ptr,
            value_ptr,
            a_ptr,
            b_ptr,
            out_ptr,
            head_ptr,
            checkpoint_pages_ptr + row,
            token_pages_ptr,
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
            a_log,
            dt_bias,
            row_stride,
            gate_stride,
            scale,
            VALUE_HEADS,
            KEY_DIM,
            VALUE_DIM,
        )
        # The thread that stores a state element need not be the one that loaded it: every load of
        # the page's state lands before any store of the new one.
        tl.debug_barrier()
        tl.store(held_ptr + tile, state.to(state_ptr.dtype.element_ty))

