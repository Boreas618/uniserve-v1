"""The gated delta rule's prompt steps in chunks: the Triton source of the package's
``gated_delta_rule/prefill`` kernel.

Per value head ``h`` (reading key head ``h // (value_heads / key_heads)``) and token ``t``:

    g = −exp(A_log[h]) · softplus(a[t, h] + dt_bias[h]),   β = sigmoid(b[t, h])
    q̂ = q · rsqrt(Σq² + 1e-6) · scale,   k̂ = k · rsqrt(Σk² + 1e-6)
    S ← exp(g) · S;   S ← S + k̂ ⊗ β (v − k̂ᵀS);   o = q̂ᵀS

A program owns ``BLOCK`` value columns of one value head of one request and traverses the
request's new tokens in chunks of ``CHUNK`` aligned to absolute multiples of ``CHUNK``, solving
each chunk at once in its WY representation: with ``Γ`` the chunk's cumulative log decay and
``D = exp(Γᵢ − Γⱼ)`` on and below the diagonal,

    A  = strictly_lower(β k̂ k̂ᵀ ⊙ D)
    T  = (I + A)⁻¹                                 forward substitution, one row at a time
    V' = T (β ⊙ V − (β exp(Γ) ⊙ K̂) S)
    O  = (exp(Γ) ⊙ Q̂) S + lower(Q̂ K̂ᵀ ⊙ D) V'
    S ← exp(Γ_last) S + (exp(Γ_last − Γ) ⊙ K̂)ᵀ V'

The triangular inverse is the forward substitution ``Tᵢ = eᵢ − Σⱼ<ᵢ Aᵢⱼ Tⱼ``: ``CHUNK`` steps,
each one row of the inverse from the rows before it, exact in the order of its sums. A
checkpoint falls at a chunk's end, a multiple of ``CHUNK`` or the request's end.

A request's state is ``[value_heads, key_dim, value_dim]`` (``VALUE_ROWS`` cleared) or
``[value_heads, value_dim, key_dim]`` in the page at byte offset ``pages[r]`` of the device
arena, from element ``pages[r] / element_size`` of ``state``, the field's view of the whole
arena. The page columns hold u64 byte offsets read as ``int64``. A request starting at position
zero begins from a zero state, any other from its page's; its page keeps the state after its last
token, and its checkpoint page the state at its checkpoint. A request whose page is negative
(``u64::MAX``, no page) is padding: zero output.

Every product is FP32 on the tensor cores in three TF32 passes into one accumulator, within
``3·2⁻²⁰`` of exact; every intermediate is FP32 and the output rounds once.
"""

import triton
import triton.language as tl

#: The l2 normalization's floor under the square root.
_L2_EPSILON = tl.constexpr(1e-6)

#: Above this argument the softplus is the identity, as `torch.nn.functional.softplus` has it.
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)

#: The bits a TF32 operand keeps of an FP32 one: the sign, the exponent and ten mantissa bits.
_TF32_BITS = tl.constexpr(0xFFFFE000)


@triton.jit
def _product(left, right):
    """``left @ right`` of FP32 tiles in three TF32 passes: each operand split into its TF32 head
    and the exact rest, the rest·rest product dropped, so a product is within ``3·2⁻²⁰`` of
    exact. One ``tl.dot`` site serves the three passes."""
    left_head = (left.to(tl.uint32, bitcast=True) & _TF32_BITS).to(
        tl.float32, bitcast=True
    )
    right_head = (right.to(tl.uint32, bitcast=True) & _TF32_BITS).to(
        tl.float32, bitcast=True
    )
    total = tl.zeros((left.shape[0], right.shape[1]), dtype=tl.float32)
    for part in range(3):
        a = tl.where(part == 0, left - left_head, left_head)
        b = tl.where(part == 1, right - right_head, right_head)
        total = tl.dot(a, b, total, input_precision="tf32")
    return total


@triton.jit
def _elements(page, state_ptr):
    """The element of the arena view ``state_ptr`` at which the page at byte offset ``page``
    starts; the base aligns every page to 256 bytes, so the element size divides it."""
    element_bytes: tl.constexpr = (
        state_ptr.dtype.element_ty.primitive_bitwidth // 8
    )
    return page // element_bytes


@triton.jit
def _normalized(rows):
    """``rows`` divided by their l2 norms along their second axis, with the floor."""
    return rows * tl.rsqrt(
        tl.sum(rows * rows, axis=1, keep_dims=True) + _L2_EPSILON
    )


@triton.jit
def _inverse(coupling, CHUNK: tl.constexpr):  # noqa: N803
    """``(I + coupling)⁻¹`` of a strictly lower ``[CHUNK, CHUNK]`` tile by forward
    substitution: row ``i`` is ``eᵢ − Σⱼ coupling[i, j] · row j``, the rows above it final."""
    lanes = tl.arange(0, CHUNK)
    inverse = tl.zeros((CHUNK, CHUNK), dtype=tl.float32)
    for i in range(CHUNK):
        at = lanes[:, None] == i
        # Row i of the coupling, its entries at and past the diagonal zero.
        row = tl.sum(tl.where(at, coupling, 0.0), axis=0)
        solved = tl.where(lanes == i, 1.0, 0.0) - tl.sum(
            row[:, None] * inverse, axis=0
        )
        inverse = tl.where(at, solved[None, :], inverse)
    return inverse


@triton.jit(
    do_not_specialize=[
        "row_stride",
        "value_stride",
        "gate_stride",
    ]
)
def _chunked_gated_delta_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    offsets_ptr,
    lengths_ptr,
    pages_ptr,
    checkpoints_ptr,
    checkpoint_pages_ptr,
    state_ptr,
    out_ptr,
    row_stride,
    value_stride,
    gate_stride,
    scale,
    KEY_HEADS: tl.constexpr,  # noqa: N803
    VALUE_HEADS: tl.constexpr,  # noqa: N803
    KEY_DIM: tl.constexpr,  # noqa: N803
    VALUE_DIM: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    CHUNK: tl.constexpr,  # noqa: N803
    VALUE_ROWS: tl.constexpr,  # noqa: N803
):
    """Advance ``BLOCK`` value columns of one value head of one request; grid
    ``(VALUE_DIM / BLOCK, VALUE_HEADS, requests)``. ``query`` and ``key`` rows are
    ``row_stride`` elements apart with ``KEY_HEADS`` heads of ``KEY_DIM``, ``value`` rows
    ``value_stride`` apart with ``VALUE_HEADS`` of ``VALUE_DIM``, ``a`` and ``b`` rows
    ``gate_stride`` apart."""
    column_block = tl.program_id(0)
    head = tl.program_id(1)
    request = tl.program_id(2)
    key_head = head // (VALUE_HEADS // KEY_HEADS)
    columns = column_block * BLOCK + tl.arange(0, BLOCK)
    keys = tl.arange(0, KEY_DIM)
    lanes = tl.arange(0, CHUNK)

    first = tl.load(offsets_ptr + request)
    count = tl.load(offsets_ptr + request + 1) - first
    end = tl.load(lengths_ptr + request)
    start = end - count
    page = tl.load(pages_ptr + request)
    checkpoint = tl.load(checkpoints_ptr + request)

    if page < 0:
        for index in range(0, count):
            token = (first + index).to(tl.int64)
            tl.store(
                out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
                tl.zeros((BLOCK,), dtype=tl.float32),
            )
    else:
        # The program's `[key_dim, BLOCK]` tile of the head's matrix in a page's state.
        if VALUE_ROWS:
            tile = keys[:, None] + columns[None, :] * KEY_DIM
        else:
            tile = keys[:, None] * VALUE_DIM + columns[None, :]
        within = head.to(tl.int64) * (KEY_DIM * VALUE_DIM) + tile
        held_at = _elements(page, state_ptr) + within
        kept_at = (
            _elements(tl.load(checkpoint_pages_ptr + request), state_ptr)
            + within
        )
        if start > 0:
            state = tl.load(state_ptr + held_at).to(tl.float32)
        else:
            state = tl.zeros((KEY_DIM, BLOCK), dtype=tl.float32)
        a_log = tl.load(a_log_ptr + head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)

        lower = lanes[:, None] >= lanes[None, :]
        strictly_lower = lanes[:, None] > lanes[None, :]
        for base in range(start // CHUNK * CHUNK, end, CHUNK):
            position = base + lanes
            valid = (position >= start) & (position < end)
            token = (first + position - start).to(tl.int64)

            q = tl.load(
                query_ptr
                + token[:, None] * row_stride
                + key_head * KEY_DIM
                + keys[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            k = tl.load(
                key_ptr
                + token[:, None] * row_stride
                + key_head * KEY_DIM
                + keys[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                value_ptr
                + token[:, None] * value_stride
                + head * VALUE_DIM
                + columns[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            a = tl.load(
                a_ptr + token * gate_stride + head, mask=valid, other=0.0
            ).to(tl.float32)
            b = tl.load(
                b_ptr + token * gate_stride + head, mask=valid, other=0.0
            ).to(tl.float32)

            # The decay and the step size; a position outside the request is the identity step.
            x = a + dt_bias
            softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
            softplus = tl.where(x > _SOFTPLUS_THRESHOLD, x, softplus)
            g = tl.where(valid, -tl.exp(a_log) * softplus, 0.0)
            beta = tl.where(valid, 1.0 / (1.0 + tl.exp(-b)), 0.0)

            q = _normalized(q) * scale
            k = _normalized(k)
            gamma = tl.cumsum(g, axis=0)
            last = tl.sum(tl.where(lanes == CHUNK - 1, gamma, 0.0), axis=0)
            decay = tl.where(
                lower,
                tl.exp(tl.where(lower, gamma[:, None] - gamma[None, :], 0.0)),
                0.0,
            )

            keys_t = tl.trans(k)
            coupling = tl.where(
                strictly_lower, beta[:, None] * _product(k, keys_t) * decay, 0.0
            )
            inverse = _inverse(coupling, CHUNK)

            recalled = _product(k * (beta * tl.exp(gamma))[:, None], state)
            fresh = _product(inverse, v * beta[:, None] - recalled)
            scores = _product(q, keys_t) * decay
            out = _product(q * tl.exp(gamma)[:, None], state) + _product(
                scores, fresh
            )
            tl.store(
                out_ptr
                + (token[:, None] * VALUE_HEADS + head) * VALUE_DIM
                + columns[None, :],
                out,
                mask=valid[:, None],
            )

            carried = k * tl.exp(last - gamma)[:, None]
            state = state * tl.exp(last) + _product(tl.trans(carried), fresh)
            if checkpoint == tl.minimum(base + CHUNK, end):
                kept = state.to(state_ptr.dtype.element_ty)
                tl.store(state_ptr + kept_at, kept)

        # Every load of the page's state lands before any store of the new one.
        tl.debug_barrier()
        tl.store(state_ptr + held_at, state.to(state_ptr.dtype.element_ty))
