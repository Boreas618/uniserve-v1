"""The recurrence of the ``gated_delta_rule`` operator: its Triton source.

The gated delta rule over rows that keep a recurrent state, per value head
``h`` (reading key head ``h // (value_heads / key_heads)``) and token ``t``:

    g = −exp(A_log[h]) · softplus(a[t, h] + dt_bias[h]),   β = sigmoid(b[t, h])
    q̂ = q · rsqrt(Σq² + 1e-6) · scale,   k̂ = k · rsqrt(Σk² + 1e-6)
    S ← exp(g) · S;   S ← S + k̂ ⊗ β (v − k̂ᵀS);   o = q̂ᵀS

with ``S`` the head's ``[key_dim, value_dim]`` state, stored as it is
(``VALUE_ROWS`` cleared) or transposed, ``[value_dim, key_dim]``
(``VALUE_ROWS`` set). ``state`` is the field's element-type view of the whole
device arena, and a page column (``pages``, ``checkpoint_pages``,
``token_pages``) holds 64-bit byte offsets into it, read as ``int64``: the page
at offset ``p`` holds a state ``[value_heads, …]`` from element ``p /
element_size`` of ``state``, and a negative offset (``u64::MAX``) names no
page. Row ``r``'s new tokens are the first ``queries[r]`` of its span
``offsets[r] .. offsets[r + 1]``, at absolute positions ``start .. end`` with
``end = seq_lens[r]`` and ``start = end − queries[r]``; a row starting at
position zero begins from a zero state, any other from the state of page
``pages[r]``, and that page keeps the state after the row's last token. When
``start < checkpoints[r] ≤ end`` names a position the traversal stops at, the
state after the token at ``checkpoints[r] − 1`` also goes into page
``checkpoint_pages[r]``. A row of no page is a padding row: zero output, no
state.

This module holds the rule's recurrence, which traverses a row's tokens one at
a time in FP32 (``_gated_delta_rule_kernel``, and the CUDA
``gdn_recurrent_kernel`` of the same contract): every row of a decode and of a
verification, and of a packed step whose shapes the chunked rule
(``gdn_chunk.cu``) does not compute. When ``per_token`` is set, the state after
every token ``t`` of the batch goes into page ``token_pages[t]`` (none for a
negative entry), so a caller that learns afterwards how many of a row's tokens
stand (a speculative verification) can take the state after any of them.

Precision. Every product and sum is FP32; a state stored in BF16 is rounded to
it after each token, as a decode stores it, so a verification of several tokens
computes what as many decodes would.

One program owns ``BLOCK`` value columns of one value head of one row, so the
state it carries is ``key_dim × BLOCK`` FP32 and it never shares a state column
with another program.

The kernel body imports nothing but Triton: the operand checks and the launch
stay with the operator's Rust side.
"""

import triton
import triton.language as tl

#: The l2 normalization's floor under the square root, as transformers and FLA
# state it.
_L2_EPSILON = tl.constexpr(1e-6)

#: Above this argument the softplus is the identity, as
# `torch.nn.functional.softplus` has it.
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)


@triton.jit
def _decay_and_step(a, b, a_log, dt_bias):
    """``(g, β)`` of FP32 projections ``a`` and ``b``.

    ``a_log`` and ``dt_bias`` are one head's FP32 ``A_log`` and ``dt_bias``.
    """
    x = a + dt_bias
    # `log(1 + exp(x))` without overflow; above the threshold torch returns `x`
    # itself.
    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    softplus = tl.where(x > _SOFTPLUS_THRESHOLD, x, softplus)
    g = -tl.exp(a_log) * softplus
    beta = 1.0 / (1.0 + tl.exp(-b))
    return g, beta


@triton.jit
def _elements(page, state_ptr):
    """The element of the arena view ``state_ptr`` where page ``page`` starts.

    ``page`` is a non-negative ``int64`` byte offset; the base aligns every page
    to 256 bytes, so the element size divides it exactly.
    """
    element_bytes: tl.constexpr = (
        state_ptr.dtype.element_ty.primitive_bitwidth // 8
    )
    return page // element_bytes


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
    """Traverse ``count`` tokens one at a time from ``state``.

    Returns the state after the last token. ``tile`` is the offset of each
    element of the program's ``[key_dim, BLOCK]`` tile in its head's matrix,
    ``head_ptr`` where that matrix would start in a page at arena offset zero,
    and ``kept_page_ptr`` the row's entry of ``checkpoint_pages``.

    The tile's offsets stay 32-bit and every page is a scalar element offset
    from ``head_ptr``, applied where a store needs it: a ``[key_dim, BLOCK]``
    tile of 64-bit offsets or pointers kept live across the loop beside the
    state (a page's, hoisted out of the loop as invariant) exceeds the register
    file, and the compiler then keeps the state in local memory: 32 registers
    and 3416 bytes of stack a thread on sm100 with Triton 3.7.1, about ten
    times the device time of the form below, 255 registers and 104 bytes.
    """
    keys = tl.arange(0, KEY_DIM)
    for index in range(0, count):
        token = (first + index).to(tl.int64)
        q = tl.load(
            query_ptr + token * row_stride + key_head * KEY_DIM + keys
        ).to(tl.float32)
        k = tl.load(
            key_ptr + token * row_stride + key_head * KEY_DIM + keys
        ).to(tl.float32)
        v = tl.load(
            value_ptr + token * row_stride + head * VALUE_DIM + columns
        ).to(tl.float32)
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
        tl.store(
            out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns, out
        )
        # Match single-token HBM state rounding between tokens so multi-token
        # verification matches single-token decoding bit-for-bit when the state
        # pool is stored in BF16.
        state_stored = state.to(head_ptr.dtype.element_ty)
        state = state_stored.to(tl.float32)

        if checkpoint == start + index + 1:
            kept = tl.load(kept_page_ptr)
            tl.store(head_ptr + _elements(kept, head_ptr) + tile, state_stored)
        if per_token != 0:
            step = tl.load(token_pages_ptr + token)
            if step >= 0:
                tl.store(
                    head_ptr + _elements(step, head_ptr) + tile, state_stored
                )
    return state


@triton.jit(
    do_not_specialize=[
        "row_stride",
        "gate_stride",
        "per_token",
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

    # Zero tail padding tokens past `offsets_ptr[rows]` in packed prefill
    # buckets.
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
    # A step of one stride lays each row's span out whole; the span's tokens
    # past the row's queries are no row's, and their outputs are finite zeros.
    for index in range(count, tl.load(offsets_ptr + row + 1) - first):
        token = (first + index).to(tl.int64)
        tl.store(
            out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
            tl.zeros((BLOCK,), dtype=tl.float32),
        )
    page = tl.load(pages_ptr + row)
    checkpoint = tl.load(checkpoints_ptr + row)

    if page < 0:
        # A padding row: finite zeros in its output, and no state read or
        # written.
        for index in range(0, count):
            token = (first + index).to(tl.int64)
            tl.store(
                out_ptr + (token * VALUE_HEADS + head) * VALUE_DIM + columns,
                tl.zeros((BLOCK,), dtype=tl.float32),
            )
    else:
        # This program's `[key_dim, BLOCK]` tile of one head's matrix: element
        # `(k, v)` lies at `k · value_dim + v` of a matrix of key rows and at `v
        # · key_dim + k` of one of value rows. A page's state starts `page /
        # element_size` elements into the arena view, and the head's matrix
        # `head · key_dim · value_dim` elements into it: the row's pages are
        # scalar pointers to the head's matrix, and the tile's 32-bit offsets
        # address it.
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
        # The thread that stores a state element need not be the one that loaded
        # it: every load of the page's state lands before any store of the new
        # one.
        tl.debug_barrier()
        tl.store(held_ptr + tile, state.to(state_ptr.dtype.element_ty))
