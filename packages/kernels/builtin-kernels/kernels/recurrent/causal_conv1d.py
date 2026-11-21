"""Short causal convolution with state: the Triton source of the ``causal_conv1d`` operator.

A gated delta network mixes each channel of its projected queries, keys and
values through ``K`` taps of a depthwise causal convolution and a SiLU, and a
PLE layer convolves its gated values through ``K`` taps ``D`` inputs apart and
activates the rounded sum itself:

    out[t, c] = act(Σ_j w[c, j] · x[t − (K − 1 − j) · D, c])        j < K

with ``act`` the SiLU when ``ACTIVATION`` is set and the identity otherwise,
over a batch of rows that continue from their blocks' last inputs. A token's
history is the ``H = (K − 1) · D`` inputs before it. A block's state is ``[H,
channels]`` (oldest first) at element ``block · block_stride`` of ``state``, the
field's view of the cache's pool. Row ``r``'s new tokens are ``x[offsets[r] ..
offsets[r + 1]]`` at absolute positions ``start .. end`` with ``end =
seq_lens[r]``; an input before ``start`` is the state of block ``blocks[r]``
when ``start > 0`` and zero otherwise. After the row that block holds its last
``H`` inputs, and a row whose ``checkpoints[r]`` falls in ``(start, end]`` also
writes the ``H`` inputs before that position into block
``checkpoint_blocks[r]``. A row of a negative block is padding: its output rows
are zero and no state is touched.

When ``per_token`` is set the row also keeps the state after each token: the ``H`` inputs before
each of its positions ``start + 1 .. end`` go into block ``token_blocks[t]`` for the row's token ``t``
(none for a negative entry), the state the row's block would hold had the row ended at that
token, so a caller that learns afterwards how many of the row's tokens stand (a speculative
verification) can take the state after any of them.

One program owns ``BLOCK`` channels of one row and visits its tokens in tiles of
``TOKENS``; each output reads its ``K`` inputs straight from the row's inputs or
the block's state, so a program reads every state value it needs before it
writes the row's new state. The taps and the sum are FP32 and the output rounds
once.

The kernel body imports nothing but Triton: the operand checks and the launch
stay with the operator's Rust side.
"""

import triton
import triton.language as tl


@triton.jit
def _inputs(
    x_ptr,
    state_ptr,
    positions,
    valid,
    channels,
    live,
    first,
    start,
    held_at,
    x_row_stride,
    CHANNELS: tl.constexpr,  # noqa: N803
    HISTORY: tl.constexpr,  # noqa: N803
):
    """The FP32 inputs at absolute ``positions`` (``[P]``) of the program's ``channels``.

    ``first`` is the row's first token in ``x``; a position at or after ``start`` is the
    row's own input, an earlier one the state of the row's block, which starts at element
    ``held_at`` of the state, and before a row with no history (``start == 0``) zero.
    ``valid`` masks positions that hold no input at all.
    """
    own = valid & (positions >= start)
    rows = (first + positions - start).to(tl.int64)
    taken = tl.load(
        x_ptr + rows[:, None] * x_row_stride + channels[None, :],
        mask=own[:, None] & live[None, :],
        other=0.0,
    ).to(tl.float32)
    kept = valid & (positions < start) & (start > 0)
    # The state's entry `j` is the input at `start − H + j`.
    entry = (positions - start + HISTORY).to(tl.int64)
    remembered = tl.load(
        state_ptr
        + held_at
        + entry[:, None] * CHANNELS
        + channels[None, :],
        mask=kept[:, None] & live[None, :],
        other=0.0,
    ).to(tl.float32)
    return taken + remembered


@triton.jit(do_not_specialize=["x_row_stride", "block_stride", "per_token"])
def _causal_conv1d_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    offsets_ptr,
    queries_ptr,
    seq_lens_ptr,
    blocks_ptr,
    checkpoints_ptr,
    checkpoint_blocks_ptr,
    token_blocks_ptr,
    state_ptr,
    x_row_stride,
    block_stride,
    per_token,
    CHANNELS: tl.constexpr,  # noqa: N803
    WIDTH: tl.constexpr,  # noqa: N803
    DILATION: tl.constexpr,  # noqa: N803
    ACTIVATION: tl.constexpr,  # noqa: N803
    KEPT: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    TOKENS: tl.constexpr,  # noqa: N803
):
    """Convolve ``BLOCK`` channels of one row.

    Grid: ``(ceil(CHANNELS / BLOCK), rows)``. ``KEPT`` is the history
    ``H = (WIDTH − 1) · DILATION`` rounded up to a power of two, the lanes of one
    state tile.
    """
    HISTORY = (WIDTH - 1) * DILATION  # noqa: N806
    block = tl.program_id(0)
    row = tl.program_id(1)
    channels = block * BLOCK + tl.arange(0, BLOCK)
    live = channels < CHANNELS

    first = tl.load(offsets_ptr + row)
    count = tl.load(queries_ptr + row)
    end = tl.load(seq_lens_ptr + row)
    start = end - count
    block_id = tl.load(blocks_ptr + row)
    checkpoint = tl.load(checkpoints_ptr + row)
    # A block's state starts `block · block_stride` elements into the field's view.
    held_at = block_id.to(tl.int64) * block_stride

    tile = tl.arange(0, TOKENS)

    # A step of one stride lays each row's span out whole; the span's tokens past the row's
    # queries are no row's, and their outputs are finite zeros.
    taken = tl.load(offsets_ptr + row + 1) - first
    for base in range(count, taken, TOKENS):
        token = base + tile
        rows = (first + token).to(tl.int64)
        tl.store(
            out_ptr + rows[:, None] * CHANNELS + channels[None, :],
            tl.zeros((TOKENS, BLOCK), dtype=tl.float32),
            mask=(token < taken)[:, None] & live[None, :],
        )

    if block_id < 0:
        # A padding row: finite zeros in its output, and no state read or written.
        for base in range(0, count, TOKENS):
            token = base + tile
            rows = (first + token).to(tl.int64)
            tl.store(
                out_ptr + rows[:, None] * CHANNELS + channels[None, :],
                tl.zeros((TOKENS, BLOCK), dtype=tl.float32),
                mask=(token < count)[:, None] & live[None, :],
            )
    else:
        for base in range(0, count, TOKENS):
            token = base + tile
            valid = token < count
            position = start + token
            total = tl.zeros((TOKENS, BLOCK), dtype=tl.float32)
            for tap in tl.static_range(WIDTH):
                weight = tl.load(
                    weight_ptr + channels * WIDTH + tap, mask=live, other=0.0
                ).to(tl.float32)
                # Tap `j` reads the input `(K − 1 − j) · D` tokens back.
                inputs = _inputs(
                    x_ptr,
                    state_ptr,
                    position - HISTORY + tap * DILATION,
                    valid,
                    channels,
                    live,
                    first,
                    start,
                    held_at,
                    x_row_stride,
                    CHANNELS,
                    HISTORY,
                )
                total += inputs * weight[None, :]
            if ACTIVATION:
                total = total / (1.0 + tl.exp(-total))
            rows = (first + token).to(tl.int64)
            tl.store(
                out_ptr + rows[:, None] * CHANNELS + channels[None, :],
                total,
                mask=valid[:, None] & live[None, :],
            )

        entry = tl.arange(0, KEPT)
        held = entry < HISTORY
        within = entry[:, None].to(tl.int64) * CHANNELS + channels[None, :]
        stored = held_at + within
        kept_at = tl.load(checkpoint_blocks_ptr + row).to(tl.int64) * block_stride + within
        # The checkpoint and the new state may both read the block's old state, and the thread that
        # stores an entry is not the one that read it: every read lands before the barrier and
        # every store after it.
        keeps = (checkpoint > start) & (checkpoint <= end)
        kept = _inputs(
            x_ptr,
            state_ptr,
            checkpoint - HISTORY + entry,
            held & keeps,
            channels,
            live,
            first,
            start,
            held_at,
            x_row_stride,
            CHANNELS,
            HISTORY,
        )
        last = _inputs(
            x_ptr,
            state_ptr,
            end - HISTORY + entry,
            held,
            channels,
            live,
            first,
            start,
            held_at,
            x_row_stride,
            CHANNELS,
            HISTORY,
        )
        # The states after each token read the block's old state too, so they land before the
        # barrier as well: the window after token `t` is the `H` inputs ending at its position.
        if per_token != 0:
            for index in range(0, count):
                step = tl.load(token_blocks_ptr + first + index)
                window = _inputs(
                    x_ptr,
                    state_ptr,
                    start + index + 1 - HISTORY + entry,
                    held,
                    channels,
                    live,
                    first,
                    start,
                    held_at,
                    x_row_stride,
                    CHANNELS,
                    HISTORY,
                )
                tl.store(
                    state_ptr + step.to(tl.int64) * block_stride + within,
                    window,
                    mask=held[:, None] & live[None, :] & (step >= 0),
                )
        tl.debug_barrier()
        tl.store(state_ptr + kept_at, kept, mask=(held & keeps)[:, None] & live[None, :])
        tl.store(state_ptr + stored, last, mask=held[:, None] & live[None, :])

