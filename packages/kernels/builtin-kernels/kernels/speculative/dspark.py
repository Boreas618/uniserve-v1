"""A DSpark drafter's programs: its block, its slots, its Markov chain.

A DSpark drafter (``layers::nn::dspark``) drafts a request's next tokens as one
block after the token the step committed last: the anchor, that committed token,
then ``width - 1`` mask tokens, at the positions after the request's last
standing one. Its decoder layers turn the block into one hidden state a depth,
whose base logits (the target's head over it) a Markov chain corrects depth by
depth with the token drafted at the depth before:

    bias(prev)    = head · embed[prev]           the Markov head, rank ``RANK``
    corrected     = step(step(base) + step(bias))
    draft at d    = argmax(corrected)            a greedy chain
                  ~ softmax(corrected / T)       a sampled chain, at the
                                                 request's temperature ``T``

``step`` rounds to the chain's step type: BF16 when ``ROUND`` (the type SGLang's
vanilla Markov head adds a BF16 base and a BF16 bias in), none for FP32 steps.

- ``draft_block``: one program a row of a step: the row's anchor and the block
  after it, the coordinates its attention attends the block at, the row's
  temperature and its draft draws;
- ``block_slots``: one program a row: the cache slot of each token of a row's
  block in one layer, through that layer's page table;
- ``markov_correct``: one program a tile of rows and vocabulary columns: one
  depth's corrected logits on one rank's vocabulary shard;
- ``markov_sample``: one program a row: one depth's draw from the row's whole
  corrected logits, and the distribution it was drawn from;
- ``markov_shard_draw``: one program a row: one depth's draw on one rank's
  vocabulary shard by the Gumbel-max rule, as the shard's best key and its
  token, which the ranks reduce to the row's draft without gathering logits.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch

# The id of no token, the slot of no entry and the table entry of no page.
NONE = tl.constexpr(0xFFFFFFFF)

# The lowest temperature a sampled row divides by: SGLang clamps a request's
# temperature to it before it drafts.
LEAST_TEMPERATURE = tl.constexpr(1e-5)

# The parameter columns a row's temperature and top-k width sit at
# (`evoserve::sampling::parameters`).
TEMPERATURE = tl.constexpr(0)
TOP_K = tl.constexpr(1)


@triton.jit
def draft_block(
    positions,  # *i32 [tokens]
    offsets,  # *u32 [rows + 1]
    logits,  # *u32 [logits]
    chosen,  # *u32 [logits] in a forward, [tokens] in a verification
    commit,  # *u32 [tokens], read in a verification
    following,  # *u32 [tokens]
    parameters,  # *fp32 [logits, columns]
    draws,  # *fp32 [2 + draft_draws, tokens]
    anchors,  # *u32 [rows]
    ids,  # *u32 [rows, width]
    block_positions,  # *i32 [rows, width]
    lengths,  # *u32 [rows]
    block_offsets,  # *u32 [rows + 1]
    queries,  # *u32 [rows]
    temperatures,  # *fp32 [rows]
    uniforms,  # *fp32 [draft_draws, rows]
    parents,  # *i32 [rows, width]
    rows_count,
    tokens,
    logits_count,
    columns,
    mask,
    vocabulary,
    width,
    WIDTH: tl.constexpr,  # noqa: N803
    DRAWS: tl.constexpr,  # noqa: N803
    VERIFY: tl.constexpr,  # noqa: N803
    SCAN: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """The block row ``r`` of a step drafts after its last standing token.

    The row's tokens are ``[offsets[r], offsets[r + 1])``. Its last standing
    token ``t``: in a verification (``VERIFY``) the last whose commit flag is
    set, the token it commits after it its anchor (``chosen`` holds the
    committed token after every position); in a forward the row's last token,
    its anchor the prompt token after it where the step states one
    (``following``) and otherwise the token the step chose there, ``chosen``
    at ``t``'s logits row. The block is the anchor then ``mask``, ``WIDTH``
    tokens at the positions ``positions[t] + 1 + j``, which a layer attends
    as the row's ``WIDTH`` strided queries (``block_offsets``, ``queries``)
    over the keys through its last (``lengths``). Its drafts chain
    (``parents``: ``j - 1``).

    The row's temperature is its request's at ``t``'s logits row: zero for a
    row that takes its largest logit (temperature zero, top-k width one, or a
    step that lends no parameters, ``columns == 0``), at least
    ``LEAST_TEMPERATURE`` otherwise. Its draft draws are draws ``2 .. 2 +
    DRAWS`` of ``t`` (``uniforms[d, r] = draws[2 + d, t]``): the uniforms of
    the drafts at ``t``'s draw position plus ``1 + d``, which
    ``prepare_inputs`` takes at its draft stage.

    A row of no tokens drafts nothing: no queries, no keys, anchor 0,
    temperature 0. A row's anchor past the vocabulary embeds as 0.
    ``WIDTH`` is a power of two at least ``width``. Grid: ``[rows]``.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(offsets + row).to(tl.int64)
    end = tl.load(offsets + row + 1).to(tl.int64)
    real = end > start

    # The row's last standing token.
    if VERIFY:
        last = start
        for first in range(0, tl.cdiv(end - start, SCAN)):
            at = start + first * SCAN + tl.arange(0, SCAN)
            stands = tl.load(commit + at, mask=at < end, other=0)
            last = tl.maximum(
                last, tl.max(tl.where(stands != 0, at, start), axis=0)
            )
    else:
        last = tl.maximum(end - 1, start)

    # The logits row of the last standing token: the first that names it.
    found = logits_count
    for first in range(0, tl.cdiv(logits_count, SCAN)):
        at = first * SCAN + tl.arange(0, SCAN)
        named = tl.load(logits + at, mask=at < logits_count, other=NONE)
        hit = (named.to(tl.int64) == last) & (at < logits_count)
        found = tl.minimum(
            found, tl.min(tl.where(hit, at, logits_count), axis=0)
        )
    sampled = real & (found < logits_count)
    found = tl.minimum(found, tl.maximum(logits_count - 1, 0))

    # The anchor: the token committed or chosen after the last standing one.
    if VERIFY:
        anchor = tl.load(chosen + last, mask=real, other=0)
    else:
        after = tl.load(following + last, mask=real, other=NONE)
        picked = tl.load(chosen + found, mask=sampled, other=0)
        anchor = tl.where(after != NONE, after, picked)
    anchor = tl.where(real & (anchor.to(tl.int64) < vocabulary), anchor, 0)
    position = tl.load(positions + last, mask=real, other=-1) + 1

    # The request's temperature, zero for a row that takes its largest logit
    # (a step that lends no parameters takes every row's).
    stated = tl.load(
        parameters + found * columns + TEMPERATURE,
        mask=sampled & (columns > TEMPERATURE),
        other=0.0,
    )
    top_k = tl.load(
        parameters + found * columns + TOP_K,
        mask=sampled & (columns > TOP_K),
        other=0.0,
    )
    argmax = (stated <= 0.0) | (top_k == 1.0) | (~sampled)
    temperature = tl.where(argmax, 0.0, tl.maximum(stated, LEAST_TEMPERATURE))

    j = tl.arange(0, WIDTH)
    lane = j < width
    block = row * width + j
    token = tl.where(j == 0, anchor, mask).to(tl.uint32)
    tl.store(anchors + row, anchor.to(tl.uint32))
    tl.store(ids + block, token, mask=lane)
    tl.store(
        block_positions + block,
        tl.where(real, position + j, j).to(tl.int32),
        mask=lane,
    )
    tl.store(parents + block, (j - 1).to(tl.int32), mask=lane)
    tl.store(lengths + row, tl.where(real, position + width, 0).to(tl.uint32))
    tl.store(queries + row, tl.where(real, width, 0).to(tl.uint32))
    tl.store(block_offsets + row, (row * width).to(tl.uint32))
    if row == rows_count - 1:
        tl.store(block_offsets + rows_count, (rows_count * width).to(tl.uint32))
    tl.store(temperatures + row, temperature)
    for d in range(DRAWS):
        drawn = tl.load(draws + (2 + d) * tokens + last, mask=real, other=0.0)
        tl.store(uniforms + d * rows_count + row, drawn)


@triton.jit
def block_slots(
    tables,  # *u32 [rows, pages]
    writable,  # *u32 [rows, pages]
    block_positions,  # *i32 [rows, width]
    queries,  # *u32 [rows]
    slots,  # *u32 [rows, width]
    pages,
    page,
    width,
    WIDTH: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """The cache slot of each token of row ``r``'s block in one layer.

    ``tables[r, p / page] · page + p % page`` for the token at position ``p``,
    where the entry names a page and its writable bit is set; ``NONE``
    elsewhere, past the table and for a row of no queries. ``WIDTH`` is a
    power of two at least ``width``. Grid: ``[rows]``.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, WIDTH)
    lane = j < width
    held = tl.load(queries + row) > 0
    position = tl.load(
        block_positions + row * width + j, mask=lane, other=-1
    ).to(tl.int64)
    block = position // page
    inside = held & (position >= 0) & (block < pages)
    entry = tl.load(tables + row * pages + block, mask=inside, other=NONE)
    allowed = tl.load(writable + row * pages + block, mask=inside, other=0)
    slot = entry.to(tl.int64) * page + position % page
    writes = inside & (entry != NONE) & (allowed != 0) & (slot < NONE)
    tl.store(
        slots + row * width + j,
        tl.where(writes, slot, NONE).to(tl.uint32),
        mask=lane,
    )


@triton.jit
def markov_correct(
    embed,  # *bf16 [vocabulary, RANK]
    prev,  # *u32 [rows]
    head,  # *bf16 [shard, RANK]
    base,  # *fp32 [rows · depths, stride]
    out,  # *fp32 [rows, stride]
    rows,
    stride,
    columns,
    depth,
    depths,
    RANK: tl.constexpr,  # noqa: N803
    ROUND: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    BLOCK_K: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """One depth's corrected logits on one rank's vocabulary shard.

    ``out[r, c] = step(step(base[r · depths + depth, c]) + step(bias))`` with
    ``bias = Σ_k embed[prev[r], k] · head[c, k]`` accumulated in FP32 for the
    shard's ``columns`` held columns; ``-inf`` past them up to ``stride``, the
    shard's padded width. Grid: ``[ceil(stride / BLOCK_N), ceil(rows /
    BLOCK_M)]``.
    """
    dependent_launch.prologue(PDL)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = m < rows
    held = n < columns

    token = tl.load(prev + m, mask=live, other=0).to(tl.int64)
    bias = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for first in range(0, RANK, BLOCK_K):
        k = first + tl.arange(0, BLOCK_K)
        latent = tl.load(
            embed + token[:, None] * RANK + k[None, :],
            mask=live[:, None],
            other=0.0,
        )
        weight = tl.load(
            head + n.to(tl.int64)[:, None] * RANK + k[None, :],
            mask=held[:, None],
            other=0.0,
        )
        bias = tl.dot(latent, tl.trans(weight), bias)

    rows_of_base = (m * depths + depth).to(tl.int64)
    logit = tl.load(
        base + rows_of_base[:, None] * stride + n[None, :],
        mask=live[:, None] & held[None, :],
        other=0.0,
    )
    if ROUND:
        logit = logit.to(tl.bfloat16).to(tl.float32)
        bias = bias.to(tl.bfloat16).to(tl.float32)
        value = (logit + bias).to(tl.bfloat16).to(tl.float32)
    else:
        value = logit + bias
    value = tl.where(held[None, :], value, float("-inf"))
    tl.store(
        out + m.to(tl.int64)[:, None] * stride + n[None, :],
        value,
        mask=live[:, None] & (n < stride)[None, :],
    )


@triton.jit
def markov_sample(
    logits,  # *fp32 [rows, vocabulary]
    temperatures,  # *fp32 [rows]
    uniforms,  # *fp32 [rows]
    distributions,  # *fp32 row r at r · row_stride
    tokens,  # *u32 [rows]
    vocabulary,
    row_stride,
    KEEPS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """One draft of row ``r`` from its corrected logits ``x``, and its law.

    At temperature zero the draft is the largest logit, the lowest token
    among equals, and its distribution one at it. Otherwise the distribution
    is ``q = exp((x - max x) / T) / Σ exp((x - max x) / T)`` in FP32, and the
    draft the first token whose running mass in token order exceeds
    ``u · Σ q``, ``u = uniforms[r]`` in ``[0, 1)``: a draw from ``q`` itself.
    With ``KEEPS`` the program writes ``q`` to ``distributions`` and draws
    from the values it wrote, so a draft follows its written distribution to
    the FP32 rounding of the running sum; otherwise it writes nothing and
    draws from ``q`` as it computes it. A token of zero mass is never drawn.
    Grid: ``[rows]``.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    source = logits + row * vocabulary
    written = distributions + row * row_stride
    temperature = tl.load(temperatures + row)
    uniform = tl.load(uniforms + row)

    # The largest logit, the lowest token among equals.
    best = tl.full([1], float("-inf"), tl.float32)
    best_index = tl.full([1], 0, tl.int64)
    for first in range(0, vocabulary, BLOCK):
        at = first + tl.arange(0, BLOCK)
        x = tl.load(source + at, mask=at < vocabulary, other=float("-inf"))
        largest = tl.max(x, axis=0)
        index = tl.min(tl.where(x == largest, at, vocabulary), axis=0)
        take = largest > best
        best = tl.where(take, largest, best)
        best_index = tl.where(take, index, best_index)

    if temperature == 0.0:
        token = best_index
        if KEEPS:
            for first in range(0, vocabulary, BLOCK):
                at = first + tl.arange(0, BLOCK)
                tl.store(
                    written + at,
                    tl.where(at == token, 1.0, 0.0),
                    mask=at < vocabulary,
                )
    else:
        scale = 1.0 / temperature
        total = tl.zeros([1], dtype=tl.float32)
        for first in range(0, vocabulary, BLOCK):
            at = first + tl.arange(0, BLOCK)
            x = tl.load(source + at, mask=at < vocabulary, other=float("-inf"))
            total += tl.sum(tl.exp((x - best) * scale), axis=0)
        inverse = 1.0 / total

        # The mass the draw spans: the written distribution's when it keeps
        # one, as written.
        mass = tl.zeros([1], dtype=tl.float32)
        for first in range(0, vocabulary, BLOCK):
            at = first + tl.arange(0, BLOCK)
            x = tl.load(source + at, mask=at < vocabulary, other=float("-inf"))
            q = tl.exp((x - best) * scale) * inverse
            if KEEPS:
                tl.store(written + at, q, mask=at < vocabulary)
            mass += tl.sum(q, axis=0)

        # The first token whose running mass exceeds `u · mass`; the last
        # token of positive mass when rounding leaves the target past them.
        target = uniform * mass
        running = tl.zeros([1], dtype=tl.float32)
        token = tl.full([1], vocabulary, tl.int64)
        positive = tl.full([1], 0, tl.int64)
        for first in range(0, vocabulary, BLOCK):
            at = first + tl.arange(0, BLOCK)
            inside = at < vocabulary
            if KEEPS:
                q = tl.load(written + at, mask=inside, other=0.0)
            else:
                x = tl.load(source + at, mask=inside, other=float("-inf"))
                q = tl.exp((x - best) * scale) * inverse
            reached = running + tl.cumsum(q, axis=0)
            crossing = (reached > target) & (q > 0.0) & inside
            hit = tl.min(tl.where(crossing, at, vocabulary), axis=0)
            token = tl.where(token == vocabulary, hit, token)
            positive = tl.maximum(
                positive, tl.max(tl.where(q > 0.0, at, 0), axis=0)
            )
            running += tl.sum(q, axis=0)
        token = tl.where(token == vocabulary, positive, token)

    tl.store(tokens + row + tl.arange(0, 1), token.to(tl.uint32))


@triton.jit
def markov_shard_draw(
    logits,  # *fp32 [rows, stride], this rank's shard of the corrected logits
    temperatures,  # *fp32 [rows]
    uniforms,  # *fp32 [rows]
    best,  # *i32 [rows, 2]
    stride,
    columns,
    first,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """One depth's draw of row ``r`` on one rank's vocabulary shard.

    Writes the shard's best key and its global token, ``best[r] = (key bits,
    token)``. The key of token ``v`` (global id ``first + j`` of column
    ``j < columns``) is its corrected logit ``x_v`` at temperature zero, and
    otherwise ``x_v / T + g_v``, ``g_v = -log(-log(h_v))`` a standard Gumbel
    variate of ``h_v``, the Philox uniform at offset ``v`` of the stream the
    row's uniform ``u = uniforms[r]`` seeds by its bits: every rank draws the
    same variates of its own tokens, and the draw is a function of the
    request's draft draw alone. The largest key over the whole vocabulary, the
    lowest token among equals (the ranks' reduction, ``reduce_argmax``), is a
    draw from ``softmax(x / T)`` by the Gumbel-max rule, and at temperature
    zero the largest logit: the law ``markov_sample`` draws from, without the
    whole logits on any rank. Grid: ``[rows]``.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    source = logits + row * stride
    temperature = tl.load(temperatures + row)

    # The largest key, the lowest column among equals.
    key_best = tl.full([1], float("-inf"), tl.float32)
    index_best = tl.full([1], 0, tl.int64)
    if temperature == 0.0:
        for start in range(0, columns, BLOCK):
            at = start + tl.arange(0, BLOCK)
            inside = at < columns
            key = tl.load(source + at, mask=inside, other=float("-inf"))
            largest = tl.max(key, axis=0)
            index = tl.min(tl.where(key == largest, at, columns), axis=0)
            take = largest > key_best
            key_best = tl.where(take, largest, key_best)
            index_best = tl.where(take, index, index_best)
    else:
        seed = tl.load(uniforms + row).to(tl.int32, bitcast=True)
        scale = 1.0 / temperature
        for start in range(0, columns, BLOCK):
            at = start + tl.arange(0, BLOCK)
            inside = at < columns
            x = tl.load(source + at, mask=inside, other=float("-inf"))
            noise = tl.rand(seed, (first + at).to(tl.uint32))
            gumbel = -tl.log(-tl.log(noise))
            key = tl.where(inside, x * scale + gumbel, float("-inf"))
            largest = tl.max(key, axis=0)
            index = tl.min(tl.where(key == largest, at, columns), axis=0)
            take = largest > key_best
            key_best = tl.where(take, largest, key_best)
            index_best = tl.where(take, index, index_best)

    pair = tl.arange(0, 2)
    value = tl.where(
        pair == 0,
        key_best.to(tl.int32, bitcast=True),
        (first + index_best).to(tl.int32),
    )
    tl.store(best + row * 2 + pair, value)
