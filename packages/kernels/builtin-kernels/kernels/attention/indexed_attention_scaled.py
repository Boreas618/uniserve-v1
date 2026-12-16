"""Attention over the tokens a selection names, over an E4M3 cache.

The Triton program of ``indexed_attention`` over an E4M3 cache; a BF16, FP16
or FP32 cache is attended by ``indexed_attention.py``. One program attends
every query head of one key/value head (``GROUP = HEADS // KV_HEADS`` heads) of
one token over the positions of the token's selection row::

    o[t, i] = sum_n p_n * v[n, i // GROUP]
    p_n     = softmax_n(q[t, i] . k[n, i // GROUP] * scale)

over the entries ``n`` of ``selection[t]`` that are not negative.

Position ``n`` of the token's request lies at row ``n % PAGE`` of page
``page_table[rows[t], n // PAGE]`` of the ``[pages, PAGE, KV_HEADS,
HEAD_DIM]`` planes, views of the device arena whose pages lie ``page_stride``
elements apart and whose rows of a page are contiguous; a negative entry
names no position. A position whose table entry names no page (``u32::MAX``,
the arena's ``NO_PAGE``, which the i32 table reads as -1) is none either: it
is neither loaded nor weighed.

The cache keeps one F32 scale a page for its keys and one for its values
(``key_scales``, ``value_scales``, ``[pages]``): a row reads as its codes
times its page's scale.

The selection is visited in tiles of ``BLOCK_N`` entries with an online
softmax, as vLLM's sparse GQA kernel for this attention computes it
(``vllm/models/qwen4_exp/nvidia/ops/qsa.py``,
``_qsa_sparse_paged_gqa_splitk_kernel``):

- scores: one MMA of the group's queries in their element type (BF16 or
  FP16) by the tile's codes converted exactly into it (an E4M3 code is a BF16
  and an FP16 value), accumulated in FP32, then times ``scale`` and the page's
  key scale in base-2 units; FP32 queries multiply the codes in FP32
  (``input_precision="ieee"``);
- the running maximum, its rescale and the normaliser in FP32;
- the weighted sum: each FP32 probability times its page's value scale by the
  codes (exact in FP32), multiplied and accumulated in FP32 (vLLM rounds the
  probabilities to FP16 here; this kernel keeps them FP32).

The output is the sum over the normaliser, rounded once into the queries'
type; a head that names no position receives zeros.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch


@triton.jit
def _indexed_attention_scaled_kernel(
    query,
    key,
    value,
    key_scales,
    value_scales,
    page_table,
    rows,
    selection,
    out,
    max_pages,
    columns,
    page_stride,
    scale,
    HEADS: tl.constexpr,  # noqa: N803
    KV_HEADS: tl.constexpr,  # noqa: N803
    HEAD_DIM: tl.constexpr,  # noqa: N803
    DIM_PAD: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    STAGES: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Attend the query heads of key/value head ``program_id(0)`` of token
    ``program_id(1)``.

    ``query`` and ``out`` are ``[tokens, HEADS, HEAD_DIM]`` and ``selection``
    ``[tokens, columns]`` i32, contiguous; ``key`` and ``value`` ``[pages,
    PAGE, KV_HEADS, HEAD_DIM]`` E4M3 codes and ``key_scales`` and
    ``value_scales`` ``[pages]`` F32, each page's rows contiguous and the pages
    ``page_stride`` elements apart in both; ``page_table`` is ``[rows,
    max_pages]`` and ``rows`` ``[tokens]``. ``BLOCK_M`` is the group's heads
    padded to a power of two; ``STAGES`` the tiles the loop's loads run ahead.
    """  # noqa: D205
    dependent_launch.prologue(PDL)
    GROUP: tl.constexpr = HEADS // KV_HEADS  # noqa: N806
    LOG2E: tl.constexpr = 1.4426950408889634  # noqa: N806
    # Below every score a named position can take, and finite, so that a
    # maximum over nothing named yet rescales by exp2(0) rather than NaN.
    FLOOR: tl.constexpr = -1.0e20  # noqa: N806

    kv_head = tl.program_id(0)
    token = tl.program_id(1).to(tl.int64)
    row = tl.load(rows + token).to(tl.int64)

    heads = tl.arange(0, BLOCK_M)
    lanes = tl.arange(0, DIM_PAD)
    within = lanes < HEAD_DIM
    in_group = heads < GROUP
    head_rows = (token * HEADS + kv_head * GROUP + heads) * HEAD_DIM

    # The group's queries, `[BLOCK_M, DIM_PAD]`, in their element type.
    q = tl.load(
        query + head_rows[:, None] + lanes[None, :],
        mask=in_group[:, None] & within[None, :],
        other=0.0,
    )
    score_scale = scale * LOG2E

    running_max = tl.full([BLOCK_M], FLOOR, tl.float32)
    normaliser = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, DIM_PAD], tl.float32)
    entries = tl.arange(0, BLOCK_N)
    for start in tl.range(0, columns, BLOCK_N, num_stages=STAGES):
        column = start + entries
        position = tl.load(
            selection + token * columns + column,
            mask=column < columns,
            other=-1,
        )
        named = position >= 0
        page = tl.load(
            page_table + row * max_pages + position // PAGE, mask=named, other=0
        ).to(tl.int64)
        named = named & (page >= 0)
        page = tl.maximum(page, 0)
        cached = (
            page * page_stride
            + ((position % PAGE) * KV_HEADS + kv_head).to(tl.int64) * HEAD_DIM
        )

        # The tile's codes, `[DIM_PAD, BLOCK_N]`, converted exactly into the
        # queries' type, and the scores in base-2 units.
        keys = tl.load(
            key + cached[None, :] + lanes[:, None],
            mask=named[None, :] & within[:, None],
            other=0.0,
        )
        if query.dtype.element_ty == tl.float32:
            scores = tl.dot(q, keys.to(tl.float32), input_precision="ieee")
        else:
            scores = tl.dot(q, keys.to(q.dtype), out_dtype=tl.float32)
        key_scale = tl.load(key_scales + page, mask=named, other=0.0)
        scores = scores * (key_scale * score_scale)[None, :]
        scores = tl.where(named[None, :], scores, FLOOR)

        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        alpha = tl.math.exp2(running_max - next_max)
        probabilities = tl.where(
            named[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        normaliser = normaliser * alpha + tl.sum(probabilities, axis=1)
        running_max = next_max

        values = tl.load(
            value + cached[:, None] + lanes[None, :],
            mask=named[:, None] & within[None, :],
            other=0.0,
        )
        # Each probability carries its page's value scale; the weights and
        # the codes (exact in FP32) multiply in FP32.
        value_scale = tl.load(value_scales + page, mask=named, other=0.0)
        weights = probabilities * value_scale[None, :]
        accumulator = tl.dot(
            weights,
            values.to(tl.float32),
            acc=accumulator * alpha[:, None],
            input_precision="ieee",
        )

    inverse = tl.where(normaliser > 0.0, 1.0 / normaliser, 0.0)
    tl.store(
        out + head_rows[:, None] + lanes[None, :],
        (accumulator * inverse[:, None]).to(out.dtype.element_ty),
        mask=in_group[:, None] & within[None, :],
    )
