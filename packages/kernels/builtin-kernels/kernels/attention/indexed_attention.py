"""Attention over the tokens a selection names.

The Triton program of ``indexed_attention``. One program attends one query
head of one token over the positions of the token's selection row::

    o[t, i] = sum_n p_n * v[n, i // GROUP]
    p_n     = softmax_n(q[t, i] . k[n, i // GROUP] * scale)

over the entries ``n`` of ``selection[t]`` that are not negative.

Position ``n`` of the token's request lies at row ``n % PAGE`` of page
``page_table[rows[t], n // PAGE]`` of the ``[pages, PAGE, KV_HEADS,
HEAD_DIM]`` planes, views of the device arena whose pages lie ``page_stride``
elements apart and whose rows of a page are contiguous; a negative entry
names no position. A position whose table entry names no page (`u32::MAX`, the
arena's `NO_PAGE`, which the i32 table reads as -1) is none either: it is
neither loaded nor weighed.

An E4M3 cache (``SCALED``) keeps one F32 scale a page for its keys and one for
its values (``key_scales``, ``value_scales``, ``[pages]``): a row reads as its
codes times its page's scale.

The scores, the softmax and the sum are FP32. Each probability is rounded
into the values' element type before it multiplies its value, as the
operator states (an E4M3 cache's probabilities stay FP32: its values are its
codes times a scale, whose type no probability is rounded into), and that needs
the normalized probability: the program visits the selection twice, once for
the scores' maximum and normaliser and once for the weighted sum, reading the
keys again. A row that names no position writes zeros.
"""

import triton
import triton.language as tl


@triton.jit
def _scores(
    query,
    key,
    key_scales,
    page_table,
    selection,
    row,
    token,
    start,
    columns,
    max_pages,
    page_stride,
    scale,
    kv_head,
    lanes,
    KV_HEADS: tl.constexpr,  # noqa: N803
    HEAD_DIM: tl.constexpr,  # noqa: N803
    PAGE: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    SCALED: tl.constexpr,  # noqa: N803
):
    """The scores of ``BLOCK_N`` selection columns from ``start``, ``-inf``
    where a column names no position, the cache rows of those positions and
    their pages.
    """  # noqa: D205
    column = start + tl.arange(0, BLOCK_N)
    position = tl.load(
        selection + token * columns + column, mask=column < columns, other=-1
    )
    named = position >= 0
    page = tl.load(
        page_table + row * max_pages + position // PAGE, mask=named, other=0
    ).to(tl.int64)
    named = named & (page >= 0)
    page = tl.maximum(page, 0)
    rows = (
        page * page_stride
        + ((position % PAGE) * KV_HEADS + kv_head).to(tl.int64) * HEAD_DIM
    )

    keys = tl.load(
        key + rows[:, None] + lanes[None, :],
        mask=named[:, None] & (lanes[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)
    if SCALED:
        keys = keys * tl.load(key_scales + page, mask=named, other=0.0)[:, None]
    scores = tl.sum(keys * query[None, :], axis=1) * scale
    return tl.where(named, scores, float("-inf")), named, rows, page


@triton.jit
def _indexed_attention_kernel(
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
    PAGE: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
    SCALED: tl.constexpr,  # noqa: N803
):
    """Attend query head ``program_id(0)`` of token ``program_id(1)``.

    ``query`` and ``out`` are ``[tokens, HEADS, HEAD_DIM]`` and ``selection``
    ``[tokens, columns]`` i32, contiguous; ``key`` and ``value`` ``[pages,
    PAGE, KV_HEADS, HEAD_DIM]``, each page's rows contiguous and the pages
    ``page_stride`` elements apart in both; ``page_table`` is ``[rows,
    max_pages]`` and ``rows`` ``[tokens]``.
    """
    head = tl.program_id(0)
    token = tl.program_id(1).to(tl.int64)
    kv_head = head // (HEADS // KV_HEADS)
    row = tl.load(rows + token).to(tl.int64)

    lanes = tl.arange(0, DIM_PAD)
    within = lanes < HEAD_DIM
    head_row = (token * HEADS + head) * HEAD_DIM
    q = tl.load(query + head_row + lanes, mask=within, other=0.0).to(tl.float32)

    # The scores' maximum and normaliser, online.
    running_max = tl.full([], float("-inf"), tl.float32)
    normaliser = tl.full([], 0.0, tl.float32)
    for start in range(0, columns, BLOCK_N):
        scores, named, _, _ = _scores(
            q,
            key,
            key_scales,
            page_table,
            selection,
            row,
            token,
            start,
            columns,
            max_pages,
            page_stride,
            scale,
            kv_head,
            lanes,
            KV_HEADS,
            HEAD_DIM,
            PAGE,
            BLOCK_N,
            SCALED,
        )
        block_max = tl.max(scores, axis=0)
        new_max = tl.maximum(running_max, block_max)
        # Nothing named yet leaves both maxima at -inf, whose difference is
        # not a number; the normaliser is then zero and stays zero.
        rescale = tl.where(
            new_max == float("-inf"), 1.0, tl.exp(running_max - new_max)
        )
        weights = tl.where(named, tl.exp(scores - new_max), 0.0)
        normaliser = normaliser * rescale + tl.sum(weights, axis=0)
        running_max = new_max

    # The weighted sum, each normalized probability rounded into the values'
    # type before its product.
    inverse = tl.where(normaliser > 0.0, 1.0 / normaliser, 0.0)
    accumulator = tl.zeros([DIM_PAD], tl.float32)
    for start in range(0, columns, BLOCK_N):
        scores, named, cached, page = _scores(
            q,
            key,
            key_scales,
            page_table,
            selection,
            row,
            token,
            start,
            columns,
            max_pages,
            page_stride,
            scale,
            kv_head,
            lanes,
            KV_HEADS,
            HEAD_DIM,
            PAGE,
            BLOCK_N,
            SCALED,
        )
        weights = tl.where(named, tl.exp(scores - running_max) * inverse, 0.0)
        if SCALED:
            scales = tl.load(value_scales + page, mask=named, other=0.0)
            weights = weights * scales
        else:
            weights = weights.to(value.dtype.element_ty).to(tl.float32)
        values = tl.load(
            value + cached[:, None] + lanes[None, :],
            mask=named[:, None] & within[None, :],
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.sum(weights[:, None] * values, axis=0)

    tl.store(
        out + head_row + lanes,
        accumulator.to(out.dtype.element_ty),
        mask=within,
    )
