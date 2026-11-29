"""The scores of a request's index keys: the Triton program of ``index_scores``.

One program scores ``BLOCK`` columns of one token's score row::

    s[t, g] = sum_h relu(q[t, h] . key[g])        g < visible[t]
    s[t, g] = -inf                                otherwise

Column ``g`` is the request's index-key group ``g``, which lies at row
``g % GROUPS`` of page ``page_table[rows[t], g // GROUPS]`` of the
``[pages, GROUPS, WIDTH]`` keys, a view of the device arena whose pages lie
``page_stride`` elements apart and whose groups of a page are contiguous. A
program whose columns all lie past the token's visible groups stores ``-inf``
alone, so a row costs what its request holds rather than the whole table its
page table could address. A group whose table entry names no page
(``u32::MAX``, the arena's ``NO_PAGE``, which the i32 table reads as -1) is not
loaded and scores ``-inf``, as a group past the visible ones does.

The scores are ranked and never rounded: the products, the rectification and
the sum over the heads are FP32 (``input_precision="ieee"``), whatever the
element type of the queries and the keys. The heads and the width are padded
to the powers of two the product's tiles take (``HEADS_PAD``, ``WIDTH_PAD``,
at least sixteen), the padding loaded as zeros, whose rectified products are
zero.
"""

import triton
import triton.language as tl


@triton.jit
def _index_scores_kernel(
    query,
    keys,
    page_table,
    rows,
    visible,
    out,
    max_pages,
    page_stride,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Score one block of one token's columns.

    ``query`` is ``[tokens, HEADS, WIDTH]``, contiguous, and ``keys``
    ``[pages, GROUPS, WIDTH]``, each page's groups contiguous and the pages
    ``page_stride`` elements apart; ``page_table`` is ``[rows, max_pages]``,
    ``rows`` and ``visible`` ``[tokens]``; ``out`` is the contiguous
    ``[tokens, max_pages * GROUPS]`` FP32 score rows.
    """
    block = tl.program_id(0)
    token = tl.program_id(1).to(tl.int64)
    columns = max_pages * GROUPS

    column = block * BLOCK + tl.arange(0, BLOCK)
    inside = column < columns
    seen = tl.load(visible + token)
    live = inside & (column < seen)

    scores = tl.full([BLOCK], float("-inf"), tl.float32)
    if block * BLOCK < seen:
        row = tl.load(rows + token).to(tl.int64)
        page = tl.load(
            page_table + row * max_pages + column // GROUPS, mask=live, other=0
        ).to(tl.int64)
        live = live & (page >= 0)
        page = tl.maximum(page, 0)
        lanes = tl.arange(0, WIDTH_PAD)
        within = lanes < WIDTH

        # The keys of the block's groups, `[BLOCK, WIDTH_PAD]`.
        key_rows = page * page_stride + (column % GROUPS) * WIDTH
        key = tl.load(
            keys + key_rows[:, None] + lanes[None, :],
            mask=live[:, None] & within[None, :],
            other=0.0,
        ).to(tl.float32)

        # The token's index heads, `[HEADS_PAD, WIDTH_PAD]`.
        heads = tl.arange(0, HEADS_PAD)
        queries = tl.load(
            query
            + token * HEADS * WIDTH
            + heads[:, None] * WIDTH
            + lanes[None, :],
            mask=(heads[:, None] < HEADS) & within[None, :],
            other=0.0,
        ).to(tl.float32)

        products = tl.dot(queries, tl.trans(key), input_precision="ieee")
        summed = tl.sum(tl.maximum(products, 0.0), axis=0)
        scores = tl.where(live, summed, scores)

    tl.store(out + token * columns + column, scores, mask=inside)
