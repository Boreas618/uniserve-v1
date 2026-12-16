"""The scores of a request's index keys: the Triton program of ``index_scores``.

One program scores ``BLOCK`` columns of the score rows of ``TOKENS``
consecutive tokens::

    s[t, g] = sum_h relu(q[t, h] . key[g])        g < visible[t]
    s[t, g] = -inf                                otherwise

Column ``g`` is the request's index-key group ``g``, which lies at row
``g % GROUPS`` of page ``page_table[rows[t], g // GROUPS]`` of the
``[pages, GROUPS, WIDTH]`` keys, a view of the device arena whose pages lie
``page_stride`` elements apart and whose groups of a page are contiguous. A
group whose table entry names no page (``u32::MAX``, the arena's ``NO_PAGE``,
which the i32 table reads as -1) is not loaded and scores ``-inf``, as a group
past the visible ones does.

The tokens of one request read the same keys, so a program whose tokens all
belong to one row loads its block of keys once for all of them and scores
them with one product of ``[TOKENS * HEADS_PAD, WIDTH_PAD]`` queries by the
keys; a program whose tokens span rows (a request boundary inside the tile)
scores each token against its own row's keys. A program whose columns all lie
past its tokens' visible groups stores ``-inf`` alone, so a row costs what its
request holds rather than the whole table its page table could address.

The products are MMAs of the queries' and keys' element type (BF16)
accumulated in FP32, the rectification and the sum over the heads FP32, as
vLLM's prompt logits kernel for this indexer computes them
(``vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py``,
``_qsa_mqa_paged_prefill_kernel``: ``tl.dot(keys, query, out_dtype=fp32)``);
FP32 queries and keys multiply in FP32 (``input_precision="ieee"``). The heads
and the width are padded to powers of two, the padding loaded as zeros, whose
rectified products are zero.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch


@triton.jit
def _product(queries, keys, IEEE: tl.constexpr):  # noqa: N803
    """``queries @ keys.T`` in FP32: an MMA accumulated in FP32."""
    if IEEE:
        return tl.dot(
            queries.to(tl.float32),
            tl.trans(keys.to(tl.float32)),
            input_precision="ieee",
        )
    return tl.dot(queries, tl.trans(keys), out_dtype=tl.float32)


@triton.jit
def _keys(
    keys,
    page_table,
    row,
    max_pages,
    page_stride,
    column,
    live,
    lanes,
    within,
    GROUPS: tl.constexpr,  # noqa: N803
    WIDTH: tl.constexpr,  # noqa: N803
):
    """The keys of ``column`` of table row ``row`` and the columns loaded.

    The keys are ``[BLOCK, WIDTH_PAD]``, zeros where a column is not live or
    names no page.
    """
    page = tl.load(
        page_table + row * max_pages + column // GROUPS, mask=live, other=0
    ).to(tl.int64)
    live = live & (page >= 0)
    page = tl.maximum(page, 0)
    key_rows = page * page_stride + (column % GROUPS) * WIDTH
    key = tl.load(
        keys + key_rows[:, None] + lanes[None, :],
        mask=live[:, None] & within[None, :],
        other=0.0,
    )
    return key, live


@triton.jit
def _index_scores_kernel(
    query,
    keys,
    page_table,
    rows,
    visible,
    out,
    tokens,
    max_pages,
    page_stride,
    HEADS: tl.constexpr,  # noqa: N803
    HEADS_PAD: tl.constexpr,  # noqa: N803
    WIDTH: tl.constexpr,  # noqa: N803
    WIDTH_PAD: tl.constexpr,  # noqa: N803
    GROUPS: tl.constexpr,  # noqa: N803
    TOKENS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    IEEE: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Score one block of columns of one tile of tokens.

    ``query`` is ``[tokens, HEADS, WIDTH]``, contiguous, and ``keys``
    ``[pages, GROUPS, WIDTH]``, each page's groups contiguous and the pages
    ``page_stride`` elements apart; ``page_table`` is ``[rows, max_pages]``,
    ``rows`` and ``visible`` ``[tokens]``; ``out`` is the contiguous
    ``[tokens, max_pages * GROUPS]`` FP32 score rows.
    """
    dependent_launch.prologue(PDL)
    block = tl.program_id(0)
    first = tl.program_id(1).to(tl.int64) * TOKENS
    columns = max_pages * GROUPS

    column = block * BLOCK + tl.arange(0, BLOCK)
    inside = column < columns
    members = first + tl.arange(0, TOKENS)
    present = members < tokens
    seen = tl.load(visible + members, mask=present, other=0)
    member_rows = tl.load(rows + members, mask=present, other=-1)
    head_row = tl.load(rows + first)
    shared = (
        tl.max(tl.where(present & (member_rows != head_row), 1, 0), axis=0) == 0
    )

    lanes = tl.arange(0, WIDTH_PAD)
    within = lanes < WIDTH
    outputs = out + members[:, None] * columns + column[None, :]
    stored = present[:, None] & inside[None, :]
    scores = tl.full([TOKENS, BLOCK], float("-inf"), tl.float32)

    if block * BLOCK < tl.max(seen, axis=0):
        if shared:
            # One row's keys for every token of the tile: the products
            # `[TOKENS * HEADS_PAD, BLOCK]`, rectified and summed over each
            # token's heads.
            live = inside & (column < tl.max(seen, axis=0))
            key, live = _keys(
                keys,
                page_table,
                head_row.to(tl.int64),
                max_pages,
                page_stride,
                column,
                live,
                lanes,
                within,
                GROUPS,
                WIDTH,
            )
            m = tl.arange(0, TOKENS * HEADS_PAD)
            member = first + m // HEADS_PAD
            head = m % HEADS_PAD
            queries = tl.load(
                query
                + member[:, None] * HEADS * WIDTH
                + head[:, None] * WIDTH
                + lanes[None, :],
                mask=(member[:, None] < tokens)
                & (head[:, None] < HEADS)
                & within[None, :],
                other=0.0,
            )
            products = _product(queries, key, IEEE)
            products = tl.reshape(
                tl.maximum(products, 0.0), (TOKENS, HEADS_PAD, BLOCK)
            )
            summed = tl.sum(products, axis=1)
            scores = tl.where(
                live[None, :] & (column[None, :] < seen[:, None]),
                summed,
                scores,
            )
            tl.store(outputs, scores, mask=stored)
        else:
            # A request boundary inside the tile: each token against its own
            # row's keys. Each token's block is stored once, by one store: a
            # second store of other threads' lanes to the same columns would
            # race the first.
            # A product's tile takes at least sixteen rows: the heads padded
            # to them.
            HEAD_ROWS: tl.constexpr = max(16, HEADS_PAD)  # noqa: N806
            heads = tl.arange(0, HEAD_ROWS)
            for index in range(TOKENS):
                token = first + index
                if token < tokens:
                    count = tl.load(visible + token)
                    if block * BLOCK >= count:
                        tl.store(
                            out + token * columns + column,
                            tl.full([BLOCK], float("-inf"), tl.float32),
                            mask=inside,
                        )
                    else:
                        row = tl.load(rows + token).to(tl.int64)
                        live = inside & (column < count)
                        key, live = _keys(
                            keys,
                            page_table,
                            row,
                            max_pages,
                            page_stride,
                            column,
                            live,
                            lanes,
                            within,
                            GROUPS,
                            WIDTH,
                        )
                        queries = tl.load(
                            query
                            + token * HEADS * WIDTH
                            + heads[:, None] * WIDTH
                            + lanes[None, :],
                            mask=(heads[:, None] < HEADS) & within[None, :],
                            other=0.0,
                        )
                        products = _product(queries, key, IEEE)
                        summed = tl.sum(tl.maximum(products, 0.0), axis=0)
                        tl.store(
                            out + token * columns + column,
                            tl.where(live, summed, float("-inf")),
                            mask=inside,
                        )
    else:
        tl.store(outputs, scores, mask=stored)
