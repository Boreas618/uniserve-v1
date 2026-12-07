"""Paged K/V scatter: the Triton source of the ``kv_write`` operator.

One program writes one tile of one token's cache row into the page the scheduler
assigned it, and raises the page's initialization flag on the tile that starts
the row. A slot of ``-1`` writes nothing and initializes nothing, and neither
does a slot past the cache's ``pages`` pages, which lies outside the device
arena the cache is a view of.

The cache may hold another dense type than the keys (BF16 keys into an FP16
cache, FP32 keys into a BF16 one): each element is rounded once into the
cache's type, to nearest even, in the store itself, so a cache of the keys' own
type receives them unchanged and a narrower one costs no pass of its own.

The kernel body imports nothing but Triton: the operand checks, the slot
computation and the torch types stay with the operator's Rust side.

``_own_slots_kernel`` is the base's check of slots a caller states itself
rather than the lent ones the base computed: it keeps a token's slot only
where the row's table gives that token's position that slot in a block the
step may write, so a writer writes no other request's block, no shared block
and nothing outside the rows' tables, whatever slots it was handed.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch

#: Largest finite FP8 E4M3 magnitude used for unit-scale FP8 cache writes.
E4M3_MAX = tl.constexpr(448.0)


@triton.jit(
    do_not_specialize=[
        "tokens",
        "key_row_stride",
        "value_row_stride",
        "page",
        "pages",
        "page_stride",
        "heads",
        "head_dim",
    ]
)
def _kv_write_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    key_initialized_ptr,
    value_initialized_ptr,
    key_scale_ptr,
    value_scale_ptr,
    tokens,
    key_row_stride,
    value_row_stride,
    page,
    pages,
    page_stride,
    heads,
    head_dim,
    TILE: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
    UNIT_FP8: tl.constexpr = False,  # noqa: N803
):
    """Scatter one tile of one token's keys and values into its page.

    ``key`` and ``value`` are ``[tokens, heads, head_dim]`` with token strides
    ``key_row_stride`` and ``value_row_stride`` (contiguous within each token's
    ``heads · head_dim`` slice), the caches ``[pages, page, heads, head_dim]``
    with ``page_stride`` elements between two pages and each page's rows
    contiguous: views of the device arena, where one page of a layer holds its
    keys and then its values, so the two caches share the stride and differ
    by the keys' part of a page. ``slots`` is the flat ``page · page_size +
    offset`` of each token (``-1`` skips it) and the flags u8, one byte per
    page. When ``UNIT_FP8`` is true, values are clamped to ``[-448, 448]``,
    rounded to E4M3 at unit scale, and ``key_scale_ptr`` / ``value_scale_ptr``
    receive ``1.0`` before the initialization flags are raised so any reader
    that multiplies by per-page scales sees unit scale. Grid:
    ``[tokens, ceil(heads · head_dim / TILE), 1]``.
    """
    dependent_launch.prologue(PDL)

    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if (slot < 0) | (slot >= pages.to(tl.int64) * page):
        return

    row = heads * head_dim
    page_of = slot // page
    offset_of = slot % page

    tile = tl.program_id(1).to(tl.int64)
    columns = tile * TILE + tl.arange(0, TILE)
    mask = columns < row

    key_source = token * key_row_stride + columns
    value_source = token * value_row_stride + columns
    # The page is a [page, heads, head_dim] block of the cache, `page_stride`
    # elements from the one before; the token's offset inside it picks the row.
    target = page_of * page_stride.to(tl.int64) + offset_of * row + columns
    # One rounding into the cache's element type, Triton's default for a
    # narrowing cast: to nearest even. For unit-scale FP8 E4M3, clamp to the
    # largest finite magnitude before rounding so finite inputs never become
    # NaN in float8_e4m3fn.
    k = tl.load(key_ptr + key_source, mask=mask)
    v = tl.load(value_ptr + value_source, mask=mask)
    if UNIT_FP8:
        k = tl.clamp(k.to(tl.float32), -E4M3_MAX, E4M3_MAX).to(
            key_cache_ptr.dtype.element_ty, fp_downcast_rounding="rtne"
        )
        v = tl.clamp(v.to(tl.float32), -E4M3_MAX, E4M3_MAX).to(
            value_cache_ptr.dtype.element_ty, fp_downcast_rounding="rtne"
        )
    else:
        k = k.to(key_cache_ptr.dtype.element_ty)
        v = v.to(value_cache_ptr.dtype.element_ty)
    tl.store(key_cache_ptr + target, k, mask=mask)
    tl.store(value_cache_ptr + target, v, mask=mask)

    # The first tile of a row records unit scales (when writing FP8) and then
    # raises both flags: the owner of a page zeroes only the storage it
    # created, so a reader waits for this mark.
    if tile == 0:
        if UNIT_FP8:
            tl.store(key_scale_ptr + page_of, 1.0)
            tl.store(value_scale_ptr + page_of, 1.0)
        tl.store(key_initialized_ptr + page_of, 1)
        tl.store(value_initialized_ptr + page_of, 1)


#: A page-table entry that names no page: ``u32::MAX``.
NO_PAGE = tl.constexpr(0xFFFFFFFF)
#: A cache slot that names no entry: ``-1``.
NO_SLOT = tl.constexpr(-1)


@triton.jit(do_not_specialize=["tokens", "rows", "width", "page", "steps"])
def _own_slots_kernel(
    slots_ptr,
    tables_ptr,
    writable_ptr,
    offsets_ptr,
    lengths_ptr,
    queries_ptr,
    owned_ptr,
    tokens,
    rows,
    width,
    page,
    steps,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """Keep each stated slot where it is its token's own, else ``NO_SLOT``.

    ``owned[t] = slots[t]`` where the slot is token ``t``'s own. A writer
    whose caller states the tokens' slots itself (a drafter's chain step, a
    model that computes its slots on the device) writes through this copy,
    so the base's tables decide what it writes, not the caller. Token
    ``t`` lies in row ``r``, the last whose span begins at or before it
    (``offsets[r] <= t``, found by bisection in ``steps`` halvings), as its
    ``q = t - offsets[r]``-th query; it is the row's query at cache position
    ``p = lengths[r] - queries[r] + q``, and its own slot is the one the row's
    table gives that position, ``tables[r, p / page] · page + p % page``,
    where the entry names a page and its writable bit
    (``writable[r, p / page]``) is set. A slot that is not that one, a token
    past its row's queries, and a position past the table write nothing.

    ``tables`` and ``writable`` are ``[rows, width]`` U32, ``offsets``
    ``[rows + 1]``, ``lengths`` and ``queries`` ``[rows]``, ``slots`` and
    ``owned`` ``[tokens]`` I64. Grid: ``[ceil(tokens / BLOCK), 1, 1]``.
    """
    dependent_launch.prologue(PDL)
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = t < tokens
    slot = tl.load(slots_ptr + t, mask=inside, other=NO_SLOT).to(tl.int64)

    # The last row whose span begins at or before the token: `low` keeps a
    # row that begins at or before it, `high` bounds the rows that may.
    low = tl.zeros([BLOCK], dtype=tl.int64)
    high = tl.zeros([BLOCK], dtype=tl.int64) + (rows - 1)
    for _ in range(steps):
        middle = (low + high + 1) // 2
        begins = tl.load(offsets_ptr + middle, mask=inside, other=0)
        begins = begins.to(tl.int64)
        before = begins <= t
        low = tl.where(before & (middle <= high), middle, low)
        high = tl.where(before, high, middle - 1)
    row = low

    start = tl.load(offsets_ptr + row, mask=inside, other=0).to(tl.int64)
    queries = tl.load(queries_ptr + row, mask=inside, other=0).to(tl.int64)
    length = tl.load(lengths_ptr + row, mask=inside, other=0).to(tl.int64)
    query = t - start
    position = length - queries + query
    column = position // page
    held = (
        inside
        & (slot >= 0)
        & (query >= 0)
        & (query < queries)
        & (position >= 0)
        & (column < width)
    )

    at = row * width + tl.where(held, column, 0)
    entry = tl.load(tables_ptr + at, mask=held, other=NO_PAGE).to(tl.int64)
    allowed = tl.load(writable_ptr + at, mask=held, other=0)
    own = entry * page + position % page
    held = held & (entry != NO_PAGE) & (allowed != 0) & (slot == own)
    tl.store(
        owned_ptr + t, tl.where(held, slot, NO_SLOT).to(tl.int64), mask=inside
    )
