"""The paged attention's Triton programs, which read a page of any cache type.

The operator is `layers::ops::PagedAttention`; its kernel, which computes these
programs' constants from the pages the base lends (`hlse::context::pages`)
and refuses what they do not compute, is `attention.rs` of the built-in
kernels. These programs serve the caches trtllm-gen's kernels do not read: a page of `E4M3` bytes
with **one f32 scale for the whole page** (`QUANTIZED`), and a dense page (BF16,
F16 or F32) of another type than the queries, such as a BF16 model's FP16 cache,
which has no scale and whose scale pointers are null and never read.

Both programs compute the operator's attention over the decoded page,
`x = f32(element) * s` with `s = key_scale[page]` (or the value plane's own) for
a quantized page and `x = f32(element)` for a dense one:
`Q · Kᵀ · softmax_scale`, an online softmax and the `P · V` sum, accumulated in
f32 and rounded once into the output's type. **Nothing is written back**: the
page stays E4M3 and the next step decodes it again. Three things neither program
may do, each of them a wrong number rather than a crash:

* re-quantize a decoded value (a read that changes the cache);
* round a decoded key or value, or a query, through a type that does not hold
  it, which would add an error the operator's tolerance does not claim;
* accumulate in E4M3 or in a 16-bit type — the accumulators are f32 whatever the
  page holds.

**Decode** is one program per (query row, query head): it visits the row's pages
once, carrying a running maximum, a running normaliser and a `[HEAD_DIM]`
accumulator, and decodes each element as `f32(byte) * s` before its product. The
key-value head is the query head divided by the group, so a call whose `q_heads`
is not a whole multiple of `kv_heads` is the launch's refusal, not this
program's rounding.

**Prefill** is one program per tile of `BLOCK_Q` consecutive query tokens of one
batch row and one key-value head, holding the `GROUP` query heads that share it:
a `[BLOCK_Q · GROUP_PAD, HEAD_DIM]` query tile whose row `m` is token
`m // GROUP_PAD` and head `m % GROUP_PAD` of the group (`GROUP_PAD` is the group
rounded up to a power of two; its extra rows are masked). It traverses the row's
keys `TILE` at a time up to the last key its last query sees, finds each key's
page in the row's table, and multiplies each key tile once against the whole
query tile, as FlashAttention does. `_paged_attention_prefill_kernel` states how
a tile finds its row and what its products round.

A key a query does not see contributes nothing. A slot past a row's length was
written by an earlier request or never, and an FP16 cache of a BF16 model holds
an infinity where such a value overflowed FP16: decode replaces a hidden lane's
value by zero before the product (`0 · inf` is NaN), and prefill never loads a
key past the last one its tile sees.

A sliding-window call (`WINDOW`, a compile-time count; zero for none) shows a
query at position `p` the keys `p - WINDOW + 1 .. p` alone, as Hugging Face's
sliding mask does. Both programs start their traversal at the earliest key a
program's queries see rather than at key zero, so the window bounds what they
read as well as what they weigh: the context of such a layer releases the
blocks wholly before the window, and their entries name no page.

A key whose table entry names no page is no key. The tables are read as i32,
in which the entry that names none (`u32::MAX`, the device arena's `NO_PAGE`)
is -1: a row whose stated keys run past the pages its table names (a padding
row, which names none, under a warm-up's idle columns) has no element there to
read, and its address would lie before the arena. Neither program dereferences
such an entry: its keys and values are not loaded, and they score `-inf`, so a
query that sees no named key writes zero.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch

#: The most (query token, query head) pairs one prefill program holds, its
#: `BLOCK_Q · GROUP_PAD`, and the most elements its query tile holds, which
#: lowers the pairs for a wide head (sixty-four at a head of 256, thirty-two at
#: 512) so that the tile, its accumulator and the key tile fit one
#: multiprocessor without spilling. A module records the `BLOCK_Q` they make
#: among its compile-time definitions, from which the operator's launch counts
#: the grid.
TILE_ROWS = 128
TILE_ELEMENTS = 16384

#: The key tile's elements, `TILE · HEAD_DIM`: sixty-four keys of a head of 128,
#: thirty-two of a head of 256, sixteen of 512, so that the tile, its pipelined
#: successor and the tensor-memory accumulators fit one multiprocessor whatever
#: the head.
KEY_TILE_ELEMENTS = 8192

#: The prefill program's compile options: eight warps over its
#: `[TILE_ROWS, head_dim]` query tile, and two software-pipelining stages, the
#: next key tile's loads in flight during this one's products.
PREFILL_OPTIONS = {"num_warps": 8, "num_stages": 2}

#: The (query, cache) element types, by `ops::abi`'s names of them, whose
#: values one 16-bit type holds exactly, so that the
#: tensor cores multiply them exactly: an E4M3 value has four significant bits
#: and an exponent in `[-9, 8]`, so BF16 and F16 both hold it, and a BF16 cache
#: is the BF16 query's own type. Any other pair is multiplied on the CUDA cores
#: in f32, one key at a time.
TENSOR_CORE_PAIRS = {("bf16", "f8e4m3"), ("bf16", "bf16"), ("f16", "f8e4m3")}


def prefill_tiles(q_heads, kv_heads, head_dim):
    """The prefill program's tile constexprs.

    ``BLOCK_Q`` is the query tokens one program holds: the tile's pairs
    (``TILE_ROWS``, fewer for a wide head, at least sixteen) divided among
    ``GROUP_PAD``, the head group ``q_heads // kv_heads`` rounded up to a power
    of two (a tile's row count must be one), and one token when the group is
    wider. ``TILE`` is the keys one iteration reads.
    """
    group_pad = triton.next_power_of_2(q_heads // kv_heads)
    rows = max(16, min(TILE_ROWS, TILE_ELEMENTS // head_dim))
    return {
        "BLOCK_Q": max(1, rows // group_pad),
        "GROUP_PAD": group_pad,
        "TILE": max(16, KEY_TILE_ELEMENTS // head_dim),
    }


def prefill_products(query, plane):
    """The prefill program's product constexprs for a query and cache type.

    The types are named as `ops::abi` names them.

    ``TENSOR_CORES`` multiplies on the tensor cores (`TENSOR_CORE_PAIRS`), with
    the scores in F16 for F16 queries (``F16_SCORES``) and in BF16 otherwise.
    """
    return {
        "TENSOR_CORES": (query, plane) in TENSOR_CORE_PAIRS,
        "F16_SCORES": query == "f16",
    }


@triton.jit
def _paged_attention_decode_kernel(
    out_ptr,
    query_ptr,
    key_ptr,
    value_ptr,
    key_scale_ptr,
    value_scale_ptr,
    page_table_ptr,
    seq_lens_ptr,
    q_stride_tokens,
    q_stride_heads,
    q_stride_dim,
    k_stride_pages,
    k_stride_tokens,
    k_stride_heads,
    k_stride_dim,
    v_stride_pages,
    v_stride_tokens,
    v_stride_heads,
    v_stride_dim,
    o_stride_tokens,
    o_stride_heads,
    o_stride_dim,
    max_pages,
    page_size,
    softmax_scale,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    QUANTIZED: tl.constexpr,
    OUT_BF16: tl.constexpr,
    WINDOW: tl.constexpr,
    PDL: tl.constexpr,  # noqa: N803
):
    dependent_launch.prologue(PDL)
    row = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // GROUP
    dims = tl.arange(0, HEAD_DIM)
    lanes = tl.arange(0, PAGE)

    query = tl.load(
        query_ptr
        + row * q_stride_tokens
        + head * q_stride_heads
        + dims * q_stride_dim
    ).to(tl.float32)

    seq_len = tl.load(seq_lens_ptr + row)
    pages = tl.cdiv(seq_len, PAGE)
    out_offsets = (
        out_ptr
        + row * o_stride_tokens
        + head * o_stride_heads
        + dims * o_stride_dim
    )
    # A row with no keys is a padded row of a bucket wider than its batch, and
    # it is a **valid token whose output is discarded** - not a row with no
    # route: the capture runs the router over every token the bucket holds, so
    # this row's result is read by the MoE block whether or not anyone serves
    # it. `0/0` would hand that block a NaN, and a NaN picks an expert from no
    # number and hands the sort an index nothing can serve, which faults one
    # kernel later. The inert value is written instead, so the route the padding
    # produces is a route of the right arity.
    if seq_len == 0:
        padded = (
            tl.zeros((HEAD_DIM,), tl.bfloat16)
            if OUT_BF16
            else tl.zeros((HEAD_DIM,), tl.float32)
        )
        tl.store(out_offsets, padded)
        return

    running_max = tl.full((), float("-inf"), tl.float32)
    running_sum = tl.zeros((), tl.float32)
    accumulator = tl.zeros((HEAD_DIM,), tl.float32)

    # The row's one query is its last key, `seq_len - 1`; a window sees the
    # keys from `seq_len - WINDOW`, and the pages wholly before that key are
    # never read (the context may have released them).
    if WINDOW > 0:
        first_key = tl.maximum(seq_len - WINDOW, 0)
    else:
        first_key = 0
    for index in range(first_key // PAGE, pages):
        page = tl.load(page_table_ptr + row * max_pages + index).to(tl.int64)
        # An entry that names no page reads -1: none of its lanes is a key.
        named = page >= 0
        page = tl.maximum(page, 0)
        key_offsets = (
            key_ptr
            + page * k_stride_pages
            + lanes[:, None] * k_stride_tokens
            + kv_head * k_stride_heads
            + dims[None, :] * k_stride_dim
        )
        value_offsets = (
            value_ptr
            + page * v_stride_pages
            + lanes[:, None] * v_stride_tokens
            + kv_head * v_stride_heads
            + dims[None, :] * v_stride_dim
        )
        keys = tl.load(key_offsets, mask=named, other=0.0)
        values = tl.load(value_offsets, mask=named, other=0.0)
        if QUANTIZED:
            # One multiply per element, in f32, and the decoded value is never
            # written back.
            key_scale = tl.load(key_scale_ptr + page, mask=named, other=0.0)
            value_scale = tl.load(value_scale_ptr + page, mask=named, other=0.0)
            keys = keys.to(tl.float32) * key_scale
            values = values.to(tl.float32) * value_scale
        else:
            keys = keys.to(tl.float32)
            values = values.to(tl.float32)

        scores = tl.sum(keys * query[None, :], axis=1) * softmax_scale
        # The last page is partial: the keys past the row's length are not
        # attended to, and a masked score cannot win the maximum or the
        # normaliser. Their values are zeroed, so a stale non-finite value meets
        # a zero weight as zero rather than as NaN.
        live = (lanes < seq_len - index * PAGE) & named
        if WINDOW > 0:
            # The first page read may begin before the window.
            live = live & (lanes >= first_key - index * PAGE)
        scores = tl.where(live, scores, float("-inf"))
        values = tl.where(live[:, None], values, 0.0)

        page_max = tl.max(scores, axis=0)
        new_max = tl.maximum(running_max, page_max)
        # While no named key was seen the maximum stays `-inf`; shifting by
        # zero keeps the weights `exp(-inf) = 0` rather than NaN.
        shift = tl.where(new_max == float("-inf"), 0.0, new_max)
        weights = tl.exp(scores - shift)
        correction = tl.exp(running_max - shift)
        running_sum = running_sum * correction + tl.sum(weights, axis=0)
        accumulator = accumulator * correction + tl.sum(
            weights[:, None] * values, axis=0
        )
        running_max = new_max

    # A row whose keys name no page has a zero normaliser: it writes zero.
    result = accumulator / tl.where(running_sum > 0.0, running_sum, 1.0)
    if OUT_BF16:
        tl.store(out_offsets, result.to(tl.bfloat16))
    else:
        tl.store(out_offsets, result)


@triton.jit
def _first_token(cum_seq_lens_q_ptr, row, max_q_len, packed):
    """The first query token of `row`.

    Its packed offset, or `row * max_q_len` in an unpacked batch.
    """
    if packed != 0:
        first = tl.load(cum_seq_lens_q_ptr + row)
    else:
        first = row * max_q_len
    return first


@triton.jit
def _first_tile(
    cum_seq_lens_q_ptr, row, max_q_len, packed, BLOCK_Q: tl.constexpr
):
    """The number of `row`'s first query tile.

    Row `r` starts at tile `first(r) // BLOCK_Q + r`. Between two rows' starts
    lie `first(r + 1) // BLOCK_Q - first(r) // BLOCK_Q + 1` numbers, at least
    the `ceil(length / BLOCK_Q)` tiles row `r` needs (its surplus tiles find no
    query and return), and the starts strictly increase with `r`, so a tile's
    row is found by bisection. Row `rows` is the padding past the last row's
    end, whose tiles write zeros.
    """
    return (
        _first_token(cum_seq_lens_q_ptr, row, max_q_len, packed) // BLOCK_Q
        + row
    )


@triton.jit
def _tile_row(
    cum_seq_lens_q_ptr, tile, rows, max_q_len, packed, BLOCK_Q: tl.constexpr
):
    """The last row in `[0, rows]` whose first tile is at most `tile`, or -1."""
    low: tl.int32 = 0
    high = rows + 1
    while low < high:
        middle = (low + high) // 2
        if (
            _first_tile(cum_seq_lens_q_ptr, middle, max_q_len, packed, BLOCK_Q)
            <= tile
        ):
            low = middle + 1
        else:
            high = middle
    return low - 1


@triton.jit
def _attend(
    query,
    own,
    running_max,
    running_sum,
    accumulator,
    key_start,
    end,
    table,
    key_heads,
    value_heads,
    key_scale_ptr,
    value_scale_ptr,
    k_stride_pages,
    k_stride_tokens,
    v_stride_pages,
    v_stride_tokens,
    softmax_scale,
    dims,
    lanes,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    QUANTIZED: tl.constexpr,
    F16_SCORES: tl.constexpr,
    MASKED: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """One key tile of the online softmax, on the tensor cores.

    Returns the running maximum, normaliser and accumulator after the keys
    `key_start .. key_start + TILE`.

    `key_heads` and `value_heads` are the planes' bases at the tile's key-value
    head. An unmasked tile (`MASKED` false) lies wholly before every live pair's
    own key, inside every live pair's window and below `end`, so it needs
    neither mask nor masked loads; a masked tile loads only its keys below
    `end` and scores `-inf` a key after a pair's own key or, under a `WINDOW`,
    a key at least `WINDOW` before it.
    """
    keys = key_start + lanes
    present = keys < end
    if TILE <= PAGE:
        # The tile lies in one page, whose entry is the row's
        # (`key_start < end <= seq_len`): one table entry and one scale per
        # plane.
        page = tl.load(table + key_start // PAGE).to(tl.int64)
    elif MASKED:
        # A tile of several pages past `end` would read table entries past the
        # row's own.
        page = tl.load(table + keys // PAGE, mask=present, other=0).to(tl.int64)
    else:
        page = tl.load(table + keys // PAGE).to(tl.int64)
    # A key whose entry names no page (-1) is none: neither loaded nor seen.
    named = page >= 0
    page = tl.maximum(page, 0)
    loaded = present & named
    slot = keys % PAGE
    key_rows = page * k_stride_pages + slot * k_stride_tokens
    value_rows = page * v_stride_pages + slot * v_stride_tokens
    key = tl.load(
        key_heads + key_rows[:, None] + dims[None, :],
        mask=loaded[:, None],
        other=0.0,
    )
    value = tl.load(
        value_heads + value_rows[:, None] + dims[None, :],
        mask=loaded[:, None],
        other=0.0,
    )

    # The query times the key bytes, exactly product by product and summed in
    # f32: the decoded key is the byte times its page's scale, which multiplies
    # the sum once below.
    if F16_SCORES:
        scores = tl.dot(query, tl.trans(key.to(tl.float16)))
    else:
        scores = tl.dot(query, tl.trans(key.to(tl.bfloat16)))
    if QUANTIZED:
        key_scale = tl.load(key_scale_ptr + page, mask=named, other=0.0)
        if TILE <= PAGE:
            scores = scores * (key_scale * softmax_scale)
        else:
            scores = scores * (key_scale * softmax_scale)[None, :]
    else:
        scores = scores * softmax_scale
    if MASKED:
        # A key after a pair's own key is in its future, and a key not loaded is
        # after every live pair's: both score `-inf` and weigh exactly zero.
        seen = keys[None, :] <= own[:, None]
        if WINDOW > 0:
            # So does a key that left the pair's window.
            seen = seen & (keys[None, :] > own[:, None] - WINDOW)
        scores = tl.where(seen, scores, float("-inf"))
    # A key of no page scores `-inf` for every pair.
    scores = tl.where(loaded[None, :], scores, float("-inf"))

    new_max = tl.maximum(running_max, tl.max(scores, axis=1))
    # A pair that has seen no key yet keeps a `-inf` maximum; shifting by zero
    # instead keeps its weights `exp(-inf) = 0` rather than
    # `exp(-inf - -inf) = NaN`. `tl.exp` is the hardware's `ex2.approx` of
    # `x · log2 e`, within a few f32 roundings of `exp(x)`.
    shift = tl.where(new_max == float("-inf"), 0.0, new_max)
    weights = tl.exp(scores - shift[:, None])
    correction = tl.exp(running_max - shift)
    running_sum = running_sum * correction + tl.sum(weights, axis=1)
    if QUANTIZED:
        # The value's page scale multiplies its weight, so the product reads the
        # value bytes.
        value_scale = tl.load(value_scale_ptr + page, mask=named, other=0.0)
        if TILE <= PAGE:
            weights = weights * value_scale
        else:
            weights = weights * value_scale[None, :]

    # The f32 weight as two BF16 parts, the weight rounded and its remainder
    # rounded, which hold it to sixteen significant bits; the parts sit side by
    # side along the contraction and the value tile twice, so one product
    # multiplies each part by its value exactly and sums both in f32. (One
    # product, not one per part: each product holds its own tensor-memory
    # accumulator, and one per part would not fit beside the scores' at every
    # declared head.)
    high = weights.to(tl.bfloat16)
    low = (weights - high.to(tl.float32)).to(tl.bfloat16)
    parts = tl.reshape(tl.join(high, low), (weights.shape[0], 2 * TILE))
    decoded = value.to(tl.bfloat16)
    twice = tl.permute(tl.join(decoded, decoded), (0, 2, 1))
    accumulator = accumulator * correction[:, None]
    accumulator = tl.dot(
        parts, tl.reshape(twice, (2 * TILE, value.shape[1])), accumulator
    )
    return new_max, running_sum, accumulator


@triton.jit
def _attend_key(
    query,
    own,
    running_max,
    running_sum,
    accumulator,
    key,
    table,
    key_heads,
    value_heads,
    key_scale_ptr,
    value_scale_ptr,
    k_stride_pages,
    k_stride_tokens,
    v_stride_pages,
    v_stride_tokens,
    softmax_scale,
    dims,
    PAGE: tl.constexpr,
    QUANTIZED: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """One key of the online softmax in f32 on the CUDA cores, for every pair.

    The decode program's arithmetic: the key and the value decoded once,
    `f32(element) * s`, every product and sum in f32, and a value the pair does
    not see replaced by zero before its product, so that a live slot holding an
    infinity reaches only the pairs that see it.
    """
    page = tl.load(table + key // PAGE).to(tl.int64)
    # A key whose entry names no page (-1) is none: neither loaded nor seen.
    named = page >= 0
    page = tl.maximum(page, 0)
    slot = key % PAGE
    decoded_key = tl.load(
        key_heads + page * k_stride_pages + slot * k_stride_tokens + dims,
        mask=named,
        other=0.0,
    )
    decoded_value = tl.load(
        value_heads + page * v_stride_pages + slot * v_stride_tokens + dims,
        mask=named,
        other=0.0,
    )
    decoded_key = decoded_key.to(tl.float32)
    decoded_value = decoded_value.to(tl.float32)
    if QUANTIZED:
        decoded_key = decoded_key * tl.load(
            key_scale_ptr + page, mask=named, other=0.0
        )
        decoded_value = decoded_value * tl.load(
            value_scale_ptr + page, mask=named, other=0.0
        )

    scores = tl.sum(query * decoded_key[None, :], axis=1) * softmax_scale
    visible = (key <= own) & named
    if WINDOW > 0:
        visible = visible & (key > own - WINDOW)
    scores = tl.where(visible, scores, float("-inf"))

    new_max = tl.maximum(running_max, scores)
    shift = tl.where(new_max == float("-inf"), 0.0, new_max)
    weights = tl.exp(scores - shift)
    correction = tl.exp(running_max - shift)
    running_sum = running_sum * correction + weights
    values = tl.where(visible[:, None], decoded_value[None, :], 0.0)
    accumulator = accumulator * correction[:, None] + weights[:, None] * values
    return new_max, running_sum, accumulator


@triton.jit
def _paged_attention_prefill_kernel(
    out_ptr,
    query_ptr,
    key_ptr,
    value_ptr,
    key_scale_ptr,
    value_scale_ptr,
    page_table_ptr,
    seq_lens_ptr,
    cum_seq_lens_q_ptr,
    queries_ptr,
    q_stride_tokens,
    q_stride_heads,
    q_stride_dim,
    k_stride_pages,
    k_stride_tokens,
    k_stride_heads,
    k_stride_dim,
    v_stride_pages,
    v_stride_tokens,
    v_stride_heads,
    v_stride_dim,
    o_stride_tokens,
    o_stride_heads,
    o_stride_dim,
    max_pages,
    page_size,
    softmax_scale,
    max_q_len,
    packed,
    tokens,
    rows,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    QUANTIZED: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TENSOR_CORES: tl.constexpr,
    F16_SCORES: tl.constexpr,
    WINDOW: tl.constexpr,
    PDL: tl.constexpr,  # noqa: N803
):
    """One tile of a batch row's query tokens, over the keys they see, causally.

    **The rows.** A batch row's queries are the last `length` of its `seq_len`
    keys: the cache already holds them from `kv_write`, after any prefix an
    earlier step or the prefix cache left there, so query `position` of the row
    sits at key `seq_len - length + position` and sees the keys up to it. A
    packed batch states each row's first query token in `cum_seq_lens_q`, and
    its length is the distance to the next row's. An unpacked batch lays every
    row out over a span of `max_q_len` tokens, so the row's first token is
    `row * max_q_len`, and states its length in `queries` (a verification's
    row holding fewer queries than drafts plus one); the span's tokens past the
    length are no row's and are written as zero. Either way the output row is
    `first + position`, which is what the operator's `[tokens, q_heads,
    head_dim]` view means.

    **The grid** is `(cdiv(tokens, BLOCK_Q) + rows, kv_heads)`: axis 0 numbers
    the query tiles of every row (`_first_tile`) and then the padding's, which
    is at least as many as they need (`first(rows) // BLOCK_Q + rows` of the
    rows', `cdiv(tokens - first(rows), BLOCK_Q)` of the padding's, whose sum is
    at most `cdiv(tokens, BLOCK_Q) + rows`), and the numbers past the padding
    return at once. The heaviest tiles of a causal row are its last, so the
    numbers run backwards from the end of the grid and the long tiles start
    first.

    **The padding.** This bucket's graph runs the router over all of its tokens,
    so a token no row owns must be written: left untouched it holds whatever the
    arena held - stale bytes from the previous replay - and the route computed
    from them indexes a table nothing can serve (an illegal address inside the
    MoE gather, one kernel later). The tokens no live row owns are those from
    the last row's end (`first(rows)`; the padded rows of a bucket have length 0
    and start there) to `tokens`, and the padding's tiles write each of them
    once, as zero. A query that sees no key - a row stating more queries than
    keys, as a warm-up's idle columns do - writes zero too, the inert value the
    decode program writes for a row with no keys.

    **The products.** On the tensor cores (`TENSOR_CORE_PAIRS`) the query and
    the key bytes are both values of the product's 16-bit type, so every
    `q_d · byte_d` is exact in f32 and the tensor core sums the score in f32;
    the page's scale then multiplies the score once, `s · Σ q · byte`, which
    equals `Σ q · (byte · s)` in exact arithmetic, the two orders differing by
    roundings of f32 alone. The value plane's scale multiplies the weight,
    `(p_j · s_j) · byte_j`, and the f32 weight enters the product as two BF16
    parts that hold it to sixteen significant bits (a relative `2⁻¹⁶`, below the
    operator's `γₙ` for any cache of 256 keys or more), each multiplied exactly
    and summed in f32. Any other pair (a dense page whose elements the query's
    type does not hold) visits its keys one at a time on the CUDA cores in f32,
    with the decode program's arithmetic, for all the tile's pairs at once.
    (Neither Triton's `ieee` product nor its `tf32x3` serves those pairs: on
    sm_100 the first multiplies in one TF32 product whenever an operand is
    widened from a 16-bit type, rounding the other to eleven bits, and the
    second holds a tensor-memory accumulator per product, more than fit.)

    **Hidden keys.** A key past the last one the tile's last query sees is never
    loaded, so a stale slot past the row's length takes no part, finite or not.
    On the tensor cores a key the tile loads and one of its queries does not see
    yet scores `-inf`, so its weight is exactly zero, and `0 · v` is zero for
    every finite `v`; a live slot holding a non-finite value would make NaN of
    the tile's earlier queries as well as of those that see it, which neither an
    E4M3 page (it holds no infinity) nor a BF16 page of a BF16 model (it cannot
    overflow) holds. The CUDA-core loop replaces a value a pair does not see by
    zero, so an FP16 page's overflow reaches only the pairs that see it.

    **The window.** Under a `WINDOW`, a pair sees the keys `own - WINDOW + 1 ..
    own`. The tile reads from the tile of keys holding its first live pair's
    earliest key, so a key before every live pair's window is never loaded and
    a block the context released before the window is never addressed; the
    tiles inside every live pair's window and before its first own key run
    unmasked, and the tiles on either side of them masked.
    """
    BLOCK_M: tl.constexpr = BLOCK_Q * GROUP_PAD
    # The operator's `check` holds every view to a sixteen-byte base and to
    # strides of whole sixteen-byte units, with a unit last stride. Rewriting
    # each stride as a multiple of its unit (which changes no value the check
    # admits) states that to the compiler, whose loads and stores then move
    # whole sixteen-byte vectors along the head dimension; a hint on the
    # argument itself would not reach them. The `*_stride_dim` words are that
    # unit last stride.
    QUERY_UNIT: tl.constexpr = (
        128 // query_ptr.dtype.element_ty.primitive_bitwidth
    )
    KEY_UNIT: tl.constexpr = 128 // key_ptr.dtype.element_ty.primitive_bitwidth
    OUT_UNIT: tl.constexpr = 128 // out_ptr.dtype.element_ty.primitive_bitwidth
    q_stride_tokens = q_stride_tokens // QUERY_UNIT * QUERY_UNIT
    q_stride_heads = q_stride_heads // QUERY_UNIT * QUERY_UNIT
    k_stride_pages = k_stride_pages // KEY_UNIT * KEY_UNIT
    k_stride_tokens = k_stride_tokens // KEY_UNIT * KEY_UNIT
    k_stride_heads = k_stride_heads // KEY_UNIT * KEY_UNIT
    v_stride_pages = v_stride_pages // KEY_UNIT * KEY_UNIT
    v_stride_tokens = v_stride_tokens // KEY_UNIT * KEY_UNIT
    v_stride_heads = v_stride_heads // KEY_UNIT * KEY_UNIT
    o_stride_tokens = o_stride_tokens // OUT_UNIT * OUT_UNIT
    o_stride_heads = o_stride_heads // OUT_UNIT * OUT_UNIT

    dependent_launch.prologue(PDL)
    tile = tl.num_programs(0) - 1 - tl.program_id(0)
    kv_head = tl.program_id(1)
    dims = tl.arange(0, HEAD_DIM)
    pairs = tl.arange(0, BLOCK_M)
    # Row `m` of the tile: query token `m // GROUP_PAD` of the tile, query head
    # `m % GROUP_PAD` of the group; the rows past the group of a group that is
    # not a power of two are masked.
    member = pairs % GROUP_PAD
    head = kv_head * GROUP + member
    in_group = member < GROUP
    offset = pairs // GROUP_PAD

    row = _tile_row(cum_seq_lens_q_ptr, tile, rows, max_q_len, packed, BLOCK_Q)
    if row < 0:
        return
    first = _first_token(cum_seq_lens_q_ptr, row, max_q_len, packed)
    start = (tile - (first // BLOCK_Q + row)) * BLOCK_Q

    if row == rows:
        # A tile of the padding: the tokens from `first(rows)` to `tokens`,
        # written as zero.
        token = (first + start + offset).to(tl.int64)
        padded = in_group & (token < tokens)
        out_rows = token * o_stride_tokens + head.to(tl.int64) * o_stride_heads
        zeros = tl.zeros(
            (BLOCK_M, HEAD_DIM), tl.bfloat16 if OUT_BF16 else tl.float32
        )
        tl.store(
            out_ptr + out_rows[:, None] + dims[None, :],
            zeros,
            mask=padded[:, None],
        )
        return

    if packed != 0:
        length = (
            _first_token(cum_seq_lens_q_ptr, row + 1, max_q_len, packed) - first
        )
        span = length
    else:
        length = tl.minimum(tl.load(queries_ptr + row), max_q_len)
        span = max_q_len

    # The tokens of the row's span past its queries belong to no row: written
    # as zero, as the padding is, so that no later layer reads stale bytes.
    idle = in_group & (start + offset >= length) & (start + offset < span)
    idle_token = (first + start + offset).to(tl.int64)
    idle_rows = (
        idle_token * o_stride_tokens + head.to(tl.int64) * o_stride_heads
    )
    tl.store(
        out_ptr + idle_rows[:, None] + dims[None, :],
        tl.zeros((BLOCK_M, HEAD_DIM), tl.bfloat16 if OUT_BF16 else tl.float32),
        mask=idle[:, None],
    )
    if start >= length:
        return

    seq_len = tl.load(seq_lens_ptr + row)
    context = seq_len - length
    position = start + offset
    live = in_group & (position < length)
    token = (first + position).to(tl.int64)
    # Each pair's own key, the last it sees.
    own = context + position
    query = tl.load(
        query_ptr
        + (token * q_stride_tokens + head.to(tl.int64) * q_stride_heads)[
            :, None
        ]
        + dims[None, :],
        mask=live[:, None],
        other=0.0,
    )
    if not TENSOR_CORES:
        query = query.to(tl.float32)

    running_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    # The keys up to the one the tile's last live query sees: no later key is
    # loaded.
    end = context + tl.minimum(start + BLOCK_Q, length)
    table = page_table_ptr + row * max_pages
    key_heads = key_ptr + kv_head * k_stride_heads
    value_heads = value_ptr + kv_head * v_stride_heads
    # The earliest key any live pair sees: the first live pair's window start.
    if WINDOW > 0:
        earliest = tl.maximum(context + start - WINDOW + 1, 0)
    else:
        earliest = 0
    if TENSOR_CORES:
        # The tiles before the first live pair's own key are seen whole by every
        # live pair that sees them at all; under a window, only those from the
        # last live pair's window start on are seen by every live pair, and
        # those run unmasked.
        whole = tl.maximum(context + start + 1, 0) // TILE * TILE
        lanes = tl.arange(0, TILE)
        if WINDOW > 0:
            begin = earliest // TILE * TILE
            clear = tl.minimum(
                tl.cdiv(tl.maximum(end - WINDOW, 0), TILE) * TILE, whole
            )
            for key_start in range(begin, clear, TILE):
                running_max, running_sum, accumulator = _attend(
                    query,
                    own,
                    running_max,
                    running_sum,
                    accumulator,
                    key_start,
                    end,
                    table,
                    key_heads,
                    value_heads,
                    key_scale_ptr,
                    value_scale_ptr,
                    k_stride_pages,
                    k_stride_tokens,
                    v_stride_pages,
                    v_stride_tokens,
                    softmax_scale,
                    dims,
                    lanes,
                    PAGE,
                    TILE,
                    QUANTIZED,
                    F16_SCORES,
                    True,
                    WINDOW,
                )
        else:
            clear = 0
        for key_start in range(clear, whole, TILE):
            running_max, running_sum, accumulator = _attend(
                query,
                own,
                running_max,
                running_sum,
                accumulator,
                key_start,
                end,
                table,
                key_heads,
                value_heads,
                key_scale_ptr,
                value_scale_ptr,
                k_stride_pages,
                k_stride_tokens,
                v_stride_pages,
                v_stride_tokens,
                softmax_scale,
                dims,
                lanes,
                PAGE,
                TILE,
                QUANTIZED,
                F16_SCORES,
                False,
                WINDOW,
            )
        for key_start in range(whole, end, TILE):
            running_max, running_sum, accumulator = _attend(
                query,
                own,
                running_max,
                running_sum,
                accumulator,
                key_start,
                end,
                table,
                key_heads,
                value_heads,
                key_scale_ptr,
                value_scale_ptr,
                k_stride_pages,
                k_stride_tokens,
                v_stride_pages,
                v_stride_tokens,
                softmax_scale,
                dims,
                lanes,
                PAGE,
                TILE,
                QUANTIZED,
                F16_SCORES,
                True,
                WINDOW,
            )
    else:
        for key in range(earliest, end):
            running_max, running_sum, accumulator = _attend_key(
                query,
                own,
                running_max,
                running_sum,
                accumulator,
                key,
                table,
                key_heads,
                value_heads,
                key_scale_ptr,
                value_scale_ptr,
                k_stride_pages,
                k_stride_tokens,
                v_stride_pages,
                v_stride_tokens,
                softmax_scale,
                dims,
                PAGE,
                QUANTIZED,
                WINDOW,
            )

    # A pair that saw no key has a zero accumulator and a zero normaliser: it
    # writes zero.
    normaliser = tl.where(running_sum > 0.0, running_sum, 1.0)
    result = accumulator / normaliser[:, None]
    out_rows = token * o_stride_tokens + head * o_stride_heads
    out_offsets = out_ptr + out_rows[:, None] + dims[None, :]
    if OUT_BF16:
        tl.store(out_offsets, result.to(tl.bfloat16), mask=live[:, None])
    else:
        tl.store(out_offsets, result, mask=live[:, None])
