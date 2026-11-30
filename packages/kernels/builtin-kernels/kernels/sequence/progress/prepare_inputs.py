"""A step's inputs from the requests' progress (``prepare_inputs``).

A request's progress lives on the device, one row of each table a request
slot: its length (the cache positions it computed), the tokens its next step
holds (``future``: the token it continues from, then the tokens a function
proposed after it, ``NONE`` past the last proposal), each one's parent among
them, and the rotary and sampling positions of the first (``logical``,
``sampling``). Every step begins with this program, one program a row of the
step:

- a row whose ids the host staged (a prompt chunk) takes them, a chain of
  parents, the staged rotary positions, and draws from the row's staged draw
  position;
- any other row takes its slot's future tokens, each one's parent (``-1`` for
  the first) and the rotary and draw positions of the first plus the token's
  depth along the parents; a token past the slot's future tokens embeds id 0
  and continues the chain;
- every token of a row takes the cache position ``length + t`` and, in each
  layer of the context, its cache slot through that layer's page table where
  the entry names a page and its writable bit (``writable``, one bit a block,
  shared by the block's layers) is set: ``index · page_tokens + position %
  page_tokens``, the entry being the page's index in the device arena at the
  page's alignment. A position past the table, without a page, or whose page a
  batch may not write takes no cache slot (``NONE``) in that layer; a token of
  a row on the device that takes none in some layer refuses its row
  (``refused``), so the device writes no block the host's ledger does not give
  the row to write. A staged token's entry the host has checked when it staged
  the row, and one it may not write (a recomputed token of a shared block)
  writes nothing without refusing the row;
- every token up to its row's count takes two draws of its request's stream at
  its draw position: stage 0 chooses the token after it, stage 1 accepts a
  proposal there. A draw is Philox4x32-10 at the counter ``[position, 0, stage,
  0]`` under the request's key, its first word's high 24 bits as a uniform in
  ``[0, 1)``: the base's ``philox`` addressing, so a draw does not depend on
  the batch or the step. In a deployment whose drafter draws its drafts, each
  token also takes ``DRAFT_DRAWS`` draft draws, rows ``2 + d`` of ``draws``:
  stage 2 at its draw position plus ``1 + d``, the draw of the draft at depth
  ``d`` a drafter proposes after the token the step chooses there;
- every token states the token after it (``following``, which a context
  whose entry at a position embeds the next token reads): for a staged token
  the next staged token of its row, for a staged row's last token the prompt
  token after the chunk (``staged_following[row]``), and ``NONE`` for a token
  whose following token this step chooses (every token of a row on the
  device, and the prompt's last token); and the position its draws are taken
  at (``drawn``), which ``commit`` continues the slot's sampling position
  from;
- every token states its row of the slots' draft distributions
  (``draft_rows``, ``[slots + 1, width - 1, vocabulary]`` read as rows): the
  distribution a proposed token ``t`` of a row on the device was drawn from,
  ``slot · (width - 1) + t - 1``, which ``commit`` installed with the
  proposal; ``-1`` for a token drawn from none (a row's first, a staged
  token, a column that holds no proposal);
- a row's tokens past its count, up to its extent in the step's layout, are
  padding: id 0, no parent, position 0, no cache slot, draws 0, no following
  token, draw position 0, no draft row;
- every row states the pages of its recurrent state, one a layer field of the
  overwritten context: its state table ``state_tables[r, k, f]`` holds, for
  field ``f``, the live page in column 0 and in column ``k >= 1`` the page that
  keeps the state after position ``k · page_tokens``, each as the page's index
  at the field's alignment ``state_aligns[f]`` (``NONE`` for none). The row's
  pages go to ``state_pages[f, r]`` and, when the step crosses a page boundary
  ``b`` in ``(length, length + count]`` whose column holds a page of every
  field, the last such ``b`` goes to ``checkpoints[r]`` and its pages to
  ``checkpoint_pages[f, r]``; ``checkpoints[r]`` is 0 and every checkpoint
  page none otherwise. A page is stated as its byte offset in the arena,
  ``index · align``, and ``NO_PAGE`` (-1 as an int64) for none.

Every page turned into an address is checked against the arena the step may
address, ``bound``, read on every replay, since the arena gives units back and
takes them again while graphs replay:

- ``bound[0]`` is the bytes of the arena, from its start, whose pages a table
  names: the region's units the arena holds. A KV entry ``index`` names the
  bytes ``[index · align, index · align + page_bytes)``, ``align`` and
  ``page_bytes`` the call's page alignment and page bytes, and a state entry
  of field ``f`` the bytes ``[index · state_aligns[f], index ·
  state_aligns[f] + state_bytes[f])``; each must end within ``bound[0]``.
- ``[bound[1], bound[2])`` is the mapped segment of the step pages the step
  addresses: the arena's own after its region, or a spare segment's. Token
  ``t``'s page of field ``f`` in ``token_pages[f, t]`` (a byte offset; the
  call lends ``token_pages`` of no column when its step keeps none) must lie
  whole in it; the checked page goes to ``step_pages[f, t]``.

A page that fails its check takes no cache slot (``NONE``) or no page
(``NO_PAGE``), so no kernel writes through it, and sets bit 1 of its row's
``refused``, whichever token or field it is; the base fails the row's call
naming it. Bit 0 of ``refused`` is the denial below.

``rows[r] = (slot, first, count, extent, draw, start)``: the row's slot (its
row of the slot tables), its first token in the step, its tokens, the tokens it
takes in the step's layout, and, for a staged row, the draw and cache positions
of its first token; a row whose ``start`` is ``NONE`` continues at its slot's
length. A row's ``length + count`` is the keys its last token sees.
``tables[l, r]`` is row ``r``'s page table in layer ``l``, the call's own, and
``writable[r]`` its writable bits, nonzero where a batch may write the entry's
block. Bit 0 of ``refused[r]`` is set when a token of row ``r`` that the device
places would write an entry it may not, bit 1 when an entry of the row names a
page past ``bound`` (above); the host fails the row's call on either.
"""

import triton
import triton.language as tl
from triton.language.random import philox_impl

# The id of a token a row does not stage, of a future column that holds no
# proposal, of a cache slot no entry has, and of a table entry that names no
# page.
NONE = tl.constexpr(0xFFFFFFFF)

# A page column's value that names no page: `u64::MAX`, read as an int64.
NO_PAGE = tl.constexpr(-1)

# The fields of a row of `rows`.
FIELDS = tl.constexpr(6)

# The bits of a row's `refused` word: a token the device places names an
# entry it may not write; an entry names a page past the arena's bound.
DENIED = tl.constexpr(1)
BEYOND = tl.constexpr(2)

# The Philox stage of a drafter's draws (`ACCEPTANCE_STAGE` + 1 of the base's
# `philox` addressing): a draft's own, apart from the target's choice (0) and
# the acceptance draw (1) at the same position.
DRAFT_STAGE = tl.constexpr(2)


@triton.jit
def _uniform(key0, key1, position, stage):
    """The uniform of stream ``(key0, key1)`` at ``position``, ``stage``."""
    c0 = (position & 0xFFFFFFFF).to(tl.uint32)
    c1 = (position >> 32).to(tl.uint32)
    c2 = tl.zeros_like(c0) + stage
    c3 = tl.zeros_like(c0)
    w0, _, _, _ = philox_impl(c0, c1, c2, c3, key0, key1)
    return (w0 >> 8).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _state_pages(
    row,
    rows_count,
    length,
    count,
    state_tables,
    state_aligns,
    state_bytes,
    checkpoints,
    state_pages,
    checkpoint_pages,
    fields,
    columns,
    bound,
    page_tokens: tl.constexpr,
    FIELD_BLOCK: tl.constexpr,  # noqa: N803
):
    """Row ``row``'s live and checkpoint pages of every layer field.

    Returns ``BEYOND`` when a page of them lies past ``bound`` bytes of the
    arena, 0 otherwise: such a page is stated as ``NO_PAGE``.

    ``state_tables`` is ``[rows, columns, fields]``: column ``k`` of row
    ``row`` begins at ``(row · columns + k) · fields``, its fields side by
    side. A boundary ``b``
    is kept when ``length < b <= length + count``, its column ``b /
    page_tokens`` lies inside the table and holds a page of every field: the
    placement of a checkpoint is all or nothing, so a column some field lacks
    is a checkpoint the step does not keep.
    """
    table = state_tables + row.to(tl.int64) * fields * columns
    end = length + count

    # The last boundary crossed, then each one below it down to the first past
    # `length`; the highest whose column every field holds wins.
    first_column = length // page_tokens + 1
    last_column = tl.minimum(end // page_tokens, columns - 1)
    # The kept column in int64 whatever the arguments' widths: the loop's bounds
    # take the widest of `length`, `count` and `columns`, which Triton
    # specializes by their values.
    kept = first_column.to(tl.int64) * 0
    for column in range(first_column, last_column + 1):
        every = column >= 0
        for start in range(0, fields, FIELD_BLOCK):
            f = start + tl.arange(0, FIELD_BLOCK)
            inside = f < fields
            entry = tl.load(
                table + column.to(tl.int64) * fields + f,
                mask=inside,
                other=0,
            )
            missing = inside & (entry == NONE)
            every = every & (tl.max(missing.to(tl.int32), axis=0) == 0)
        kept = tl.where(every, column.to(tl.int64), kept)

    checkpoint = kept * page_tokens
    tl.store(checkpoints + row, checkpoint.to(tl.uint32))

    # Each field's live page (column 0) and the kept checkpoint's page, as
    # byte offsets: `index · align` in int64, `NO_PAGE` for none and for a page
    # whose bytes reach past the bound.
    beyond_any = tl.zeros([FIELD_BLOCK], dtype=tl.int32)
    for start in range(0, fields, FIELD_BLOCK):
        f = start + tl.arange(0, FIELD_BLOCK)
        inside = f < fields
        align = tl.load(state_aligns + f, mask=inside, other=0).to(tl.int64)
        span = tl.load(state_bytes + f, mask=inside, other=0)
        live = tl.load(table + f, mask=inside, other=NONE)
        held = tl.load(
            table + kept * fields + f,
            mask=inside & (kept > 0),
            other=NONE,
        )
        live_beyond = (
            inside & (live != NONE) & (live.to(tl.int64) * align + span > bound)
        )
        held_beyond = (
            inside & (held != NONE) & (held.to(tl.int64) * align + span > bound)
        )
        live_page = tl.where(
            (live == NONE) | live_beyond, NO_PAGE, live.to(tl.int64) * align
        )
        held_page = tl.where(
            (held == NONE) | held_beyond, NO_PAGE, held.to(tl.int64) * align
        )
        at = f.to(tl.int64) * rows_count + row
        tl.store(state_pages + at, live_page, mask=inside)
        tl.store(checkpoint_pages + at, held_page, mask=inside)
        beyond_any = tl.maximum(
            beyond_any, (live_beyond | held_beyond).to(tl.int32)
        )
    return tl.where(tl.max(beyond_any, axis=0) > 0, BEYOND, 0)


@triton.jit
def prepare_inputs(
    lengths,  # *i32 [slots]
    future,  # *u32 [slots, width]
    future_parents,  # *i32 [slots, width]
    logical,  # *i32 [slots]
    sampling,  # *i32 [slots]
    rows,  # *u32 [rows, FIELDS]
    staged,  # *u32 [tokens]
    staged_positions,  # *i32 [tokens]
    tables,  # *u32 [layers, rows, pages]
    writable,  # *u32 [rows, pages]
    seeds,  # *u32 [rows, 2]
    state_tables,  # *u32 [rows, columns, fields]
    state_aligns,  # *u32 [fields]
    staged_following,  # *u32 [rows]
    ids,  # *u32 [tokens]
    parents,  # *i32 [tokens]
    positions,  # *i32 [tokens]
    slots,  # *u32 [layers, tokens]
    draws,  # *f32 [2 + DRAFT_DRAWS, tokens]
    seq_lens,  # *u32 [rows]
    checkpoints,  # *u32 [rows]
    state_pages,  # *i64 [fields, rows]
    checkpoint_pages,  # *i64 [fields, rows]
    refused,  # *u32 [rows]
    following,  # *u32 [tokens]
    drawn,  # *i32 [tokens]
    draft_rows,  # *i32 [tokens]
    bound,  # *i64 [3]: the held region end; the step pages' first byte, end
    state_bytes,  # *i64 [fields]: the bytes of a page of each layer field
    token_pages,  # *i64 [fields, token_columns]: each token's step page
    step_pages,  # *i64 [fields, token_columns]: receives the checked pages
    token_columns,  # `tokens` for a step that keeps token pages, 0 otherwise
    token_stride,  # the elements between two fields' rows of `token_pages`
    align,  # the byte alignment of a page of `tables`, which an entry counts in
    page_bytes,  # the bytes of a page of `tables`
    tokens,  # the step's tokens: the stride of `draws` and of `slots`
    layers,  # the layers of `tables` and `slots`
    pages,  # columns per row of `tables`
    fields,  # the layer fields of `state_tables`
    columns,  # columns per field of `state_tables`
    width: tl.constexpr,
    page_tokens: tl.constexpr,
    block: tl.constexpr,
    FIELD_BLOCK: tl.constexpr,  # noqa: N803
    DRAFT_DRAWS: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(0)
    rows_count = tl.num_programs(0)
    fields_of_row = rows + row * FIELDS
    slot = tl.load(fields_of_row).to(tl.int64)
    first = tl.load(fields_of_row + 1).to(tl.int64)
    count = tl.load(fields_of_row + 2).to(tl.int32)
    extent = tl.load(fields_of_row + 3).to(tl.int32)
    staged_draw = tl.load(fields_of_row + 4).to(tl.int64)
    staged_start = tl.load(fields_of_row + 5)
    key0 = tl.load(seeds + row * 2)
    key1 = tl.load(seeds + row * 2 + 1)
    length = tl.where(
        staged_start == NONE,
        tl.load(lengths + slot),
        staged_start.to(tl.int32),
    )
    rotary_base = tl.load(logical + slot)
    draw_base = tl.load(sampling + slot).to(tl.int64)
    future_row = slot * width
    # Row `row`'s table of layer `l` begins at `(l · rows + row) · pages`.
    layer_stride = rows_count.to(tl.int64) * pages
    table = tables + row.to(tl.int64) * pages
    allowed_row = writable + row.to(tl.int64) * pages
    # The prompt token after a staged row's last, `NONE` for a row that ends
    # the prompt or continues from the device.
    chunk_following = tl.load(staged_following + row)

    end_pos = length + count
    tl.store(seq_lens + row, end_pos.to(tl.uint32))

    # The bytes of the arena a table entry may name, as the arena holds them
    # now: read at every replay, never captured.
    held_bytes = tl.load(bound)
    step_first = tl.load(bound + 1)
    step_end = tl.load(bound + 2)
    page_align = align.to(tl.int64)
    page_span = page_bytes.to(tl.int64)

    state_beyond = _state_pages(
        row,
        rows_count,
        length,
        count,
        state_tables,
        state_aligns,
        state_bytes,
        checkpoints,
        state_pages,
        checkpoint_pages,
        fields,
        columns,
        held_bytes,
        page_tokens,
        FIELD_BLOCK,
    )

    # Whether a token the device places names an entry it may not write, and
    # whether any token names a page past the arena's bound.
    denied_any = tl.zeros([block], dtype=tl.int32)
    beyond_any = tl.zeros([block], dtype=tl.int32)
    for start in range(0, extent, block):
        t = start + tl.arange(0, block)
        inside = t < extent
        real = t < count
        held_on_device = real & (t < width)
        at = first + t

        held = tl.load(staged + at, mask=real, other=NONE)
        is_staged = held != NONE

        # A row on the device: its slot's future tokens in order, the first
        # with no parent; a column that holds no proposal embeds id 0 and clears
        # its parent to -1 so acceptance never treats an absent slot as a draft.
        raw_device_id = tl.load(
            future + future_row + t, mask=held_on_device, other=NONE
        )
        device_id = tl.where(raw_device_id == NONE, 0, raw_device_id)
        device_parent = tl.load(
            future_parents + future_row + t,
            mask=held_on_device & (t > 0),
            other=-1,
        )
        device_parent = tl.where(
            t < width,
            tl.where((t > 0) & (raw_device_id == NONE), -1, device_parent),
            t - 1,
        )
        # The depth of a token along its parents: a chain's token `t` lies `t`
        # below the first, a tree's as deep as its path, and a token past the
        # future columns continues the chain.
        depth = tl.zeros_like(t)
        walk = tl.where(t < width, device_parent, -1)
        for _ in tl.static_range(width):
            up = walk >= 0
            depth += up.to(tl.int32)
            above = tl.load(
                future_parents + future_row + tl.maximum(walk, 0),
                mask=up & (walk > 0),
                other=-1,
            )
            walk = tl.where(up, above, walk)
        depth = tl.where(t < width, depth, t)

        token = tl.where(is_staged, held, device_id)
        parent = tl.where(is_staged, tl.where(t > 0, t - 1, -1), device_parent)
        rotary = tl.where(
            is_staged,
            tl.load(staged_positions + at, mask=real & is_staged, other=0),
            rotary_base + depth,
        )
        drawn_at = tl.where(
            is_staged,
            staged_draw + t.to(tl.int64),
            draw_base + depth.to(tl.int64),
        )

        # The cache slot of the token's entry in each layer: its page's index,
        # through the layer's page table, and its offset in the page, for an
        # entry that names a page and whose writable bit is set. Any other
        # token the device places writes nothing and refuses its row: a page
        # past the table, an entry without a page, a page a batch may not
        # write (a shared block). A staged token that may not write is a
        # recomputed one: it writes nothing and refuses nothing.
        cache = length + t
        page = (cache // page_tokens).to(tl.int64)
        within = (cache % page_tokens).to(tl.int64)
        in_table = real & (page < pages)
        allowed = tl.load(allowed_row + page, mask=in_table, other=0)
        for layer in range(layers):
            index = tl.load(
                table + layer * layer_stride + page, mask=in_table, other=NONE
            ).to(tl.int64)
            entry = index * page_tokens + within
            # A page whose bytes reach past the arena's bound is no page the
            # arena holds: the token writes nothing there, and its row is
            # refused whatever the token is.
            beyond = (
                real
                & (index != NONE)
                & (index * page_align + page_span > held_bytes)
            )
            # A slot is a u32 below `NONE`; the host sizes the arena so every
            # page's slots are, and an entry past them writes nothing.
            writes = (
                (index != NONE) & (~beyond) & (allowed != 0) & (entry < NONE)
            )
            tl.store(
                slots + layer * tokens + at,
                tl.where(writes, entry, NONE).to(tl.uint32),
                mask=inside,
            )
            denied = real & (~is_staged) & (~writes)
            denied_any = tl.maximum(denied_any, denied.to(tl.int32))
            beyond_any = tl.maximum(beyond_any, beyond.to(tl.int32))

        # Each field's step page of the token, whole inside the mapped step
        # pages: a token page outside them is no page, and refuses its row.
        stepped = inside & (at < token_columns)
        for f in range(fields):
            span = tl.load(state_bytes + f)
            at_page = f * token_columns + at
            at_token = f * token_stride + at
            step_page = tl.load(token_pages + at_token, mask=stepped, other=0)
            outside = stepped & (
                (step_page < step_first) | (step_page + span > step_end)
            )
            tl.store(
                step_pages + at_page,
                tl.where(outside, NO_PAGE, step_page),
                mask=stepped,
            )
            beyond_any = tl.maximum(beyond_any, outside.to(tl.int32))

        # The token after each token: a staged token's next staged token
        # within the row, the row's last the prompt token after the chunk; a
        # token on the device precedes the token this step chooses.
        next_staged = tl.load(
            staged + at + 1, mask=real & (t + 1 < count), other=NONE
        )
        after = tl.where(t + 1 < count, next_staged, chunk_following)
        after = tl.where(is_staged, after, NONE)

        # The row of the slots' draft distributions a proposed token was drawn
        # from: the slot's row of `width - 1` columns, the token's column less
        # the next token's.
        proposed = (
            real
            & (~is_staged)
            & (t > 0)
            & (t < width)
            & (raw_device_id != NONE)
        )
        draft_row = slot * (width - 1) + t.to(tl.int64) - 1

        sample = _uniform(key0, key1, drawn_at, 0)
        accept = _uniform(key0, key1, drawn_at, 1)

        tl.store(ids + at, tl.where(real, token, 0).to(tl.uint32), mask=inside)
        tl.store(
            parents + at, tl.where(real, parent, -1).to(tl.int32), mask=inside
        )
        tl.store(
            positions + at, tl.where(real, rotary, 0).to(tl.int32), mask=inside
        )
        tl.store(draws + at, tl.where(real, sample, 0.0), mask=inside)
        tl.store(draws + tokens + at, tl.where(real, accept, 0.0), mask=inside)
        for depth in range(DRAFT_DRAWS):
            draft = _uniform(key0, key1, drawn_at + 1 + depth, DRAFT_STAGE)
            tl.store(
                draws + (2 + depth) * tokens + at,
                tl.where(real, draft, 0.0),
                mask=inside,
            )
        tl.store(
            following + at,
            tl.where(real, after, NONE).to(tl.uint32),
            mask=inside,
        )
        tl.store(
            drawn + at, tl.where(real, drawn_at, 0).to(tl.int32), mask=inside
        )
        tl.store(
            draft_rows + at,
            tl.where(proposed, draft_row, -1).to(tl.int32),
            mask=inside,
        )

    denied_bit = tl.where(tl.max(denied_any, axis=0) > 0, DENIED, 0)
    beyond_bit = tl.where(tl.max(beyond_any, axis=0) > 0, BEYOND, 0)
    tl.store(
        refused + row, (denied_bit | beyond_bit | state_beyond).to(tl.uint32)
    )
