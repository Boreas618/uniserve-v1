"""The moves of a compacted tree path's cache entries (``compact_entries``).

``commit`` commits a tree's standing path as a prefix of its row: the
``k``-th standing token, at row index ``i_k >= k``, moves to index ``k``, and
``commit`` states each move as step token indices
(``cache_from[first + k] = first + i_k``, ``cache_into[first + k] = first +
k``, ``-1`` where no entry moves). This program applies the moves to one
appended context: every field of every layer of it, each a ``[units, page,
entry]`` view whose entry of cache slot ``unit * page + offset`` is unit
strided, through that context's own cache slot of each token in the view's
layer (``slots[layer]``, under the layer's page table its rows write). A
view's ``unit`` is a page's index in the device arena at the page's
alignment, its unit stride the alignment's words.

Within a row the moves run in increasing ``k``, one after the other: a move
reads index ``i_k`` and writes ``k``, every later move reads past ``k``
(``i_j >= j > k``), and an earlier move wrote below ``k``, so a move never
reads an entry an earlier one wrote and every entry it overwrites was read
first (a path 0, 2, 3 moves 2 to 1, then 3 to 2). Rows hold distinct slots,
fields distinct storage and the chunks of an entry distinct words, so each
program owns one row, one view and one chunk of the entry.

The views are words of the entry's storage (``u32`` or ``u8``, whichever the
launch states); a view the launch does not bind is never read.
"""

import triton
import triton.language as tl

# A cache slot no entry has, and a row on no slot.
NONE = tl.constexpr(0xFFFFFFFF)

# The fields of a row of `rows`.
FIELDS = tl.constexpr(6)


@triton.jit
def _view(
    v,
    v0, v1, v2, v3, v4, v5, v6, v7,
    v8, v9, v10, v11, v12, v13, v14, v15,
    v16, v17, v18, v19, v20, v21, v22, v23,
    v24, v25, v26, v27, v28, v29, v30, v31,
):  # fmt: skip
    """The view a program moves the entries of: the ``v``-th."""
    view = tl.where(v == 1, v1, v0)
    view = tl.where(v == 2, v2, view)
    view = tl.where(v == 3, v3, view)
    view = tl.where(v == 4, v4, view)
    view = tl.where(v == 5, v5, view)
    view = tl.where(v == 6, v6, view)
    view = tl.where(v == 7, v7, view)
    view = tl.where(v == 8, v8, view)
    view = tl.where(v == 9, v9, view)
    view = tl.where(v == 10, v10, view)
    view = tl.where(v == 11, v11, view)
    view = tl.where(v == 12, v12, view)
    view = tl.where(v == 13, v13, view)
    view = tl.where(v == 14, v14, view)
    view = tl.where(v == 15, v15, view)
    view = tl.where(v == 16, v16, view)
    view = tl.where(v == 17, v17, view)
    view = tl.where(v == 18, v18, view)
    view = tl.where(v == 19, v19, view)
    view = tl.where(v == 20, v20, view)
    view = tl.where(v == 21, v21, view)
    view = tl.where(v == 22, v22, view)
    view = tl.where(v == 23, v23, view)
    view = tl.where(v == 24, v24, view)
    view = tl.where(v == 25, v25, view)
    view = tl.where(v == 26, v26, view)
    view = tl.where(v == 27, v27, view)
    view = tl.where(v == 28, v28, view)
    view = tl.where(v == 29, v29, view)
    view = tl.where(v == 30, v30, view)
    view = tl.where(v == 31, v31, view)
    return view


@triton.jit
def compact_entries(
    v0, v1, v2, v3, v4, v5, v6, v7,
    v8, v9, v10, v11, v12, v13, v14, v15,
    v16, v17, v18, v19, v20, v21, v22, v23,
    v24, v25, v26, v27, v28, v29, v30, v31,
    l0, l1, l2, l3, l4, l5, l6, l7,
    l8, l9, l10, l11, l12, l13, l14, l15,
    l16, l17, l18, l19, l20, l21, l22, l23,
    l24, l25, l26, l27, l28, l29, l30, l31,
    rows,  # *u32 [rows, FIELDS]
    slots,  # *u32 [layers, tokens]: each token's cache slot in each layer
    cache_into,  # *i32 [tokens]: the token index each move writes
    cache_from,  # *i32 [tokens]: the token index each move reads
    unit_stride,  # words between two units of a view
    slot_stride,  # words between two entries of a unit
    units,  # the units of a view
    token_count,  # the step's tokens
    ENTRY: tl.constexpr,  # noqa: N803  the words of one entry
    PAGE: tl.constexpr,  # noqa: N803  the cache slots of one unit
    BLOCK: tl.constexpr,  # noqa: N803  an entry's words a program moves
    SCAN: tl.constexpr,  # noqa: N803  the tokens one read for moves covers
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    view = _view(
        tl.program_id(1),
        v0, v1, v2, v3, v4, v5, v6, v7,
        v8, v9, v10, v11, v12, v13, v14, v15,
        v16, v17, v18, v19, v20, v21, v22, v23,
        v24, v25, v26, v27, v28, v29, v30, v31,
    )  # fmt: skip
    # The layer of the view, whose cache slots the moves address it by.
    layer = _view(
        tl.program_id(1),
        l0, l1, l2, l3, l4, l5, l6, l7,
        l8, l9, l10, l11, l12, l13, l14, l15,
        l16, l17, l18, l19, l20, l21, l22, l23,
        l24, l25, l26, l27, l28, l29, l30, l31,
    )  # fmt: skip
    layer_slots = slots + layer.to(tl.int64) * token_count
    word = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    in_entry = word < ENTRY

    fields = rows + row * FIELDS
    slot = tl.load(fields)
    first = tl.load(fields + 1).to(tl.int64)
    count = tl.load(fields + 2).to(tl.int32)
    # A row reads and moves only its tokens inside the step.
    count = tl.minimum(count, tl.maximum(token_count - first, 0).to(tl.int32))
    if slot != NONE:
        for begin in range(0, count, SCAN):
            # Most rows move nothing: a block of tokens is read for moves
            # once, and walked one move at a time only when it holds one.
            t = begin + tl.arange(0, SCAN)
            into = tl.load(cache_into + first + t, mask=t < count, other=-1)
            if tl.max(into, 0) >= 0:
                for j in range(0, tl.minimum(SCAN, count - begin)):
                    at = first + begin + j
                    destination = tl.load(cache_into + at).to(tl.int64)
                    source = tl.load(cache_from + at).to(tl.int64)
                    # A move names two tokens of the step, each with an
                    # entry inside the view, or it moves nothing.
                    named = (destination >= 0) & (destination < token_count)
                    named &= (source >= 0) & (source < token_count)
                    if named:
                        read = tl.load(layer_slots + source).to(tl.int64)
                        written = tl.load(layer_slots + destination).to(
                            tl.int64
                        )
                        held_read = (read != NONE) & (read // PAGE < units)
                        held_written = (written != NONE) & (
                            written // PAGE < units
                        )
                        if held_read & held_written:
                            held = tl.load(
                                view
                                + (read // PAGE) * unit_stride
                                + (read % PAGE) * slot_stride
                                + word,
                                mask=in_entry,
                            )
                            tl.store(
                                view
                                + (written // PAGE) * unit_stride
                                + (written % PAGE) * slot_stride
                                + word,
                                held,
                                mask=in_entry,
                            )
                            # A later move may overwrite the entry this one
                            # read (2 to 1, then 3 to 2), and a word can be
                            # held by more than one thread: every thread's
                            # reads of this move end before a later move's
                            # stores begin.
                            tl.debug_barrier()
