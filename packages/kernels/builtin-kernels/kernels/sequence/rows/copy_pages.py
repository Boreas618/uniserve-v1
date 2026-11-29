"""Copies of recurrent-state pages inside the device arena (``copy_pages``).

A step of several tokens a request (a verification of drafts) keeps the state
after each token in a page of its own; once ``commit`` knows how many of them
stand, the state after the last standing one becomes the request's live state.
This program copies it, every layer field of the overwritten context in one
launch:

```text
arena[into[f, r] ..][.. bytes[f]] = arena[from[f, s] ..][.. bytes[f]]
    for every row r with s = pick[r] >= 0, every field f,
    where both pages are named (a non-negative offset) and differ
```

Offsets are byte offsets in the arena, ``-1`` (``u64::MAX``) for no page.
Every page of the arena starts at a multiple of 256 bytes, so the program
moves 32-bit words, and the last ``bytes[f] % 4`` bytes of a field one byte
at a time. A program is one (row, field, lane of chunks): lane ``c`` of ``C``
copies the chunks of ``CHUNK`` words ``c, c + C, c + 2C, ...`` of the page,
so the grid's lanes cover a page of any size. The pages
of two rows of one field are distinct, as are a row's pages of two fields, so
no two programs write one byte; a source page is no row's live page, so no
program reads what another writes.
"""

import triton
import triton.language as tl


@triton.jit
def copy_pages(
    arena,  # *u8 [arena bytes]
    into,  # *i64 [fields, rows]: each row's live page of each field
    source,  # *i64 [fields, sources]: the pages a row may take its state from
    pick,  # *i32 [rows]: the source column each row takes, -1 for none
    sizes,  # *i64 [fields]: the bytes of a page of each field
    rows,  # the rows of `into`
    sources,  # the columns of `source`
    CHUNK: tl.constexpr,  # noqa: N803  the words one program copies
    TILE: tl.constexpr,  # noqa: N803  the words one pass of a program copies
):
    row = tl.program_id(0).to(tl.int64)
    field = tl.program_id(1).to(tl.int64)
    chunk = tl.program_id(2).to(tl.int64)

    column = tl.load(pick + row).to(tl.int64)
    if (column >= 0) & (column < sources):
        target = tl.load(into + field * rows + row)
        origin = tl.load(source + field * sources + column)
        if (target >= 0) & (origin >= 0) & (target != origin):
            size = tl.load(sizes + field)
            words = size // 4
            # Pages start at multiples of 256 bytes: their words are aligned.
            target_words = (arena + target).to(tl.pointer_type(tl.int32))
            origin_words = (arena + origin).to(tl.pointer_type(tl.int32))

            lanes = tl.num_programs(2).to(tl.int64)
            for first in range(chunk * CHUNK, words, lanes * CHUNK):
                last = tl.minimum(first + CHUNK, words)
                for start in range(first, last, TILE):
                    word = start + tl.arange(0, TILE)
                    held = word < last
                    value = tl.load(origin_words + word, mask=held)
                    tl.store(target_words + word, value, mask=held)

            # The bytes past the last whole word, copied by the field's
            # first lane.
            if chunk == 0:
                tail = words * 4 + tl.arange(0, 4)
                held = tail < size
                value = tl.load(arena + origin + tail, mask=held)
                tl.store(arena + target + tail, value, mask=held)
