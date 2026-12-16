"""Accepts a fixed draft prefix per request in speculative verification."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "tokens"])
def prefix(
    chosen_ptr,
    ids_ptr,
    parents_ptr,
    offsets_ptr,
    commit_ptr,
    committed_ptr,
    rows,
    tokens,
    BLOCK: tl.constexpr,  # noqa: N803
    ACCEPT: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(0)
    if row >= rows:
        return

    start = tl.load(offsets_ptr + row).to(tl.int64)
    end = tl.load(offsets_ptr + row + 1).to(tl.int64)
    count = (end - start).to(tl.int32)
    j = tl.arange(0, BLOCK)

    if count > 0:
        in_row = j < count
        pos = start + j
        parents = tl.load(parents_ptr + pos, mask=in_row, other=-1)
        chosen = tl.load(chosen_ptr + pos, mask=in_row, other=0)

        valid_draft = (j > 0) & in_row & (parents >= 0) & (parents < count)
        max_drafts = tl.sum(valid_draft.to(tl.uint32), axis=0)
        kept = tl.minimum(tl.full((), ACCEPT, tl.uint32), max_drafts).to(
            tl.int32
        )

        standing = in_row & ((j == 0) | (valid_draft & (j <= kept)))
        has_next = in_row & ((j + 1) < count) & ((j + 1) <= kept)
        next_id = tl.load(ids_ptr + pos + 1, mask=has_next, other=0)
        committed = tl.where(has_next, next_id, chosen)

        tl.store(
            commit_ptr + pos,
            tl.where(standing, 1, 0).to(tl.uint32),
            mask=in_row,
        )
        tl.store(committed_ptr + pos, committed, mask=in_row)

    if row == rows - 1:
        for off in range(end.to(tl.int32), tokens.to(tl.int32), BLOCK):
            idx = off + j
            tail_mask = idx < tokens
            tl.store(
                commit_ptr + idx,
                tl.zeros([BLOCK], dtype=tl.uint32),
                mask=tail_mask,
            )
            tl.store(
                committed_ptr + idx,
                tl.zeros([BLOCK], dtype=tl.uint32),
                mask=tail_mask,
            )
