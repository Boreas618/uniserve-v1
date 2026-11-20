"""Accepts a fixed draft prefix per request in a speculative verification step."""

import triton
import triton.language as tl


@triton.jit
def prefix(
    windows_ptr,
    firsts_ptr,
    agreed_ptr,
    last_ptr,
    rows,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ACCEPT: tl.constexpr,
):
    request = tl.program_id(0)
    if request >= rows:
        return

    cols = tl.arange(0, BLOCK)
    row_base = windows_ptr + request * WIDTH
    cur = tl.load(row_base + cols, mask=cols < WIDTH, other=0xFFFFFFFF)
    nxt = tl.load(row_base + cols + 1, mask=(cols + 1) < WIDTH, other=0xFFFFFFFF)

    # A valid draft slot exists between adjacent distinct non-padding entries of `windows[request]`.
    valid_draft = (
        ((cols + 1) < WIDTH) & (cur != 0xFFFFFFFF) & (nxt != 0xFFFFFFFF) & (nxt != cur)
    )
    max_drafts = tl.sum(valid_draft.to(tl.uint32), axis=0)
    kept = tl.minimum(tl.full((), ACCEPT, tl.uint32), max_drafts)

    first = tl.load(firsts_ptr + request)
    tl.store(agreed_ptr + request, kept)
    tl.store(last_ptr + request, first + kept)
