"""The acceptance of a speculative verification: which drafts stand.

A verification of ``R`` requests is ``T`` tokens, each request's certain
token and its drafts packed. Each program owns one request ``r`` and reads
its ``D + 1`` tokens through ``windows[r, :]``, the token at each offset (the
request's last token repeated past its end, ``0xFFFFFFFF`` for a request the
step does not hold). The choice after token ``t`` agrees when it is the draft
that follows it, ``chosen[t] == drafts[t]`` (a request's last token names no
draft, ``0xFFFFFFFF``). The request's agreed drafts are the first offset whose
choice does not agree, and its accepted prefix ends on token
``firsts[r] + agreed[r]``.
"""

import triton
import triton.language as tl

NO_TOKEN = tl.constexpr(0xFFFFFFFF)


@triton.jit(do_not_specialize=["rows"])
def accept(
    chosen_ptr,
    drafts_ptr,
    windows_ptr,
    firsts_ptr,
    agreed_ptr,
    last_ptr,
    rows,
    WIDTH: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """``agreed[r]`` and ``last[r]`` of request ``r``, one program a request."""
    row = tl.program_id(0)
    if row < rows:
        offsets = tl.arange(0, BLOCK)
        within = offsets < WIDTH

        # The request's token at each offset; one the step does not hold
        # agrees nothing.
        tokens = tl.load(
            windows_ptr + row * WIDTH + offsets, mask=within, other=NO_TOKEN
        )
        held = within & (tokens != NO_TOKEN)
        chosen = tl.load(chosen_ptr + tokens, mask=held, other=0)
        drafts = tl.load(drafts_ptr + tokens, mask=held, other=NO_TOKEN)
        agrees = held & (chosen == drafts)

        # The first offset that does not agree: every draft before it stands.
        agreed = tl.min(tl.where(agrees, BLOCK, offsets), axis=0)
        first = tl.load(firsts_ptr + row)
        tl.store(agreed_ptr + row, agreed.to(tl.uint32))
        tl.store(last_ptr + row, (first + agreed).to(tl.uint32))
