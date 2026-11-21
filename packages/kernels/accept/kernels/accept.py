"""The acceptance of a speculative verification: which drafts stand.

A verification of ``R`` requests is ``T`` tokens, each request's certain
token and its drafts packed. Each program owns one request ``r`` and reads
its ``D + 1`` tokens through ``windows[r, :]``, the token at each offset (the
request's last token repeated past its end, ``0xFFFFFFFF`` for a request the
step does not hold). The draft after token ``t`` is ``drafts[t]`` (a
request's last token names no draft, ``0xFFFFFFFF``).

Which drafts stand is the deployment's rejection sampling method, which
``rates[0]`` states:

- standard (``rates[0] < 0``): the draft at offset ``j`` stands when the
  choice after its token is the draft, ``chosen[t] == drafts[t]``;
- synthetic (``rates[0] >= 0``, vLLM 0.34.0's ``"synthetic"`` method): it
  stands when its token's acceptance draw is below the offset's conditional
  rate, ``draws[t] < rates[j]``, whatever the tokens.

The request's agreed drafts are the first offset whose draft does not stand,
so a draft stands only once every earlier one stood, and its accepted prefix
ends on token ``firsts[r] + agreed[r]``.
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
    rates_ptr,
    draws_ptr,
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
        # stands for nothing.
        tokens = tl.load(
            windows_ptr + row * WIDTH + offsets, mask=within, other=NO_TOKEN
        )
        held = within & (tokens != NO_TOKEN)
        drafts = tl.load(drafts_ptr + tokens, mask=held, other=NO_TOKEN)

        # The method is the first offset's rate: a negative one is the
        # standard rule, which reads no draw. The last offset, `D`, carries
        # no draft and so no rate.
        synthetic = tl.load(rates_ptr) >= 0.0
        drafted = offsets < WIDTH - 1
        rates = tl.load(rates_ptr + offsets, mask=drafted, other=0.0)
        draws = tl.load(draws_ptr + tokens, mask=held & synthetic, other=1.0)
        chosen = tl.load(chosen_ptr + tokens, mask=held, other=0)
        drawn = (drafts != NO_TOKEN) & (draws < rates)
        stands = held & tl.where(synthetic, drawn, chosen == drafts)

        # The first offset whose draft does not stand: every draft before it
        # stands.
        agreed = tl.min(tl.where(stands, BLOCK, offsets), axis=0)
        first = tl.load(firsts_ptr + row)
        tl.store(agreed_ptr + row, agreed.to(tl.uint32))
        tl.store(last_ptr + row, (first + agreed).to(tl.uint32))
