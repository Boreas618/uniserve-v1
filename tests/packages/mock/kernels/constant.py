"""Writes one constant U32 token id at every position."""

import triton
import triton.language as tl


@triton.jit
def constant(
    out_ptr,
    count,
    BLOCK: tl.constexpr,  # noqa: N803
    VALUE: tl.constexpr,  # noqa: N803
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        out_ptr + index,
        tl.full((BLOCK,), VALUE, tl.uint32),
        mask=index < count,
    )
