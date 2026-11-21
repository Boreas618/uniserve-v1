"""Single-pass chosen-token log-probability and rank from raw logits.

One program reads one row of raw logits once using online log-sum-exp while
counting entries strictly larger than the chosen token's logit, avoiding the
``[rows, vocabulary]`` log-probabilities allocation and write when no top-k
candidates are requested.
"""

import triton
import triton.language as tl
from uniserve_kernels import dependent_launch


@triton.jit(do_not_specialize=["rows", "columns"])
def _logprob_score_kernel(
    logits_ptr,
    tokens_ptr,
    out_ptr,
    ranks_ptr,
    rows,
    columns,
    STEP: tl.constexpr,  # noqa: N803
    requested_ptr,
    SELECTED: tl.constexpr,  # noqa: N803
    REQUESTED_STRIDE: tl.constexpr,  # noqa: N803
    LEAST: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Compute chosen-token log-probability and rank in one streaming pass.

    ``logits`` is ``[rows, columns]``, ``tokens`` ``[rows]`` i32 (negative or
    out-of-range reports ``0.0`` and rank ``0``), ``out`` ``[rows]`` FP32, and
    ``ranks`` ``[rows]`` i32. Grid: (rows,).
    """
    dependent_launch.prologue(PDL)

    row = tl.program_id(0).to(tl.int64)

    # A row whose request asks for less than this kernel computes stores nothing: its outputs
    # are read for no request.
    if SELECTED:
        asked = tl.load(requested_ptr + row * REQUESTED_STRIDE)
        if asked < LEAST:
            return
    base = row * columns
    token = tl.load(tokens_ptr + row).to(tl.int64)
    inside = (token >= 0) & (token < columns)
    chosen = tl.load(logits_ptr + base + token, mask=inside, other=0.0).to(
        tl.float32
    )

    running_max = tl.full((), -float("inf"), tl.float32)
    denom = tl.zeros((), dtype=tl.float32)
    above = tl.zeros((), dtype=tl.int32)

    for start in range(0, columns, STEP):
        offsets = start + tl.arange(0, STEP)
        mask = offsets < columns
        vals = tl.load(
            logits_ptr + base + offsets, mask=mask, other=-float("inf")
        ).to(tl.float32)
        tile_max = tl.max(vals, axis=0)
        new_max = tl.maximum(running_max, tile_max)
        finite = new_max > -float("inf")
        scale = tl.where(finite, tl.exp(running_max - new_max), 0.0)
        exps = tl.where(mask & finite, tl.exp(vals - new_max), 0.0)
        denom = denom * scale + tl.sum(exps, axis=0)
        running_max = new_max
        above += tl.sum((vals > chosen).to(tl.int32), axis=0)

    logsumexp = running_max + tl.log(denom)
    logprob = chosen - logsumexp
    tl.store(out_ptr + row, tl.where(inside, logprob, 0.0))
    tl.store(ranks_ptr + row, tl.where(inside, above + 1, 0))
