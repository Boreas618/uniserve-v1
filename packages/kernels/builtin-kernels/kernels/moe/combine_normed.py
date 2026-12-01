"""The routes' weighted sum with each expert's output norm.

A Triton source of `mxfp4_fused_moe`.

A block whose experts normalize their outputs before the routes' weighted sum
(Ergo's per-expert RMSNorm) sums, for token ``t``, over its routes ``k`` whose
permuted row ``p = expanded[t, k]`` this rank computed (``p >= 0``):

```text
x      = products[p]                         BF16, read in FP32
e      = tile_to_expert[p / TILE]
y      = bf16(x · rsqrt(mean(x²) + eps) · norm[e])
out[t] = Σ_k weights[t, k] · y               FP32, rounded to out's type
```

The norm reads the route's whole row, so the block's experts are whole on the
rank. A route this rank does not hold (``p == -1``) or of a row past the live
ones (``p == -2``) adds nothing; a token with no held route gets zeros. One
program sums one token's routes; the hidden width ``HIDDEN`` is one tile of
``BLOCK`` lanes.

The kernel body imports nothing but Triton.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch


@triton.jit
def _combine_normed_kernel(
    products_ptr,
    expanded_ptr,
    weights_ptr,
    tile_to_expert_ptr,
    norm_ptr,
    out_ptr,
    tokens,
    eps,
    TOP: tl.constexpr,  # noqa: N803
    HIDDEN: tl.constexpr,  # noqa: N803
    TILE: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """Sum token ``program_id(0)``'s normalized routes."""
    dependent_launch.prologue(PDL)
    token = tl.program_id(0)
    if token >= tokens:
        return

    columns = tl.arange(0, BLOCK)
    inside = columns < HIDDEN
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOP):
        # The sort writes the maps as 32-bit words whose negative values mark
        # the routes without a row; the launch states them unsigned, so the
        # word is read back as the signed row it is.
        row = tl.load(expanded_ptr + token * TOP + k).to(tl.int32, bitcast=True)
        if row >= 0:
            weight = tl.load(weights_ptr + token * TOP + k).to(tl.float32)
            x = tl.load(
                products_ptr + row.to(tl.int64) * HIDDEN + columns,
                mask=inside,
                other=0.0,
            ).to(tl.float32)
            expert = tl.load(tile_to_expert_ptr + row // TILE)
            gain = tl.load(
                norm_ptr + expert.to(tl.int64) * HIDDEN + columns,
                mask=inside,
                other=0.0,
            )
            inverse = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
            routed = (x * inverse * gain).to(tl.bfloat16).to(tl.float32)
            total += routed * weight
    tl.store(
        out_ptr + token.to(tl.int64) * HIDDEN + columns,
        total.to(out_ptr.dtype.element_ty),
        mask=inside,
    )
