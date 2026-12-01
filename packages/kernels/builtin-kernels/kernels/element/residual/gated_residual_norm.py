"""The Triton source of the ``gated_residual_norm`` operator.

It is a sublayer's boundary over an FP32 residual stream with a gated residual
and sandwich norms.

One program computes one row, in FP32, as Ergo's reference composes it
(Hugging Face's ``ErgoDecoderLayer``, vLLM's ``ergo_residual_norm``):

```text
shared   = bf16(shared / sqrt(mean(shared²) + eps) · shared_weight)  SHARED
branch   = bf16(branch + shared)                                      SHARED
branch   = branch · rsqrt(mean(branch²) + eps) · post_weight
c        = sigmoid(gate)
residual = c · branch + r(gate) · residual
next     = rnd(residual · rsqrt(mean(residual²) + eps) · next_weight)
```

with ``r(s) = sqrt(1 − c²)`` for ``s < 1`` and ``c · sqrt(2 e^−s + e^−2s)``
otherwise (the same value without the cancellation of ``1 − c²`` at large
``s``), and ``rnd`` the rounding to ``next``'s element type. Without
``BRANCH`` the program normalizes the residual alone (``next`` only), the
stack's first norm. The residual is read and written in place. The row is
one tile of ``BLOCK`` columns.

The kernel body imports nothing but Triton.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch


@triton.jit
def _gated_residual_norm_kernel(
    branch_ptr,
    shared_ptr,
    shared_weight_ptr,
    post_weight_ptr,
    gate_ptr,
    residual_ptr,
    next_weight_ptr,
    next_ptr,
    columns,
    eps,
    BRANCH: tl.constexpr,  # noqa: N803
    SHARED: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr = False,  # noqa: N803
):
    """Compute row ``program_id(0)``'s boundary."""
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < columns
    offsets = row * columns + cols

    residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    if BRANCH:
        branch = tl.load(branch_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        if SHARED:
            shared = tl.load(shared_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            shared_weight = tl.load(
                shared_weight_ptr + cols, mask=mask, other=0.0
            )
            rms = tl.sqrt(tl.sum(shared * shared, axis=0) / columns + eps)
            shared = (
                (shared / rms * shared_weight).to(tl.bfloat16).to(tl.float32)
            )
            branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
        post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
        branch = branch * tl.rsqrt(
            tl.sum(branch * branch, axis=0) / columns + eps
        )
        branch = branch * post_weight

        gate = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        coefficient = tl.sigmoid(gate)
        large = coefficient * tl.sqrt(2.0 * tl.exp(-gate) + tl.exp(-2.0 * gate))
        small = tl.sqrt(1.0 - coefficient * coefficient)
        kept = tl.where(gate < 1.0, small, large)
        residual = coefficient * branch + kept * residual
        tl.store(residual_ptr + offsets, residual, mask=mask)

    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    inverse = tl.rsqrt(tl.sum(residual * residual, axis=0) / columns + eps)
    tl.store(
        next_ptr + offsets,
        (residual * inverse * next_weight).to(next_ptr.dtype.element_ty),
        mask=mask,
    )
