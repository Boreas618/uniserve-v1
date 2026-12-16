"""The routed NVFP4 products' alphas, a Triton source of `nvfp4_fused_moe`.

Every scale the operator reads is a tensor scale that decodes its encoding
(``value = code · block scale · scale``): ``hidden_scale`` and ``gated_scale``
(``[1]``, the two products' activations), ``up_gate_scale`` (``[2, held]``, the
up rows' then the gate rows') and ``down_scale`` (``[held]``). The products
multiply codes of unit tensor scale, so their epilogues take, for held expert
``e``:

```text
up   = hidden_scale · up_scale[e] / gated_scale     the first product's up rows,
                                                    with the gated rows' encoder
gate = hidden_scale · gate_scale[e]                 its gate rows
down = gated_scale · down_scale[e]                  the second product
```

each ``[held]`` F32: the first product's epilogue evaluates
``act(gate · gate acc) · (up · up acc)``, whose NVFP4 encoding of unit tensor
scale is the gated row's under ``gated_scale``. The products and the quotient
are FP32 operations rounded to nearest; the scales stay on the device, so a
scale measured in the same step needs no host read.

The kernel body imports nothing but Triton.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch


@triton.jit
def _nvfp4_alphas_kernel(
    hidden_scale_ptr,
    gated_scale_ptr,
    up_gate_scale_ptr,
    down_scale_ptr,
    up_ptr,
    gate_ptr,
    down_ptr,
    held,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """The three ``[held]`` alphas; grid ``(cdiv(held, BLOCK),)``."""
    dependent_launch.prologue(PDL)
    hidden_scale = tl.load(hidden_scale_ptr)
    gated_scale = tl.load(gated_scale_ptr)

    experts = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = experts < held
    up = tl.load(up_gate_scale_ptr + experts, mask=mask, other=0.0)
    gate = tl.load(up_gate_scale_ptr + held + experts, mask=mask, other=0.0)
    down = tl.load(down_scale_ptr + experts, mask=mask, other=0.0)

    tl.store(
        up_ptr + experts,
        tl.math.div_rn(hidden_scale * up, gated_scale),
        mask=mask,
    )
    tl.store(gate_ptr + experts, hidden_scale * gate, mask=mask)
    tl.store(down_ptr + experts, gated_scale * down, mask=mask)
