"""The gated residual of an adaptive-norm block: the ``gated_residual`` source.

One program updates one block of one contiguous activation row:

```text
out[row] = residual[row] + gate[rows[row]] · update[row]
```

``gate`` is a modulation table whose row ``rows[row]`` holds the row's gate,
``gate_row_stride`` elements after the one before it. The product rounds to
the activation's type before the sum, and the sum rounds once more, as the
gather of the gate rows and the two eager element-wise products it fuses
round them: each loads its operands in FP32 and stores its result in the
activation's type. The kernel is compiled without fused multiply-adds, so the
product is rounded before it is added.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["gate_row_stride"])
def _gated_residual_kernel(
    residual_ptr,
    update_ptr,
    gate_ptr,
    row_indices_ptr,
    out_ptr,
    gate_row_stride,
    WIDTH: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Write ``BLOCK`` columns of one row of ``out``.

    Grid: ``(rows, ceil(WIDTH / BLOCK))``. ``WIDTH`` is the row's elements,
    the activation rows being contiguous and ``WIDTH`` apart.
    """
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < WIDTH
    offsets = row * WIDTH + columns
    activation = out_ptr.dtype.element_ty

    modulation_row = tl.load(row_indices_ptr + row).to(tl.int64)
    gate = tl.load(
        gate_ptr + modulation_row * gate_row_stride + columns,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    update = tl.load(update_ptr + offsets, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0)

    gated = (gate * update.to(tl.float32)).to(
        activation, fp_downcast_rounding="rtne"
    )
    total = residual.to(tl.float32) + gated.to(tl.float32)
    tl.store(
        out_ptr + offsets,
        total.to(activation, fp_downcast_rounding="rtne"),
        mask=mask,
    )
