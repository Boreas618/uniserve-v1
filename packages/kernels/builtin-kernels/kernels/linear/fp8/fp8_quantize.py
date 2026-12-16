"""Per-tensor E4M3 encoding: the Triton source of the ``fp8_quantize`` operator.

```text
out = e4m3(clamp(x / scale[0], -448, 448))        rounded to nearest even
```

``scale`` is one FP32 word in device memory, the tensor scale that decodes the
codes (a calibrated checkpoint's, or one ``dynamic_scale`` measured). The
quotient is ``div_rn``, the IEEE division the formula states, and Triton's
conversion to ``float8e4nv`` is the round-to-nearest-even
``cvt.rn.satfinite.e4m3x2.f32``, so a code is the formula's exactly.

The kernel body imports nothing but Triton.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch

#: The largest finite E4M3 magnitude.
E4M3_MAX = tl.constexpr(448.0)


@triton.jit
def _fp8_quantize_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    columns,
    x_row_stride,
    out_row_stride,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Encode a row's block; grid ``(rows, cdiv(columns, BLOCK))``.

    ``x`` and ``out`` are ``[rows, columns]`` with unit column stride, their
    rows ``x_row_stride`` and ``out_row_stride`` elements apart.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    index = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = index < columns

    scale = tl.load(scale_ptr)
    x = tl.load(x_ptr + row * x_row_stride + index, mask=live, other=0.0)
    scaled = tl.clamp(
        tl.math.div_rn(x.to(tl.float32), scale), -E4M3_MAX, E4M3_MAX
    )
    tl.store(
        out_ptr + row * out_row_stride + index,
        scaled.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=live,
    )
