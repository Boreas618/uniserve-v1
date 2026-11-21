"""In-place residual-add RMS normalization for `BuiltinAddRmsNorm`.

One program adds one row of ``x`` into ``r`` in place, keeps the FP32 sum as
the updated residual stream, normalizes that sum, and rounds once into each
output. Taking a single ``r_ptr`` operand lets the Wasm kernel pass
``Arg::Write(residual)`` once without handle aliasing, temporary allocation, or
an extra copy back into ``residual``.
"""

import triton
import triton.language as tl
from evoserve_kernels import dependent_launch


@triton.jit(do_not_specialize=["columns"])
def _add_rms_norm_inplace_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    columns,
    eps,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
    CENTRED: tl.constexpr,  # noqa: N803
):
    """Add ``x`` into ``r`` in place and write the RMS-normalized sum to ``y``.

    ``x``, ``r``, ``w``, and ``y`` are packed contiguous row operands. Each
    program finishes loading its entire row from ``r_ptr`` before storing the
    updated FP32 residual sum back into ``r_ptr``, so the in-place update is
    race-free and bit-identical to the out-of-place formulation.
    """
    dependent_launch.prologue(PDL)

    # Rows are contiguous; int64 row bases keep offsets past 2**31 valid.
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < columns
    row_base = row * columns
    x = tl.load(x_ptr + row_base + offsets, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row_base + offsets, mask=mask, other=0.0).to(tl.float32)
    c = x + r

    # Both outputs derive from the same FP32 sum: ``r_ptr`` carries the updated
    # residual stream in place and ``y_ptr`` carries its normalized projection.
    w = tl.load(w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # A zero-centred weight scales by `1 + w`, the one added in FP32.
    if CENTRED:
        w = w + 1.0
    variance = tl.sum(c * c, axis=0) / columns
    y = c * tl.rsqrt(variance + eps) * w
    tl.store(r_ptr + row_base + offsets, c, mask=mask)
    tl.store(y_ptr + row_base + offsets, y, mask=mask)
