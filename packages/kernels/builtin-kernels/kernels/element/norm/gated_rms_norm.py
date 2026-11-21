"""Gated RMS normalization: the Triton source of the ``gated_rms_norm`` operator.

One program normalizes one contiguous row with FP32 statistics, scales it by the
per-channel weight and by an activation of the same row of the gate, and rounds
once when storing: the output norm of a gated delta network, normalized before it
is gated (FLA's ``RMSNormGated`` with ``norm_before_gate``). The activation is the
SiLU, or the sigmoid when the module is compiled with ``SIGMOID``
(``output_gate_type: "sigmoid"``). The row tile is compiled in; the row count
comes from the grid and ``columns`` from the launch.

The kernel body imports nothing but Triton: the operand checks and the launch
stay with the operator's Rust side.
"""

import triton
import triton.language as tl
from uniserve_kernels import dependent_launch


@triton.jit(do_not_specialize=["columns", "heads", "gate_token_stride"])
def _gated_rms_norm_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    y_ptr,
    columns,
    heads,
    gate_token_stride,
    eps,
    BLOCK: tl.constexpr,  # noqa: N803
    SIGMOID: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Normalize and gate one row per program.

    ``x`` and ``y`` are contiguous ``[rows, columns]`` (or ``[tokens, heads, columns]``)
    views, ``gate`` is either contiguous ``[rows, columns]`` (``heads == 1``,
    ``gate_token_stride == columns``) or strided ``[tokens, heads * columns]`` with row
    stride ``gate_token_stride``, and ``w`` is the ``[columns]`` weight. Every operand of
    the row is loaded before the store, so the output may alias either input.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < columns
    row_base = row * columns
    heads_i64 = heads.to(tl.int64)
    token = row // heads_i64
    head = row - token * heads_i64
    gate_base = token * gate_token_stride + head * columns
    x = tl.load(x_ptr + row_base + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + gate_base + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / columns
    normalized = x * tl.rsqrt(variance + eps) * w
    opened = 1.0 / (1.0 + tl.exp(-gate))
    if SIGMOID:
        y = normalized * opened
    else:
        y = normalized * (gate * opened)
    tl.store(y_ptr + row_base + offsets, y, mask=mask)
