"""Gated activation: the Triton source of the ``act_and_mul`` operator.

Programs tile the flattened contiguous output, so no row width leaves a
mostly-masked tail program. ``gate`` and ``value`` are arbitrary views whose
rows are each one stride apart and unit-strided per channel; the activation
evaluates in FP32 and the product rounds to the output type.

The kernel body imports nothing but Triton: the launch-time wrapper, its operand
checks and its torch types stay with the operator's Rust side.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from evoserve_kernels import dependent_launch

#: sqrt(8 / pi) and sqrt(1 / 2): constants of the two GELU forms.
_SQRT_8_OVER_PI = tl.constexpr(1.5957691216057308)
_SQRT_HALF = tl.constexpr(0.7071067811865476)

#: The gate below which the exact GELU takes its scaled tail form: erfc of
#: -x / sqrt(2) is still normal in FP32 here (about 4e-33).
_GELU_TAIL = tl.constexpr(-12.0)


@triton.jit
def activate(gate, ACTIVATION: tl.constexpr):  # noqa: N803
    """Apply the named gate activation to an FP32 tile.

    The activations every gated program evaluates (``act_and_mul``, the
    routed experts' ``moe/dequant_experts.py``), by their names: ``silu``,
    ``sigmoid``, ``gelu_tanh``, ``gelu``, and the ungated ``relu2``.
    """
    if ACTIVATION == "silu":
        return gate / (1.0 + tl.exp(-gate))
    elif ACTIVATION == "sigmoid":
        # An attention's output gate: the logistic sigmoid alone, saturating
        # to exact 0 and 1.
        return 1.0 / (1.0 + tl.exp(-gate))
    elif ACTIVATION == "relu2":
        # Non-gated squared ReLU: evaluated in FP32 and rounded once on store.
        positive = tl.maximum(gate, 0.0)
        return positive * positive
    elif ACTIVATION == "gelu_tanh":
        # 0.5 * x * (1 + tanh(u)) equals x * sigmoid(2u) for
        # u = sqrt(2 / pi) * (x + 0.044715 x^3); the sigmoid form needs
        # one exponential and saturates to exact 0 and x at both ends.
        inner = _SQRT_8_OVER_PI * (gate + 0.044715 * gate * gate * gate)
        return gate / (1.0 + tl.exp(-inner))
    else:
        # x * Phi(x) with Phi(x) = erfc(z) / 2, z = -x / sqrt(2). The
        # complementary error function keeps its relative accuracy for a
        # negative gate, where `1 + erf(x / sqrt(2))` cancels (to exactly zero
        # in FP32 below about x = -5.5), so the activation's tail of tiny
        # values survives instead of collapsing to zero. For a positive gate
        # erfc lies in [1, 2] and equals `1 + erf` to its rounding.
        z = -gate * _SQRT_HALF
        head = 0.5 * gate * libdevice.erfc(z)
        # A negative gate's erfc(z) falls below FP32's smallest normal past
        # x = -13.0, where libdevice, compiled flushing subnormals to zero,
        # returns zero. Past x = -12 the tail is therefore erfcx(z) exp(-z^2),
        # the scaled function (about 1 / (z sqrt(pi))) times the Gaussian,
        # with the Gaussian split into two normal factors exp(-x^2 / 4):
        # every factor stays normal down to x = -18.7, and only the last plain
        # multiply, which keeps subnormals, steps below 2^-126. The
        # exponential's argument carries its rounding into the result, a few
        # ulps of FP32 at these gates, so the direct form serves every gate
        # above the threshold. An unselected lane's overflow (erfcx of a
        # large negative z) is discarded by the select.
        root = tl.exp(-0.25 * gate * gate)
        tail = 0.5 * gate * libdevice.erfcx(z) * root * root
        return tl.where(gate < _GELU_TAIL, tail, head)


@triton.jit(
    do_not_specialize=["elements", "gate_row_stride", "value_row_stride"]
)
def _act_and_mul_kernel(
    gate_ptr,
    value_ptr,
    out_ptr,
    elements,
    gate_row_stride,
    value_row_stride,
    n_cols: tl.constexpr,  # noqa: N803
    ACTIVATION: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    WIDE: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
    stepwise: tl.constexpr,
):
    """Store ``act(gate) * value`` for one block of the flattened output.

    Grid: ``ceil(elements / BLOCK)`` programs over the contiguous
    ``[rows, n_cols]`` output. Gate rows start ``gate_row_stride`` and value
    rows ``value_row_stride`` elements apart. ``WIDE`` computes offsets in
    int64, which launches whose input or output spans ``2**31`` elements
    require. ``PDL`` launches run the dependent-launch prologue before the
    first load.
    """
    dependent_launch.prologue(PDL)

    start = tl.program_id(0)
    if WIDE:
        start = start.to(tl.int64)
    offsets = start * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    row = offsets // n_cols
    column = offsets - row * n_cols

    gate = tl.load(
        gate_ptr + row * gate_row_stride + column, mask=mask, other=0.0
    ).to(tl.float32)
    activated = activate(gate, ACTIVATION)
    if ACTIVATION == "relu2":
        out = activated
    else:
        value = tl.load(
            value_ptr + row * value_row_stride + column, mask=mask, other=0.0
        ).to(tl.float32)
        if stepwise:
            activated = activated.to(gate_ptr.dtype.element_ty).to(tl.float32)
        out = activated * value
    tl.store(out_ptr + offsets, out, mask=mask)
