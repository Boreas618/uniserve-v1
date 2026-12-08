"""Scaled residual layer normalization for ``scaled_residual_layer_norm``.

One program folds a channel-scaled, optionally biased update into the residual
row and stores the layer-normalized, affine-transformed result; the residual
itself is unchanged.

The kernel bodies import nothing but Triton: the launch-time wrapper, its
operand checks and its torch types stay with the operator's Rust side.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["eps", "scale_width", "width"])
def _scaled_residual_layer_norm_kernel(
    hidden_ptr,
    update_ptr,
    update_bias_ptr,
    scale_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    eps,
    scale_width,
    width,
    HAS_UPDATE_BIAS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
):
    """Fuse a scaled residual update with layer normalization."""
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    offsets = row * width + columns

    hidden = tl.load(hidden_ptr + offsets, mask=columns < width, other=0.0).to(
        tl.float32
    )
    update = tl.load(update_ptr + offsets, mask=columns < width, other=0.0).to(
        tl.float32
    )
    if HAS_UPDATE_BIAS:
        update += tl.load(
            update_bias_ptr + columns, mask=columns < width, other=0.0
        ).to(tl.float32)
    scale = tl.load(
        scale_ptr + tl.where(scale_width == 1, 0, columns),
        mask=columns < width,
        other=0.0,
    ).to(tl.float32)

    residual = hidden + update * scale
    mean = tl.sum(residual, axis=0) / width
    # Masked lanes center to zero so they contribute nothing to the variance.
    centered = tl.where(columns < width, residual - mean, 0.0)
    inverse_std = tl.rsqrt(tl.sum(centered * centered, axis=0) / width + eps)
    weight = tl.load(weight_ptr + columns, mask=columns < width, other=0.0).to(
        tl.float32
    )
    bias = tl.load(bias_ptr + columns, mask=columns < width, other=0.0).to(
        tl.float32
    )

    tl.store(
        output_ptr + offsets,
        centered * inverse_std * weight + bias,
        mask=columns < width,
    )
