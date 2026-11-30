"""Build module for vectorized single-CTA-per-row Blackwell PDL BF16 row-norm kernels."""

from evoserve_compile import cuda

RMS_SIGNATURE = {
    "x": "*bf16",
    "w": "*bf16",
    "y": "*bf16",
    "rows": "i64",
    "columns": "i32",
    "eps": "fp32",
    "centred": "i32",
}

GRN_SIGNATURE = {
    "branch": "*bf16",
    "shared": "*bf16",
    "shared_weight": "*fp32",
    "post_weight": "*fp32",
    "gate": "*fp32",
    "residual": "*fp32",
    "next_weight": "*fp32",
    "next": "*bf16",
    "rows": "i64",
    "columns": "i32",
    "eps": "fp32",
}

KERNELS = {
    "evoserve_rms_norm_bf16": (8, RMS_SIGNATURE, ("w",)),
    "evoserve_gated_residual_norm_plain_w8_bf16": (8, GRN_SIGNATURE, ("next_weight",)),
    "evoserve_gated_residual_norm_plain_w16_bf16": (16, GRN_SIGNATURE, ("next_weight",)),
    "evoserve_gated_residual_norm_plain_w32_bf16": (32, GRN_SIGNATURE, ("next_weight",)),
    "evoserve_gated_residual_norm_plain_w16c2_bf16": (16, GRN_SIGNATURE, ("next_weight",)),
    "evoserve_gated_residual_norm_branch_w8_bf16": (
        8,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate"),
    ),
    "evoserve_gated_residual_norm_branch_w16_bf16": (
        16,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate"),
    ),
    "evoserve_gated_residual_norm_branch_w32_bf16": (
        32,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate"),
    ),
    "evoserve_gated_residual_norm_branch_w16c2_bf16": (
        16,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate"),
    ),
    "evoserve_gated_residual_norm_shared_w8_bf16": (
        8,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate", "shared_weight"),
    ),
    "evoserve_gated_residual_norm_shared_w16_bf16": (
        16,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate", "shared_weight"),
    ),
    "evoserve_gated_residual_norm_shared_w32_bf16": (
        32,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate", "shared_weight"),
    ),
    "evoserve_gated_residual_norm_shared_w16c2_bf16": (
        16,
        GRN_SIGNATURE,
        ("next_weight", "post_weight", "gate", "shared_weight"),
    ),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, signature, constant = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "rms_norm_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            shared=0,
            pdl=True,
            constant=constant,
        ),
    )
