"""The build module of Qwen3.6 MTP's fused dual RMSNorm + concat kernels."""

from uniserve_compile import cuda


def compile(request):
    kernel_name = str(
        request.fields.get("KERNEL", "uniserve_dual_rms_norm_cat_bf16")
    )
    unit = cuda.Unit(
        source=request.package / "dual_norm_cat.cu",
        standard="c++20",
    )
    if kernel_name == "uniserve_embed_dual_rms_norm_cat_bf16":
        signature = {
            "ids": "*u32",
            "embed_table": "*bf16",
            "left_weight": "*bf16",
            "right": "*bf16",
            "right_weight": "*bf16",
            "out": "*bf16",
            "vocab_size": "i32",
            "width": "i32",
            "eps": "fp32",
            "centred": "i32",
        }
    else:
        signature = {
            "left": "*bf16",
            "left_weight": "*bf16",
            "right": "*bf16",
            "right_weight": "*bf16",
            "out": "*bf16",
            "width": "i32",
            "eps": "fp32",
            "centred": "i32",
        }
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=8,
            signature=signature,
            pdl=True,
        ),
    )
