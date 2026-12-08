"""Build module for per-expert RMSNorm + MoE combine (combine_normed_cuda)."""

from hlse_compile import cuda

COMBINE_NORMED_SIGNATURE = {
    "products": "*bf16",
    "expanded": "*i32",
    "weights": "*fp32",
    "tile_to_expert": "*i32",
    "norm": "*fp32",
    "out": "*bf16",
    "tokens": "i32",
    "hidden": "i32",
    "top": "i32",
    "tile": "i32",
    "held": "i32",
    "eps": "fp32",
}

COMBINE_NORMED_PUBLISH_SIGNATURE = {
    "products": "*bf16",
    "expanded": "*i32",
    "weights": "*fp32",
    "tile_to_expert": "*i32",
    "norm": "*fp32",
    "shared_out": "*bf16",
    "out": "*bf16",
    "publish_buf": "*u8",
    "publish_local": "*u8",
    "publish_region_bytes": "i64",
    "tokens": "i32",
    "hidden": "i32",
    "top": "i32",
    "tile": "i32",
    "held": "i32",
    "eps": "fp32",
    "rank": "i32",
    "ranks": "i32",
}

KERNELS = {
    "hlse_combine_normed_w8_bf16": (8, COMBINE_NORMED_SIGNATURE),
    "hlse_combine_normed_w16_bf16": (16, COMBINE_NORMED_SIGNATURE),
    "hlse_combine_normed_w16c2_bf16": (16, COMBINE_NORMED_SIGNATURE),
    "hlse_combine_normed_bt_w8_bf16": (8, COMBINE_NORMED_PUBLISH_SIGNATURE),
    "hlse_combine_normed_bt_w16_bf16": (16, COMBINE_NORMED_PUBLISH_SIGNATURE),
    "hlse_combine_normed_bt_w16c2_bf16": (16, COMBINE_NORMED_PUBLISH_SIGNATURE),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "combine_normed_cuda.cu",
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
        ),
    )
