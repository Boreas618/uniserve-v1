"""Build module for MXFP8 row encoding and sort+MXFP8 (`mxfp8_rows_cuda.cu`)."""

from hlse_compile import cuda

MXFP8_ROWS_SIGNATURE = {
    "x": "*bf16",
    "codes": "*u8",
    "scales": "*u8",
    "rows": "i32",
    "columns": "i32",
    "x_stride": "i32",
}

SORT_MXFP8_SIGNATURE = {
    "ids": "*i32",
    "live_tokens": "*i32",
    "hidden": "*bf16",
    "tile_to_expert": "*i32",
    "tile_to_limit": "*i32",
    "expanded_to_permuted": "*i32",
    "permuted_to_expanded": "*i32",
    "permuted_to_token": "*i32",
    "total_padded_tokens": "*i32",
    "num_non_exiting_tiles": "*i32",
    "x_codes": "*u8",
    "x_scales": "*u8",
    "tokens": "i32",
    "top": "i32",
    "local_experts": "i32",
    "local_offset": "i32",
    "tile_tokens": "i32",
    "columns": "i32",
    "x_stride": "i64",
}

KERNELS = {
    "hlse_mxfp8_rows_bf16": (8, MXFP8_ROWS_SIGNATURE),
    "hlse_sort_mxfp8_bf16": (32, SORT_MXFP8_SIGNATURE),
}


def compile(request):
    name = str(request.field("KERNEL"))
    shared = int(request.field("SHARED"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "mxfp8_rows_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            shared=shared,
            pdl=True,
        ),
    )
