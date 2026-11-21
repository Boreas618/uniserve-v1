"""Build module for direct `copy_rows` and batched `copy_rows_batch` CUDA."""

from evoserve_compile import cuda

BATCH_SIGNATURE = {
    **{f"d{i}": "*u8" for i in range(32)},
    **{f"s{i}": "*u8" for i in range(32)},
    "src_indices": "*i32",
    "dst_indices": "*i32",
    "count": "i32",
    "row_bytes": "i64",
    "num_views": "i32",
    "src_rows": "i64",
    "dst_rows": "i64",
}

SINGLE_SIGNATURE = {
    "source": "*u8",
    "destination": "*u8",
    "src_indices": "*i32",
    "dst_indices": "*i32",
    "count": "i32",
    "row_bytes": "i64",
    "same_buf": "i32",
    "src_rows": "i64",
    "dst_rows": "i64",
}


def compile(request):
    kernel_name = str(request.field("KERNEL"))
    signature = (
        BATCH_SIGNATURE
        if kernel_name == "evoserve_copy_rows_batch32_bytes"
        else SINGLE_SIGNATURE
    )
    unit = cuda.Unit(
        source=request.package / "copy_rows_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=8,
            signature=signature,
            shared=0,
            pdl=True,
        ),
    )
