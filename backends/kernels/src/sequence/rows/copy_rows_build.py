"""Build module for vectorized direct `copy_rows` CUDA kernel."""

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "copy_rows_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="uniserve_copy_rows_bytes",
            warps=8,
            signature={
                "source": "*u8",
                "destination": "*u8",
                "src_indices": "*i32",
                "dst_indices": "*i32",
                "count": "i32",
                "row_bytes": "i64",
                "same_buf": "i32",
            },
            shared=0,
        ),
    )
