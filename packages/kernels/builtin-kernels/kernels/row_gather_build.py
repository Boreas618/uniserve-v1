"""Build module for vectorized 16-byte Blackwell PDL row-gather CUDA kernels."""

from uniserve_compile import cuda

ID_TYPES = {
    "uniserve_row_gather_u32_u128": "*u32",
    "uniserve_row_gather_i32_u128": "*i32",
    "uniserve_row_gather_i64_u128": "*i64",
}


def compile(request):
    name = str(request.field("KERNEL"))
    if name not in ID_TYPES:
        raise ValueError(f"unknown row_gather kernel: {name}")
    signature = {
        "ids": ID_TYPES[name],
        "table": "*u8",
        "out": "*u8",
        "tokens": "i64",
        "row_bytes": "i64",
        "first": "i64",
        "table_rows": "i64",
        "tiles_per_row": "i64",
        "clamp_neg": "i32",
    }
    unit = cuda.Unit(
        source=request.package / "row_gather_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=8, signature=signature, shared=0, pdl=True
        ),
    )
