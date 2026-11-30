"""Build module of the per-token columns PDL CUDA kernel."""

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "columns.cu",
        standard="c++20",
    )
    signature = {
        "offsets": "*u32",
        "lengths": "*u32",
        "queries": "*u32",
        "entry_out": "*u32",
        "position_out": "*i32",
        "live_out": "*u8",
        "leading_out": "*i32",
        "trailing_out": "*i32",
        "tokens": "i32",
        "entries": "i32",
        "has_queries": "i32",
    }
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="evoserve_columns_build",
            warps=4,
            signature=signature,
            pdl=True,
        ),
    )
