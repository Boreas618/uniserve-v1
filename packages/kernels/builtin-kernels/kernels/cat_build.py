"""Build module for vectorized single-launch last-axis concat CUDA kernel."""

from uniserve_compile import cuda

SIGNATURE = {
    "left": "*u8",
    "right": "*u8",
    "out": "*u8",
    "rows": "i64",
    "left_bytes": "i64",
    "right_bytes": "i64",
    "tiles_per_row": "i64",
}


def compile(request):
    name = str(request.field("KERNEL"))
    unit = cuda.Unit(
        source=request.package / "cat_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=8, signature=SIGNATURE, shared=0, pdl=True
        ),
    )
