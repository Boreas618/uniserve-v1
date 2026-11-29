"""Build module for vectorized CUDA recurrent-state page copies."""

from evoserve_compile import cuda

SIGNATURE = {
    "arena": "*u8",
    "into": "*i64",
    "source": "*i64",
    "pick": "*i32",
    "sizes": "*i64",
    "rows": "i64",
    "sources": "i64",
}


def compile(request):
    unit = cuda.Unit(
        source=request.package / "copy_pages.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="copy_pages",
            warps=8,
            signature=SIGNATURE,
            shared=0,
            pdl=True,
        ),
    )
