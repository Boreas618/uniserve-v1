"""Build module for `mxfp8_gemm`'s CUDA 13 cuBLASLt native kernel."""

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "mxfp8_gemm.cu",
        standard="c++17",
        cuda=True,
        definitions=dict(request.fields),
    )
    cuda.native(request, [unit], libraries=["cublasLt"])
