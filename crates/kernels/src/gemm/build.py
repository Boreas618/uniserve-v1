"""The build module of `gemm`'s cuBLASLt kernel.

One unit of host code, linked with cuBLASLt into a native module.

Every constant the kernel's launch computes is a definition of the unit, by
its own name (`mod.rs`): the cuBLASLt data types and compute type, the weight
order and whether a bias is added.
"""

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "gemm.cpp",
        standard="c++20",
        definitions=dict(request.fields),
    )
    cuda.native(request, [unit], libraries=["cublasLt"])
