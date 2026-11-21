"""Build module for small-M BF16 PDL Tensor-Core GEMM (`small_bf16.cu`)."""

from uniserve_compile import cuda

SIGNATURE = {
    "input": "*bf16",
    "weight": "*bf16",
    "out": "*bf16",
    "m": "i32",
    "n": "i32",
    "k": "i32",
    "in_stride": "i64",
    "w_stride": "i64",
    "out_stride": "i64",
    "alpha": "fp32",
}

KERNELS = {
    "uniserve_gemm_bf16_m16n8",
    "uniserve_gemm_bf16_m16n16",
}


def compile(request):
    name = str(request.field("KERNEL"))
    if name not in KERNELS:
        raise ValueError(f"unknown small BF16 GEMM kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "small_bf16.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=4, signature=SIGNATURE, shared=0, pdl=True
        ),
    )
