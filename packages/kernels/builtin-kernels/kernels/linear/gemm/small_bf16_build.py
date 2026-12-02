"""Build module for small-M BF16 PDL GEMV and Tensor-Core GEMM."""

from evoserve_compile import cuda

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
    "evoserve_gemv_bf16_m1_r1": 4,
    "evoserve_gemv_bf16_m1_r2": 4,
    "evoserve_gemv_bf16_m1_r4": 4,
    "evoserve_gemv_bf16_m4_r1": 4,
    "evoserve_gemv_bf16_m4_r2": 4,
    "evoserve_gemv_bf16_m4_r4": 4,
    "evoserve_gemv_bf16_m8_r1": 4,
    "evoserve_gemv_bf16_m8_r2": 4,
    "evoserve_gemv_bf16_m8_r4": 4,
    "evoserve_gemm_bf16_m8_kw8": 8,
    "evoserve_gemm_bf16_m8_kw16": 16,
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps = KERNELS.get(name)
    if warps is None:
        raise ValueError(f"unknown small BF16 GEMM kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "small_bf16.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=SIGNATURE,
            shared=0,
            pdl=True,
            # The weight, a model parameter no kernel of a step writes.
            constant=("weight",),
        ),
    )
