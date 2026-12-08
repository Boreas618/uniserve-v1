"""Build module for Blackwell PDL BF16 activation kernels (`act_cuda.cu`)."""

from hlse_compile import cuda

RELU2_SIGNATURE = {
    "x": "*bf16",
    "out": "*bf16",
    "elements": "i64",
}

SILU_MUL_SIGNATURE = {
    "gate": "*bf16",
    "up": "*bf16",
    "out": "*bf16",
    "rows": "i32",
    "cols": "i32",
    "gate_stride": "i64",
    "up_stride": "i64",
}

KERNELS = {
    "hlse_relu2_bf16": (8, RELU2_SIGNATURE),
    "hlse_silu_mul_bf16": (8, SILU_MUL_SIGNATURE),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "act_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            shared=0,
            pdl=True,
        ),
    )
