"""Build module for native 1-D PDL CUDA rotary factor tables."""

from evoserve_compile import cuda

KERNELS = {
    "evoserve_rotary_1d_f32_i32": "*i32",
    "evoserve_rotary_1d_f32_i64": "*i64",
    "evoserve_rotary_1d_f32_u32": "*u32",
}


def compile(request):
    name = str(request.field("KERNEL"))
    pos_ty = KERNELS.get(name)
    if pos_ty is None:
        raise ValueError(f"unknown rotary CUDA kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "rotary_cuda.cu",
        standard="c++17",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=4,
            signature={
                "positions": pos_ty,
                "frequencies": "*fp32",
                "cosine": "*fp32",
                "sine": "*fp32",
                "total": "i64",
                "columns": "i32",
                "scale": "fp32",
            },
            shared=0,
            pdl=True,
            constant=(),
        ),
    )
