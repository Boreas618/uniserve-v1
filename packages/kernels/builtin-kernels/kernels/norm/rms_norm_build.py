"""Build module for vectorized single-CTA-per-row Blackwell PDL BF16 RMSNorm."""

from evoserve_compile import cuda

SIGNATURE = {
    "x": "*bf16",
    "w": "*bf16",
    "y": "*bf16",
    "rows": "i64",
    "columns": "i32",
    "eps": "fp32",
    "centred": "i32",
}


def compile(request):
    name = str(request.field("KERNEL"))
    unit = cuda.Unit(
        source=request.package / "rms_norm_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=8,
            signature=SIGNATURE,
            shared=0,
            pdl=True,
            # The RMSNorm gain, a model parameter no kernel of a step writes.
            constant=("w",),
        ),
    )
