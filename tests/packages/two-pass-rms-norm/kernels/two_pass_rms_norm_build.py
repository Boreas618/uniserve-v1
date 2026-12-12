"""The build module of the two-pass BF16 row norm, one block a row.

``THREADS``, the module's one constant, is the thread count of a block: the
unit is compiled with it as a definition, and the launch metadata states it as
whole warps. The kernel is launched as an ordinary grid, without programmatic
dependent launch.
"""

from hlse_compile import cuda

SIGNATURE = {
    "x": "*bf16",
    "w": "*bf16",
    "y": "*bf16",
    "columns": "i32",
    "eps": "fp32",
    "centred": "i32",
}


def compile(request):
    threads = int(request.field("THREADS"))
    unit = cuda.Unit(
        source=request.package / "two_pass_rms_norm.cu",
        standard="c++20",
        definitions={"THREADS": threads},
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="two_pass_rms_norm_bf16",
            warps=threads // 32,
            signature=SIGNATURE,
        ),
    )
