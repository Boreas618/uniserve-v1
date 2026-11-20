"""The build module of `sampling_from_logits`'s kernel: one CUDA unit compiled
into a cubin.

The warps of a block are the kernel's constant `warps` (`mod.rs`), defined as
`UNISERVE_WARPS`; the cubin's signature is the order the kernel launches its
arguments in. The block keeps its histogram and its candidate list in static
shared memory, so the launch asks for no dynamic shared memory.
"""

from uniserve_compile import cuda

#: The kernel's parameters in launch order, as a module's signature spells them.
SIGNATURE = {
    "logits": "*fp32",
    "row_stride": "i64",
    "rows": "i32",
    "vocabulary": "i32",
    "parameters": "*fp32",
    "draws": "*fp32",
    "tokens": "*i32",
    "valid": "*i32",
}


def compile(request):
    warps = request.field("warps")
    unit = cuda.Unit(
        source=request.package / "sampling_from_logits.cu",
        standard="c++20",
        definitions={"UNISERVE_WARPS": warps},
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="uniserve_sampling_from_logits", warps=warps, signature=SIGNATURE
        ),
    )
