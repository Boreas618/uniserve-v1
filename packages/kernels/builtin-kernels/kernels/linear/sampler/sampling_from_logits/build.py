"""The build module of the sampler's draw and distribution kernels.

One CUDA unit compiled into a cubin of the one entry the call names. The source
holds three entries over one selection of each row's kept set: the draw
(``evoserve_sampling_from_logits``), the distribution the draw takes its token
from (``evoserve_sampling_distribution``), and the distribution of a greedy
choice (``evoserve_sampling_one_hot``). The call's ``kernel`` constant
names the entry, and its ``warps`` (``sampling.rs``) are defined as
``EVOSERVE_WARPS``; the cubin's signature is the order the kernel launches its
arguments in. The block keeps its histogram and its candidate list in static
shared memory, so the launch asks for no dynamic shared memory.
"""

from evoserve_compile import cuda

#: Each entry's parameters in launch order, as a module's signature spells them.
SIGNATURES = {
    "evoserve_sampling_from_logits": {
        "logits": "*fp32",
        "row_stride": "i64",
        "rows": "i32",
        "vocabulary": "i32",
        "parameters": "*fp32",
        "draws": "*fp32",
        "tokens": "*i32",
        "valid": "*i32",
    },
    "evoserve_sampling_distribution": {
        "logits": "*fp32",
        "row_stride": "i64",
        "rows": "i32",
        "vocabulary": "i32",
        "parameters": "*fp32",
        "distribution": "*fp32",
        "distribution_stride": "i64",
        "valid": "*i32",
    },
    "evoserve_sampling_one_hot": {
        "tokens": "*i32",
        "rows": "i32",
        "vocabulary": "i32",
        "distribution": "*fp32",
        "distribution_stride": "i64",
    },
}


def compile(request):
    name = str(request.field("kernel"))
    if name not in SIGNATURES:
        raise SystemExit(f"the sampler has no entry {name!r}")
    warps = request.field("warps")
    unit = cuda.Unit(
        source=request.package / "sampling_from_logits.cu",
        standard="c++20",
        definitions={"EVOSERVE_WARPS": warps},
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(name=name, warps=warps, signature=SIGNATURES[name]),
    )
