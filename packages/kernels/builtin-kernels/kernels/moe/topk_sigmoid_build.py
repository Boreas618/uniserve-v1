"""The build module of `topk_sigmoid`'s CUDA kernel.

One unit compiled into a cubin.

The expert count, the top-k width and the warps of a block are the unit's
definitions; the signature is the kernel's parameter list in its order, the
scores' pointer type being a constant the launch states (`moe.rs`). Every other
parameter is a launch value: the scores' storage kind, the renormalization, the
routed scale, the rounding, the bias, and the map, the live count and the
expert load, which are null pointers without them.
"""

from evoserve_compile import cuda


def compile(request):
    warps = request.field("warps")
    unit = cuda.Unit(
        source=request.package / "topk_sigmoid.cu",
        standard="c++20",
        definitions={
            "EVOSERVE_EXPERTS": request.field("experts"),
            "EVOSERVE_TOP": request.field("top"),
            "EVOSERVE_WARPS": warps,
        },
    )
    signature = {
        "scores": request.field("scores"),
        "score_kind": "i32",
        "row_stride": "i64",
        "rows": "i32",
        "experts": "i32",
        "top": "i32",
        "renormalize": "i32",
        "scale": "fp32",
        "rounded": "i32",
        "bias": "*fp32",
        "ids": "*i32",
        "weights": "*fp32",
        "map": "*i32",
        "live": "*u32",
        "load": "*i64",
    }
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            "evoserve_topk_sigmoid",
            warps,
            signature,
            pdl=True,
            # The selection bias, a model parameter no kernel of a step writes.
            constant=("bias",),
        ),
    )
