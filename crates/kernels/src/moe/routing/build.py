"""The build module of `topk_softmax`'s CUDA kernel.

One unit compiled into a cubin.

The expert count, the top-k width and the warps of a block are the unit's
definitions; the signature is the kernel's parameter list in its order, the
scores' and the scale's pointer types being the constants the launch states
(`mod.rs`). Every other parameter is a launch value: the storage kinds, the
renormalization, and the map, the live count and the expert load, which are
null pointers without them.
"""

from uniserve_compile import cuda


def compile(request):
    warps = request.field("warps")
    unit = cuda.Unit(
        source=request.package / "topk_softmax.cu",
        standard="c++20",
        definitions={
            "UNISERVE_EXPERTS": request.field("experts"),
            "UNISERVE_TOP": request.field("top"),
            "UNISERVE_WARPS": warps,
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
        "scale": request.field("scale"),
        "scale_kind": "i32",
        "ids": "*i32",
        "weights": "*fp32",
        "map": "*i32",
        "live": "*u32",
        "load": "*i64",
    }
    cuda.cubin(
        request, unit, cuda.Kernel("uniserve_topk_softmax", warps, signature)
    )
